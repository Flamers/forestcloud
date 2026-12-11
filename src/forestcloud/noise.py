"""Noise handling: drop pre-classified noise, then find *missed* noise.

find_missed_noise (all tile-local, vectorised; no per-point python, no global KD-tree)
-------------------------------------------------------------------------------------
Never touched: ground-class points and points with hag-estimate < ``noise_min_hag`` (1 m) for high-noise rules.
A point is removed when one of:

LOW    z < terrain - noise_low_m (default 2 m): below a coarse true-terrain surface (TIN built from the ground
       class; lowest-percentile grid if none).  Typical "multipath / below ground" noise.
ISO    isolated voxel: the 3x3x3 block of ``noise_voxel_m`` voxels around the point holds only the point itself.
STAT   statistical outlier: the 3x3x3 block holds <= ``noise_k`` points (sparse) AND the mean distance to the
       ``noise_k`` nearest neighbours exceeds median + ``noise_std_ratio`` * 1.4826*MAD of the same quantity
       measured on reference windows of this tile (robust, so adapts to the tile's own density; the kNN search is
       confined to the voxel neighbourhood of the candidates, so the KD-tree stays small).

ISO and STAT candidates are then checked for vertical support - this is what protects real canopy-top single
returns and tall thin treetops: a candidate is *kept* if >= ``noise_support_min`` (2) other points lie in the
column below it (+-1 cell of ``noise_support_cell_m`` = 2 m, from 0.5 m to ``noise_gap_m`` = 3 m below).  A tree tip
or a crown-top return always has crown material directly under it; a floating bird/cloud/atmospheric return has
a vertical gap.  Understory points are supported by ground/vegetation below.  Consequence: noise that floats
< ~3 m directly above canopy is (deliberately) not removed.

Tile + buffer: ``core_bounds`` restricts only the statistics (counts) to the core; all points (buffer too) act as
neighbours, and noise in the buffer is removed as well.
Density adaptivity: the voxel is max(``noise_voxel_m``, 1.5 x median kNN spacing measured on reference windows),
so sparse airborne data (1-3 pts/m2) and ultra-dense TLS plots are both handled with the same defaults.
Memory (measured, see report): coordinates are handled in 2M-point chunks; the dominant temporaries are the sorted
int64 voxel keys (8 B/pt, freed before the kNN stage), 3 bool flag arrays (3 B/pt) and, for the support test, the
sorted keys of the points in candidate columns (<= 8 B/pt).  Peak extra ~ 15-40 B/pt, never a full-tile KD-tree.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from .ground import CHUNK, _scaled, _xy_extent, crs_units, build_ground_surface, in_core, n_core, core_count

_B = 1 << 21          # voxel index radix (21 bits per axis)
_ZQ = 0.25            # z quantisation of the support test (m)
_ZR = 1 << 16


# --------------------------------------------------------------------------- simple stage
def drop_noise_classes(pc, cfg, core_bounds=None):
    """Remove points whose class is in ``cfg.noise_classes``."""
    cls = pc.rec["classification"]
    noise = np.isin(cls, np.asarray(cfg.noise_classes, dtype=np.uint8)) if len(cfg.noise_classes) else np.zeros(len(pc), bool)
    n_in = n_core(pc, core_bounds)
    n_rm = core_count(pc, noise, core_bounds)
    out = pc.select(~noise) if noise.any() else pc
    return out, {"n_in": n_in, "n_removed": n_rm, "n_out": n_in - n_rm,
                 "classes": list(cfg.noise_classes)}


# --------------------------------------------------------------------------- numba kernels
@njit(cache=True)
def _runs(sk):
    n = len(sk)
    u = 0
    for i in range(n):
        if i == 0 or sk[i] != sk[i - 1]:
            u += 1
    uk = np.empty(u, np.int64)
    uc = np.empty(u, np.int32)
    j = -1
    for i in range(n):
        if i == 0 or sk[i] != sk[i - 1]:
            j += 1
            uk[j] = sk[i]
            uc[j] = 1
        else:
            uc[j] += 1
    return uk, uc


@njit(cache=True)
def _block_counts(uk, uc):
    """Per unique voxel: number of points in its 3x3x3 neighbourhood (monotone two-pointer, 9 sweeps)."""
    U = len(uk)
    out = np.zeros(U, np.int32)
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            off = np.int64(dx) * _B * _B + np.int64(dy) * _B
            j = 0
            for i in range(U):
                lo = uk[i] + off - 1
                hi = uk[i] + off + 1
                while j < U and uk[j] < lo:
                    j += 1
                k = j
                while k < U and uk[k] <= hi:
                    out[i] += uc[k]
                    k += 1
    return out


# --------------------------------------------------------------------------- helpers
class _Grid:
    """Integer voxel origin shared by all chunks of one call."""

    def __init__(self, pc, vox):
        h, r = pc.header, pc.rec
        self.vox = vox
        self.o = [float(r[n].min()) * h.scales[i] + h.offsets[i] for i, n in enumerate(("X", "Y", "Z"))]

    def keys(self, x, y, z):
        v = self.vox
        ix = np.floor((x - self.o[0]) / v).astype(np.int64) + 2
        iy = np.floor((y - self.o[1]) / v).astype(np.int64) + 2
        iz = np.floor((z - self.o[2]) / v).astype(np.int64) + 2
        return (ix * _B + iy) * _B + iz


def _dilate(keys, r):
    offs = [(dx * _B + dy) * _B + dz for dx in range(-r, r + 1) for dy in range(-r, r + 1) for dz in range(-r, r + 1)]
    return np.unique((keys[:, None] + np.asarray(offs, np.int64)[None, :]).ravel())


def _mean_knn(tree, q, k, ub=np.inf, cap=None):
    out = np.empty(len(q))
    for a in range(0, len(q), 500_000):
        d = tree.query(q[a:a + 500_000], k=k + 1, workers=1, distance_upper_bound=ub)[0][:, 1:]
        if cap is not None:
            d = np.where(np.isfinite(d), d, cap)
        out[a:a + 500_000] = d.mean(axis=1)
    return out


def _reference_spacing(pc, cfg, nonground, n_windows=3, win=40.0, edge=4.0, max_pts=120_000, unit=1.0):
    """(median, MAD) of mean kNN distance on a few random windows of the tile (non-ground points)."""
    rng = np.random.default_rng(12345)
    cand = np.flatnonzero(nonground[::max(1, len(pc) // 200_000)]) * max(1, len(pc) // 200_000)
    if len(cand) == 0:
        return None
    ctr = rng.choice(cand, size=min(n_windows, len(cand)), replace=False)
    centres = []
    h, r = pc.header, pc.rec
    for i in ctr:
        centres.append((float(r["X"][i]) * h.scales[0] + h.offsets[0], float(r["Y"][i]) * h.scales[1] + h.offsets[1]))
    meds = []
    x0, y0, x1, y1 = _xy_extent(pc)
    dens = len(pc) / max((x1 - x0) * (y1 - y0), 1.0)          # pts / m^2 (rough)
    win = float(np.clip(np.sqrt(max_pts / dens), 6.0 * unit, win * unit))    # keep each reference tree small
    edge = min(edge * unit, win / 4)
    for (wx, wy) in centres:
        P = []
        for a in range(0, len(pc), CHUNK):
            b = min(a + CHUNK, len(pc))
            x, y, z = _scaled(pc, a, b)
            m = (np.abs(x - wx) < win / 2) & (np.abs(y - wy) < win / 2)
            if m.any():
                P.append(np.column_stack((x[m], y[m], z[m], nonground[a:b][m])))
        if not P:
            continue
        P = np.concatenate(P)
        if len(P) < cfg.noise_k + 2:
            continue
        d = _mean_knn(cKDTree(P[:, :3]), P[:, :3], cfg.noise_k)
        inner = (np.abs(P[:, 0] - wx) < win / 2 - edge) & (np.abs(P[:, 1] - wy) < win / 2 - edge) & (P[:, 3] > 0)
        if inner.sum() > 50:
            meds.append(d[inner])
    if not meds:
        return None
    d = np.concatenate(meds)
    med = float(np.median(d))
    return med, float(np.median(np.abs(d - med)))


# --------------------------------------------------------------------------- main stage
def find_missed_noise(pc, cfg, core_bounds=None, surface=None, noise_low_m: float = 2.0,
                      noise_min_hag: float = 1.0, noise_gap_m: float = 3.0,
                      noise_support_min: int = 2, noise_support_cell_m: float = 2.0,
                      noise_iso_max: int = 1, return_mask: bool = False, noise_protect_classes=None):
    """Detect and REMOVE missed noise (see module docstring).  Returns (pc, stats)."""
    N = len(pc)
    stats = {"n_in": n_core(pc, core_bounds), "n_low": 0, "n_isolated": 0, "n_statistical": 0,
             "n_protected": 0, "n_removed": 0, "n_out": 0, "n_candidates_sparse": 0}
    if not cfg.detect_missed_noise or N == 0:
        stats["n_out"] = stats["n_in"]
        return pc, stats
    k = int(cfg.noise_k)
    uxy, uz = crs_units(pc.header)
    mx, mz = 1.0 / uxy, 1.0 / uz                      # metres -> native units
    noise_low_m, noise_min_hag, noise_gap_m = noise_low_m * mz, noise_min_hag * mz, noise_gap_m * mz
    noise_support_cell_m *= mx
    if noise_protect_classes is None:
        noise_protect_classes = (9, 17, 20) if cfg.ground_class == 2 else ()
    cls = pc.rec["classification"]
    # ground (and protected classes: water, bridges, ignored-ground) are never touched
    is_ground = (cls == cfg.ground_class)
    if len(noise_protect_classes):
        is_ground |= np.isin(cls, np.asarray(noise_protect_classes, np.uint8))
    # density-adaptive scale: never finer than 1.5x the tile's typical point spacing (robust reference windows)
    ref = _reference_spacing(pc, cfg, ~is_ground, unit=mx)
    vox = float(cfg.noise_voxel_m) * mx
    if ref is not None:
        vox = max(vox, 1.5 * ref[0])
    stats["voxel_m"] = vox * uxy
    g = _Grid(pc, vox)

    # ---- pass 1: sorted voxel keys -> unique voxels -> 3x3x3 block counts
    keys = np.empty(N, np.int64)
    for a in range(0, N, CHUNK):
        b = min(a + CHUNK, N)
        keys[a:b] = g.keys(*_scaled(pc, a, b))
    keys.sort()
    uk, uc = _runs(keys)
    del keys
    n27u = _block_counts(uk, uc)
    del uc

    # ---- terrain floor (coarse true surface) for LOW rule and min-hag rule
    if surface is None:
        surface = build_ground_surface(pc, cfg, grid_m=max(3.0, 3 * cfg.ground_grid_m))   # metres (converted inside)

    # ---- pass 2: flags per chunk
    iso = np.zeros(N, bool)
    sparse = np.zeros(N, bool)
    low = np.zeros(N, bool)
    for a in range(0, N, CHUNK):
        b = min(a + CHUNK, N)
        x, y, z = _scaled(pc, a, b)
        n27 = n27u[np.searchsorted(uk, g.keys(x, y, z))]
        hagE = z - surface.height_at(x, y)
        ng = ~is_ground[a:b]
        low[a:b] = ng & (hagE < -noise_low_m)
        hi_ok = ng & (hagE >= noise_min_hag) & ~low[a:b]
        iso[a:b] = hi_ok & (n27 <= noise_iso_max)
        sparse[a:b] = hi_ok & (n27 <= k) & ~iso[a:b]
        del x, y, z, n27, hagE
    del n27u

    # ---- vertical-support protection first (cheap), then the kNN test only for the unsupported sparse points
    cand = np.flatnonzero(iso | sparse)
    prot_c = _supported(pc, cand, g, noise_support_cell_m, noise_gap_m, noise_support_min, _ZQ * mz) if len(cand) else np.zeros(0, bool)
    stats["n_candidates_sparse"] = int(len(cand))
    stat = np.zeros(N, bool)
    ci = cand[~prot_c & ~iso[cand]]
    del sparse
    if len(ci):
        if ref is not None:
            med, mad = ref
            thr = max(med + cfg.noise_std_ratio * 1.4826 * mad, 1.5 * med)
            thr = min(thr, 1.5 * vox)
            cap = 2.0 * vox
            _stat_strips(pc, ci, k, cap, thr, 2.0 * vox, stat)
            stats["stat_threshold_m"] = thr * uxy
            stats["ref_median_m"] = med * uxy
    protected = prot_c
    rm = low.copy()
    ck = np.unique(np.concatenate([cand[~protected & iso[cand]], np.flatnonzero(stat)]))
    rm[ck] = True
    is_iso_rm = np.zeros(N, bool); is_iso_rm[ck] = iso[ck]
    is_stat_rm = np.zeros(N, bool); is_stat_rm[ck] = stat[ck] & ~iso[ck]
    stats["n_low"] = core_count(pc, low, core_bounds)
    stats["n_isolated"] = core_count(pc, is_iso_rm, core_bounds)
    stats["n_statistical"] = core_count(pc, is_stat_rm, core_bounds)
    prot_mask = np.zeros(N, bool); prot_mask[cand[protected]] = True
    stats["n_protected"] = core_count(pc, prot_mask, core_bounds)
    del prot_mask, is_iso_rm, is_stat_rm, iso, stat, low
    stats["n_removed"] = core_count(pc, rm, core_bounds)
    stats["n_out"] = stats["n_in"] - stats["n_removed"]
    if return_mask:
        stats["removed_mask"] = rm
    out = pc.select(~rm) if rm.any() else pc
    return out, stats


def _stat_strips(pc, ci, k, cap, thr, halo_m, stat, target=600_000):
    """kNN outlier test for candidate indices ``ci`` using x-strips of ~``target`` points (+halo) as local trees.

    Each strip's KD-tree is bounded (~target points) regardless of tile size -> memory is O(target), and the
    kNN of a candidate is exact as long as its neighbours lie within ``halo_m`` (distances are capped there).
    """
    h, r = pc.header, pc.rec
    X = r["X"]
    X0 = int(X.min())
    bin_int = max(1, int(round(1.0 / h.scales[0])))
    halo = int(np.ceil(halo_m)) + 1
    bins = ((X - X0) // bin_int).astype(np.int32)
    nb = int(bins.max()) + 1
    cnt = np.bincount(bins, minlength=nb)
    start = np.r_[0, np.cumsum(cnt)]
    order = np.argsort(bins, kind="stable")
    cb_bins = bins[ci]
    del bins
    # strip edges (in bins) so each strip holds ~target points
    cs = np.cumsum(cnt)
    edges = np.unique(np.r_[0, np.searchsorted(cs, np.arange(target, cs[-1], target)) + 1, nb])
    for e0, e1 in zip(edges[:-1], edges[1:]):
        sel = (cb_bins >= e0) & (cb_bins < e1)
        if not sel.any():
            continue
        lo, hi = max(e0 - halo, 0), min(e1 + halo, nb)
        idx = order[start[lo]:start[hi]]
        x, y, z = _xyz_at(pc, idx)
        tree = cKDTree(np.column_stack((x, y, z)), balanced_tree=False, compact_nodes=False)
        del x, y, z, idx
        cc = ci[sel]
        for a in range(0, len(cc), 500_000):
            s_ = cc[a:a + 500_000]
            x, y, z = _xyz_at(pc, s_)
            d = _mean_knn(tree, np.column_stack((x, y, z)), k, ub=cap, cap=cap)
            stat[s_[d > thr]] = True
        del tree


def _xyz_at(pc, idx):
    h, r = pc.header, pc.rec
    return (r["X"][idx].astype(np.float64) * h.scales[0] + h.offsets[0],
            r["Y"][idx].astype(np.float64) * h.scales[1] + h.offsets[1],
            r["Z"][idx].astype(np.float64) * h.scales[2] + h.offsets[2])


def _keys_at(pc, g, idx):
    h, r = pc.header, pc.rec
    x = r["X"][idx].astype(np.float64) * h.scales[0] + h.offsets[0]
    y = r["Y"][idx].astype(np.float64) * h.scales[1] + h.offsets[1]
    z = r["Z"][idx].astype(np.float64) * h.scales[2] + h.offsets[2]
    return g.keys(x, y, z)


def _supported(pc, cand, g, cell, gap, need, zres=_ZQ):
    """For each candidate index: True if >= ``need`` points lie 0.5..gap m below it in the +-1 cell column."""
    h, r = pc.header, pc.rec
    N = len(pc)
    ox, oy, oz = g.o

    def cellkey(x, y):
        return (np.floor((x - ox) / cell).astype(np.int64) + 2) * _B + (np.floor((y - oy) / cell).astype(np.int64) + 2)

    def xyz_at(idx):
        return (r["X"][idx].astype(np.float64) * h.scales[0] + h.offsets[0],
                r["Y"][idx].astype(np.float64) * h.scales[1] + h.offsets[1],
                r["Z"][idx].astype(np.float64) * h.scales[2] + h.offsets[2])

    cx, cy, cz = xyz_at(cand)
    ck = cellkey(cx, cy)
    nbr = np.asarray([dx * _B + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1)], np.int64)
    wanted = np.unique((np.unique(ck)[:, None] + nbr[None, :]).ravel())
    parts = []
    for a in range(0, N, CHUNK):
        b = min(a + CHUNK, N)
        x, y, z = _scaled(pc, a, b)
        kk = cellkey(x, y)
        p = np.searchsorted(wanted, kk)
        p[p >= len(wanted)] = len(wanted) - 1
        m = wanted[p] == kk
        if m.any():
            zq = np.clip(np.floor((z[m] - oz) / zres).astype(np.int64) + 2, 0, _ZR - 1)
            parts.append(kk[m] * _ZR + zq)
    allk = np.concatenate(parts)
    del parts
    allk.sort()
    zq_c = np.clip(np.floor((cz - oz) / zres).astype(np.int64) + 2, 0, _ZR - 1)
    lo_q = np.clip(zq_c - int(np.ceil(gap / zres)), 0, _ZR - 1)
    hi_q = np.clip(zq_c - 2, 0, _ZR - 1)           # >= 0.25-0.5 m below
    lo_a = np.clip(zq_c + 2, 0, _ZR - 1)
    hi_a = np.clip(zq_c + int(np.ceil(gap / zres)), 0, _ZR - 1)
    below = np.zeros(len(cand), np.int32)
    above = np.zeros(len(cand), np.int32)
    for o in nbr:
        base = (ck + o) * _ZR
        below += (np.searchsorted(allk, base + hi_q, side="right") - np.searchsorted(allk, base + lo_q, side="left")).astype(np.int32)
        above += (np.searchsorted(allk, base + hi_a, side="right") - np.searchsorted(allk, base + lo_a, side="left")).astype(np.int32)
    return (below >= need) | (above >= need)
