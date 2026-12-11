"""Large stem / trunk candidate detector (for human validation).

Pipeline (all vectorised numpy / numba, tile-local, memory ~ O(points in the HAG window)):

1. Keep points with HAG in the working window [-0.3, stem_track_max_m]; the *slice* is
   [stem_slice_min_m, stem_slice_max_m] (default 0.5-3.0 m) cut into bins of stem_bin_m (0.5 m).
2. Per bin, per spatial block (<= 32 m core + radius pad, so raster memory is bounded whatever the
   tile size) a binary 2-D occupancy raster is built and correlated (FFT) with a signed ring kernel
   (ring = +, interior disc = -) for a geometric ladder of radii (multi-scale: coarser cells for
   bigger radii).  Peaks = circle-centre hypotheses (robust to partly visible stems / clutter).
3. Every hypothesis is refined on the raw points in an annulus: RANSAC 3-point circles ->
   Taubin fit on inliers -> rmse, 36-sector arc coverage, interior-clutter ratio  (numba).
4. Hypotheses of different bins are chained (nearest centre/similar radius, <=1 bin gap), a line
   centre(h) gives the lean; all chain points are de-leaned and pooled for one final Taubin fit
   -> dbh, rmse, arc coverage.  Chains need >= stem_min_bins bins.
5. Score in 0..1 (bins, arc coverage, fit residual, verticality, interior emptiness).  The stem is then
   tracked up to stem_track_max_m (12-sector support per 0.25 m) for ``height_extent``.

Tiling contract (SPEC addendum 2): ``detect_stems(pc, cfg, core_bounds=(xmin, ymin, xmax, ymax))`` runs
on a buffered tile and reports only candidates whose centre lies in ``[min, max)`` of the core; the
buffer must be >= ~2 m (stem radius + lean + clutter margin).  ``merge_candidates`` dedupes lists from
several tiles; ``StemWriter`` streams per-tile results to the three output files with memory bounded
by the candidates (not the tile points).

Airborne data: 0.5-3 m HAG points exist only as sparse understorey returns, so a candidate needs
>= ``stem_min_ring_pts`` points on its ring in >= 3 bins; typical ALS yields zero candidates.
"""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field

import numba as nb
import numpy as np
from scipy import fft as sfft
from scipy.ndimage import maximum_filter

__all__ = ["StemCandidate", "detect_stems", "write_candidates", "merge_candidates", "StemWriter"]

N_SECT = 36
SPARSE_MAX_CELLS = 2500   # occupied raster cells below which sparse voting beats FFT correlation
_DBG = None   # set to a list to collect rejection diagnostics (dev only)

_REVIEW_DTYPE = np.dtype([("x", "f8"), ("y", "f8"), ("z", "f8"), ("hag", "f4"),
                          ("cls", "u1"), ("intensity", "u2")])


@dataclass
class StemCandidate:
    id: int
    x: float                 # centre at breast height (1.3 m HAG), CRS units
    y: float
    z_base: float            # ground elevation at the stem
    height_extent: float     # m of contiguous stem support (from the lowest supported bin)
    dbh_m: float             # 2 * fitted radius of the pooled (de-leaned) circle
    n_points: int            # points supporting the pooled circle fit
    circle_fit_rmse: float   # m
    arc_coverage: float      # 0..1 fraction of the 36 angular sectors with support
    score: float             # 0..1
    lean_deg: float = 0.0
    n_bins: int = 0
    interior_ratio: float = 0.0   # points inside the circle / ring points (stems are hollow for the scanner)
    continuity: float = 0.0       # fraction of 0.25 m slice bins with >=3/12 sectors supported
    pass_id: str = "A"            # A = chained 0.5 m bins, B = single thick slice
    review: np.ndarray | None = field(default=None, repr=False, compare=False)  # _REVIEW_DTYPE points in cylinder


# --------------------------------------------------------------------------------------------
# parameters
# --------------------------------------------------------------------------------------------
_DEFAULTS = dict(
    stem_bin_m=0.5,
    stem_cell_m=0.03,
    stem_min_bins=3,
    stem_min_arc=0.30,
    stem_min_ring_pts=12,
    stem_track_max_m=12.0,
    stem_hough_min=0.22,
    stem_max_lean_deg=15.0,
    stem_review_max_pts=20000,
    stem_multipass=True,
    stem_hough_min_b=0.15,
    stem_cell_b_m=0.05,
    stem_min_cont=0.5,
    stem_min_cont_b=0.7,
    stem_b_max_interior=0.30,
    stem_b_min_arc=0.40,
    stem_gate_pts=14.0,
    stem_gate_pts_b=24.0,
    stem_gate_vert_pts=8.0,
    stem_b_max_dbh_m=1.2,
    stem_min_pts_per_arc_m=25.0,
    stem_col_min_pts=8.0,
)


def _p(cfg, name):
    return getattr(cfg, name, _DEFAULTS.get(name))


# --------------------------------------------------------------------------------------------
# numba kernels
# --------------------------------------------------------------------------------------------
@nb.njit(cache=True)
def _taubin(px, py, n):
    """Taubin circle fit (Chernov's Newton form). returns (ok, cx, cy, r)."""
    if n < 3:
        return False, 0.0, 0.0, 0.0
    mx = 0.0
    my = 0.0
    for i in range(n):
        mx += px[i]
        my += py[i]
    mx /= n
    my /= n
    Mxx = Myy = Mxy = Mxz = Myz = Mzz = 0.0
    for i in range(n):
        u = px[i] - mx
        v = py[i] - my
        z = u * u + v * v
        Mxx += u * u
        Myy += v * v
        Mxy += u * v
        Mxz += u * z
        Myz += v * z
        Mzz += z * z
    Mxx /= n
    Myy /= n
    Mxy /= n
    Mxz /= n
    Myz /= n
    Mzz /= n
    Mz = Mxx + Myy
    Cov_xy = Mxx * Myy - Mxy * Mxy
    Var_z = Mzz - Mz * Mz
    A3 = 4.0 * Mz
    A2 = -3.0 * Mz * Mz - Mzz
    A1 = Var_z * Mz + 4.0 * Cov_xy * Mz - Mxz * Mxz - Myz * Myz
    A0 = Mxz * (Mxz * Myy - Myz * Mxy) + Myz * (Myz * Mxx - Mxz * Mxy) - Var_z * Cov_xy
    A22 = A2 + A2
    A33 = A3 + A3 + A3
    x = 0.0
    y = A0
    for _ in range(25):
        Dy = A1 + x * (A22 + x * A33)
        if Dy == 0.0:
            break
        xnew = x - y / Dy
        if xnew == x or not np.isfinite(xnew):
            break
        ynew = A0 + xnew * (A1 + xnew * (A2 + xnew * A3))
        if abs(ynew) >= abs(y):
            break
        x = xnew
        y = ynew
    DET = x * x - x * Mz + Cov_xy
    if abs(DET) < 1e-18:
        return False, 0.0, 0.0, 0.0
    xc = (Mxz * (Myy - x) - Myz * Mxy) / DET / 2.0
    yc = (Myz * (Mxx - x) - Mxz * Mxy) / DET / 2.0
    rr = xc * xc + yc * yc + Mz - 2.0 * x
    if rr <= 0 or not np.isfinite(rr):
        return False, 0.0, 0.0, 0.0
    return True, xc + mx, yc + my, math.sqrt(rr)


@nb.njit(cache=True)
def _circ3(x1, y1, x2, y2, x3, y3):
    a = x2 - x1
    b = y2 - y1
    c = x3 - x1
    d = y3 - y1
    e = a * (x1 + x2) + b * (y1 + y2)
    f = c * (x1 + x3) + d * (y1 + y3)
    g = 2.0 * (a * (y3 - y2) - b * (x3 - x2))
    if abs(g) < 1e-9:
        return False, 0.0, 0.0, 0.0
    cx = (d * e - b * f) / g
    cy = (a * f - c * e) / g
    return True, cx, cy, math.hypot(x1 - cx, y1 - cy)


@nb.njit(cache=True)
def _sector_cov(px, py, mask, n, cx, cy):
    hit = np.zeros(N_SECT, np.uint8)
    for i in range(n):
        if mask[i]:
            a = math.atan2(py[i] - cy, px[i] - cx)
            s = int((a + math.pi) / (2.0 * math.pi) * N_SECT)
            if s >= N_SECT:
                s = N_SECT - 1
            hit[s] = 1
    return hit.sum() / N_SECT


@nb.njit(cache=True)
def _refine(cx0, cy0, r0, sx, sy, starts, gx0, gy0, gnx, gny, gcell, min_pts, seed, n_iter):
    """Refine circle hypotheses on the raw points of one bin (points grid-sorted).
    out columns: ok, cx, cy, R, rmse, cov, n_in, interior_ratio"""
    nc = len(cx0)
    out = np.zeros((nc, 8))
    for k in range(nc):
        cx = cx0[k]
        cy = cy0[k]
        r0k = r0[k]
        # per-candidate seed: result independent of block partition / tile layout
        np.random.seed(seed + int(round(cx * 50.0)) * 7919 + int(round(cy * 50.0)) * 104729 + int(round(r0k * 100.0)))
        rmax_s = 1.4 * r0k + 0.1
        rmin_a = 0.75 * r0k - 0.03
        rmax_p = 1.3 * r0k + 0.05
        nr = int(math.ceil(rmax_s / gcell))
        ix0 = int((cx - gx0) / gcell)
        iy0 = int((cy - gy0) / gcell)
        # gather
        m = 0
        for gy in range(max(iy0 - nr, 0), min(iy0 + nr, gny - 1) + 1):
            for gx in range(max(ix0 - nr, 0), min(ix0 + nr, gnx - 1) + 1):
                c = gy * gnx + gx
                m += starts[c + 1] - starts[c]
        if m < min_pts:
            continue
        bx = np.empty(m)
        by = np.empty(m)
        m = 0
        for gy in range(max(iy0 - nr, 0), min(iy0 + nr, gny - 1) + 1):
            for gx in range(max(ix0 - nr, 0), min(ix0 + nr, gnx - 1) + 1):
                c = gy * gnx + gx
                for j in range(starts[c], starts[c + 1]):
                    d = math.hypot(sx[j] - cx, sy[j] - cy)
                    if d <= rmax_s:
                        bx[m] = sx[j]
                        by[m] = sy[j]
                        m += 1
        # annulus pool
        pool = np.empty(m, np.int64)
        npool = 0
        for j in range(m):
            d = math.hypot(bx[j] - cx, by[j] - cy)
            if d >= rmin_a and d <= rmax_p:
                pool[npool] = j
                npool += 1
        if npool < min_pts:
            continue
        best_n = 0
        bcx = 0.0
        bcy = 0.0
        bR = 0.0
        for _ in range(n_iter):
            i1 = pool[np.random.randint(0, npool)]
            i2 = pool[np.random.randint(0, npool)]
            i3 = pool[np.random.randint(0, npool)]
            if i1 == i2 or i2 == i3 or i1 == i3:
                continue
            ok, ccx, ccy, R = _circ3(bx[i1], by[i1], bx[i2], by[i2], bx[i3], by[i3])
            if not ok or R < 0.75 * r0k or R > 1.3 * r0k:
                continue
            if math.hypot(ccx - cx, ccy - cy) > 0.4 * r0k + 0.05:
                continue
            tol = 0.02 + 0.03 * R
            cnt = 0
            for jj in range(npool):
                j = pool[jj]
                if abs(math.hypot(bx[j] - ccx, by[j] - ccy) - R) <= tol:
                    cnt += 1
            if cnt > best_n:
                best_n = cnt
                bcx = ccx
                bcy = ccy
                bR = R
        if best_n < min_pts:
            continue
        ix = np.empty(npool)
        iy = np.empty(npool)
        for it in range(2):
            tol = 0.02 + 0.03 * bR
            ni = 0
            for jj in range(npool):
                j = pool[jj]
                if abs(math.hypot(bx[j] - bcx, by[j] - bcy) - bR) <= tol:
                    ix[ni] = bx[j]
                    iy[ni] = by[j]
                    ni += 1
            ok, ccx, ccy, R = _taubin(ix, iy, ni)
            if not ok or R < 0.6 * r0k or R > 1.6 * r0k:
                ni = 0
                break
            bcx, bcy, bR = ccx, ccy, R
        if ni < min_pts:
            continue
        tol = 0.02 + 0.03 * bR
        ni = 0
        ss = 0.0
        hit = np.zeros(N_SECT, np.uint8)
        nint = 0
        for j in range(m):
            d = math.hypot(bx[j] - bcx, by[j] - bcy)
            e = d - bR
            if abs(e) <= tol:
                ni += 1
                ss += e * e
                a = math.atan2(by[j] - bcy, bx[j] - bcx)
                s = int((a + math.pi) / (2.0 * math.pi) * N_SECT)
                if s >= N_SECT:
                    s = N_SECT - 1
                hit[s] = 1
            elif d < 0.6 * bR:
                nint += 1
        if ni < min_pts:
            continue
        out[k, 0] = 1.0
        out[k, 1] = bcx
        out[k, 2] = bcy
        out[k, 3] = bR
        out[k, 4] = math.sqrt(ss / ni)
        out[k, 5] = hit.sum() / N_SECT
        out[k, 6] = ni
        out[k, 7] = nint / ni
    return out


@nb.njit(cache=True)
def _pooled(ax, ay, bx, by, R0, hlo, hhi, sx, sy, sh, starts, gx0, gy0, gnx, gny, gcell, tolfac):
    """Pooled de-leaned fit. Centre(h) = (ax+bx*h, ay+by*h).
    returns (ok, cx0, cy0, R, rmse, cov, n_in, interior_ratio)  cx0/cy0 = centre at h=0."""
    hm = 0.5 * (hlo + hhi)
    cxm = ax + bx * hm
    cym = ay + by * hm
    lean = max(abs(bx), abs(by)) * (hhi - hlo) * 0.5
    rs = R0 * 1.3 + 0.12 + lean
    nr = int(math.ceil(rs / gcell))
    ix0 = int((cxm - gx0) / gcell)
    iy0 = int((cym - gy0) / gcell)
    n = 0
    for gy in range(max(iy0 - nr, 0), min(iy0 + nr, gny - 1) + 1):
        for gx in range(max(ix0 - nr, 0), min(ix0 + nr, gnx - 1) + 1):
            c = gy * gnx + gx
            n += starts[c + 1] - starts[c]
    ux = np.empty(n)
    uy = np.empty(n)
    mm = 0
    for gy in range(max(iy0 - nr, 0), min(iy0 + nr, gny - 1) + 1):
        for gx in range(max(ix0 - nr, 0), min(ix0 + nr, gnx - 1) + 1):
            c = gy * gnx + gx
            for j in range(starts[c], starts[c + 1]):
                h = sh[j]
                if h < hlo or h > hhi:
                    continue
                ux[mm] = sx[j] - bx * h
                uy[mm] = sy[j] - by * h
                mm += 1
    ox = ax
    oy = ay
    R = R0
    ni = 0
    ix = np.empty(mm)
    iy = np.empty(mm)
    msk = np.zeros(mm, np.bool_)
    for it in range(3):
        tol = tolfac * (0.02 + 0.03 * R)
        ni = 0
        for j in range(mm):
            ok_ = abs(math.hypot(ux[j] - ox, uy[j] - oy) - R) <= tol
            msk[j] = ok_
            if ok_:
                ix[ni] = ux[j]
                iy[ni] = uy[j]
                ni += 1
        ok, ccx, ccy, RR = _taubin(ix, iy, ni)
        if not ok or RR < 0.6 * R0 or RR > 1.6 * R0 or math.hypot(ccx - ox, ccy - oy) > 0.6 * R0 + 0.1:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ox, oy, R = ccx, ccy, RR
    tol = tolfac * (0.02 + 0.03 * R)
    ni = 0
    ss = 0.0
    nint = 0
    hit = np.zeros(N_SECT, np.uint8)
    for j in range(mm):
        d = math.hypot(ux[j] - ox, uy[j] - oy)
        e = d - R
        if abs(e) <= tol:
            ni += 1
            ss += e * e
            a = math.atan2(uy[j] - oy, ux[j] - ox)
            s = int((a + math.pi) / (2.0 * math.pi) * N_SECT)
            if s >= N_SECT:
                s = N_SECT - 1
            hit[s] = 1
        elif d < 0.6 * R:
            nint += 1
    if ni < 3:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return 1.0, ox, oy, R, math.sqrt(ss / ni), hit.sum() / N_SECT, float(ni), nint / ni


@nb.njit(cache=True)
def _track(ax, ay, bx, by, R, sx, sy, sh, sz, starts, gx0, gy0, gnx, gny, gcell, hmax, dh):
    """12-sector support per height bin of the stem cylinder (centre line) over HAG -0.5 .. hmax.
    returns (support[nb] int sectors, ground elevation (mean of z-hag near base))"""
    hbase = -0.5
    nbn = int((hmax - hbase) / dh) + 1
    sup = np.zeros((nbn, 12), np.uint8)
    rs = R + 0.3 + max(abs(bx), abs(by)) * hmax
    nr = int(math.ceil(rs / gcell))
    cxm = ax + bx * 1.3
    cym = ay + by * 1.3
    ix0 = int((cxm - gx0) / gcell)
    iy0 = int((cym - gy0) / gcell)
    gsum = 0.0
    gn = 0
    for gy in range(max(iy0 - nr, 0), min(iy0 + nr, gny - 1) + 1):
        for gx in range(max(ix0 - nr, 0), min(ix0 + nr, gnx - 1) + 1):
            c = gy * gnx + gx
            for j in range(starts[c], starts[c + 1]):
                h = sh[j]
                if h < hbase or h > hmax:
                    continue
                cx = ax + bx * h
                cy = ay + by * h
                d = math.hypot(sx[j] - cx, sy[j] - cy)
                if h < 0.6 and d < R + 1.5:
                    gsum += sz[j] - h
                    gn += 1
                tol = 0.04 + 0.06 * R + 0.012 * max(h, 0.0)
                if abs(d - R) <= tol:
                    b = int((h - hbase) / dh)
                    if b < 0 or b >= nbn:
                        continue
                    a = math.atan2(sy[j] - cy, sx[j] - cx)
                    s = int((a + math.pi) / (2.0 * math.pi) * 12)
                    if s >= 12:
                        s = 12 - 1
                    sup[b, s] = 1
    cnt = np.zeros(nbn, np.int32)
    for b in range(nbn):
        for s in range(12):
            cnt[b] += sup[b, s]
    return cnt, (gsum / gn if gn > 0 else np.nan)


@nb.njit(cache=True)
def _cyl_count(ax, ay, bx, by, rad, hlo, hhi, sx, sy, sh, starts, gx0, gy0, gnx, gny, gcell, out):
    """collect indices of points inside the (leaning) cylinder; returns count (out sized by caller, -1 = full)"""
    hm = 0.5 * (hlo + hhi)
    cxm = ax + bx * hm
    cym = ay + by * hm
    rs = rad + max(abs(bx), abs(by)) * (hhi - hlo) * 0.5
    nr = int(math.ceil(rs / gcell))
    ix0 = int((cxm - gx0) / gcell)
    iy0 = int((cym - gy0) / gcell)
    n = 0
    for gy in range(max(iy0 - nr, 0), min(iy0 + nr, gny - 1) + 1):
        for gx in range(max(ix0 - nr, 0), min(ix0 + nr, gnx - 1) + 1):
            c = gy * gnx + gx
            for j in range(starts[c], starts[c + 1]):
                h = sh[j]
                if h < hlo or h > hhi:
                    continue
                if math.hypot(sx[j] - (ax + bx * h), sy[j] - (ay + by * h)) <= rad:
                    if n < len(out):
                        out[n] = j
                    n += 1
    return n


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
class _Grid:
    """uniform 1 m cell CSR grid over (x,y) points (sorted copies)."""

    def __init__(self, x, y, cell=1.0):
        self.cell = cell
        self.gx0 = float(x.min()) - 1e-6
        self.gy0 = float(y.min()) - 1e-6
        self.nx = int((x.max() - self.gx0) / cell) + 1
        self.ny = int((y.max() - self.gy0) / cell) + 1
        ix = ((x - self.gx0) / cell).astype(np.int64)
        iy = ((y - self.gy0) / cell).astype(np.int64)
        key = iy * self.nx + ix
        self.order = np.argsort(key, kind="stable")
        ks = key[self.order]
        self.starts = np.searchsorted(ks, np.arange(self.nx * self.ny + 1)).astype(np.int64)


def _radii(rmin, rmax, ratio=1.10):
    n = int(math.ceil(math.log(rmax / rmin) / math.log(ratio))) + 1
    return np.geomspace(rmin, rmax, max(n, 2))


def _groups(radii, cell0):
    """split radii in octaves, each with its own raster cell"""
    out = []
    i = 0
    while i < len(radii):
        lo = radii[i]
        j = i
        while j < len(radii) and radii[j] < 2.0 * lo:
            j += 1
        j = max(j, i + 1)
        out.append((radii[i:j], max(cell0, lo / 3.5)))
        i = j
    return out


def _ring_kernel(r, cell):
    hw = max(0.6 * cell, 0.03 + 0.05 * r)
    kr = int(math.ceil((r + hw) / cell)) + 1
    ax = (np.arange(-kr, kr + 1)) * cell
    X, Y = np.meshgrid(ax, ax)
    d = np.hypot(X, Y)
    ring = np.abs(d - r) <= hw
    disc = d <= (r - hw - 0.02)
    k = np.zeros(d.shape, np.float32)
    nr_ = max(ring.sum(), 1)
    k[ring] = 1.0 / nr_
    nd = disc.sum()
    if nd > 0:
        k[disc] = -0.6 / nd
    return k


@nb.njit(cache=True)
def _vote(oy, ox, H, W, ptr_r, dy_r, dx_r, w_r, ptr_d, dy_d, dx_d, w_d, nrad):
    """sparse correlation of an occupancy list with signed ring kernels: best score / radius index per cell"""
    best = np.full((H, W), -1.0, np.float32)
    bidx = np.zeros((H, W), np.int16)
    acc = np.zeros((H, W), np.float32)
    for ri in range(nrad):
        acc[:, :] = 0.0
        wr = w_r[ri]
        wd = w_d[ri]
        for k in range(len(oy)):
            y0 = oy[k]
            x0 = ox[k]
            for t in range(ptr_r[ri], ptr_r[ri + 1]):
                y = y0 - dy_r[t]
                x = x0 - dx_r[t]
                if y >= 0 and y < H and x >= 0 and x < W:
                    acc[y, x] += wr
            for t in range(ptr_d[ri], ptr_d[ri + 1]):
                y = y0 - dy_d[t]
                x = x0 - dx_d[t]
                if y >= 0 and y < H and x >= 0 and x < W:
                    acc[y, x] += wd
        for y in range(H):
            for x in range(W):
                if acc[y, x] > best[y, x]:
                    best[y, x] = acc[y, x]
                    bidx[y, x] = ri
    return best, bidx


def _sparse_kernels(radii, cell, kcache):
    key = ("sp", tuple(round(float(r), 5) for r in radii), round(cell, 5))
    v = kcache.get(key)
    if v is not None:
        return v
    ptr_r, dy_r, dx_r, w_r = [0], [], [], []
    ptr_d, dy_d, dx_d, w_d = [0], [], [], []
    for r in radii:
        K = _ring_kernel(float(r), cell)
        kr = K.shape[0] // 2
        yy, xx = np.nonzero(K > 0)
        dy_r += list(yy - kr)
        dx_r += list(xx - kr)
        w_r.append(float(K[K > 0][0]) if len(yy) else 0.0)
        ptr_r.append(len(dy_r))
        yy, xx = np.nonzero(K < 0)
        dy_d += list(yy - kr)
        dx_d += list(xx - kr)
        w_d.append(float(K[K < 0][0]) if len(yy) else 0.0)
        ptr_d.append(len(dy_d))
    v = (np.array(ptr_r, np.int64), np.array(dy_r, np.int64), np.array(dx_r, np.int64), np.array(w_r, np.float32),
         np.array(ptr_d, np.int64), np.array(dy_d, np.int64), np.array(dx_d, np.int64), np.array(w_d, np.float32))
    kcache[key] = v
    return v


def _hough_block(px, py, x0_full, y0_full, wx_full, wy_full, groups, core, thr, kcache, max_peaks, pad_full):
    """px,py: bin points inside block+pad. window [x0,x0+wx]x[y0,y0+wy].  core: (xmin,ymin,xmax,ymax) of
    admissible centres.  returns arrays cx, cy, r, score."""
    pk_x, pk_y, pk_r, pk_s = [], [], [], []
    for radii, cell in groups:
        sh_ = pad_full - (1.2 * radii[-1] + 0.2)        # each octave only needs its own radius as margin
        sh_ = max(sh_, 0.0)
        x0, y0 = x0_full + sh_, y0_full + sh_
        wx, wy = wx_full - 2 * sh_, wy_full - 2 * sh_
        W = int(wx / cell) + 2
        H = int(wy / cell) + 2
        ix = ((px - x0) / cell).astype(np.int64)
        iy = ((py - y0) / cell).astype(np.int64)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        flat = np.unique(iy[ok] * W + ix[ok])           # occupied cells, row-major (== np.nonzero of a dense raster)
        n_occ = len(flat)
        if n_occ < 8:
            continue
        if n_occ <= SPARSE_MAX_CELLS:
            oy, ox = np.divmod(flat, W)
            sk = _sparse_kernels(radii, cell, kcache)
            best, bidx = _vote(oy.astype(np.int64), ox.astype(np.int64), H, W, *sk[:4], *sk[4:], len(radii))
        else:
            O = np.zeros((H, W), np.float32)
            O.ravel()[flat] = 1.0
            kmax = int(math.ceil((radii[-1] + 0.03 + 0.05 * radii[-1]) / cell)) + 2
            shape = (sfft.next_fast_len(H + 2 * kmax + 1, real=True), sfft.next_fast_len(W + 2 * kmax + 1, real=True))
            FO = sfft.rfft2(O, shape, workers=1)
            best = np.full((H, W), -1.0, np.float32)
            bidx = np.zeros((H, W), np.int16)
            for ri, r in enumerate(radii):
                kk = (round(float(r), 5), round(cell, 5))
                K = kcache.get(kk)
                if K is None:
                    K = _ring_kernel(float(r), cell)
                    kcache[kk] = K
                kr = K.shape[0] // 2
                Kp = np.zeros(shape, np.float32)
                Kp[:K.shape[0], :K.shape[1]] = K
                C = sfft.irfft2(FO * sfft.rfft2(Kp, shape, workers=1), shape, workers=1)
                C = C[kr:kr + H, kr:kr + W]
                upd = C > best
                best[upd] = C[upd]
                bidx[upd] = ri
        # restrict to admissible centre window; only cells >= thr can be peaks, so the (expensive) non-maximum
        # suppression filter runs on the bounding box of those candidates only (identical result)
        cxs = x0 + (np.arange(W) + 0.5) * cell
        cys = y0 + (np.arange(H) + 0.5) * cell
        xi = (cxs >= core[0]) & (cxs < core[2])
        yi = (cys >= core[1]) & (cys < core[3])
        if not (xi.any() and yi.any()):
            continue
        nms = int(max(3, round(radii[0] * 1.2 / cell))) | 1
        hw_ = nms // 2
        c0 = best >= thr
        ys_ = np.flatnonzero(c0.any(axis=1))
        if len(ys_) == 0:
            continue
        xs_ = np.flatnonzero(c0.any(axis=0))
        ya, yb = max(int(ys_[0]) - hw_, 0), min(int(ys_[-1]) + hw_ + 1, H)
        xa, xb = max(int(xs_[0]) - hw_, 0), min(int(xs_[-1]) + hw_ + 1, W)
        sub = best[ya:yb, xa:xb]
        mf = maximum_filter(sub, size=nms, mode="constant", cval=-1.0)
        pk = (sub >= thr) & (sub == mf)
        pk &= (yi[ya:yb, None] & xi[None, xa:xb])
        yy, xx = np.nonzero(pk)
        if len(yy):
            yy = yy + ya
            xx = xx + xa
            pk_x.append(cxs[xx])
            pk_y.append(cys[yy])
            pk_r.append(radii[bidx[yy, xx]])
            pk_s.append(best[yy, xx])
    if not pk_x:
        return None
    cx = np.concatenate(pk_x)
    cy = np.concatenate(pk_y)
    r = np.concatenate(pk_r)
    s = np.concatenate(pk_s)
    # cross-scale NMS
    o = np.argsort(-s)
    if len(o) > max_peaks:
        o = o[:max_peaks]
    cx, cy, r, s = cx[o], cy[o], r[o], s[o]
    from scipy.spatial import cKDTree
    t = cKDTree(np.column_stack((cx, cy)))
    keep = np.ones(len(cx), bool)
    for i in range(len(cx)):
        if not keep[i]:
            continue
        for j in t.query_ball_point((cx[i], cy[i]), 0.7 * r[i] + 0.04):
            if j > i:
                keep[j] = False
    return cx[keep], cy[keep], r[keep], s[keep]


def _column_gate(qxs, qys, bid, nb, gnx, gny, min_pts, cell=0.25, stripe=64):
    """Fine-scale vertical-column prefilter -> bool raster (gny, gnx) on the 1 m gate grid.

    A trunk is a vertical cylinder: within a 3x3 block of ``cell`` (0.25 m) cells at least ``min(3, nb)`` of the
    HAG bins must each hold >= ``min_pts`` returns.  Scattered foliage / understorey of airborne data fails this
    (measured: 5 of 26 M cells pass at 6 pts on a 17.9 M-point USGS tile, 0 at 8; every true candidate in the
    FOR-instance plots has >= 12).  Computed in horizontal stripes so memory is bounded by the tile *width* only.
    Cells are then reduced to 1 m and dilated by one cell.  ``min_pts <= 0`` disables the gate (all True)."""
    from scipy.ndimage import uniform_filter, maximum_filter
    if min_pts <= 0:
        return np.ones((gny, gnx), bool)
    k = 4                                            # sub-cells per metre (cell = 0.25 m)
    need = min(3, nb)
    out = np.zeros((gny, gnx), bool)
    order = np.argsort(qys, kind="stable")
    ys_sorted = qys[order]
    for y0 in range(0, gny, stripe):
        y1 = min(y0 + stripe, gny)
        lo = np.searchsorted(ys_sorted, y0 - 1.0, side="left")
        hi = np.searchsorted(ys_sorted, y1 + 1.0, side="left")
        if hi - lo < min_pts * need:
            continue
        sel = order[lo:hi]
        rows = int(round((y1 - y0 + 2) * k))
        iy = ((qys[sel] - (y0 - 1.0)) * k).astype(np.int64)
        ix = (qxs[sel] * k).astype(np.int64)
        W = gnx * k
        m = (iy >= 0) & (iy < rows) & (ix >= 0) & (ix < W)
        iy, ix, b = iy[m], ix[m], bid[sel][m]
        stack = np.empty((nb, rows, W), np.float32)
        for bb in range(nb):
            mb = b == bb
            c = np.bincount(iy[mb] * W + ix[mb], minlength=rows * W).reshape(rows, W).astype(np.float32)
            stack[bb] = uniform_filter(c, size=3, mode="constant") * 9.0
        third = np.partition(stack, nb - need, axis=0)[nb - need]
        ok = third >= min_pts
        ok = ok[k:k + (y1 - y0) * k]                  # drop the 1 m halo rows
        out[y0:y1] = ok.reshape(y1 - y0, k, gnx, k).any(axis=(1, 3))
    return maximum_filter(out.astype(np.uint8), size=3, mode="constant") > 0


def _fallback_hag(pc, cfg):
    """crude HAG if pc.hag is missing: nearest-3 IDW of ground-class grid minima"""
    from scipy.spatial import cKDTree
    cls = pc.classification
    g = cls == getattr(cfg, "ground_class", 2)
    if g.sum() < 20:
        return None
    x, y, z = pc.x, pc.y, pc.z
    gx, gy, gz = x[g], y[g], z[g]
    cell = 1.0
    ix = np.floor((gx - gx.min()) / cell).astype(np.int64)
    iy = np.floor((gy - gy.min()) / cell).astype(np.int64)
    key = ix * 1000003 + iy
    o = np.lexsort((gz, key))
    first = np.r_[True, key[o][1:] != key[o][:-1]]
    sel = o[first]
    t = cKDTree(np.column_stack((gx[sel], gy[sel])))
    d, i = t.query(np.column_stack((x, y)), k=min(3, len(sel)))
    d = np.maximum(d, 1e-3)
    w = 1.0 / d
    gzs = gz[sel][i]
    if gzs.ndim == 1:
        return (z - gzs).astype(np.float32)
    return (z - (w * gzs).sum(1) / w.sum(1)).astype(np.float32)


# --------------------------------------------------------------------------------------------
# detector
# --------------------------------------------------------------------------------------------
def detect_stems(pc, cfg, core_bounds=None, return_debug=False):
    """Detect candidate large stems.

    pc: PointCloud (pc.hag normally filled; if None a crude HAG from ground class is used, if that fails -> []).
    core_bounds: (xmin, ymin, xmax, ymax) - only candidates whose centre is in [min,max) are returned
                 (use with a buffered tile).  None = whole cloud.
    Never raises on weak/airborne data: returns [] (exceptions inside are not swallowed for real bugs).
    """
    n_all = len(pc)
    if n_all < 100:
        return []
    hag = pc.hag
    if hag is None:
        hag = _fallback_hag(pc, cfg)
        if hag is None:
            return []
    smin = float(_p(cfg, "stem_slice_min_m"))
    smax = float(_p(cfg, "stem_slice_max_m"))
    track_max = float(_p(cfg, "stem_track_max_m"))
    binm = float(_p(cfg, "stem_bin_m"))
    cell0 = float(_p(cfg, "stem_cell_m"))
    min_bins_cfg = int(_p(cfg, "stem_min_bins"))
    min_arc = float(_p(cfg, "stem_min_arc"))
    min_ring = int(_p(cfg, "stem_min_ring_pts"))
    thr = float(_p(cfg, "stem_hough_min"))
    max_lean = float(_p(cfg, "stem_max_lean_deg"))
    min_dbh = float(cfg.stem_min_dbh_m)
    max_dbh = float(cfg.stem_max_dbh_m)
    min_score = float(cfg.stem_min_score)
    rev_cap = int(_p(cfg, "stem_review_max_pts"))

    rec = pc.rec
    names = rec.dtype.names
    h = pc.header
    try:                                   # all internal geometry is in metres; USGS tiles are in (US survey) feet
        from .ground import crs_units
        mxy, mz = crs_units(h)
    except Exception:
        mxy = mz = 1.0
    wmask = (hag >= -0.5) & (hag <= track_max) & np.isfinite(hag)
    if "classification" in names:
        # ground (and noise) points cannot belong to a stem: HAG errors on slopes would create phantom stems
        bad = rec["classification"] == getattr(cfg, "ground_class", 2)
        for c_ in getattr(cfg, "noise_classes", ()):
            bad |= rec["classification"] == c_
        wmask &= ~bad
    smask = wmask & (hag >= smin) & (hag < smax)
    if int(np.count_nonzero(smask)) < min_ring * 3:
        return []                      # airborne-like: nothing in the stem slice
    qidx = np.nonzero(smask)[0]
    # local coordinates (exact from the integer record; float-safe for big UTM values)
    x0i = int(rec["X"][qidx].min())
    y0i = int(rec["Y"][qidx].min())
    ox = x0i * h.scales[0] + h.offsets[0]
    oy = y0i * h.scales[1] + h.offsets[1]
    qx = (rec["X"][qidx].astype(np.int64) - x0i) * (h.scales[0] * mxy)
    qy = (rec["Y"][qidx].astype(np.int64) - y0i) * (h.scales[1] * mxy)
    qh = hag[qidx].astype(np.float64)

    if core_bounds is None:
        core = (-1e18, -1e18, 1e18, 1e18)
    else:
        core = ((core_bounds[0] - ox) * mxy, (core_bounds[1] - oy) * mxy, (core_bounds[2] - ox) * mxy, (core_bounds[3] - oy) * mxy)
    rmin = max(0.8 * min_dbh / 2.0, 0.03)
    rmax = min(1.2 * max_dbh / 2.0, 1.8)
    multipass = bool(_p(cfg, "stem_multipass"))
    thr_b = float(_p(cfg, "stem_hough_min_b"))
    cell_b = float(_p(cfg, "stem_cell_b_m"))
    min_cont_a = float(_p(cfg, "stem_min_cont"))
    min_cont_b = float(_p(cfg, "stem_min_cont_b"))
    gate_a = float(_p(cfg, "stem_gate_pts"))       # points in any 2x2 m window of one 0.5 m bin
    gate_v = float(_p(cfg, "stem_gate_vert_pts"))
    gate_b = float(_p(cfg, "stem_gate_pts_b"))     # ... of the thick slice
    b_max_int = float(_p(cfg, "stem_b_max_interior"))
    b_min_arc = float(_p(cfg, "stem_b_min_arc"))
    b_max_dbh = float(_p(cfg, "stem_b_max_dbh_m"))
    pts_per_m = float(_p(cfg, "stem_min_pts_per_arc_m"))
    pad = rmax * 1.2 + 0.3
    B = 12                       # block size in 1 m gate cells
    kcache = {}

    from scipy.ndimage import uniform_filter

    qx_min, qy_min = float(qx.min()), float(qy.min())
    gx_shift, gy_shift = qx_min, qy_min
    qxs = qx - gx_shift
    qys = qy - gy_shift
    gnx_, gny_ = int(qxs.max()) + 2, int(qys.max()) + 2
    if gnx_ * gny_ > 400_000_000:
        raise MemoryError("stem tile too large for one call; tile it (see core_bounds)")

    def _wcount(px, py):
        """points per 2x2 m window (1 m cells, origin at the slice min)"""
        cnt = np.bincount(py.astype(np.int64) * gnx_ + px.astype(np.int64), minlength=gnx_ * gny_)
        return uniform_filter(cnt.reshape(gny_, gnx_).astype(np.float32), size=2, mode="constant") * 4.0

    # vertical coherence: >= 3 of the bins must hold >= gate_v points in the same 2x2 m window
    nb_a = max(int(round((smax - smin) / binm)), 1)
    bid_a = np.minimum(((qh - smin) / binm).astype(np.int64), nb_a - 1)
    vert = np.zeros((gny_, gnx_), np.int8)
    for b_ in range(nb_a):
        m_ = bid_a == b_
        if m_.sum() >= gate_v:
            vert += (_wcount(qxs[m_], qys[m_]) >= gate_v).astype(np.int8)
    vert_ok = vert >= min(3, nb_a)
    vert_ok &= _column_gate(qxs, qys, bid_a, nb_a, gnx_, gny_, float(_p(cfg, "stem_col_min_pts")))
    thick = _wcount(qxs, qys) >= min(gate_b, gate_a)
    if not (vert_ok & thick).any():
        return []                      # no vertical structure with stem-like density (airborne etc.)

    def _active(px, py, gate):
        return (_wcount(px, py) >= gate) & vert_ok

    # window arrays / grid are built lazily (only when chains exist)
    W = {}

    def _ensure_win():
        if W:
            return
        widx = np.nonzero(wmask)[0]
        wx = (rec["X"][widx].astype(np.int64) - x0i) * (h.scales[0] * mxy)
        wy = (rec["Y"][widx].astype(np.int64) - y0i) * (h.scales[1] * mxy)
        wz = (rec["Z"][widx].astype(np.float64) * h.scales[2] + h.offsets[2]) * mz
        wh = hag[widx].astype(np.float64)
        g = _Grid(wx, wy, 1.0)
        W.update(widx=widx, wgrid=g, sx=wx[g.order], sy=wy[g.order], sh=wh[g.order], sz=wz[g.order],
                 starts=g.starts)

    def _pass(binm, min_bins_cfg, thr, cell0, min_cont, gate):
        nb_bins = max(int(round((smax - smin) / binm)), 1)
        bin_id = np.minimum(((qh - smin) / binm).astype(np.int64), nb_bins - 1)
        groups = _groups(_radii(rmin, rmax), cell0)
        cands = []   # rows: bin, cx, cy, R, rmse, cov, n_in, intr, hough
        for b in range(nb_bins):
            sel = np.nonzero(bin_id == b)[0]
            if len(sel) < min_ring:
                continue
            bx, by = qx[sel], qy[sel]
            bxs, bys = qxs[sel], qys[sel]
            act = _active(bxs, bys, gate)
            if not act.any():
                continue
            from scipy.ndimage import maximum_filter as _mf, label as _label, find_objects as _fo
            act = _mf(act.astype(np.uint8), size=3, mode="constant") > 0     # a centre may lie up to ~2 m from the active window
            # points of this bin sorted by (row, col) of the 1 m gate raster -> any rectangle = <= ny row slices
            nxk = act.shape[1]
            key = (bys.astype(np.int64)) * nxk + bxs.astype(np.int64)
            order_k = np.argsort(key, kind="stable")
            ks = key[order_k]
            bgrid = _Grid(bx, by, 1.0)
            bsx, bsy = bx[bgrid.order], by[bgrid.order]
            lab, nlab = _label(act)
            padc = int(math.ceil(pad)) + 1
            T = 24                                   # max window edge (m): bounds raster memory
            for sl in _fo(lab):
                for ys in range(sl[0].start, sl[0].stop, T):
                    for xs in range(sl[1].start, sl[1].stop, T):
                        ye, xe = min(ys + T, sl[0].stop), min(xs + T, sl[1].stop)
                        if not act[ys:ye, xs:xe].any():
                            continue
                        cx0, cy0 = gx_shift + xs, gy_shift + ys
                        cx1, cy1 = gx_shift + xe, gy_shift + ye
                        if cx1 <= core[0] or cx0 >= core[2] or cy1 <= core[1] or cy0 >= core[3]:
                            continue
                        rows = np.arange(max(ys - padc, 0), min(ye + padc, act.shape[0]))
                        xlo, xhi = max(xs - padc, 0), min(xe + padc, nxk)
                        lo = np.searchsorted(ks, rows * nxk + xlo, side="left")
                        hi = np.searchsorted(ks, rows * nxk + xhi, side="left")
                        m = np.concatenate([order_k[l_:h_] for l_, h_ in zip(lo, hi) if h_ > l_] or [order_k[:0]])
                        if len(m) < min_ring:
                            continue
                        px, py = bx[m], by[m]
                        bcore = (max(cx0, core[0]), max(cy0, core[1]), min(cx1, core[2]), min(cy1, core[3]))
                        res = _hough_block(px, py, cx0 - pad, cy0 - pad, (cx1 - cx0) + 2 * pad, (cy1 - cy0) + 2 * pad,
                                           groups, bcore, thr, kcache, 4000, pad)
                        if res is None:
                            continue
                        pcx, pcy, pr, ps = res
                        rr = _refine(pcx, pcy, pr, bsx, bsy, bgrid.starts, bgrid.gx0, bgrid.gy0, bgrid.nx, bgrid.ny,
                                     bgrid.cell, min_ring, 12345, 150)
                        ok = rr[:, 0] > 0
                        if ok.any():
                            rr = rr[ok]
                            cands.append(np.column_stack((np.full(len(rr), b), rr[:, 1:8], ps[ok])))
        if not cands:
            return []
        C = np.vstack(cands)
        # columns: 0 bin,1 cx,2 cy,3 R,4 rmse,5 cov,6 n,7 intr,8 hough
        good = (C[:, 5] >= min_arc * 0.8) & (C[:, 4] <= 0.30 * C[:, 3] + 0.01) & (C[:, 7] <= 0.8) & \
               (C[:, 3] >= rmin * 0.9) & (C[:, 3] <= rmax * 1.1)
        C = C[good]
        if len(C) == 0:
            return []
        min_bins = min(min_bins_cfg, nb_bins)
        qual = C[:, 5] * (1.0 - np.minimum(C[:, 4] / (0.3 * C[:, 3] + 0.01), 1.0)) * (1.0 - 0.5 * np.minimum(C[:, 7], 1.0)) \
            + 0.1 * np.minimum(C[:, 8], 1.0)
        order = np.argsort(-qual)
        used = np.zeros(len(C), bool)
        bins_idx = [np.nonzero(C[:, 0] == b)[0] for b in range(nb_bins)]

        def _find(chain_c, b, used_):
            idx = bins_idx[b]
            idx = idx[~used_[idx]]
            if len(idx) == 0:
                return -1
            cxp, cyp, Rm = chain_c
            d = np.hypot(C[idx, 1] - cxp, C[idx, 2] - cyp)
            tol = 0.08 + 0.4 * Rm
            okk = (d <= tol) & (np.abs(C[idx, 3] - Rm) <= 0.35 * Rm + 0.03)
            if not okk.any():
                return -1
            cost = d / tol + np.abs(C[idx, 3] - Rm) / (0.35 * Rm + 0.03)
            cost[~okk] = 1e9
            return idx[int(np.argmin(cost))]

        chains = []
        for s in order:
            if used[s]:
                continue
            members = {int(C[s, 0]): int(s)}
            used[s] = True
            for direction in (1, -1):
                b = int(C[s, 0]) + direction
                gaps = 0
                last = int(s)
                while 0 <= b < nb_bins and gaps < 2:
                    mem = [C[i] for i in members.values()]
                    Rm = float(np.median([m_[3] for m_ in mem]))
                    cx_, cy_ = C[last, 1], C[last, 2]
                    j = _find((cx_, cy_, Rm), b, used)
                    if j >= 0:
                        members[b] = j
                        used[j] = True
                        last = j
                        gaps = 0
                    else:
                        gaps += 1
                    b += direction
            if len(members) >= min_bins:
                chains.append(members)
            else:
                # release for other chains? keep simple: members of failed chains stay used (they are weak)
                pass
        if not chains:
            return []
        _ensure_win()

        sx, sy, sh, sz, starts, wgrid = W["sx"], W["sy"], W["sh"], W["sz"], W["starts"], W["wgrid"]
        out = []
        bin_h = smin + (np.arange(nb_bins) + 0.5) * binm
        for members in chains:
            bs = np.array(sorted(members))
            rows = C[[members[b] for b in bs]]
            hh = bin_h[bs]
            w = rows[:, 5] * rows[:, 6]
            w = w / w.sum()
            R0 = float(np.median(rows[:, 3]))
            if len(bs) >= 3:
                A = np.column_stack((np.ones_like(hh), hh))
                Wm = np.sqrt(w)[:, None]
                bxy = np.linalg.lstsq(A * Wm, np.column_stack((rows[:, 1], rows[:, 2])) * Wm, rcond=None)[0]
                ax_, bx_ = bxy[0, 0], bxy[1, 0]
                ay_, by_ = bxy[0, 1], bxy[1, 1]
            else:
                ax_, ay_ = float(np.average(rows[:, 1], weights=w)), float(np.average(rows[:, 2], weights=w))
                bx_ = by_ = 0.0
            slope = math.hypot(bx_, by_)
            lean = math.degrees(math.atan(slope))
            if lean > max_lean * 1.5:
                continue
            hlo, hhi = smin, smax
            res = _pooled(ax_, ay_, bx_, by_, R0, hlo, hhi, sx, sy, sh, starts, wgrid.gx0, wgrid.gy0,
                          wgrid.nx, wgrid.ny, wgrid.cell, 1.0)
            ok, ccx, ccy, R, rmse, cov, nin, intr = res
            if ok <= 0:
                if _DBG is not None:
                    _DBG.append(('pooled_fail', ax_ + ox, ay_ + oy, R0, len(bs)))
                continue
            dbh = 2.0 * R
            if dbh < min_dbh or dbh > max_dbh:
                continue
            # centre at breast height
            cxh = ccx + bx_ * 1.3
            cyh = ccy + by_ * 1.3
            gx_abs, gy_abs = cxh / mxy + ox, cyh / mxy + oy
            if core_bounds is not None and not (core_bounds[0] <= gx_abs < core_bounds[2] and
                                                core_bounds[1] <= gy_abs < core_bounds[3]):
                continue
            # track extent
            sup, zb = _track(ccx, ccy, bx_, by_, R, sx, sy, sh, sz, starts, wgrid.gx0, wgrid.gy0, wgrid.nx,
                             wgrid.ny, wgrid.cell, track_max, 0.25)
            supported = sup >= 3
            hb = -0.5
            # bin containing 1.5 m HAG
            b15 = int((1.5 - hb) / 0.25)
            # extend allowing one gap
            lo = b15
            hi = b15
            if not supported[b15]:
                # nearest supported bin within the slice
                cand_b = [bb for bb in range(int((smin - hb) / 0.25), int((smax - hb) / 0.25)) if supported[bb]]
                if not cand_b:
                    continue
                lo = hi = cand_b[0]
            k = hi + 1
            gaps = 0
            while k < len(supported) and gaps < 2:
                if supported[k]:
                    hi = k
                    gaps = 0
                else:
                    gaps += 1
                k += 1
            k = lo - 1
            gaps = 0
            while k >= 0 and gaps < 2:
                if supported[k]:
                    lo = k
                    gaps = 0
                else:
                    gaps += 1
                k -= 1
            h_bot = max(hb + lo * 0.25, 0.0)
            h_top = hb + (hi + 1) * 0.25
            extent = max(h_top - h_bot, 0.0)
            # score
            s_bins = min(1.0, len(bs) / max(nb_bins, 1)) if nb_bins > 1 else 0.5
            nsl = int(round((smax - smin) / 0.25))
            b0 = int(round((smin - hb) / 0.25))
            cont = float(supported[b0:b0 + nsl].mean())
            if cont < min_cont:
                if _DBG is not None:
                    _DBG.append(('cont', gx_abs, gy_abs, dbh, cont, cov, len(bs)))
                continue
            s_arc = min(1.0, cov / 0.75)
            s_fit = max(0.0, 1.0 - (rmse / R) / 0.15)
            s_vert = max(0.0, 1.0 - lean / max_lean)
            s_int = max(0.0, 1.0 - 2.0 * intr)
            s_ext = 0.5 * min(1.0, extent / 2.5) + 0.5 * cont
            score = 0.15 * s_bins + 0.25 * s_arc + 0.15 * s_fit + 0.10 * s_vert + 0.10 * s_int + 0.25 * s_ext
            if nb_bins == 1 and (intr > b_max_int or cov < b_min_arc or dbh > b_max_dbh):
                continue
            if nin < pts_per_m * cov * 2.0 * math.pi * R:
                continue                      # too few returns for a circle of this size (blobs / airborne)
            if cov < min_arc or nin < min_ring * 2 or score < min_score:
                if _DBG is not None:
                    _DBG.append(('score', gx_abs, gy_abs, dbh, score, cov, nin, len(bs)))
                continue
            zbase = float(zb if np.isfinite(zb) else np.median(sz - sh)) / mz
            out.append(dict(x=gx_abs, y=gy_abs, zbase=zbase, extent=extent, dbh=dbh, n=int(nin), rmse=float(rmse),
                            cov=float(cov), score=float(score), lean=lean, nbins=len(bs),
                            ax=ccx, ay=ccy, bx=bx_, by=by_, R=R, h_top=h_top, intr=float(intr), cont=cont, pid=('A' if nb_bins > 1 else 'B')))
        return out

    out = _pass(binm, min_bins_cfg, thr, cell0, min_cont_a, gate_a)
    if multipass:
        out += _pass(smax - smin, 1, thr_b, max(cell0, cell_b), min_cont_b, gate_b)
    if not out:
        return []
    _ensure_win()
    sx, sy, sh, sz, starts, wgrid, widx = W["sx"], W["sy"], W["sh"], W["sz"], W["starts"], W["wgrid"], W["widx"]
    # cross-chain NMS
    out.sort(key=lambda d: -d["score"])
    keep = []
    for d in out:
        if all(math.hypot(d["x"] - k["x"], d["y"] - k["y"]) > 1.0 * max(d["R"], k["R"]) + 0.1 for k in keep):
            keep.append(d)
    keep.sort(key=lambda d: (d["x"], d["y"]))
    cl = []
    for i, d in enumerate(keep, 1):
        rev = None
        if rev_cap > 0:
            hi_top = min(d["h_top"] + 0.25, track_max)
            buf = np.empty(rev_cap * 2, np.int64)
            n = _cyl_count(d["ax"], d["ay"], d["bx"], d["by"], d["R"] + 0.12, -0.5, hi_top, sx, sy, sh, starts,
                           wgrid.gx0, wgrid.gy0, wgrid.nx, wgrid.ny, wgrid.cell, buf)
            if n > len(buf):
                buf = np.empty(n, np.int64)
                n = _cyl_count(d["ax"], d["ay"], d["bx"], d["by"], d["R"] + 0.12, -0.5, hi_top, sx, sy, sh, starts,
                               wgrid.gx0, wgrid.gy0, wgrid.nx, wgrid.ny, wgrid.cell, buf)
            ii = buf[:n]
            if n > rev_cap:
                ii = ii[np.linspace(0, n - 1, rev_cap).astype(np.int64)]
            orig = widx[wgrid.order[ii]]
            rev = np.empty(len(ii), _REVIEW_DTYPE)
            rev["x"] = sx[ii] / mxy + ox
            rev["y"] = sy[ii] / mxy + oy
            rev["z"] = sz[ii] / mz
            rev["hag"] = sh[ii]
            rev["cls"] = rec["classification"][orig] if "classification" in names else 0
            rev["intensity"] = rec["intensity"][orig] if "intensity" in names else 0
        cl.append(StemCandidate(i, float(d["x"]), float(d["y"]), d["zbase"], float(d["extent"]), float(d["dbh"]),
                                d["n"], d["rmse"], d["cov"], d["score"], float(d["lean"]), d["nbins"], d["intr"], d["cont"], d["pid"], rev))
    return cl


# --------------------------------------------------------------------------------------------
# merge / output
# --------------------------------------------------------------------------------------------
def merge_candidates(list_of_lists, min_sep_m: float = 0.5):
    """Flatten per-tile candidate lists, drop duplicates (centres closer than max(min_sep_m, 0.8*dbh))
    keeping the higher score, renumber ids 1..n (x,y order)."""
    flat = [c for lst in list_of_lists for c in lst]
    flat.sort(key=lambda c: -c.score)
    cell = max(min_sep_m, 1.0)
    grid = {}
    kept = []
    for c in flat:
        gx, gy = int(c.x // cell), int(c.y // cell)
        dup = False
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for k in grid.get((ix, iy), ()):
                    if math.hypot(c.x - k.x, c.y - k.y) < max(min_sep_m, 0.4 * (c.dbh_m + k.dbh_m)):
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept.append(c)
            grid.setdefault((gx, gy), []).append(c)
    kept.sort(key=lambda c: (c.x, c.y))
    for i, c in enumerate(kept, 1):
        c.id = i
    return kept


_CSV_COLS = ["id", "x", "y", "z_base", "height_extent", "dbh_m", "n_points", "circle_fit_rmse",
             "arc_coverage", "score", "lean_deg", "n_bins"]


class StemWriter:
    """Streams candidates (e.g. tile after tile) into <prefix>.stems.csv/.geojson/.review.laz.
    Ids are assigned sequentially; candidates within ``min_sep_m`` of an already written one are skipped
    (cores should make that unnecessary).  Memory is bounded by the number of candidates.
    Outputs are written to *.tmp and renamed atomically on close()."""

    def __init__(self, path_prefix, crs_wkt=None, min_sep_m=0.5, scales=(0.001, 0.001, 0.001), offsets=None,
                 write_review=True):
        self.prefix = str(path_prefix)
        self.crs_wkt = crs_wkt
        self.min_sep = min_sep_m
        self.scales = scales
        self.offsets = offsets
        self.write_review = write_review
        self.n = 0
        self._grid = {}
        d = os.path.dirname(self.prefix)
        if d:
            os.makedirs(d, exist_ok=True)
        self._csv_tmp = self.prefix + ".stems.csv.tmp"
        self._geo_tmp = self.prefix + ".stems.geojson.tmp"
        self._laz_tmp = self.prefix + ".stems.review.laz.tmp"
        self._csv = open(self._csv_tmp, "w", newline="")
        self._cw = csv.writer(self._csv)
        self._cw.writerow(_CSV_COLS)
        self._geo = open(self._geo_tmp, "w")
        self._geo.write('{"type":"FeatureCollection","forestcloud":{"crs_wkt":%s},"features":[\n'
                        % json.dumps(crs_wkt))
        self._first_feat = True
        self._laz = None
        self._closed = False

    def _dup(self, c):
        cell = max(self.min_sep, 1.0)
        gx, gy = int(c.x // cell), int(c.y // cell)
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for (x, y, d) in self._grid.get((ix, iy), ()):
                    if math.hypot(c.x - x, c.y - y) < max(self.min_sep, 0.4 * (c.dbh_m + d)):
                        return True
        self._grid.setdefault((gx, gy), []).append((c.x, c.y, c.dbh_m))
        return False

    def _open_laz(self, first_review):
        import laspy
        hdr = laspy.LasHeader(point_format=6, version="1.4")
        hdr.scales = np.array(self.scales)
        if self.offsets is None:
            self.offsets = (math.floor(first_review["x"].min()), math.floor(first_review["y"].min()),
                            math.floor(first_review["z"].min()))
        hdr.offsets = np.array(self.offsets)
        if self.crs_wkt:
            try:
                from laspy.vlrs.known import WktCoordinateSystemVlr
                hdr.vlrs.append(WktCoordinateSystemVlr(self.crs_wkt))
                hdr.global_encoding.wkt = True
            except Exception:
                pass
        self._laz = laspy.open(self._laz_tmp, mode="w", header=hdr, do_compress=True)

    def add(self, cands):
        import laspy
        for c in cands:
            if self._dup(c):
                continue
            self.n += 1
            cid = self.n
            self._cw.writerow([cid, f"{c.x:.3f}", f"{c.y:.3f}", f"{c.z_base:.3f}", f"{c.height_extent:.2f}",
                               f"{c.dbh_m:.3f}", c.n_points, f"{c.circle_fit_rmse:.4f}", f"{c.arc_coverage:.3f}",
                               f"{c.score:.3f}", f"{c.lean_deg:.1f}", c.n_bins])
            feat = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(c.x, 3), round(c.y, 3)]},
                    "properties": {"id": cid, "z_base": round(c.z_base, 3), "height_extent": round(c.height_extent, 2),
                                   "dbh_m": round(c.dbh_m, 3), "n_points": c.n_points,
                                   "circle_fit_rmse": round(c.circle_fit_rmse, 4),
                                   "arc_coverage": round(c.arc_coverage, 3), "score": round(c.score, 3),
                                   "lean_deg": round(c.lean_deg, 1), "n_bins": c.n_bins}}
            self._geo.write(("" if self._first_feat else ",\n") + json.dumps(feat))
            self._first_feat = False
            rv = c.review
            if self.write_review and rv is not None and len(rv):
                if self._laz is None:
                    self._open_laz(rv)
                pts = laspy.ScaleAwarePointRecord.zeros(len(rv), header=self._laz.header)
                pts.x = rv["x"]
                pts.y = rv["y"]
                pts.z = rv["z"]
                pts.classification = rv["cls"]
                pts.intensity = rv["intensity"]
                pts.point_source_id = np.full(len(rv), min(cid, 65535), np.uint16)
                self._laz.write_points(pts)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._csv.close()
        self._geo.write("\n]}\n")
        self._geo.close()
        if self._laz is None and self.write_review:
            # empty review file so downstream always finds the three outputs
            import laspy
            hdr = laspy.LasHeader(point_format=6, version="1.4")
            self._laz = laspy.open(self._laz_tmp, mode="w", header=hdr, do_compress=True)
        if self._laz is not None:
            self._laz.close()
        os.replace(self._csv_tmp, self.prefix + ".stems.csv")
        os.replace(self._geo_tmp, self.prefix + ".stems.geojson")
        if self.write_review:
            os.replace(self._laz_tmp, self.prefix + ".stems.review.laz")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def write_candidates(cands, path_prefix, crs_wkt=None, **kw):
    """Write <prefix>.stems.csv, .stems.geojson, .stems.review.laz (point_source_id = candidate id).
    Returns the list of written paths."""
    with StemWriter(path_prefix, crs_wkt, **kw) as w:
        w.add(cands)
    p = str(path_prefix)
    return [p + ".stems.csv", p + ".stems.geojson"] + ([p + ".stems.review.laz"] if w.write_review else [])
