"""Dynamic point-cloud thinning (stage 7).

``thin_cloud(pc, cfg) -> (pc, stats)``

Uniform mode
    One representative per occupied voxel of ``cfg.thin_voxel_cm``: the point closest to the
    voxel centroid (ties -> lowest original index, so the result is deterministic).

Adaptive mode
    Voxel edges form a nested pyramid ``v0 * 2**k`` (k = 0..K, largest <= ``thin_adaptive_max_cm``).
    Top-down, a coarse cell is *collapsed* to one representative only if it is locally redundant:
      * dense      : >= ``adaptive_min_pts`` points,
      * planar     : smallest PCA std-dev <= ``planar_tol`` * cell edge,
      * not linear : mid/major std-dev ratio >= ``linearity_min``  (keeps thin branches / twigs),
      * interior   : all 8 horizontal neighbour columns are occupied (keeps canopy edges,
                     stem silhouettes, branch tips and the cloud border at fine resolution).
    Everything else falls through to the next finer level; level 0 is the plain uniform voxel,
    so the result is never thinner than ``thin_voxel_cm``.

Rules (both modes): ground (``cfg.ground_class``) and non-ground are thinned independently (never merged
across); ``cfg.thin_keep_classes`` pass through untouched; ``cfg.thin_ground_cm`` (if set) is a uniform voxel
for ground points. Fully vectorised: one stable sort of Morton (bit-interleaved) int64 keys per tile gives
the voxel segmentation of *every* pyramid level; per-segment statistics run in numba. Extents that exceed
2**20 voxels per axis are processed in independent aligned tiles, so nothing overflows.
"""
from __future__ import annotations

import time
import numpy as np
import numba as nb

_TILE_BITS = 20
BAND_MIN_POINTS = 1_200_000    # uniform thinning of a bigger cloud runs in x-bands (bounded transient memory)
BAND_POINTS = 800_000
_TILE_MASK = (1 << _TILE_BITS) - 1


# ----------------------------------------------------------------------------------------------
# low-level helpers
# ----------------------------------------------------------------------------------------------
def _spread3(v: np.ndarray) -> np.ndarray:
    """Spread the low 21 bits of int64 ``v`` so that two zero bits separate each bit."""
    v = v & 0x1FFFFF
    v = (v | (v << 32)) & 0x1F00000000FFFF
    v = (v | (v << 16)) & 0x1F0000FF0000FF
    v = (v | (v << 8)) & 0x100F00F00F00F00F
    v = (v | (v << 4)) & 0x10C30C30C30C30C3
    v = (v | (v << 2)) & 0x1249249249249249
    return v


def _morton(ix, iy, iz):
    return (_spread3(ix) << 2) | (_spread3(iy) << 1) | _spread3(iz)


@nb.njit(cache=True, inline="always")
def _eig3(a00, a01, a02, a11, a12, a22):
    """Eigenvalues (descending) of a symmetric 3x3 matrix, closed form."""
    p1 = a01 * a01 + a02 * a02 + a12 * a12
    q = (a00 + a11 + a22) / 3.0
    if p1 < 1e-30:
        e0, e1, e2 = a00, a11, a22
        if e0 < e1:
            e0, e1 = e1, e0
        if e1 < e2:
            e1, e2 = e2, e1
        if e0 < e1:
            e0, e1 = e1, e0
        return e0, e1, e2
    p2 = (a00 - q) ** 2 + (a11 - q) ** 2 + (a22 - q) ** 2 + 2.0 * p1
    p = np.sqrt(p2 / 6.0)
    b00 = (a00 - q) / p
    b11 = (a11 - q) / p
    b22 = (a22 - q) / p
    b01 = a01 / p
    b02 = a02 / p
    b12 = a12 / p
    det = (b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02)
           + b02 * (b01 * b12 - b11 * b02))
    r = det / 2.0
    if r < -1.0:
        r = -1.0
    elif r > 1.0:
        r = 1.0
    phi = np.arccos(r) / 3.0
    e0 = q + 2.0 * p * np.cos(phi)
    e2 = q + 2.0 * p * np.cos(phi + 2.0943951023931953)
    e1 = 3.0 * q - e0 - e2
    return e0, e1, e2


@nb.njit(parallel=True, cache=True)
def _segment_kernel(xs, ys, zs, starts, want_eig):
    """Per-segment: representative (closest to centroid), count and PCA std-devs (s1>=s2>=s3)."""
    S = starts.shape[0]
    n = xs.shape[0]
    rep = np.empty(S, np.int64)
    cnt = np.empty(S, np.int64)
    s1 = np.zeros(S, np.float64)
    s2 = np.zeros(S, np.float64)
    s3 = np.zeros(S, np.float64)
    for s in nb.prange(S):
        a = starts[s]
        b = starts[s + 1] if s + 1 < S else n
        m = b - a
        cnt[s] = m
        if m == 1:
            rep[s] = a
            continue
        ox, oy, oz = xs[a], ys[a], zs[a]          # shift origin for numerical stability
        sx = 0.0
        sy = 0.0
        sz = 0.0
        for i in range(a, b):
            sx += xs[i] - ox
            sy += ys[i] - oy
            sz += zs[i] - oz
        cx, cy, cz = sx / m, sy / m, sz / m
        best = np.inf
        bi = a
        cxx = 0.0
        cxy = 0.0
        cxz = 0.0
        cyy = 0.0
        cyz = 0.0
        czz = 0.0
        for i in range(a, b):
            dx = xs[i] - ox - cx
            dy = ys[i] - oy - cy
            dz = zs[i] - oz - cz
            d = dx * dx + dy * dy + dz * dz
            if d < best:
                best = d
                bi = i
            if want_eig:
                cxx += dx * dx
                cxy += dx * dy
                cxz += dx * dz
                cyy += dy * dy
                cyz += dy * dz
                czz += dz * dz
        rep[s] = bi
        if want_eig:
            e0, e1, e2 = _eig3(cxx / m, cxy / m, cxz / m, cyy / m, cyz / m, czz / m)
            s1[s] = np.sqrt(max(e0, 0.0))
            s2[s] = np.sqrt(max(e1, 0.0))
            s3[s] = np.sqrt(max(e2, 0.0))
    return rep, cnt, s1, s2, s3


def _interior_mask(ms, lxs, lys, k, cx, cy):
    """True for cells (given by index arrays cx, cy at level k) whose 8 horizontal neighbour columns are occupied.
    ``ms/lxs/lys`` are the Morton-sorted keys / fine indices of *all* points of the tile."""
    cell = ms >> (3 * k)
    first = np.flatnonzero(np.concatenate(([True], cell[1:] != cell[:-1])))
    gx = (lxs[first] >> k) + 1
    gy = (lys[first] >> k) + 1
    cols = np.unique((gx << 22) | gy)
    ok = np.ones(cx.shape[0], bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            q = ((cx + 1 + dx) << 22) | (cy + 1 + dy)
            p = np.searchsorted(cols, q)
            p[p >= cols.shape[0]] = cols.shape[0] - 1
            ok &= cols[p] == q
    return ok


def _thin_tile(lx, ly, lz, x, y, z, K, adaptive, min_pts, planar_tol, lin_min, v0, protect_edges):
    """Return positions (into the tile arrays) of the points to keep. lx.. are fine voxel indices < 2**20."""
    n = lx.shape[0]
    m = _morton(lx, ly, lz)
    order = np.argsort(m, kind="stable")
    ms = m[order]
    del m
    if adaptive:
        lxs, lys = lx[order], ly[order]
    else:
        lxs = lys = None            # only the adaptive interior test needs them
    del lx, ly, lz
    xs, ys, zs = x[order], y[order], z[order]
    kept = []
    alive = None  # None == everything alive
    levels = range(K, -1, -1) if adaptive else (0,)
    per_level = {}
    for k in levels:
        if alive is None:
            pos = None
            cell = ms >> (3 * k)
            sx_, sy_, sz_ = xs, ys, zs
        else:
            pos = np.flatnonzero(alive)
            if pos.size == 0:
                break
            cell = ms[pos] >> (3 * k)
            sx_, sy_, sz_ = xs[pos], ys[pos], zs[pos]
        flag = np.empty(cell.shape[0], bool)
        flag[0] = True
        np.not_equal(cell[1:], cell[:-1], out=flag[1:])
        starts = np.flatnonzero(flag)
        rep, cnt, s1, s2, s3 = _segment_kernel(sx_, sy_, sz_, starts, k > 0)
        if k == 0:
            sel = rep if pos is None else pos[rep]
            kept.append(sel)
            per_level[k] = int(sel.size)
            break
        V = v0 * (1 << k)
        ok = (cnt >= min_pts) & (s3 <= planar_tol * V) & (s2 >= lin_min * s1)
        if protect_edges and ok.any():
            first = starts[ok] if pos is None else pos[starts[ok]]
            ok_idx = np.flatnonzero(ok)
            inter = _interior_mask(ms, lxs, lys, k, lxs[first] >> k, lys[first] >> k)
            ok[ok_idx[~inter]] = False
        if not ok.any():
            per_level[k] = 0
            continue
        sel = rep[ok] if pos is None else pos[rep[ok]]
        kept.append(sel)
        per_level[k] = int(sel.size)
        seg = np.cumsum(flag) - 1
        dead = ok[seg]
        if alive is None:
            alive = np.ones(n, bool)
            alive[dead] = False
        else:
            alive[pos[dead]] = False
    return order[np.concatenate(kept)], per_level


_XY_TILE_BITS = 18         # max xy tile edge 2**18 cells; 3 tiles (halo) < 2**20 Morton range
_Z_BIAS = 1 << 19          # z cells are biased so +-5 km around z=0 (any terrestrial height) share one z-tile


def _pick_tile_bits(fx, fy, K, max_pass_points):
    """Largest b<=20 such that the (estimated) busiest 2^b x 2^b cell xy-tile holds <= max_pass_points points."""
    n = fx.shape[0]
    minb = max(K + 2, 6)
    step = max(1, n // 1_000_000)
    sx, sy = fx[::step], fy[::step]
    scale = n / sx.shape[0]
    for b in range(_XY_TILE_BITS, minb - 1, -1):
        tx, ty = sx >> b, sy >> b
        _, inv = np.unique((tx - tx.min()) * (int(ty.max() - ty.min()) + 1) + (ty - ty.min()), return_inverse=True)
        if np.bincount(inv).max() * scale <= max_pass_points:
            return b
    return minb


def thin_indices(x, y, z, voxel_m, *, max_voxel_m=None, adaptive=False, adaptive_min_pts=4,
                 planar_tol=0.15, linearity_min=0.15, protect_edges=True,
                 core_bounds=None, max_pass_points=16_000_000):
    """Indices (ascending) of points kept, from float64 coordinate arrays.

    The voxel grid is anchored to the ABSOLUTE origin (cell = floor(coord / voxel)), never to the data
    minimum, and sorting passes are done on aligned xy-tiles (3x3 tile neighbourhood loaded so adaptive
    neighbour tests see across tile edges). Hence the kept set is independent of how the data is chunked.

    core_bounds=(xmin, ymin, xmax, ymax), half-open: all points inform the decisions but only points whose
    xy lies inside are returned (use for tile + buffer processing; buffer must be >= 2 * largest voxel edge
    for results identical to whole-file thinning; the default 20 m buffer is ample).
    max_pass_points bounds the points per sort pass (about 150 bytes/point peak per pass).
    """
    n = x.shape[0]
    if n == 0:
        return np.empty(0, np.int64), {}
    v0 = float(voxel_m)
    K = 0
    if adaptive and max_voxel_m is not None and max_voxel_m > v0:
        K = int(np.floor(np.log2(max_voxel_m / v0) + 1e-9))
    ad = bool(adaptive and K > 0)
    fx = np.floor(x / v0).astype(np.int64)
    fy = np.floor(y / v0).astype(np.int64)
    fz = np.floor(z / v0).astype(np.int64) + _Z_BIAS
    kw = (K, ad, adaptive_min_pts, planar_tol, linearity_min, v0, protect_edges)
    b = _pick_tile_bits(fx, fy, K, max_pass_points)
    tx, ty, tz = fx >> b, fy >> b, fz >> _TILE_BITS
    levels_tot = {}
    ux, ix = np.unique(tx, return_inverse=True)
    uy, iy = np.unique(ty, return_inverse=True)
    uz, iz = np.unique(tz, return_inverse=True)
    ix, iy, iz = ix.ravel(), iy.ravel(), iz.ravel()
    xsh, ysh = x, y   # absolute coords (kernel shifts per segment, so precision is fine)
    if ux.size == 1 and uy.size == 1 and uz.size == 1:
        sel, lv = _thin_tile_rel(fx, fy, fz, slice(None), xsh, ysh, z, kw)
        out = np.sort(sel)
        tiles = 1
        levels_tot = lv
    else:
        ny, nz = uy.size, uz.size
        tk = (ix.astype(np.int64) * ny + iy) * nz + iz
        torder = np.argsort(tk, kind="stable")
        tks = tk[torder]
        cuts = np.flatnonzero(np.concatenate(([True], tks[1:] != tks[:-1], [True])))
        slices = {int(tks[a]): (a, e) for a, e in zip(cuts[:-1], cuts[1:])}
        outs = []
        tiles = len(slices)
        for key, (a, e) in slices.items():
            cz = key % nz
            cy = (key // nz) % ny
            cx = key // (nz * ny)
            parts = [torder[a:e]]
            if ad and protect_edges:      # halo: neighbouring xy tiles (same z tile) for the interior test
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if (dx or dy) and 0 <= cx + dx < ux.size and 0 <= cy + dy < uy.size:
                            # neighbour must be spatially adjacent (unique-rank adjacency == coordinate adjacency)
                            if ux[cx + dx] - ux[cx] != dx or uy[cy + dy] - uy[cy] != dy:
                                continue
                            sl = slices.get(int(((cx + dx) * ny + cy + dy) * nz + cz))
                            if sl is not None:
                                parts.append(torder[sl[0]:sl[1]])
            idx = np.concatenate(parts) if len(parts) > 1 else parts[0]
            sel, lv = _thin_tile_rel(fx, fy, fz, idx, xsh, ysh, z, kw)
            g = idx[sel]
            own = (ix[g] == cx) & (iy[g] == cy) & (iz[g] == cz)
            outs.append(g[own])
            for k, c in lv.items():
                levels_tot[k] = levels_tot.get(k, 0) + c
        out = np.sort(np.concatenate(outs))
    if core_bounds is not None:
        x0, y0, x1, y1 = core_bounds
        keep = (x[out] >= x0) & (x[out] < x1) & (y[out] >= y0) & (y[out] < y1)
        out = out[keep]
    return out, {"levels": levels_tot, "tiles": tiles, "K": K, "tile_bits": b}


def _thin_tile_rel(fx, fy, fz, idx, x, y, z, kw):
    """Tile pass with a halo: local Morton indices are taken relative to the tile's own minimum cell
    (aligned down to a multiple of 2**K so coarse cells stay aligned with the global grid)."""
    K = kw[0]
    lx, ly, lz = fx[idx], fy[idx], fz[idx]
    al = (1 << max(K, 0)) - 1
    ox, oy, oz = (lx.min() & ~al), (ly.min() & ~al), (lz.min() & ~al)
    return _thin_tile(lx - ox, ly - oy, lz - oz, x[idx], y[idx], z[idx], *kw)


# ----------------------------------------------------------------------------------------------
# pipeline stage
# ----------------------------------------------------------------------------------------------
def thin_cloud(pc, cfg, *, adaptive_min_pts=4, planar_tol=0.15, linearity_min=0.15, protect_edges=True,
               core_bounds=None, max_pass_points=16_000_000):
    """Thin ``pc`` per ``cfg`` (thin_voxel_cm / thin_mode / thin_adaptive_max_cm / thin_ground_cm /
    thin_keep_classes). Returns (new PointCloud, stats). Output keeps original point order."""
    t0 = time.perf_counter()
    n = len(pc)
    stats = {"n_in": n, "mode": cfg.thin_mode, "voxel_cm": cfg.thin_voxel_cm}
    stats["unit_scale_xy"], stats["unit_scale_z"] = (float(v) for v in pc.unit_scales)
    if n == 0:
        stats.update(n_out=0, ratio=1.0, seconds=0.0)
        return pc, stats
    mode = cfg.thin_mode
    if mode not in ("uniform", "adaptive"):
        raise ValueError(f"thin_mode must be 'uniform' or 'adaptive', got {mode!r}")
    uxy, uz = pc.unit_scales            # metres per native horizontal / vertical unit
    v0 = cfg.thin_voxel_cm / 100.0      # metres
    if v0 <= 0:
        raise ValueError("thin_voxel_cm must be > 0")
    vmax = max(cfg.thin_adaptive_max_cm / 100.0, v0)
    cls = pc.rec["classification"]
    if core_bounds is not None:
        core_bounds = tuple(float(b) * uxy for b in core_bounds)   # given in native units
    kw = dict(adaptive_min_pts=adaptive_min_pts, planar_tol=planar_tol, linearity_min=linearity_min,
              protect_edges=protect_edges, core_bounds=core_bounds, max_pass_points=max_pass_points)
    rec, hd = pc.rec, pc.header

    def coords(idx):
        """x, y, z in METRES (x*uxy ...) of records ``idx`` (slice or index array); the voxel grid is anchored at
        the absolute origin, so tiled and in-core results stay identical."""
        return ((rec["X"][idx].astype(np.float64) * hd.scales[0] + hd.offsets[0]) * uxy,
                (rec["Y"][idx].astype(np.float64) * hd.scales[1] + hd.offsets[1]) * uxy,
                (rec["Z"][idx].astype(np.float64) * hd.scales[2] + hd.offsets[2]) * uz)

    banded = mode == "uniform" and n > BAND_MIN_POINTS
    parts = []
    lv_info = {}
    if banded:
        # Uniform voxels never straddle a band edge placed on the voxel grid, so x-bands of ~BAND_POINTS points
        # give the identical result with ~16x less transient memory than one pass over the whole cloud.
        fx = np.empty(n, np.int64)
        for a_ in range(0, n, 2_000_000):
            b_ = min(a_ + 2_000_000, n)
            fx[a_:b_] = np.floor(coords(slice(a_, b_))[0] / v0).astype(np.int64)
        fx -= fx.min()
        SH = 7                                      # strips of 128 voxels (>= 1.28 m at 1 cm)
        cnt = np.bincount(fx >> SH)
        edges = [0]
        run = 0
        for i_, c_ in enumerate(cnt):
            if run and run + c_ > BAND_POINTS:
                edges.append(i_)
                run = 0
            run += int(c_)
        edges = np.asarray(edges + [len(cnt)])
        band = (np.searchsorted(edges, fx >> SH, side="right") - 1).astype(np.int32)
        del fx
        bands = [np.flatnonzero(band == j) for j in range(len(edges) - 1)] if len(edges) > 2 else [None]
        del band
    else:
        bands = [None]
    tot_gin = tot_oin = tot_gout = tot_oout = 0
    n_pass_through = 0
    n_pass = 0
    for bidx in bands:
        sl = slice(None) if bidx is None else bidx
        bcls = cls[sl]
        keep_pass = np.isin(bcls, np.asarray(cfg.thin_keep_classes, dtype=cls.dtype)) if cfg.thin_keep_classes \
            else np.zeros(len(bcls), bool)
        ground = (bcls == cfg.ground_class) & ~keep_pass
        other = ~(ground | keep_pass)
        x = y = z = None
        if core_bounds is not None and keep_pass.any():
            x, y, z = coords(sl)
            x0, y0, x1, y1 = core_bounds
            keep_pass &= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        gl = (lambda loc: loc) if bidx is None else (lambda loc, bidx=bidx: bidx[loc])
        kp = np.flatnonzero(keep_pass)
        n_pass_through += int(kp.size)
        parts.append(gl(kp))
        for name, mask in (("ground", ground), ("nonground", other)):
            loc = np.flatnonzero(mask)
            if loc.size == 0:
                continue
            if x is None or bidx is not None:
                xs_, ys_, zs_ = coords(gl(loc))
            else:
                xs_, ys_, zs_ = x[loc], y[loc], z[loc]
            if name == "ground" and cfg.thin_ground_cm is not None:
                sel, info = thin_indices(xs_, ys_, zs_, max(cfg.thin_ground_cm / 100.0, v0),
                                         core_bounds=core_bounds, max_pass_points=max_pass_points)
            else:
                sel, info = thin_indices(xs_, ys_, zs_, v0, max_voxel_m=vmax,
                                         adaptive=(mode == "adaptive"), **kw)
            del xs_, ys_, zs_
            parts.append(gl(loc[sel]))
            if name == "ground":
                tot_gin += int(loc.size); tot_gout += int(sel.size)
            else:
                tot_oin += int(loc.size); tot_oout += int(sel.size)
            lv_info[name] = info
        n_pass += 1
        del x, y, z, keep_pass, ground, other
    for name, a_, b_ in (("ground", tot_gin, tot_gout), ("nonground", tot_oin, tot_oout)):
        stats[f"n_{name}_in"], stats[f"n_{name}_out"] = a_, b_
    keep = np.sort(np.concatenate(parts))
    del parts
    out = pc if keep.size == n else pc.select(keep)
    stats.update(n_out=int(keep.size), n_passthrough=int(n_pass_through), ratio=n / max(keep.size, 1),
                 levels=lv_info, seconds=time.perf_counter() - t0)
    return out, stats


# ----------------------------------------------------------------------------------------------
# objective fidelity metrics
# ----------------------------------------------------------------------------------------------
def _n_occupied(xyz, origin, v):
    i = np.floor((xyz - origin) / v).astype(np.int64)
    i -= i.min(axis=0)
    dims = i.max(axis=0) + 1
    if float(dims[0]) * float(dims[1]) * float(dims[2]) < 2.0 ** 62:
        k = np.sort((i[:, 0] * dims[1] + i[:, 1]) * dims[2] + i[:, 2])
        return int(1 + np.count_nonzero(k[1:] != k[:-1]))
    return len(np.unique(i, axis=0))  # pragma: no cover


def fidelity_metrics(orig_xyz, thin_xyz, *, sample=500_000, voxels_cm=(1, 2, 5, 10), chm_cell_m=1.0, seed=0):
    """How faithfully ``thin_xyz`` (a subset of ``orig_xyz``) represents the original.

    nn_*        : distance (m) from original points to nearest thinned point (cKDTree, random sample);
                  p50/p95/p99/max. Because thinned is a subset, thin->orig is 0, so this equals the
                  symmetric Chamfer/Hausdorff distance (max = one-sided = symmetric Hausdorff).
    occ_<v>cm   : % of the original's occupied v-cm voxels that still contain >= 1 thinned point.
    chm_*       : canopy-height-model (max z per chm_cell_m cell) difference orig-thin: cells with any
                  loss, mean/p99/max loss (m), and global max-z loss (tree top preserved?).
    zhist_tv    : total-variation distance (0..1) between 0.5 m height histograms (vertical profile).
    """
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    m = {}
    n0 = orig_xyz.shape[0]
    sel = orig_xyz if n0 <= sample else orig_xyz[rng.choice(n0, sample, replace=False)]
    d, _ = cKDTree(thin_xyz).query(sel, workers=-1)
    for q in (50, 95, 99):
        m[f"nn_p{q}_cm"] = float(np.percentile(d, q)) * 100
    m["nn_max_cm"] = float(d.max()) * 100
    o = orig_xyz.min(axis=0)
    for vc in voxels_cm:
        v = vc / 100.0
        # thinned is a subset of orig, so its occupied voxels are a subset of the original's
        m[f"occ_{vc}cm_pct"] = 100.0 * _n_occupied(thin_xyz, o, v) / _n_occupied(orig_xyz, o, v)
    c = chm_cell_m

    def chm(p):
        gi = np.floor((p[:, :2] - o[:2]) / c).astype(np.int64)
        return gi, p[:, 2]
    gi, zz = chm(orig_xyz)
    gj, zt = chm(thin_xyz)
    w = int(max(gi[:, 1].max(), gj[:, 1].max())) + 1
    ko, kt = gi[:, 0] * w + gi[:, 1], gj[:, 0] * w + gj[:, 1]
    def cellmax(k, zv):
        o_ = np.argsort(k, kind="stable")
        ks = k[o_]
        st = np.flatnonzero(np.concatenate(([True], ks[1:] != ks[:-1])))
        return ks[st], np.maximum.reduceat(zv[o_], st)
    uk, mo = cellmax(ko, zz)
    ukt, mtv = cellmax(kt, zt)
    mt = np.full(uk.size, -np.inf)
    mt[np.searchsorted(uk, ukt)] = mtv
    empty = ~np.isfinite(mt)          # cell lost every point (a rep moved <= voxel into the neighbour cell)
    m["chm_cells_emptied_pct"] = 100.0 * float(empty.mean())
    loss = (mo - mt)[~empty]
    if loss.size == 0:
        loss = np.zeros(1)
    m["chm_cells_with_loss_pct"] = 100.0 * float((loss > 1e-9).mean())
    m["chm_mean_loss_cm"] = float(loss.mean()) * 100
    m["chm_p99_loss_cm"] = float(np.percentile(loss, 99)) * 100
    m["chm_max_loss_cm"] = float(loss.max()) * 100
    m["top_loss_cm"] = float(orig_xyz[:, 2].max() - thin_xyz[:, 2].max()) * 100
    zmin = orig_xyz[:, 2].min()
    nb_ = int((orig_xyz[:, 2].max() - zmin) / 0.5) + 1
    h0 = np.bincount(((orig_xyz[:, 2] - zmin) / 0.5).astype(np.int64), minlength=nb_) / n0
    h1 = np.bincount(((thin_xyz[:, 2] - zmin) / 0.5).astype(np.int64), minlength=nb_) / thin_xyz.shape[0]
    m["zhist_tv"] = float(0.5 * np.abs(h0 - h1).sum())
    m["n_orig"], m["n_thin"] = n0, int(thin_xyz.shape[0])
    m["kept_pct"] = 100.0 * thin_xyz.shape[0] / n0
    return m
