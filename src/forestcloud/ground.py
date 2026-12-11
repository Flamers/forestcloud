"""Ground surface, missed-ground relabelling, height-above-ground and HAG clipping.

Design
------
* The terrain is a *true surface*, never a plane: ground-class points are reduced to one mean point per
  ``ground_grid_m`` cell, triangulated (Delaunay TIN, linear interpolation) and the TIN is sampled onto a
  regular DEM raster (float32, node spacing = ``ground_grid_m/2``, coarser only if the node cap would be exceeded).  ``height_at`` is a bilinear lookup in that
  raster (vectorised, O(1) per point, no per-point python).  Raster nodes outside the TIN hull take the
  height of the nearest ground point.  Raster size and TIN size are capped (``max_nodes``, ``max_tin_points``)
  so memory depends on the *area*, never on the point count.
* < 50 ground points (or none): fallback = lowest-percentile (3 %) point per coarse (5 m) cell of *all*
  points, then the same TIN/raster path.
* Everything is tile-local and works on a tile plus buffer.  ``core_bounds=(xmin,ymin,xmax,ymax)`` makes the
  *statistics* count only core points; the buffer points still inform the surface and are processed identically.
* Nothing here keeps global state; all large work is chunked (``CHUNK`` points) so temporaries are small.
Peak extra memory (excluding the PointCloud itself) is ~ 4 B/pt for the HAG array plus chunk temporaries and
the DEM raster/TIN (area-bound).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.spatial import cKDTree
from numba import njit

CHUNK = 1 << 19
MIN_GROUND_POINTS = 50


# --------------------------------------------------------------------------- helpers
def crs_units(header) -> tuple[float, float]:
    """(metres per horizontal unit, metres per vertical unit) from the LAS CRS VLRs (default 1, 1).

    Understands OGC WKT (LASF_Spec 7 / LASF_Projection 2111,2112 - 'US survey foot' etc.) and the GeoTIFF key
    ProjLinearUnitsGeoKey (3076).  No pyproj needed.  Many USGS tiles are in US survey feet: every metre-valued
    parameter (voxels, tolerances, HAG limits) is converted so behaviour is unit independent.
    """
    import re
    mxy = mz = 1.0
    try:
        for v in header.vlrs:
            rid = getattr(v, "record_id", None)
            uid = getattr(v, "user_id", "")
            if rid in (7, 2111, 2112) and uid in ("LASF_Spec", "LASF_Projection"):
                raw = getattr(v, "record_data", None)
                if raw is None:        # laspy parses LASF_Projection 2111/2112 into WktCoordinateSystemVlr (no record_data)
                    raw = v.record_data_bytes() if hasattr(v, "record_data_bytes") else str(getattr(v, "string", "")).encode()
                txt = bytes(raw).decode("utf-8", "ignore")
                us = [float(f) for f in re.findall(r'UNIT\["[^"]*",\s*([0-9.]+)', txt) if float(f) > 0.1]
                if us:
                    mxy = mz = us[0]
                    m = re.search(r'VERT(?:_CS|CRS)\[', txt)
                    if m:
                        vz = [float(f) for f in re.findall(r'UNIT\["[^"]*",\s*([0-9.]+)', txt[m.start():]) if float(f) > 0.1]
                        if vz:
                            mz = vz[0]
                return mxy, mz
            if hasattr(v, "geo_keys"):
                for k in v.geo_keys:
                    if k.id == 3076 and k.tiff_tag_location == 0:
                        mxy = mz = {9001: 1.0, 9002: 0.3048, 9003: 0.3048006096012192}.get(k.value_offset, 1.0)
    except Exception:
        pass
    return mxy, mz


def _scaled(pc, a: int, b: int):
    """float64 x, y, z of records a:b."""
    h, r = pc.header, pc.rec
    x = r["X"][a:b].astype(np.float64) * h.scales[0] + h.offsets[0]
    y = r["Y"][a:b].astype(np.float64) * h.scales[1] + h.offsets[1]
    z = r["Z"][a:b].astype(np.float64) * h.scales[2] + h.offsets[2]
    return x, y, z


def _xy_extent(pc):
    h, r = pc.header, pc.rec
    X, Y = r["X"], r["Y"]
    x0 = float(X.min()) * h.scales[0] + h.offsets[0]
    x1 = float(X.max()) * h.scales[0] + h.offsets[0]
    y0 = float(Y.min()) * h.scales[1] + h.offsets[1]
    y1 = float(Y.max()) * h.scales[1] + h.offsets[1]
    return x0, y0, x1, y1


def in_core(x, y, core_bounds):
    if core_bounds is None:
        return np.ones(len(x), bool)
    x0, y0, x1, y1 = core_bounds
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)


def _core_int_bounds(h, core_bounds):
    """core_bounds (native units) -> half-open integer record bounds (X0, X1, Y0, Y1): x >= x0  <=>  X >= X0 ..."""
    x0, y0, x1, y1 = core_bounds
    sx, sy, ox, oy = float(h.scales[0]), float(h.scales[1]), float(h.offsets[0]), float(h.offsets[1])
    c = lambda v: int(np.ceil(v - 1e-9))              # noqa: E731  (guards float noise on exact boundaries)
    return c((x0 - ox) / sx), c((x1 - ox) / sx), c((y0 - oy) / sy), c((y1 - oy) / sy)


def core_count(pc, mask, core_bounds) -> int:
    """Number of True entries of ``mask`` (len N) that lie in the core (integer compare: no float coordinates)."""
    if core_bounds is None:
        return int(np.count_nonzero(mask))
    X0, X1, Y0, Y1 = _core_int_bounds(pc.header, core_bounds)
    X, Y = pc.rec["X"], pc.rec["Y"]
    n = 0
    for a in range(0, len(pc), CHUNK):
        b = min(a + CHUNK, len(pc))
        m = (X[a:b] >= X0) & (X[a:b] < X1) & (Y[a:b] >= Y0) & (Y[a:b] < Y1)
        m &= mask[a:b]
        n += int(np.count_nonzero(m))
    return n


def n_core(pc, core_bounds) -> int:
    if core_bounds is None:
        return len(pc)
    X0, X1, Y0, Y1 = _core_int_bounds(pc.header, core_bounds)
    X, Y = pc.rec["X"], pc.rec["Y"]
    n = 0
    for a in range(0, len(pc), CHUNK):
        b = min(a + CHUNK, len(pc))
        n += int(np.count_nonzero((X[a:b] >= X0) & (X[a:b] < X1) & (Y[a:b] >= Y0) & (Y[a:b] < Y1)))
    return n


def _reduce_cells(x, y, z, cell: float):
    """One mean point per ``cell``-sized XY cell."""
    ix = np.floor((x - x.min()) / cell).astype(np.int64)
    iy = np.floor((y - y.min()) / cell).astype(np.int64)
    key = ix * (int(iy.max()) + 1) + iy
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return (np.bincount(inv, x) / cnt, np.bincount(inv, y) / cnt, np.bincount(inv, z) / cnt)


def _lowest_percentile_points(pc, cell: float, q: float = 0.03, max_pts: int = 4_000_000):
    """Fallback ground proxy: low-percentile z per coarse cell (strided subsample for very large clouds)."""
    step = max(1, len(pc) // max_pts)
    xs, ys, zs = [], [], []
    for a in range(0, len(pc), CHUNK):
        b = min(a + CHUNK, len(pc))
        x, y, z = _scaled(pc, a, b)
        xs.append(x[::step]); ys.append(y[::step]); zs.append(z[::step])
    x, y, z = np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)
    ix = np.floor((x - x.min()) / cell).astype(np.int64)
    iy = np.floor((y - y.min()) / cell).astype(np.int64)
    key = ix * (int(iy.max()) + 1) + iy
    order = np.lexsort((z, key))
    ks = key[order]
    first = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    cnt = np.diff(np.r_[first, len(ks)])
    pick = order[first + np.floor(q * cnt).astype(np.int64)]
    # the low percentile of every cell, then lightly smoothed by the TIN
    return x[pick], y[pick], z[pick]


def _grid_reduce_ground(pc, gmask, ext, cell, max_cells=30_000_000):
    """Mean (x, y, z) of the ground points in each ``cell``-sized XY cell, via chunked dense-grid accumulation
    (memory = 32 B per grid cell, i.e. area-bound; never copies the ground records)."""
    x0, y0, x1, y1 = ext
    nx = int((x1 - x0) / cell) + 1
    ny = int((y1 - y0) / cell) + 1
    while nx * ny > max_cells:
        cell *= 1.5
        nx = int((x1 - x0) / cell) + 1
        ny = int((y1 - y0) / cell) + 1
    cnt = np.zeros(nx * ny, np.int32)
    sx = np.zeros(nx * ny); sy = np.zeros(nx * ny); sz = np.zeros(nx * ny)
    for a in range(0, len(pc), CHUNK):
        b = min(a + CHUNK, len(pc))
        m = gmask[a:b]
        if not m.any():
            continue
        x, y, z = _scaled(pc, a, b)
        x, y, z = x[m], y[m], z[m]
        key = np.minimum(((y - y0) / cell).astype(np.int64), ny - 1) * nx + np.minimum(((x - x0) / cell).astype(np.int64), nx - 1)
        cnt += np.bincount(key, minlength=nx * ny).astype(np.int32)
        sx += np.bincount(key, x - x0, minlength=nx * ny)
        sy += np.bincount(key, y - y0, minlength=nx * ny)
        sz += np.bincount(key, z, minlength=nx * ny)
    nz = np.flatnonzero(cnt)
    c = cnt[nz]
    return sx[nz] / c + x0, sy[nz] / c + y0, sz[nz] / c


# --------------------------------------------------------------------------- surface
@dataclass
class GroundSurface:
    x0: float
    y0: float
    res: float
    dem: np.ndarray                 # float32 (ny, nx), node (i,j) at (x0 + j*res, y0 + i*res)
    n_ground: int = 0               # raw ground points used
    n_nodes_tin: int = 0            # reduced TIN vertices
    mode: str = "tin"               # "tin" | "fallback" | "flat"
    gx: np.ndarray = field(default=None, repr=False)   # reduced ground xy (support queries)
    gy: np.ndarray = field(default=None, repr=False)
    _tree: object = field(default=None, repr=False, compare=False)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_tree"] = None
        return d

    def height_at(self, x, y) -> np.ndarray:
        """Bilinear terrain height at (x, y) -> float32 array (edge-clamped outside the raster)."""
        x = np.asarray(x); y = np.asarray(y)
        ny, nx = self.dem.shape
        out = np.empty(len(x), np.float32)
        for a in range(0, len(x), CHUNK):
            b = min(a + CHUNK, len(x))
            fx = np.clip((x[a:b] - self.x0) / self.res, 0, nx - 1)
            fy = np.clip((y[a:b] - self.y0) / self.res, 0, ny - 1)
            j0 = np.minimum(fx.astype(np.int64), max(nx - 2, 0))
            i0 = np.minimum(fy.astype(np.int64), max(ny - 2, 0))
            tx = (fx - j0).astype(np.float32); ty = (fy - i0).astype(np.float32)
            j1 = np.minimum(j0 + 1, nx - 1); i1 = np.minimum(i0 + 1, ny - 1)
            d = self.dem
            h0 = d[i0, j0] * (1 - tx) + d[i0, j1] * tx
            h1 = d[i1, j0] * (1 - tx) + d[i1, j1] * tx
            out[a:b] = h0 * (1 - ty) + h1 * ty
        return out

    def distance_to_ground(self, x, y, upper: float = np.inf) -> np.ndarray:
        """XY distance to the nearest (reduced) ground point; inf beyond ``upper``."""
        if self.gx is None or len(self.gx) == 0:
            return np.full(len(x), np.inf)
        if self._tree is None:
            self._tree = cKDTree(np.column_stack((self.gx, self.gy)))
        out = np.empty(len(x))
        for a in range(0, len(x), CHUNK):
            q = np.column_stack((x[a:a + CHUNK], y[a:a + CHUNK]))
            out[a:a + CHUNK] = self._tree.query(q, k=1, workers=1, distance_upper_bound=upper)[0]
        return out


@njit(cache=True)
def _raster_tris(px, py, pz, tri, x0, y0, res, dem):
    """Scan-convert Delaunay triangles into the DEM raster (linear interpolation inside each triangle)."""
    ny, nx = dem.shape
    eps = -1e-9
    for t in range(tri.shape[0]):
        a, b, c = tri[t, 0], tri[t, 1], tri[t, 2]
        ax, ay, bx, by, cx, cy = px[a], py[a], px[b], py[b], px[c], py[c]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if den == 0.0:
            continue
        jmin = int(np.ceil((min(ax, bx, cx) - x0) / res)); jmax = int(np.floor((max(ax, bx, cx) - x0) / res))
        imin = int(np.ceil((min(ay, by, cy) - y0) / res)); imax = int(np.floor((max(ay, by, cy) - y0) / res))
        jmin = max(jmin, 0); imin = max(imin, 0); jmax = min(jmax, nx - 1); imax = min(imax, ny - 1)
        for i in range(imin, imax + 1):
            qy = y0 + i * res
            for j in range(jmin, jmax + 1):
                qx = x0 + j * res
                l1 = ((by - cy) * (qx - cx) + (cx - bx) * (qy - cy)) / den
                l2 = ((cy - ay) * (qx - cx) + (ax - cx) * (qy - cy)) / den
                l3 = 1.0 - l1 - l2
                if l1 >= eps and l2 >= eps and l3 >= eps:
                    dem[i, j] = l1 * pz[a] + l2 * pz[b] + l3 * pz[c]


def _raster_from_points(gx, gy, gz, ext, res, max_nodes):
    """TIN (Delaunay, linear) -> DEM raster covering ext; nodes outside the hull take the nearest TIN-covered value."""
    from scipy.spatial import Delaunay, QhullError
    from scipy import ndimage
    x0, y0, x1, y1 = ext
    x0 -= res; y0 -= res; x1 += res; y1 += res
    w, hgt = x1 - x0, y1 - y0
    res = max(res, float(np.sqrt(w * hgt / max_nodes)))
    nx, ny = int(np.ceil(w / res)) + 1, int(np.ceil(hgt / res)) + 1
    dem = np.full((ny, nx), np.nan, np.float32)
    # work in coordinates relative to the raster origin (float64 precision, smaller numbers)
    px = np.ascontiguousarray(gx - x0); py = np.ascontiguousarray(gy - y0); pz = np.ascontiguousarray(gz, np.float64)
    try:
        tri = Delaunay(np.column_stack((px, py))).simplices
        _raster_tris(px, py, pz, np.ascontiguousarray(tri, np.int32), 0.0, 0.0, res, dem)
        del tri
    except (QhullError, ValueError):
        pass
    bad = np.isnan(dem)
    if bad.all():                                   # degenerate: nearest-point surface
        tree = cKDTree(np.column_stack((px, py)))
        jj, ii = np.meshgrid(np.arange(nx) * res, np.arange(ny) * res)
        dem[:] = pz[tree.query(np.column_stack((jj.ravel(), ii.ravel())), workers=1)[1]].reshape(ny, nx)
    elif bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        dem[bad] = dem[idx[0][bad], idx[1][bad]]
    return x0, y0, res, dem


def build_ground_surface(pc, cfg, grid_m: float | None = None, core_bounds=None,
                         max_tin_points: int = 1_000_000, max_nodes: int = 16_000_000,
                         dem_res_factor: float = 0.5) -> GroundSurface:
    """True terrain surface (TIN -> DEM raster) from ground-class points.

    ``grid_m`` overrides ``cfg.ground_grid_m`` (the noise stage uses a coarser one).  ``core_bounds`` is accepted
    for API symmetry: the surface deliberately uses *all* points (buffer included) so it is correct at tile edges.
    """
    uxy, uz = crs_units(pc.header)
    grid = float(grid_m or cfg.ground_grid_m) / uxy      # native horizontal units
    cls = pc.rec["classification"]
    gmask = cls == cfg.ground_class
    n_g = int(np.count_nonzero(gmask))
    ext = _xy_extent(pc)
    if len(pc) == 0:
        return GroundSurface(0.0, 0.0, grid, np.zeros((2, 2), np.float32), 0, 0, "flat")
    mode = "tin"
    if n_g >= MIN_GROUND_POINTS:
        cell = grid
        while True:
            rx, ry, rz = _grid_reduce_ground(pc, gmask, ext, cell)
            if len(rx) <= max_tin_points:
                break
            cell *= 1.5
        n_g_used = len(rx)
    else:
        mode = "fallback"
        rx, ry, rz = _lowest_percentile_points(pc, max(5.0 / uxy, 5 * grid))
        n_g_used = len(rx)
    if len(rx) < 3:
        z = _scaled(pc, 0, min(len(pc), CHUNK))[2]
        c = float(np.percentile(z, 2))
        return GroundSurface(ext[0], ext[1], grid, np.full((2, 2), c, np.float32), n_g, 0, "flat")
    x0, y0, res, dem = _raster_from_points(rx, ry, rz, ext, grid * dem_res_factor, max_nodes)
    return GroundSurface(x0, y0, res, dem, n_g, n_g_used, mode,
                         rx, ry)


# --------------------------------------------------------------------------- stages
def _eligible_classes(cfg, candidate_classes):
    if candidate_classes is not None:
        return np.array(sorted(set(candidate_classes)), np.uint8)
    skip = set(cfg.noise_classes) | {cfg.ground_class}
    if cfg.ground_class == 2:                       # ASPRS: leave buildings/water/rail/bridges/etc. alone
        skip |= {6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}
    return np.array([c for c in range(256) if c not in skip], np.uint8)


def find_missed_ground(pc, surface, cfg, core_bounds=None, candidate_classes=None,
                       support_m: float | None = None):
    """Relabel non-ground points lying on the terrain surface to ``cfg.ground_class``.

    A point is promoted when (a) its class is eligible (unclassified / vegetation; never noise, building, water,
    bridge ...), (b) ``-tol <= z - surface <= +tol`` (``cfg.ground_tol_m``), and (c) a *real* ground point lies
    within ``support_m`` in XY (default max(4 m, 4*grid)) so promotion never happens on interpolation across
    large voids.  The surface is rebuilt once afterwards.  Classification is modified in place.
    """
    stats = {"ground_before": int(np.count_nonzero(pc.rec["classification"] == cfg.ground_class)),
             "n_relabelled": 0, "n_relabelled_core": 0, "n_candidates_core": 0, "pct_relabelled_of_candidates": 0.0}
    if not cfg.detect_missed_ground or len(pc) == 0:
        stats["ground_after"] = stats["ground_before"]
        return pc, surface, stats
    uxy, uz = crs_units(pc.header)
    tol = float(cfg.ground_tol_m) / uz                       # native vertical units
    sup = float(support_m if support_m is not None else max(4.0, 4 * cfg.ground_grid_m)) / uxy
    elig = np.zeros(256, bool); elig[_eligible_classes(cfg, candidate_classes)] = True
    cls = pc.rec["classification"]
    n_rel = n_rel_core = n_cand_core = 0
    for a in range(0, len(pc), CHUNK):
        b = min(a + CHUNK, len(pc))
        c = elig[cls[a:b]]
        if not c.any():
            continue
        x, y, z = _scaled(pc, a, b)
        core = in_core(x, y, core_bounds)
        n_cand_core += int(np.count_nonzero(c & core))
        ci = np.flatnonzero(c)
        dz = z[ci] - surface.height_at(x[ci], y[ci])
        ok = (dz >= -tol) & (dz <= tol)
        ci, dz = ci[ok], dz[ok]
        if len(ci):
            d = surface.distance_to_ground(x[ci], y[ci], upper=sup)
            ci = ci[np.isfinite(d)]
        if len(ci):
            cls[a + ci] = cfg.ground_class
            n_rel += len(ci); n_rel_core += int(np.count_nonzero(core[ci]))
    stats.update(n_relabelled=n_rel, n_relabelled_core=n_rel_core, n_candidates_core=n_cand_core,
                 pct_relabelled_of_candidates=100.0 * n_rel_core / max(n_cand_core, 1),
                 ground_after=stats["ground_before"] + n_rel, surface_mode=surface.mode)
    if n_rel:
        surface = build_ground_surface(pc, cfg, grid_m=None)
    return pc, surface, stats


def compute_hag(pc, surface, core_bounds=None):
    """pc.hag = (z - terrain(x, y)) in METRES (float32, unit-converted).  Chunked; extra memory = 4 B/pt."""
    uz = crs_units(pc.header)[1]
    hag = np.empty(len(pc), np.float32)
    for a in range(0, len(pc), CHUNK):
        b = min(a + CHUNK, len(pc))
        x, y, z = _scaled(pc, a, b)
        hag[a:b] = (z - surface.height_at(x, y)) * uz
    pc.hag = hag
    return pc


def clip_hag(pc, cfg, core_bounds=None):
    """Keep ``hag_min <= hag <= hag_max`` (NaN removed).  Stats count core points only."""
    if pc.hag is None:
        raise ValueError("clip_hag needs pc.hag (run compute_hag first)")
    keep = (pc.hag >= cfg.hag_min) & (pc.hag <= cfg.hag_max)
    n_in = n_core(pc, core_bounds)
    n_rm = core_count(pc, ~keep, core_bounds)
    below = core_count(pc, pc.hag < cfg.hag_min, core_bounds)
    out = pc.select(keep) if not keep.all() else pc
    return out, {"n_in": n_in, "n_removed": n_rm, "n_below_min": below, "n_above_max": n_rm - below,
                 "n_out": n_in - n_rm}
