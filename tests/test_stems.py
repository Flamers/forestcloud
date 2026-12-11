"""Tests for forestcloud.stems (synthetic + optional real FOR-instance data)."""
import csv
import json
import math
import os

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")

from forestcloud.cloud import PointCloud
from forestcloud.config import Config
from forestcloud import stems

FORINSTANCE = os.environ.get("FORINSTANCE_DIR", "")   # optional: FOR-instance dataset root (tests skip without it)


def make_pc(x, y, z, cls=None, hag=None, scale=0.001):
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.scales = np.array([scale] * 3)
    hdr.offsets = np.array([math.floor(x.min()), math.floor(y.min()), 0.0])
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = x, y, z
    if cls is not None:
        las.classification = cls
    return PointCloud(las.points.array.copy(), las.header, None if hag is None else hag.astype(np.float32))


def forest(stems_spec, extent=30.0, seed=1, clutter=3000, slope=0.0, ground_pts=4000):
    """flat ground z=slope*x + stems (x,y,dbh,lean_deg) as partial arcs + clutter. returns pc with hag."""
    rng = np.random.default_rng(seed)
    gx = rng.uniform(0, extent, ground_pts)
    gy = rng.uniform(0, extent, ground_pts)
    gz = slope * gx + rng.normal(0, 0.01, ground_pts)
    X, Y, Z, C = [gx], [gy], [gz], [np.full(ground_pts, 2, np.uint8)]
    for (cx, cy, dbh, lean) in stems_spec:
        n = 6000
        h = rng.uniform(0.0, 8.0, n)
        a = rng.uniform(-np.pi * 0.8, np.pi * 0.8, n) + rng.uniform(0, 2 * np.pi)  # arc, not full
        r = dbh / 2 + rng.normal(0, 0.008, n)
        sh = math.tan(math.radians(lean))
        px = cx + sh * h + r * np.cos(a)
        X.append(px)
        Y.append(cy + r * np.sin(a))
        Z.append(slope * px + h)
        C.append(np.full(n, 4, np.uint8))
    # understorey / branch clutter (blobs, not circles)
    cxs = rng.uniform(0, extent, clutter)
    cys = rng.uniform(0, extent, clutter)
    X.append(cxs)
    Y.append(cys)
    Z.append(slope * cxs + rng.uniform(0.2, 6, clutter))
    C.append(np.full(clutter, 1, np.uint8))
    x, y, z, c = map(np.concatenate, (X, Y, Z, C))
    hag = z - slope * x
    pc = make_pc(x, y, z, c, hag)
    return pc


CFG = Config(ground_class=2, noise_classes=(7, 18), stem_min_dbh_m=0.30, stem_min_score=0.4)


def test_synthetic_finds_large_stems_only():
    pc = forest([(8, 8, 0.50, 0), (20, 12, 0.36, 3), (12, 22, 0.15, 0), (24, 24, 0.9, 0)])
    c = stems.detect_stems(pc, CFG)
    assert len(c) == 3
    got = sorted((round(k.x), round(k.y), round(k.dbh_m, 2)) for k in c)
    for (gx, gy, gd), (sx, sy, sd) in zip([(8, 8, .5), (20, 12, .36), (24, 24, .9)], got):
        assert (gx, gy) == (sx, sy)
        assert abs(gd - sd) < 0.04
    for k in c:
        assert 0 < k.score <= 1 and 0 < k.arc_coverage <= 1
        assert k.height_extent > 3.0
        assert abs(k.z_base) < 0.2
        assert k.review is not None and len(k.review) > 100


def test_small_threshold_finds_small_stem():
    pc = forest([(12, 22, 0.15, 0)])
    assert stems.detect_stems(pc, CFG) == []
    c = stems.detect_stems(pc, Config(stem_min_dbh_m=0.10))
    assert len(c) == 1 and abs(c[0].dbh_m - 0.15) < 0.03


def test_slope_and_lean():
    pc = forest([(10, 10, 0.5, 6)], slope=0.3)
    c = stems.detect_stems(pc, CFG)
    assert len(c) == 1
    assert abs(c[0].dbh_m - 0.5) < 0.05
    assert 2 < c[0].lean_deg < 10


def test_degrades_gracefully():
    rng = np.random.default_rng(0)
    # empty-ish
    pc = make_pc(rng.uniform(0, 5, 50), rng.uniform(0, 5, 50), rng.uniform(0, 5, 50), hag=rng.uniform(0, 5, 50))
    assert stems.detect_stems(pc, CFG) == []
    # airborne-like: 8 pts/m2, mostly canopy, a few understorey returns
    n = 200000
    x, y = rng.uniform(0, 160, n), rng.uniform(0, 160, n)
    hag = np.where(rng.random(n) < 0.9, rng.uniform(15, 40, n), rng.uniform(-0.1, 3, n))
    pc = make_pc(x, y, hag + 100, np.where(hag < 0.3, 2, 1).astype(np.uint8), hag)
    assert stems.detect_stems(pc, CFG) == []
    # no hag and no ground
    pc2 = make_pc(x[:5000], y[:5000], hag[:5000], np.ones(5000, np.uint8), None)
    assert stems.detect_stems(pc2, CFG) == []


def test_hag_fallback_from_ground_class():
    pc = forest([(8, 8, 0.5, 0)])
    pc.hag = None
    c = stems.detect_stems(pc, CFG)
    assert len(c) == 1


def test_core_bounds_tiling_equals_whole():
    spec = [(8, 8, 0.5, 0), (15.0, 15.0, 0.4, 0), (22, 10, 0.6, 0), (14.9, 22, 0.35, 0), (5, 24, 0.45, 0)]
    pc = forest(spec, extent=30)
    whole = stems.detect_stems(pc, CFG)
    x, y = pc.x, pc.y
    tiles = []
    buf = 3.0
    for (x0, x1) in [(0, 15), (15, 31)]:
        sel = (x >= x0 - buf) & (x < x1 + buf)
        sub = pc.select(sel)
        tiles.append(stems.detect_stems(sub, CFG, core_bounds=(x0, -1, x1, 31)))
    merged = stems.merge_candidates(tiles, 0.5)
    assert len(whole) == len(merged) == 5
    for a, b in zip(sorted(whole, key=lambda c: (c.x, c.y)), merged):
        assert math.hypot(a.x - b.x, a.y - b.y) < 0.05
    # no duplicates in each tile even though cores overlap buffers
    assert sum(len(t) for t in tiles) == 5


def test_merge_dedupes_and_renumbers():
    mk = lambda i, x, y, s: stems.StemCandidate(i, x, y, 0, 3, 0.4, 100, 0.01, 0.8, s)
    out = stems.merge_candidates([[mk(1, 10, 10, 0.6), mk(2, 50, 5, 0.7)], [mk(1, 10.2, 10.1, 0.9)]], 0.5)
    assert len(out) == 2
    assert out[0].score == 0.9 and [c.id for c in out] == [1, 2]


def test_write_outputs(tmp_path):
    pc = forest([(8, 8, 0.5, 0), (20, 20, 0.4, 0)])
    c = stems.detect_stems(pc, CFG)
    assert len(c) == 2
    prefix = str(tmp_path / "sub" / "tileA")
    paths = stems.write_candidates(c, prefix, crs_wkt='LOCAL_CS["test"]')
    assert all(os.path.exists(p) for p in paths) and len(paths) == 3
    rows = list(csv.DictReader(open(prefix + ".stems.csv")))
    assert len(rows) == 2
    assert set(rows[0]) >= {"id", "x", "y", "z_base", "height_extent", "dbh_m", "n_points",
                            "circle_fit_rmse", "arc_coverage", "score"}
    gj = json.load(open(prefix + ".stems.geojson"))
    assert len(gj["features"]) == 2 and gj["features"][0]["geometry"]["type"] == "Point"
    las = laspy.read(prefix + ".stems.review.laz")
    assert sorted(set(las.point_source_id.tolist())) == [1, 2]
    # points really lie in cylinders
    for cid, cd in ((1, c[0]), (2, c[1])):
        m = las.point_source_id == cid
        d = np.hypot(las.x[m] - cd.x, las.y[m] - cd.y)
        assert d.max() < cd.dbh_m / 2 + 0.3
    assert not [f for f in os.listdir(tmp_path / "sub") if f.endswith(".tmp")]


def test_writer_streams_tiles(tmp_path):
    pc = forest([(8, 8, 0.5, 0), (24, 8, 0.4, 0)])
    x = pc.x
    prefix = str(tmp_path / "t")
    with stems.StemWriter(prefix) as w:
        for (x0, x1) in [(0, 16), (16, 31)]:
            sub = pc.select((x >= x0 - 3) & (x < x1 + 3))
            w.add(stems.detect_stems(sub, CFG, core_bounds=(x0, -1, x1, 31)))
    assert len(list(csv.DictReader(open(prefix + ".stems.csv")))) == 2
    las = laspy.read(prefix + ".stems.review.laz")
    assert sorted(set(las.point_source_id.tolist())) == [1, 2]


def test_empty_outputs(tmp_path):
    prefix = str(tmp_path / "e")
    stems.write_candidates([], prefix)
    assert len(list(csv.DictReader(open(prefix + ".stems.csv")))) == 0
    assert json.load(open(prefix + ".stems.geojson"))["features"] == []
    assert len(laspy.read(prefix + ".stems.review.laz").points) == 0


def _hag_from_ground(x, y, z, g, cell=0.5):
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    gx, gy, gz = x[g], y[g], z[g]
    key = (np.floor((gx - x.min()) / cell).astype(np.int64) * 100003 + np.floor((gy - y.min()) / cell).astype(np.int64))
    o = np.lexsort((gz, key))
    sel = o[np.r_[True, key[o][1:] != key[o][:-1]]]
    P = np.column_stack((gx[sel], gy[sel]))
    v = LinearNDInterpolator(P, gz[sel])(x, y)
    bad = np.isnan(v)
    if bad.any():
        v[bad] = NearestNDInterpolator(P, gz[sel])(x[bad], y[bad])
    return (z - v).astype(np.float32)


@pytest.mark.skipif(not os.path.exists(FORINSTANCE), reason="FOR-instance data not present")
def test_real_for_instance_culs():
    las = laspy.read(os.path.join(FORINSTANCE, "CULS", "plot_1_annotated.las"))
    x, y, z = las.x.copy(), las.y.copy(), las.z.copy()
    cls = np.asarray(las.classification)
    hag = _hag_from_ground(x, y, z, cls == 2)       # FOR-instance: 2 = terrain, 4 = stem
    l6 = laspy.convert(las, point_format_id=6)
    pc = PointCloud(l6.points.array, l6.header, hag)
    c = stems.detect_stems(pc, Config(stem_min_dbh_m=0.30))
    assert len(c) >= 4
    good = 0
    for k in c:
        near = (np.hypot(x - k.x, y - k.y) < k.dbh_m / 2 + 0.1) & (hag > 0.5) & (hag < 3)
        if near.sum() and (np.isin(cls[near], (3, 4))).mean() > 0.3:
            good += 1
    assert good / len(c) >= 0.8
    # labelled-stem recall: 5 of the 6 labelled stems >= 0.3 m dbh
    tid = np.asarray(las["treeID"])
    hit = 0
    for t in np.unique(tid[(cls == 4) & (tid > 0)]):
        s = (tid == t) & (cls == 4) & (hag > 1.0) & (hag < 1.6)
        if s.sum() < 30:
            continue
        cx, cy = np.median(x[s]), np.median(y[s])
        if any(math.hypot(k.x - cx, k.y - cy) < 0.3 for k in c):
            hit += 1
    assert hit >= 5


def _airborne(n, seed=0, side=None):
    """ALS-like cloud: ~8 pts/m2, 90 % canopy returns 15-40 m, sparse understorey, scattered shrub clumps."""
    rng = np.random.default_rng(seed)
    side = side or math.sqrt(n / 8.0)
    x, y = rng.uniform(0, side, n), rng.uniform(0, side, n)
    hag = np.where(rng.random(n) < 0.9, rng.uniform(15, 40, n), rng.uniform(0, 3, n))
    # shrub clumps: dense blobs of low points (the case that tempts a circle detector)
    k = n // 50
    cx, cy = rng.uniform(0, side, 200), rng.uniform(0, side, 200)
    j = rng.integers(0, 200, k)
    x[:k] = cx[j] + rng.normal(0, 0.8, k)
    y[:k] = cy[j] + rng.normal(0, 0.8, k)
    hag[:k] = rng.uniform(0.3, 3, k)
    cls = np.where(hag < 0.3, 2, 1).astype(np.uint8)
    return make_pc(x, y, hag + 50.0, cls, hag)


def test_perf_airborne_5m_linear_and_fast():
    import time
    stems.detect_stems(_airborne(200_000, 9), CFG)            # warm numba cache / compile
    pc1 = _airborne(2_500_000, 1)
    pc2 = _airborne(5_000_000, 2)
    t = time.perf_counter(); c1 = stems.detect_stems(pc1, CFG); t1 = time.perf_counter() - t
    t = time.perf_counter(); c2 = stems.detect_stems(pc2, CFG); t2 = time.perf_counter() - t
    assert len(c1) <= 3 and len(c2) <= 5          # adversarial shrub clumps may rarely pass; never a flood
    assert t2 < 2.0 * 5.0 + 2.0, f"{t2:.1f}s for 5M pts (budget 2 s/Mpt)"
    assert t2 < 3.0 * t1 + 1.0, f"super-linear: {t1:.1f}s -> {t2:.1f}s"


def test_perf_dense_uav_5m():
    import time
    rng = np.random.default_rng(3)
    spec = [(rng.uniform(3, 57), rng.uniform(3, 57), rng.uniform(0.3, 0.7), 0) for _ in range(25)]
    pc = forest(spec, extent=60, clutter=200_000, ground_pts=2_000_000)
    # inflate to ~5M points with canopy returns above the stem window
    n = 2_800_000
    x, y = rng.uniform(0, 60, n), rng.uniform(0, 60, n)
    hag = rng.uniform(8, 25, n)
    big = make_pc(np.r_[pc.x, x], np.r_[pc.y, y], np.r_[pc.z, hag], np.r_[pc.classification, np.ones(n, np.uint8)],
                  np.r_[pc.hag, hag])
    t = time.perf_counter()
    c = stems.detect_stems(big, CFG)
    dt = time.perf_counter() - t
    assert len(c) >= 20
    assert dt < 2.0 * len(big) / 1e6 + 2.0, f"{dt:.1f}s for {len(big)/1e6:.1f}M pts"


def test_column_gate_rejects_scattered_foliage_keeps_trunk():
    """airborne-like scattered understorey fails the fine-scale column prefilter; a vertical trunk passes it."""
    from forestcloud.stems import _column_gate
    rng = np.random.default_rng(3)
    # 60 x 60 m of sparse "foliage": ~3 pts / m^2 spread over the 0.5-3 m slice
    n = 3 * 3600
    fx, fy = rng.uniform(0, 60, n), rng.uniform(0, 60, n)
    fh = rng.uniform(0.5, 3.0, n)
    # one 0.4 m trunk at (30, 30): ring points over all heights
    t = 400
    ang = rng.uniform(0, 2 * np.pi, t)
    tx, ty = 30 + 0.2 * np.cos(ang), 30 + 0.2 * np.sin(ang)
    th = rng.uniform(0.5, 3.0, t)
    nb = 5

    def run(x, y, h):
        bid = np.minimum(((h - 0.5) / 0.5).astype(np.int64), nb - 1)
        return _column_gate(x, y, bid, nb, 62, 62, 8.0)

    assert not run(fx, fy, fh).any()
    g = run(np.r_[fx, tx], np.r_[fy, ty], np.r_[fh, th])
    assert g[30, 30] and g.sum() < 30
    assert _column_gate(fx, fy, np.zeros(n, np.int64), nb, 62, 62, 0.0).all()   # 0 disables the gate
