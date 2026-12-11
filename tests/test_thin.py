import numpy as np
import laspy
import pytest
from forestcloud.cloud import PointCloud
from forestcloud.config import Config
from forestcloud.thin import thin_cloud, thin_indices, fidelity_metrics


def make_pc(x, y, z, cls=None, scale=0.001):
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales = [scale] * 3
    h.offsets = [0.0, 0.0, 0.0]
    las = laspy.LasData(h)
    las.x, las.y, las.z = x, y, z
    if cls is not None:
        las.classification = cls
    return PointCloud(rec=las.points.array.copy(), header=las.header)


def keys(pc, v):
    return np.floor((pc.xyz - pc.xyz.min(0)) / v).astype(np.int64)


def test_uniform_one_per_voxel_and_closest_to_centroid():
    rng = np.random.default_rng(1)
    n = 20000
    pc = make_pc(rng.uniform(0, 1, n), rng.uniform(0, 1, n), rng.uniform(0, 0.5, n))
    cfg = Config(thin_voxel_cm=5.0)
    out, st = thin_cloud(pc, cfg)
    k_in = keys(pc, 0.05)
    # voxel grid is anchored at min of the (non)ground group -> use same origin
    o = pc.xyz.min(0)
    kk = np.floor((out.xyz - o) / 0.05).astype(np.int64)
    assert len(np.unique(kk, axis=0)) == len(out)            # one per voxel
    assert len(np.unique(k_in, axis=0)) == len(out)          # every occupied voxel kept
    assert st["n_out"] == len(out) and st["n_in"] == n
    # deterministic
    out2, _ = thin_cloud(pc, cfg)
    assert np.array_equal(out.rec, out2.rec)
    # representative is closest to centroid
    xyz = pc.xyz
    full = {tuple(k): [] for k in np.unique(k_in, axis=0)}
    ids = np.unique(k_in, axis=0, return_inverse=True)[1].ravel()
    sel_ids = np.unique(np.floor((out.xyz - o) / 0.05).astype(np.int64), axis=0, return_inverse=True)[1]
    for g in (0, 7, 100):
        pts = xyz[ids == g]
        c = pts.mean(0)
        best = pts[np.argmin(((pts - c) ** 2).sum(1))]
        assert any(np.allclose(best, p) for p in out.xyz)


def test_ground_never_merged_and_keep_classes_untouched():
    n = 2000
    x = np.zeros(n) + 0.00001 * np.arange(n)       # all in one 10cm voxel
    y = np.zeros(n); z = np.zeros(n)
    cls = np.array([2] * 500 + [1] * 500 + [9] * 1000, dtype=np.uint8)
    pc = make_pc(x, y, z, cls)
    out, st = thin_cloud(pc, Config(thin_voxel_cm=10.0, thin_keep_classes=(9,)))
    c = out.classification
    assert (c == 9).sum() == 1000 and (c == 2).sum() == 1 and (c == 1).sum() == 1
    out, st = thin_cloud(pc, Config(thin_voxel_cm=10.0, thin_keep_classes=(9,), thin_ground_cm=100.0))
    assert (out.classification == 2).sum() == 1


def test_hag_sliced():
    rng = np.random.default_rng(2)
    pc = make_pc(rng.uniform(0, 1, 5000), rng.uniform(0, 1, 5000), rng.uniform(0, 1, 5000))
    pc.hag = pc.z.astype(np.float32)
    out, _ = thin_cloud(pc, Config(thin_voxel_cm=10.0))
    assert out.hag is not None and np.allclose(out.hag, out.z, atol=1e-3)


def test_adaptive_collapses_flat_keeps_stem_and_edge():
    rng = np.random.default_rng(3)
    # dense flat patch 3x3 m, 0.5 cm spacing noise-free-ish ; plus thin vertical pole (linear)
    g = np.arange(0, 3, 0.005)
    gx, gy = np.meshgrid(g, g)
    fx, fy = gx.ravel(), gy.ravel()
    fz = rng.normal(0, 0.001, fx.size)
    pz = np.arange(0.1, 3, 0.002)
    px, py = np.full(pz.size, 1.5), np.full(pz.size, 1.5)
    x = np.r_[fx, px]; y = np.r_[fy, py]; z = np.r_[fz, pz]
    pc = make_pc(x, y, z)
    uni, su = thin_cloud(pc, Config(thin_voxel_cm=1.0))
    ada, sa = thin_cloud(pc, Config(thin_voxel_cm=1.0, thin_mode="adaptive", thin_adaptive_max_cm=8.0))
    assert len(ada) < 0.5 * len(uni)
    # pole kept at full 1 cm resolution (it's linear)
    pole_uni = (uni.z > 0.2).sum(); pole_ada = (ada.z > 0.2).sum()
    assert pole_ada >= 0.95 * pole_uni
    # never thinner than uniform voxel: every uniform-occupied 1cm voxel... at least as many as 8cm voxels
    o = pc.xyz.min(0)
    assert len(ada) >= len(np.unique(np.floor((pc.xyz - o) / 0.08).astype(np.int64), axis=0))
    # subset of original
    assert len(ada) == len(np.unique(ada.rec[["X", "Y", "Z"]]))


def test_tile_overflow_path_matches_semantics():
    # extent 3e6 cm at 1 cm voxels -> > 2**20 cells: tiled path
    rng = np.random.default_rng(4)
    n = 30000
    x = rng.uniform(0, 30000, n); y = rng.uniform(0, 10, n); z = rng.uniform(0, 1, n)
    x[:100] = x[100:200]  # exact duplicates
    idx, info = thin_indices(x, y, z, 0.01)
    assert info["tiles"] > 1
    allk = np.floor(np.c_[x, y, z] / 0.01).astype(np.int64)
    assert len(np.unique(allk[idx], axis=0)) == len(idx)
    assert len(idx) == len(np.unique(allk, axis=0))


def _tiled(pc, cfg, tile, buf, **kw):
    x, y = pc.x, pc.y
    parts = []
    for i in range(int(np.floor(x.min() / tile)), int(np.floor(x.max() / tile)) + 1):
        for j in range(int(np.floor(y.min() / tile)), int(np.floor(y.max() / tile)) + 1):
            x0, x1, y0, y1 = i * tile, (i + 1) * tile, j * tile, (j + 1) * tile   # shared edges, no float drift
            m = (x >= x0 - buf) & (x < x1 + buf) & (y >= y0 - buf) & (y < y1 + buf)
            if not m.any():
                continue
            o, _ = thin_cloud(pc.select(np.flatnonzero(m)), cfg, core_bounds=(x0, y0, x1, y1), **kw)
            parts.append(o.rec)
    return np.concatenate(parts)


@pytest.mark.parametrize("mode", ["uniform", "adaptive"])
def test_tiled_equals_whole_file(mode):
    rng = np.random.default_rng(7)
    n = 150000
    # clumpy scene: ground plane + trees (vertical blobs) so adaptive decisions vary spatially
    gx, gy = rng.uniform(-30, 30, n), rng.uniform(-30, 30, n)
    tx, ty = rng.normal(0, 3, n // 3) + 5, rng.normal(0, 3, n // 3) - 4
    x = np.r_[gx, tx]; y = np.r_[gy, ty]
    z = np.r_[rng.normal(0, 0.005, n), rng.uniform(0, 12, n // 3)]
    cls = np.r_[np.full(n, 2), np.full(n // 3, 1)].astype(np.uint8)
    pc = make_pc(x, y, z, cls)
    cfg = Config(thin_voxel_cm=2.0, thin_mode=mode, thin_adaptive_max_cm=16.0)
    whole, _ = thin_cloud(pc, cfg)
    for tile, buf in ((17.3, 1.0), (40.0, 1.0)):
        t = _tiled(pc, cfg, tile, buf)
        assert len(t) == len(whole)
        assert np.array_equal(np.sort(t, order=["X", "Y", "Z"]), np.sort(whole.rec, order=["X", "Y", "Z"]))
    # internal tile passes (tiny pass budget -> many sort passes + halo) identical to single pass
    small, _ = thin_cloud(pc, cfg, max_pass_points=20000)
    assert np.array_equal(small.rec, whole.rec)


def test_fidelity_metrics_perfect_and_degraded():
    rng = np.random.default_rng(5)
    n = 20000
    p = np.c_[rng.uniform(0, 5, n), rng.uniform(0, 5, n), rng.uniform(0, 5, n)]
    m = fidelity_metrics(p, p)
    assert m["nn_max_cm"] == 0 and m["occ_5cm_pct"] == 100 and m["top_loss_cm"] == 0
    m2 = fidelity_metrics(p, p[::10])
    assert m2["nn_p95_cm"] > 0 and m2["kept_pct"] == pytest.approx(10, abs=0.1)


def test_empty_cloud():
    pc = make_pc(np.array([]), np.array([]), np.array([]))
    out, st = thin_cloud(pc, Config())
    assert len(out) == 0
