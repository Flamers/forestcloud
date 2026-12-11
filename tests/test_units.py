"""Unit handling: every user-facing length is metres/cm and is converted to the CRS unit (US survey feet here)."""
import numpy as np
import laspy
import pytest

from forestcloud.config import Config
from forestcloud.cloud import PointCloud, unit_scales
from forestcloud import thin, tiling as T, pipeline
from conftest import FT, feet_header, make_feet_laz, make_laz


def lattice_cloud(hdr, to_native):
    """3-D lattice, spacing 5 cm, 20 per axis, centred in 10 cm cells (cell origin at metre 0): 8 points/cell."""
    i = np.arange(20)
    g = 0.025 + 0.05 * i
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = (to_native(c.ravel()) for c in (X, Y, Z))
    las.classification = np.full(X.size, 1, np.uint8)
    return PointCloud(las.points.array.copy(), las.header)


def test_unit_scales_feet_and_metres():
    assert unit_scales(feet_header()) == pytest.approx((FT, FT))
    h = laspy.LasHeader(point_format=6, version="1.4")
    assert unit_scales(h) == (1.0, 1.0)


def test_thin_voxel_is_metric_on_feet_data():
    cfg = Config(thin_voxel_cm=10.0)
    ft = lattice_cloud(feet_header(), lambda m: m / FT)
    out, st = thin.thin_cloud(ft, cfg)
    assert st["n_in"] == 8000 and st["n_out"] == 1000          # one per 10 cm voxel (a feet-blind voxel keeps ~all)
    assert st["unit_scale_xy"] == pytest.approx(FT)
    # identical lattice in a metre file gives the same count
    h = laspy.LasHeader(point_format=6, version="1.4"); h.scales = [0.001] * 3
    m, st_m = thin.thin_cloud(lattice_cloud(h, lambda v: v), cfg)
    assert st_m["n_out"] == 1000
    # kept points are >= 10 cm apart on average in metres: kept xyz in metres are one per voxel
    xyz = out.xyz * FT
    cells = np.unique(np.floor(xyz / 0.10 + 1e-9).astype(np.int64), axis=0)
    assert len(cells) == len(out)


def test_thin_core_bounds_native_units():
    cfg = Config(thin_voxel_cm=10.0)
    pc = lattice_cloud(feet_header(), lambda m: m / FT)
    xmid = float(np.median(pc.x))
    out, _ = thin.thin_cloud(pc, cfg, core_bounds=(-1e9, -1e9, xmid, 1e9))   # bounds are native (feet)
    assert 0 < len(out) < 1000 and out.x.max() < xmid


def test_plan_converts_buffer_and_tile_to_native_units(tmp_path):
    f = make_feet_laz(tmp_path / "f.laz")
    tp = T.TileParams(buffer_m=20, tile_m=100)
    plan = T.make_plan(str(f), str(tmp_path / "f.copc.laz"), Config(), tp, 2**30, 260, 4)
    assert plan["B"] == pytest.approx(20 / FT) and plan["B_m"] == pytest.approx(20.0)
    assert plan["T"] == pytest.approx(100 / FT) and plan["T_m"] == pytest.approx(100.0)
    assert plan["unit_xy_m"] == pytest.approx(FT)
    # a metre file is unchanged
    g = make_laz(tmp_path / "m.laz", n=5000, extent=300)
    p2 = T.make_plan(str(g), str(tmp_path / "m.copc.laz"), Config(), tp, 2**30, 260, 4)
    assert p2["B"] == 20 and p2["T"] == 100


def test_spilled_halo_is_20_metres_on_feet_data(tmp_path):
    f = make_feet_laz(tmp_path / "f.laz", n=40_000, extent_m=150)
    tp = T.TileParams(buffer_m=20, tile_m=80, tmp_dir=str(tmp_path / "tmp"), keep_tmp=True)
    plan = T.make_plan(str(f), str(tmp_path / "f.copc.laz"), Config(), tp, 2**30, 260, 4)
    T.init_work_dir(plan)
    for k in range(len(plan["ranges"])):
        T.scan_range(plan, k)
    reach = 0.0
    for (ix, iy), fl in T.list_tiles(plan).items():
        r = np.concatenate([np.load(p) for p in fl])
        x, y = r["X"] * 0.001, r["Y"] * 0.001
        x0, y0, Tn = plan["x0"] + ix * plan["T"], plan["y0"] + iy * plan["T"], plan["T"]
        dx = np.maximum(np.maximum(x0 - x, x - (x0 + Tn)), 0)
        dy = np.maximum(np.maximum(y0 - y, y - (y0 + Tn)), 0)
        reach = max(reach, float(np.maximum(dx, dy).max()) * FT)
    assert 19.0 < reach <= 20.0 + 1e-3        # halo reaches the full 20 m (feet-blind code would stop at ~6 m)
    T.cleanup(plan)


def test_real_stages_feet_hag_in_metres_and_tiled_matches(tmp_path):
    f = make_feet_laz(tmp_path / "f.laz", n=120_000, extent_m=140, canopy_ft=30.0)
    cfg = Config(stems_enable=False, detect_missed_noise=False, detect_missed_ground=False, thin_voxel_cm=5.0)
    a = tmp_path / "a.copc.laz"
    r = pipeline.process_file(str(f), str(a), cfg)
    assert r["status"] == "ok", r
    la = laspy.read(str(a))
    hag = np.asarray(la["HeightAboveGround"])
    assert hag.max() == pytest.approx(30.0 * FT, abs=0.1)       # 30 ft canopy = 9.14 m, in METRES
    assert abs(float(np.median(hag[la.classification == 2]))) < 0.02
    b = tmp_path / "b.copc.laz"
    tp = T.TileParams(buffer_m=20, tile_m=60, tmp_dir=str(tmp_path / "tmp"))
    res = T.run_tiled_inline(str(f), str(b), cfg, tp, per_worker_bytes=2**30, cpus=4)
    assert len(res["tiles"]) >= 4
    lb = laspy.read(str(b))
    assert abs(len(lb.points) - len(la.points)) <= 0.001 * len(la.points)    # same thinning grid in both modes
    assert np.asarray(lb["HeightAboveGround"]).max() == pytest.approx(30.0 * FT, abs=0.1)
