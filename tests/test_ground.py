import numpy as np
from forestcloud.config import Config
from forestcloud import ground
from _synth import make_pc, terrain, forest_scene

CFG = Config()


def test_surface_is_true_terrain_not_plane():
    (x, y, z, c), _ = forest_scene()
    pc = make_pc(x, y, z, c)
    s = ground.build_ground_surface(pc, CFG)
    assert s.mode == "tin"
    qx = np.random.default_rng(1).uniform(3, 57, 2000); qy = np.random.default_rng(2).uniform(3, 57, 2000)
    err = np.abs(s.height_at(qx, qy) - terrain(qx, qy))
    assert np.percentile(err, 95) < 0.05 and err.max() < 0.2
    # a best-fit plane would be off by > 1 m on this terrain
    A = np.column_stack((x[c == 2], y[c == 2], np.ones((c == 2).sum())))
    coef = np.linalg.lstsq(A, z[c == 2], rcond=None)[0]
    plane_err = np.abs(coef[0] * qx + coef[1] * qy + coef[2] - terrain(qx, qy))
    assert plane_err.max() > 1.0


def test_hag_of_trees_and_clip():
    (x, y, z, c), tops = forest_scene()
    pc = ground.compute_hag(make_pc(x, y, z, c), ground.build_ground_surface(make_pc(x, y, z, c), CFG))
    g = (c == 2) & (x > 3) & (x < 57) & (y > 3) & (y < 57)   # edges (hull border) use nearest extrapolation
    assert np.abs(pc.hag[g]).max() < 0.05 and np.abs(pc.hag[c == 2]).max() < 0.5
    hmax = pc.hag.max()
    assert 18 < hmax < 26.5
    cfg = Config(hag_max=10.0, hag_min=-0.01)
    out, st = ground.clip_hag(pc, cfg)
    assert out.hag.max() <= 10.0 and out.hag.min() >= -0.01
    assert st["n_out"] == len(out) and st["n_removed"] == len(pc) - len(out)


def test_missed_ground_relabel_only_on_surface():
    (x, y, z, c), _ = forest_scene(n_ground=5000)
    rng = np.random.default_rng(3)
    n = 400
    ux, uy = rng.uniform(5, 55, n), rng.uniform(5, 55, n)
    on = terrain(ux, uy) + rng.uniform(-0.05, 0.05, n)          # unclassified on the ground
    off = terrain(ux, uy) + rng.uniform(0.6, 2.0, n)            # low shrub above tolerance
    x2 = np.r_[x, ux, ux]; y2 = np.r_[y, uy, uy]; z2 = np.r_[z, on, off]
    c2 = np.r_[c, np.full(2 * n, 1)].astype(np.uint8)
    pc = make_pc(x2, y2, z2, c2)
    s = ground.build_ground_surface(pc, CFG)
    pc, s2, st = ground.find_missed_ground(pc, s, CFG)
    cls = pc.classification
    n0 = len(x)
    assert (cls[n0:n0 + n] == 2).mean() > 0.95
    assert (cls[n0 + n:] == 2).mean() < 0.01
    assert st["n_relabelled"] >= int(0.95 * n)


def test_few_ground_points_fallback():
    (x, y, z, c), _ = forest_scene(n_ground=5000)
    c = np.where(c == 2, 1, c).astype(np.uint8)
    c[:10] = 2
    pc = make_pc(x, y, z, c)
    s = ground.build_ground_surface(pc, CFG)
    assert s.mode == "fallback"
    qx = np.linspace(5, 55, 50); qy = np.linspace(5, 55, 50)
    assert np.median(np.abs(s.height_at(qx, qy) - terrain(qx, qy))) < 1.5   # lowest-percentile proxy, not exact


def test_core_bounds_stats_only_core():
    (x, y, z, c), _ = forest_scene()
    pc = make_pc(x, y, z, c)
    s = ground.build_ground_surface(pc, CFG)
    ground.compute_hag(pc, s)
    core = (20.0, 20.0, 40.0, 40.0)
    cfg = Config(hag_max=5.0)
    _, st = ground.clip_hag(pc, cfg, core_bounds=core)
    _, st_all = ground.clip_hag(pc, cfg)
    assert st["n_in"] < st_all["n_in"] and st["n_removed"] <= st_all["n_removed"]
    inside = (pc.x >= 20) & (pc.x < 40) & (pc.y >= 20) & (pc.y < 40)
    assert st["n_in"] == int(inside.sum())


def test_surface_pickles():
    import pickle
    (x, y, z, c), _ = forest_scene()
    s = ground.build_ground_surface(make_pc(x, y, z, c), CFG)
    s.distance_to_ground(np.array([10.0]), np.array([10.0]))
    s2 = pickle.loads(pickle.dumps(s))
    assert np.allclose(s.height_at(np.array([12.0]), np.array([9.0])), s2.height_at(np.array([12.0]), np.array([9.0])))


def test_feet_crs_units_give_metre_hag():
    import laspy
    (x, y, z, c), _ = forest_scene()
    k = 1 / 0.3048006096012192
    pc_m = make_pc(x, y, z, c)
    pc_f = make_pc(x * k, y * k, z * k, c)
    wkt = ('PROJCS["t",UNIT["US survey foot",0.3048006096012192],AXIS["X",EAST]],'
           'VERT_CS["v",UNIT["US survey foot",0.3048006096012192]]').encode() + b"\x00"
    pc_f.header.vlrs.append(laspy.VLR(user_id="LASF_Spec", record_id=7, description="wkt", record_data=wkt))
    assert abs(ground.crs_units(pc_f.header)[0] - 0.3048006) < 1e-6
    hm = ground.compute_hag(pc_m, ground.build_ground_surface(pc_m, CFG)).hag
    hf = ground.compute_hag(pc_f, ground.build_ground_surface(pc_f, CFG)).hag
    assert np.percentile(np.abs(hm - hf), 99) < 0.1
