import numpy as np
from forestcloud.config import Config
from forestcloud import noise
from _synth import make_pc, terrain, forest_scene

CFG = Config()


def test_drop_noise_classes_and_core():
    (x, y, z, c), _ = forest_scene()
    c = c.copy(); c[::50] = 7; c[1::97] = 18
    pc = make_pc(x, y, z, c)
    out, st = noise.drop_noise_classes(pc, CFG)
    assert not np.isin(out.classification, [7, 18]).any()
    assert st["n_removed"] == int(np.isin(c, [7, 18]).sum()) and st["n_out"] == len(out)
    core = (0, 0, 30, 60)
    _, st2 = noise.drop_noise_classes(pc, CFG, core_bounds=core)
    assert 0 < st2["n_removed"] < st["n_removed"]


def _with_noise():
    (x, y, z, c), tops = forest_scene()
    rng = np.random.default_rng(5)
    nh = 40
    hx, hy = rng.uniform(5, 55, nh), rng.uniform(5, 55, nh)
    hz = terrain(hx, hy) + rng.uniform(45, 90, nh)               # floating high noise
    nl = 20
    lx, ly = rng.uniform(5, 55, nl), rng.uniform(5, 55, nl)
    lz = terrain(lx, ly) - rng.uniform(4, 15, nl)                # below ground
    X = np.r_[x, hx, lx]; Y = np.r_[y, hy, ly]; Z = np.r_[z, hz, lz]
    C = np.r_[c, np.full(nh + nl, 1)].astype(np.uint8)
    lab = np.r_[np.zeros(len(x), int), np.ones(nh, int), np.full(nl, 2)]
    return make_pc(X, Y, Z, C), lab, tops, len(x)


def test_missed_noise_removed_and_treetops_kept():
    pc, lab, tops, n = _with_noise()
    out, st = noise.find_missed_noise(pc, CFG, return_mask=True)
    rm = st["removed_mask"]
    assert rm[lab == 1].mean() > 0.9 and rm[lab == 2].mean() > 0.95
    # real data: the single thin-treetop returns (last point of each tree block) and ground must survive
    real_rm = rm[:n]
    assert real_rm.mean() < 0.002
    assert not (real_rm & (pc.classification[:n] == 2)).any()
    for cx, cy, cz in tops:
        d = np.hypot(pc.x[:n] - cx, pc.y[:n] - cy) + np.abs(pc.z[:n] - cz)
        assert not real_rm[np.argmin(d)]
    assert len(out) == len(pc) - st["n_removed"]


def test_missed_noise_core_bounds_counts_only_core():
    pc, lab, _, n = _with_noise()
    core = (0.0, 0.0, 30.0, 60.0)
    _, st_all = noise.find_missed_noise(pc, CFG)
    _, st_core = noise.find_missed_noise(pc, CFG, core_bounds=core)
    assert 0 < st_core["n_removed"] < st_all["n_removed"]
    assert st_core["n_in"] < st_all["n_in"]


def test_disabled():
    pc, *_ = _with_noise()
    out, st = noise.find_missed_noise(pc, Config(detect_missed_noise=False))
    assert len(out) == len(pc) and st["n_removed"] == 0
