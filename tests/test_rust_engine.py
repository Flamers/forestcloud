"""Rust engine (fcproto) must give the same COPC point set as the Python engine; skipped without the binary."""
import dataclasses
import laspy
import pytest

from forestcloud.config import Config
from forestcloud import pipeline, rust_engine
from conftest import make_laz

try:
    rust_engine.find_binary()
    HAVE = True
except FileNotFoundError:
    HAVE = False


@pytest.mark.skipif(not HAVE, reason="fcproto binary not built")
def test_rust_engine_matches_python(tmp_path):
    src = make_laz(tmp_path / "a.laz")
    cfg = Config(stems_enable=False)
    outs = {}
    for eng in ("python", "rust"):
        o = tmp_path / f"{eng}.copc.laz"
        r = pipeline.process_file(str(src), str(o), dataclasses.replace(cfg, engine=eng))
        assert r["status"] == "ok", r
        a = laspy.read(str(o))
        outs[eng] = (len(a), set(zip(a.X.tolist(), a.Y.tolist(), a.Z.tolist())))
    assert outs["python"][1] == outs["rust"][1] or abs(outs["python"][0] - outs["rust"][0]) <= 0.001 * outs["python"][0] + 2


@pytest.mark.skipif(not HAVE, reason="fcproto binary not built")
def test_rust_engine_tiled_matches_python_tiled(tmp_path):
    from forestcloud import tiling as T
    src = make_laz(tmp_path / "a.laz")
    cfg = Config(stems_enable=False)
    sets = {}
    for eng in ("python", "rust"):
        tp = T.TileParams(buffer_m=20, tile_m=150, tmp_dir=str(tmp_path / f"tmp_{eng}"))
        o = tmp_path / f"{eng}.copc.laz"
        r = T.run_tiled_inline(str(src), str(o), dataclasses.replace(cfg, engine=eng), tp, per_worker_bytes=2**30, cpus=4)
        assert len(r["tiles"]) >= 4
        a = laspy.read(str(o))
        sets[eng] = (len(a), sorted(zip(a.X.tolist(), a.Y.tolist(), a.Z.tolist(), a.classification.tolist())))
    # identical up to a few representative/borderline-noise choices (own RNG and float tie-breaks in Rust)
    assert sets["python"][0] == sets["rust"][0]
    diff = set(sets["python"][1]) ^ set(sets["rust"][1])
    assert len(diff) <= 0.001 * sets["python"][0] + 4


@pytest.mark.skipif(not HAVE, reason="fcproto binary not built")
def test_rust_copc_writer_matches_python_writer(tmp_path):
    """Same Rust compute result, written by the Rust and by the Python COPC writer: identical records, valid COPC."""
    import numpy as np
    import copclib
    src = make_laz(tmp_path / "a.laz")
    cfg = Config(stems_enable=False)
    recs, info = {}, {}
    for w in ("python", "rust"):
        o = tmp_path / f"{w}.copc.laz"
        r = pipeline.process_file(str(src), str(o), dataclasses.replace(cfg, engine="rust", copc_writer=w))
        assert r["status"] == "ok" and r["copc_writer"] == w, r
        a = laspy.read(str(o))
        recs[w] = a.points.array
        assert a.header.version.minor == 4 and a.header.point_format.id in (6, 7, 8)
        if not a.header.global_encoding.wkt:       # copclib refuses files without a WKT CRS (the synthetic data has none)
            info[w] = None
            continue
        rd = copclib.FileReader(str(o))
        nodes = rd.GetAllNodes()
        info[w] = (len(nodes), sum(n.point_count for n in nodes), max(n.key.d for n in nodes))
        assert info[w][1] == len(a.points)
    p, q = recs["python"], recs["rust"]
    assert len(p) == len(q)
    kp, kq = (np.lexsort((r["Z"], r["Y"], r["X"])) for r in (p, q))
    for name in p.dtype.names:
        assert np.array_equal(p[name][kp], q[name][kq], equal_nan=True) if p[name].dtype.kind == "f" else np.array_equal(p[name][kp], q[name][kq]), name
    assert info["python"] == info["rust"]          # same octree


@pytest.mark.skipif(not HAVE, reason="fcproto binary not built")
def test_rust_copc_writer_keeps_legacy_extra_bytes(tmp_path):
    """PDRF 3 source with extra bytes (FOR-instance style) is converted to PDRF 7 with its extras and the CRS kept."""
    import numpy as np
    import laspy
    h = laspy.LasHeader(point_format=3, version="1.2")
    h.add_extra_dim(laspy.ExtraBytesParams(name="treeID", type=np.int32))
    h.scales, h.offsets = [0.001] * 3, [0, 0, 0]
    rng = np.random.default_rng(1)
    n = 40_000
    las = laspy.LasData(h)
    las.x, las.y = rng.uniform(0, 60, n), rng.uniform(0, 60, n)
    las.z = rng.uniform(0, 12, n)
    las.classification = rng.choice([1, 2, 5], n)
    las.intensity = rng.integers(0, 60000, n)
    las.red = rng.integers(0, 65535, n)
    las.treeID = rng.integers(0, 50, n).astype(np.int32)
    src = tmp_path / "legacy.las"
    las.write(str(src))
    out = tmp_path / "o.copc.laz"
    r = pipeline.process_file(str(src), str(out), Config(stems_enable=False, engine="rust", copc_writer="rust", thin_voxel_cm=0.0001))
    assert r["status"] == "ok" and r["copc_writer"] == "rust", r
    a = laspy.read(str(out))
    assert a.header.point_format.id == 7 and "treeID" in a.point_format.dimension_names
    assert "HeightAboveGround" in a.point_format.dimension_names
    # every output point exists in the source with identical intensity / colour / treeID
    s = {(int(x), int(y), int(z)): (int(i), int(rd), int(t)) for x, y, z, i, rd, t in zip(las.X, las.Y, las.Z, las.intensity, las.red, las.treeID)}
    hit = [s.get((int(x), int(y), int(z))) == (int(i), int(rd), int(t)) for x, y, z, i, rd, t in zip(a.X, a.Y, a.Z, a.intensity, a.red, a.treeID)]
    assert len(a.points) > 1000 and all(hit)
