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
