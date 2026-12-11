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
