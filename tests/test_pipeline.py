"""process_file orchestration + tiled (out-of-core) mode, using deterministic stage doubles."""
import json
from pathlib import Path

import numpy as np
import laspy
import pytest

from forestcloud.config import Config
from forestcloud import pipeline, parallel as P, tiling as T
from conftest import make_laz


def exact_keys(r):
    """Exact, collision-free sortable key of every record (X, Y, Z as one 12-byte void)."""
    a = np.ascontiguousarray(np.stack([r["X"], r["Y"], r["Z"]], 1).astype(">i4"))
    return np.sort(a.view(np.dtype((np.void, 12))).ravel())


def keys(path):
    return exact_keys(laspy.read(str(path)).points.array)


def test_process_file_stage_report(fake_stages, small_laz, tmp_path):
    out = tmp_path / "o" / "small.copc.laz"
    res = pipeline.process_file(str(small_laz), str(out), Config())
    assert res["status"] == "ok" and out.exists()
    for st in ("read", "drop_noise", "missed_noise", "ground_surface", "hag", "clip_hag", "stems", "thin",
               "write_copc"):
        assert st in res["stages"] and res["stages"][st]["sec"] >= 0
    assert res["n_in"] == 60_000 and 0 < res["n_out"] < res["n_in"]      # class 7 dropped
    assert res["peak_rss_mb"] > 0 and res["seconds"] > 0
    json.dumps(res)                                                      # JSON-able
    assert (tmp_path / "o" / "small.stems.csv").exists()
    assert len(laspy.read(str(out)).points) == res["n_out"]


def test_process_file_never_raises_and_leaves_no_output(fake_stages, small_laz, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NOISE_FAIL", "1")
    out = tmp_path / "small.copc.laz"
    res = pipeline.process_file(str(small_laz), str(out), Config())
    assert res["status"] == "error" and res["error_type"] == "RuntimeError" and not out.exists()
    res = pipeline.process_file(str(tmp_path / "missing.laz"), str(out), Config())
    assert res["status"] == "error" and not out.exists()


def test_stems_failure_is_nonfatal(fake_stages, small_laz, tmp_path, monkeypatch):
    import fake_stages as fs
    real = fs.funcs

    def boom_funcs():
        f = real()
        f.detect_stems = lambda pc, cfg: (_ for _ in ()).throw(ValueError("stem boom"))
        return f
    monkeypatch.setattr(fs, "funcs", boom_funcs)
    out = tmp_path / "s.copc.laz"
    res = pipeline.process_file(str(small_laz), str(out), Config())
    assert res["status"] == "ok" and "stem boom" in res["stems_error"] and out.exists()


def test_tiled_inline_equals_incore_exactly(fake_stages, small_laz, tmp_path):
    cfg = Config()
    a = tmp_path / "a.copc.laz"
    assert pipeline.process_file(str(small_laz), str(a), cfg)["status"] == "ok"
    b = tmp_path / "b.copc.laz"
    tp = T.TileParams(buffer_m=20, tile_m=100, tmp_dir=str(tmp_path / "tmp"))
    r = T.run_tiled_inline(str(small_laz), str(b), cfg, tp, per_worker_bytes=2**30, cpus=4)
    assert len(r["tiles"]) >= 16
    assert np.array_equal(keys(a), keys(b))                       # per-point stages => identical point set
    assert not (tmp_path / "tmp").exists() or not any((tmp_path / "tmp").iterdir())   # spill cleaned
    la, lb = laspy.read(str(a)), laspy.read(str(b))
    ha, hb = np.asarray(la["HeightAboveGround"]), np.asarray(lb["HeightAboveGround"])
    oa, ob = np.argsort(la.points.array["X"].astype(np.int64) * 1000003 + la.points.array["Y"]), \
        np.argsort(lb.points.array["X"].astype(np.int64) * 1000003 + lb.points.array["Y"])
    assert np.abs(np.sort(ha) - np.sort(hb)).max() < 1e-4
    # stems: same candidates (one per qualifying point), written once, merged
    ca = (tmp_path / "a.stems.csv").read_text().splitlines()
    cb = (tmp_path / "b.stems.csv").read_text().splitlines()
    assert len(ca) == len(cb)


def test_tile_assignment_is_a_partition(fake_stages, tmp_path):
    f = make_laz(tmp_path / "p.laz", n=30_000, extent=300)
    tp = T.TileParams(buffer_m=20, tile_m=80, tmp_dir=str(tmp_path / "tmp"), keep_tmp=True)
    plan = T.make_plan(str(f), str(tmp_path / "p.copc.laz"), Config(), tp, 2**30, 260, 4)
    T.init_work_dir(plan)
    for k in range(len(plan["ranges"])):
        T.scan_range(plan, k)
    tiles = T.list_tiles(plan)
    total_core = 0
    for (ix, iy), fl in tiles.items():
        r = np.concatenate([np.load(p) for p in fl])
        x = r["X"] * 0.01 + 1000.0
        y = r["Y"] * 0.01 + 2000.0
        core = (np.floor((x - plan["x0"]) / plan["T"]) == ix) & (np.floor((y - plan["y0"]) / plan["T"]) == iy)
        total_core += int(core.sum())
        # every halo point lies within the buffer of the tile
        ux, uy = (x - plan["x0"]) / plan["T"], (y - plan["y0"]) / plan["T"]
        b = plan["B"] / plan["T"]
        assert ((ux >= ix - b - 1e-9) & (ux < ix + 1 + b + 1e-9) & (uy >= iy - b - 1e-9) & (uy < iy + 1 + b + 1e-9)).all()
    assert total_core == 30_000
    T.cleanup(plan)


def test_batch_mixed_incore_and_tiled_in_pool(fake_stages, tmp_path):
    big = make_laz(tmp_path / "in" / "big.laz", n=120_000, extent=800, seed=1) if (tmp_path / "in").mkdir() is None else None
    small = make_laz(tmp_path / "in" / "small.laz", n=5_000, extent=100, seed=2)
    out = tmp_path / "out"
    rep = P.run_batch([big, small], out, Config(), workers=3, mem_budget_gb=4, progress=False,
                      tiling=T.TileParams(mode="always", tile_m=200, buffer_m=20, tmp_dir=str(tmp_path / "tmp")))
    assert rep["totals"]["ok"] == 2 and rep["totals"]["error"] == 0, rep["files"]
    f = {Path(r["file"]).name: r for r in rep["files"]}
    assert f["big.laz"]["mode"] == "tiled" and f["big.laz"]["n_tiles"] >= 4
    assert rep["workers_peak_concurrent"] > 1                      # tiles ran in parallel
    ref = tmp_path / "ref.copc.laz"
    pipeline.process_file(str(big), str(ref), Config())
    assert np.array_equal(keys(ref), keys(out / "big.copc.laz"))
    assert not (tmp_path / "tmp").exists() or not any((tmp_path / "tmp").iterdir())


def test_auto_mode_switches_to_tiled_when_over_budget(fake_stages, tmp_path):
    f = make_laz(tmp_path / "in" / "x.laz", n=50_000, extent=400) if (tmp_path / "in").mkdir() is None else None
    out = tmp_path / "out"
    # in-core estimate (size*25 + 400MB) cannot fit a 0.3 GB budget -> auto must choose tiled
    rep = P.run_batch([f], out, Config(), workers=2, mem_budget_gb=0.3, progress=False,
                      tiling=T.TileParams(buffer_m=20, tile_m=100, tmp_dir=str(tmp_path / "tmp")))
    assert rep["totals"]["ok"] == 1 and rep["files"][0]["mode"] == "tiled"
    # plenty of budget and many files -> stays in-core
    g = make_laz(tmp_path / "in" / "y.laz", n=5_000, extent=100)
    rep2 = P.run_batch([f, g], tmp_path / "out2", Config(), workers=1, mem_budget_gb=8, progress=False)
    assert {r["mode"] for r in rep2["files"]} == {"incore"}


def test_tiled_failure_isolated_and_cleaned(fake_stages, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NOISE_FAIL", "1")
    f = make_laz(tmp_path / "in" / "x.laz", n=20_000, extent=300) if (tmp_path / "in").mkdir() is None else None
    g = make_laz(tmp_path / "in" / "y.laz", n=2_000, extent=50)
    out = tmp_path / "out"
    rep = P.run_batch([f, g], out, Config(), workers=2, mem_budget_gb=4, progress=False,
                      tiling=T.TileParams(mode="always", tile_m=100, buffer_m=20, tmp_dir=str(tmp_path / "tmp")))
    assert rep["totals"]["error"] == 2                              # both fail (stage patched), batch still returns
    assert not list(out.glob("*.copc.laz"))
    assert not (tmp_path / "tmp").exists() or not any((tmp_path / "tmp").iterdir())
