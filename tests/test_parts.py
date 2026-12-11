"""Output splitting: a tiled file whose output exceeds the merge memory budget becomes several COPC parts."""
from pathlib import Path

import numpy as np
import laspy

from forestcloud.config import Config
from forestcloud import parallel as P, tiling as T, pipeline
from conftest import make_laz
from test_pipeline import exact_keys


def test_group_parts_and_naming(tmp_path):
    pieces = [(f"p{i}", n) for i, n in enumerate([5, 5, 5, 5, 5, 5, 5, 5, 40, 1])]
    assert T.group_parts(pieces, 10**9) == [[p for p, _ in pieces]]
    parts = T.group_parts(pieces, 20)
    assert all(sum(dict(pieces)[p] for p in g) <= 20 or len(g) == 1 for g in parts)
    assert [p for g in parts for p in g] == [p for p, _ in pieces]          # order kept, nothing lost
    assert T.part_path("o/x.copc.laz", 0, 1) == "o/x.copc.laz"
    assert T.part_path("o/x.copc.laz", 0, 3) == "o/x.part01of03.copc.laz"
    assert T.part_path("o/x.copc.laz", 11, 120) == "o/x.part012of120.copc.laz"
    assert T.derive_part_points(1 * 2**30) == T.MIN_PART_POINTS                 # tiny budget -> floor
    assert T.derive_part_points(64 * 2**30) > 400_000_000 * 0 + 30_000_000      # large budget -> big parts
    # completeness marker: all parts present, or the single file
    o = tmp_path / "x.copc.laz"
    assert not T.output_done(o)
    (tmp_path / "x.part01of02.copc.laz").write_bytes(b"1")
    assert not T.output_done(o)
    (tmp_path / "x.part02of02.copc.laz").write_bytes(b"1")
    assert T.output_done(o) and len(T.output_files(o)) == 2
    T.remove_outputs(o)
    assert not T.output_done(o)


def test_big_output_splits_into_parts_and_resumes(fake_stages, tmp_path):
    f = make_laz(tmp_path / "in" / "big.laz", n=120_000, extent=800, seed=1) if (tmp_path / "in").mkdir() is None else None
    out = tmp_path / "out"
    tp = T.TileParams(mode="always", tile_m=200, buffer_m=20, tmp_dir=str(tmp_path / "tmp"), part_points=30_000)
    rep = P.run_batch([f], out, Config(), workers=3, mem_budget_gb=4, progress=False, tiling=tp)
    r = rep["files"][0]
    assert r["status"] == "ok" and r["n_parts"] >= 3, r
    parts = sorted(out.glob("big.part*of*.copc.laz"))
    assert len(parts) == r["n_parts"] and not (out / "big.copc.laz").exists()
    assert [p.name for p in parts] == r["out_parts"]
    counts = [len(laspy.read(str(p)).points) for p in parts]
    assert sum(counts) == r["n_out"] and max(counts) <= 30_000 * 1.0 + 1
    # union of the parts == the single in-core output
    ref = tmp_path / "ref.copc.laz"
    pipeline.process_file(str(f), str(ref), Config())
    got = np.sort(np.concatenate([exact_keys(laspy.read(str(p)).points.array) for p in parts]))
    assert np.array_equal(got, exact_keys(laspy.read(str(ref)).points.array))
    assert (out / "big.stems.csv").exists()                       # stems written once for the whole file
    # resume: complete part set counts as done
    rep2 = P.run_batch([f], out, Config(), workers=2, mem_budget_gb=4, progress=False, tiling=tp)
    assert rep2["totals"]["skipped"] == 1
    # an incomplete set is redone, and a later single-file result replaces stale parts
    parts[0].unlink()
    rep3 = P.run_batch([f], out, Config(), workers=2, mem_budget_gb=4, progress=False, tiling=tp)
    assert rep3["totals"]["ok"] == 1 and len(list(out.glob("big.part*of*.copc.laz"))) == r["n_parts"]
    tp1 = T.TileParams(mode="always", tile_m=200, buffer_m=20, tmp_dir=str(tmp_path / "tmp"))
    rep4 = P.run_batch([f], out, Config(), workers=2, mem_budget_gb=4, progress=False, tiling=tp1, overwrite=True)
    assert rep4["files"][0]["n_parts"] == 1 and (out / "big.copc.laz").exists()
    assert not list(out.glob("big.part*of*.copc.laz"))


def test_candidate_spill_roundtrip_without_pickle(tmp_path):
    """stem candidates written by tile workers survive the .npz spill (no pickle involved)."""
    import numpy as np
    from forestcloud import tiling
    from forestcloud.stems import StemCandidate, _REVIEW_DTYPE
    rev = np.zeros(3, _REVIEW_DTYPE)
    rev["x"] = [1.0, 2.0, 3.0]
    cs = [StemCandidate(1, 10.5, 20.5, 3.2, 4.0, 0.5, 100, 0.01, 0.8, 0.9, review=rev),
          StemCandidate(2, 11.5, 21.5, 3.3, 3.0, 0.4, 80, 0.02, 0.7, 0.8)]
    p = tmp_path / "c_0_0.npz"
    tiling._dump_cands(p, cs)
    out = tiling._load_cands(p)
    assert [c.x for c in out] == [10.5, 11.5] and out[1].review is None
    assert np.array_equal(out[0].review["x"], rev["x"])


def test_tiled_keeps_every_point_when_buffer_exceeds_half_tile(tmp_path):
    """Regression: with buffer > tile/2 the scan only spilled a point to its two corner cells and lost the rest."""
    src = make_laz(tmp_path / "s.laz", n=20_000, extent=30.0)
    cfg = Config(stems_enable=False, thin_voxel_cm=0.01)
    whole = tmp_path / "w.copc.laz"
    assert pipeline.process_file(str(src), str(whole), cfg)["status"] == "ok"
    tp = T.TileParams(buffer_m=20, tile_m=15, tmp_dir=str(tmp_path / "tmp"))
    tp_plan = T.make_plan(str(src), str(tmp_path / "t.copc.laz"), cfg, tp, 2**30, T.TILE_BYTES_PER_POINT, 4)
    assert tp_plan["B"] > tp_plan["T"] / 2          # the situation under test
    r = T.run_tiled_inline(str(src), str(tmp_path / "t.copc.laz"), cfg, tp, per_worker_bytes=2**30, cpus=4)
    assert r["n_out"] == len(laspy.read(str(whole)))
