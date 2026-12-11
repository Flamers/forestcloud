"""Scheduler tests with picklable file_fn doubles (no real stages needed)."""
import json
import os
import time
from pathlib import Path

import pytest

from forestcloud.config import Config
from forestcloud import parallel as P


def fake_file(in_path, out_path, cfg):
    name = Path(in_path).name
    if "bad" in name:
        raise ValueError("synthetic failure")
    if "mem" in name:
        marker = Path(out_path).with_suffix(".attempt")
        first = not marker.exists()
        marker.write_text("x")
        if first:
            raise MemoryError()
    t0 = time.time()
    time.sleep(0.05)
    tmp = Path(out_path).with_suffix(".tmp")
    tmp.write_bytes(b"out")
    os.replace(tmp, out_path)
    return {"status": "ok", "n_in": os.path.getsize(in_path), "n_out": 1, "started": t0}


def _mk(tmp, names_sizes):
    d = tmp / "in"
    d.mkdir()
    out = []
    for n, s in names_sizes:
        p = d / n
        p.write_bytes(b"x" * s)
        out.append(p)
    return out


def _jobs(files, out):
    return [(str(p), str(P.default_out_path(p, out))) for p in files]


def test_plan_workers_math():
    gb = 2**30
    assert P.plan_workers([], 16, 10 * gb) == 0
    # memory bound: each file est = 0.4GB + 0.1GB*25 = ~2.9GB -> 3 fit in 9 GB
    assert P.plan_workers([100 * 2**20] * 10, 16, 9 * gb) == 3
    # cpu bound
    assert P.plan_workers([1000] * 50, 4, 100 * gb) == 4
    # fewer files than cpus
    assert P.plan_workers([1000] * 2, 16, 100 * gb) == 2
    # a file bigger than the budget still gets one worker
    assert P.plan_workers([10 * gb], 8, 1 * gb) == 1


def test_memmodel_learns_and_is_conservative():
    m = P.MemModel(25.0)
    assert not m.learned
    m.observe(100 * 2**20, 0.4 * 2**30 + 100 * 2**20 * 10)   # expansion 10
    assert m.learned and 10 < m.expansion < 12
    m.observe(100 * 2**20, 0.4 * 2**30 + 100 * 2**20 * 14)
    assert m.expansion > 14
    m.observe(100 * 2**20, 0.4 * 2**30 + 100 * 2**20 * 5)    # lower sample never relaxes the max
    assert m.expansion > 14


def test_shards_partition_exactly_once():
    names = [f"tile_{i}.laz" for i in range(200)]
    seen = []
    for i in range(7):
        seen += [n for n in names if P.in_shard(n, (i, 7))]
    assert sorted(seen) == sorted(names)
    assert all(P.in_shard(n, None) for n in names)


def test_discover_resources_env_overrides(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "1024")
    r = P.discover_resources()
    assert r["cpus"] <= 2 and r["mem_available"] <= 1024 * 2**20
    assert "SLURM_CPUS_PER_TASK" in r["sources"]


def test_run_jobs_isolation_resume_and_report(tmp_path):
    files = _mk(tmp_path, [("a.laz", 300), ("bad.laz", 200), ("c.laz", 100), ("d.laz", 50)])
    out = tmp_path / "out"
    cfg = Config()
    rep = P.run_jobs(_jobs(files, out), out, cfg, workers=3, mem_budget_gb=8, file_fn=fake_file, progress=False)
    t = rep["totals"]
    assert (t["ok"], t["error"], t["skipped"]) == (3, 1, 0)
    bad = [r for r in rep["files"] if r["file"].endswith("bad.laz")][0]
    assert bad["status"] == "error" and bad["error_type"] == "ValueError"
    assert not Path(bad["out"]).exists()
    rj = json.loads(Path(rep["report_path"]).read_text())
    assert rj["totals"]["points_in"] == 450 and rj["totals"]["points_per_sec"] > 0
    assert rj["workers_peak_concurrent"] <= 3
    assert rj["resources"]["cpus"] >= 1
    # resume: outputs exist -> skipped, the failed one is retried (still fails)
    rep2 = P.run_jobs(_jobs(files, out), out, cfg, workers=3, mem_budget_gb=8, file_fn=fake_file, progress=False)
    assert rep2["totals"]["skipped"] == 3 and rep2["totals"]["error"] == 1
    # overwrite reprocesses
    rep3 = P.run_jobs(_jobs(files, out), out, cfg, workers=3, mem_budget_gb=8, file_fn=fake_file, progress=False,
                      overwrite=True)
    assert rep3["totals"]["ok"] == 3 and rep3["totals"]["skipped"] == 0


def test_largest_first_ordering(tmp_path):
    files = _mk(tmp_path, [("s1.laz", 10), ("big.laz", 5000), ("mid.laz", 700), ("s2.laz", 20)])
    out = tmp_path / "out"
    rep = P.run_jobs(_jobs(files, out), out, Config(), workers=1, mem_budget_gb=8, file_fn=fake_file,
                     progress=False)
    order = [Path(r["file"]).name for r in sorted(rep["files"], key=lambda r: r["started"])]
    assert order == ["big.laz", "mid.laz", "s2.laz", "s1.laz"]


def test_memory_error_retried_once_with_fewer_workers(tmp_path):
    files = _mk(tmp_path, [("mem.laz", 300), ("a.laz", 200), ("b.laz", 100)])
    out = tmp_path / "out"
    rep = P.run_jobs(_jobs(files, out), out, Config(), workers=4, mem_budget_gb=8, file_fn=fake_file,
                     progress=False)
    assert rep["totals"]["ok"] == 3 and rep["totals"]["error"] == 0
    assert rep["retries"] == 1 and rep["cap_history"][-1] < rep["cap_history"][0]
    m = [r for r in rep["files"] if "mem" in r["file"]][0]
    assert m["retried"] is True


def test_shard_runs_only_its_share(tmp_path):
    files = _mk(tmp_path, [(f"f{i}.laz", 10 + i) for i in range(8)])
    out = tmp_path / "out"
    got = set()
    for i in range(2):
        rep = P.run_jobs(_jobs(files, out), out, Config(), workers=2, mem_budget_gb=8, file_fn=fake_file,
                         progress=False, shard=(i, 2))
        names = {Path(r["file"]).name for r in rep["files"]}
        assert not (names & got)
        got |= names
        assert Path(rep["report_path"]).name == f"report.shard{i}of2.json"
    assert len(got) == 8


def test_is_complete_laz_detects_truncation(tmp_path):
    from conftest import make_laz
    good = make_laz(tmp_path / "g.laz", n=20000)
    time.sleep(0.1)
    ok, why = P.is_complete_laz(good)
    assert ok, why
    data = good.read_bytes()
    bad = tmp_path / "b.laz"
    bad.write_bytes(data[: len(data) // 2])
    ok, why = P.is_complete_laz(bad)
    assert not ok and why
    usable, skipped = P.discover_inputs([tmp_path])
    assert [p.name for p in usable] == ["g.laz"] and skipped[0][0].name == "b.laz"


def test_worker_threads_pinned(monkeypatch):
    monkeypatch.delenv("FORESTCLOUD_THREADS_PER_FILE", raising=False)
    for k in P.THREAD_ENV:
        monkeypatch.setenv(k, "9")        # monkeypatch restores whatever set_thread_env writes
    P.set_thread_env()
    assert os.environ["OMP_NUM_THREADS"] == "1" and os.environ["NUMBA_NUM_THREADS"] == "1"
    P.set_thread_env(3)
    assert os.environ["OPENBLAS_NUM_THREADS"] == "3"
