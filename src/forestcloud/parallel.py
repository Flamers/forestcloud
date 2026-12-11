"""Batch scheduler: many files in parallel, memory-aware, largest first, resumable.

Design
------
* ``ProcessPoolExecutor`` with the ``spawn`` context (Windows; also avoids fork-after-threads).
* Jobs are sorted largest-first (LPT scheduling: the long poles start first, small files fill the tail).
* We never ask the pool to run more files than memory allows. Each job gets an estimate
  ``est = BASE + file_size * expansion``; ``expansion`` starts from a conservative prior and is
  re-learned from the measured peak RSS of the first completed files. A job is only submitted when
  ``sum(est of in-flight) + est(next) <= budget`` (at least one job always runs) and the machine still
  has some free RAM.
* A file that dies with ``MemoryError`` (or a worker killed by the OS -> BrokenProcessPool) is retried
  once, after backing the concurrency cap off by half and inflating the expansion estimate.
* Whole-file work: fresh worker process per file (``max_tasks_per_child=1``) so peak RSS is exact per file and
  allocator fragmentation never carries over.  Tiled work (hundreds of ~1-2 s units per big file): a worker runs up
  to ``TILE_WORKER_REUSE`` units before it is replaced, so spawn + imports + numba cache loading (~1.5 s) are paid
  once per worker instead of once per tile; unit peak RSS is then the sampled peak (conservative).
* BLAS/OMP/MKL/NUMBA threads are pinned to 1 in every worker (parallelism is across files).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}

BASE_BYTES = 400 * 2**20          # interpreter + numpy/scipy/numba imports per worker
DEFAULT_EXPANSION = 25.0          # prior: peak RSS / LAZ file size (refined at run time)
MIN_FREE_BYTES = int(1.2 * 2**30)  # never start a new job if free RAM is below this
BUDGET_FRACTION = 0.85
SCAN_LOOKAHEAD = 2                 # files whose scan may run ahead of the tile queue
MERGE_HELPERS_MAX = 4              # extra compression processes a tail merge may borrow from idle cores
TILE_WORKER_REUSE = 8              # units per worker process when a batch contains tiled files


# ----------------------------------------------------------------------------------------- helpers
def set_thread_env(threads: int | None = None) -> None:
    """Pin BLAS/OMP/NUMBA to ``threads`` (default env FORESTCLOUD_THREADS_PER_FILE, else 1)."""
    t = str(int(threads or os.environ.get("FORESTCLOUD_THREADS_PER_FILE", 1)))
    os.environ.update({k: t for k in THREAD_ENV})


def worker_init() -> None:
    """Runs first thing in each spawned worker (before the job's numpy-heavy imports)."""
    set_thread_env()


def _read_int(path):
    try:
        v = Path(path).read_text().strip()
        return None if v in ("", "max") else int(v)
    except (OSError, ValueError):
        return None


def _cgroup_limits() -> tuple[float | None, int | None]:
    """(cpu limit in cores, memory headroom in bytes) from cgroup v2/v1 when running in a container/Slurm."""
    cpu = mem = None
    try:  # v2
        t = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if t and t[0] != "max":
            cpu = int(t[0]) / int(t[1])
    except (OSError, ValueError, IndexError):
        pass
    q, per = _read_int("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read_int("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if cpu is None and q and per and q > 0:
        cpu = q / per
    lim = _read_int("/sys/fs/cgroup/memory.max")
    cur = _read_int("/sys/fs/cgroup/memory.current")
    if lim is None:
        lim = _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        cur = _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if lim is not None and lim < 2**60:
        mem = max(0, lim - (cur or 0))
    return cpu, mem


def discover_resources() -> dict:
    """Runtime CPU / RAM discovery honouring affinity, cgroup limits and Slurm allocations."""
    import psutil
    src = []
    try:
        cpus = len(os.sched_getaffinity(0))
        src.append("affinity")
    except AttributeError:
        cpus = os.cpu_count() or 1
        src.append("os.cpu_count")
    cg_cpu, cg_mem = _cgroup_limits()
    if cg_cpu:
        cpus = min(cpus, max(1, int(cg_cpu)))
        src.append("cgroup-cpu")
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        v = os.environ.get(var, "")
        if v.isdigit() and int(v) > 0:
            cpus = min(cpus, int(v))
            src.append(var)
            break
    vm = psutil.virtual_memory()
    avail = int(vm.available)
    if cg_mem is not None:
        avail = min(avail, cg_mem)
        src.append("cgroup-mem")
    sl = os.environ.get("SLURM_MEM_PER_NODE", "")
    if sl.isdigit():
        avail = min(avail, int(sl) * 2**20)
        src.append("SLURM_MEM_PER_NODE")
    elif os.environ.get("SLURM_MEM_PER_CPU", "").isdigit() and os.environ.get("SLURM_CPUS_ON_NODE", "").isdigit():
        avail = min(avail, int(os.environ["SLURM_MEM_PER_CPU"]) * int(os.environ["SLURM_CPUS_ON_NODE"]) * 2**20)
        src.append("SLURM_MEM_PER_CPU")
    return {"cpus": max(1, cpus), "mem_available": avail, "mem_total": int(vm.total), "sources": src}


def physical_cores() -> int | None:
    """Physical core count (psutil), None if unknown."""
    try:
        import psutil
        return psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001
        return None


def available_bytes() -> int:
    return discover_resources()["mem_available"]


def cpu_count() -> int:
    return discover_resources()["cpus"]


def in_shard(path, shard) -> bool:
    """Deterministic file partition for multi-machine runs: crc32(basename) mod n == i."""
    if not shard:
        return True
    import zlib
    i, n = shard
    return zlib.crc32(Path(path).name.lower().encode()) % n == i


def plan_workers(sizes, cpus: int, budget_bytes: float, expansion: float = DEFAULT_EXPANSION,
                 base_bytes: float = BASE_BYTES) -> int:
    """Max concurrent jobs: min(cpus, how many of the *largest* files fit in the budget together)."""
    sizes = sorted(sizes, reverse=True)
    if not sizes:
        return 0
    k, used = 0, 0.0
    for s in sizes[:cpus]:
        e = base_bytes + s * expansion
        if k > 0 and used + e > budget_bytes:
            break
        used += e
        k += 1
    return max(1, min(k, cpus, len(sizes)))


class MemModel:
    """Estimates per-file peak RSS = BASE + size*expansion; expansion learned from completed files."""

    def __init__(self, prior: float = DEFAULT_EXPANSION, base: float = BASE_BYTES):
        self.expansion = float(prior)
        self.base = float(base)
        self.learned = False
        self.n_obs = 0

    def est(self, size: int) -> float:
        return self.base + size * self.expansion

    def observe(self, size: int, peak_bytes: float) -> None:
        """Conservative: the expansion is the max (with 10% margin) ratio seen so far."""
        if size <= 0 or peak_bytes <= 0:
            return
        ratio = max(0.5, (peak_bytes - self.base) / size) * 1.10
        self.max_seen = max(self.max_seen, ratio)
        self.expansion = self.max_seen       # replaces the prior as soon as real data exists
        self.learned = True
        self.n_obs += 1

    max_seen = 0.0


def _fmt_t(s: float) -> str:
    s = int(s)
    return f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


# ------------------------------------------------------------------------------- input discovery
def is_complete_laz(path, settle_s: float = 0.0) -> tuple[bool, str]:
    """True if the LAS/LAZ opens and its last point decodes (catches partial downloads).

    A file modified in the last few seconds or whose size changes over ``settle_s`` is treated as growing.
    """
    p = Path(path)
    try:
        st = p.stat()
    except OSError as e:
        return False, f"stat failed: {e}"
    if st.st_size == 0:
        return False, "empty file"
    if time.time() - st.st_mtime < 3.0:
        settle_s = max(settle_s, 0.7)       # recently touched: only accept if its size is stable
    if settle_s > 0:
        time.sleep(settle_s)
        if p.stat().st_size != st.st_size:
            return False, "size changing (still downloading)"
    try:
        import laspy
        with laspy.open(str(p)) as r:
            n = r.header.point_count
            if n > 0:
                r.seek(n - 1)
                got = r.read_points(1)
                if len(got) != 1:
                    return False, "could not read last point"
    except Exception as e:  # noqa: BLE001 - any failure means "not usable"
        return False, f"{type(e).__name__}: {str(e)[:120]}"
    return True, ""


def discover_inputs(paths, check_complete: bool = True, recursive: bool = True):
    """Expand files/dirs/globs into a list of LAS/LAZ paths. Returns (usable, skipped[(path, why)])."""
    import glob
    found: list[Path] = []
    for item in paths:
        item = str(item)
        p = Path(item)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            found += [q for q in it if q.suffix.lower() in (".laz", ".las") and not q.name.lower().endswith(".copc.laz")]
        elif any(ch in item for ch in "*?["):
            found += [Path(q) for q in glob.glob(item, recursive=True)]
        else:
            found.append(p)
    seen, uniq = set(), []
    for q in found:
        k = str(q.resolve()).lower()
        if k not in seen:
            seen.add(k)
            uniq.append(q)
    usable, skipped = [], []
    for q in sorted(uniq):
        if not check_complete:
            usable.append(q)
            continue
        ok, why = is_complete_laz(q)
        (usable if ok else skipped).append(q if ok else (q, why))
    return usable, skipped


def default_out_path(in_path, out_dir) -> Path:
    name = Path(in_path).name
    for suf in (".copc.laz", ".laz", ".las"):
        if name.lower().endswith(suf):
            name = name[: -len(suf)]
            break
    return Path(out_dir) / f"{name}.copc.laz"


# ------------------------------------------------------------------------------------------ worker
def worker_task(file_fn, in_path: str, out_path: str, cfg) -> dict:
    """Executed in the worker process. Never raises."""
    set_thread_env()
    t0 = time.perf_counter()
    try:
        res = file_fn(in_path, out_path, cfg)
        if not isinstance(res, dict):
            res = {"status": "ok", "result": res}
    except MemoryError:
        res = {"status": "error", "error_type": "MemoryError", "error": "MemoryError"}
    except BaseException as e:  # noqa: BLE001
        res = {"status": "error", "error_type": type(e).__name__, "error": str(e)[:500]}
    res.setdefault("seconds", time.perf_counter() - t0)
    res.setdefault("pid", os.getpid())
    if "peak_rss_mb" not in res:
        try:
            import psutil
            mi = psutil.Process().memory_info()
            res["peak_rss_mb"] = round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)
        except Exception:  # noqa: BLE001
            pass
    return res


# --------------------------------------------------------------------------------------- scheduler
def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def unit_call(fn, args) -> dict:
    """Generic worker entry for tile-level units. Never raises; adds timing + peak RSS."""
    set_thread_env()
    from .pipeline import RssSampler
    t0 = time.perf_counter()
    with RssSampler() as rss:
        try:
            res = fn(*args)
        except MemoryError:
            res = {"status": "error", "error_type": "MemoryError", "error": "MemoryError"}
        except BaseException as e:  # noqa: BLE001
            import traceback
            res = {"status": "error", "error_type": type(e).__name__, "error": str(e)[:500],
                   "traceback": traceback.format_exc()[-1200:]}
    res["seconds"] = round(time.perf_counter() - t0, 3)
    res["peak_rss_mb"] = rss.peak_mb_of(os.environ.get("FORESTCLOUD_WORKER_REUSE", "1") == "1")
    return res


class _Unit:
    __slots__ = ("job", "kind", "est", "fn", "args", "attempts", "prio", "key", "t_sub")

    def __init__(self, job, kind, est, fn, args, prio, key=None):
        self.job, self.kind, self.est, self.fn, self.args = job, kind, est, fn, args
        self.prio, self.attempts, self.key = prio, 0, key
        self.t_sub = None


def _phase(kind):
    return {"file": 0, "scan": 0, "tile": 1, "merge": 2}[kind]


def run_jobs(jobs, out_dir, cfg, workers: int | None = None, mem_budget_gb: float | None = None,
             overwrite: bool = False, file_fn=None, progress: bool = True, report_path=None,
             fresh_worker: bool = True, inline: bool = False, initial_expansion: float = DEFAULT_EXPANSION,
             retry_memory: bool = True, stream=None, tiling=None, threads_per_file: int | None = None,
             shard=None, tmp_dir=None) -> dict:
    """Run ``jobs`` = [(in_path, out_path), ...] and return the batch report dict.

    Two-level scheduling: whole small files are one work unit; files that do not fit their share of the memory
    budget (or that are too few/large to keep all cores busy) are cut into tiles (scan -> tile -> merge units).
    """
    import heapq
    from . import tiling as T
    tp = tiling or T.TileParams()
    if tmp_dir:
        tp.tmp_dir = str(tmp_dir)
    default_fn = file_fn is None
    if file_fn is None:
        from .pipeline import process_file as file_fn
    stream = stream or sys.stderr
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    if threads_per_file:
        os.environ["FORESTCLOUD_THREADS_PER_FILE"] = str(int(threads_per_file))

    res_info = discover_resources()
    cpus, avail0 = res_info["cpus"], res_info["mem_available"]
    budget = (mem_budget_gb * 2**30) if mem_budget_gb else avail0 * BUDGET_FRACTION
    cap = max(1, int(workers)) if workers else cpus

    jobs = [(str(i), str(o)) for i, o in jobs if in_shard(i, shard)]
    files: dict[str, dict] = {}
    todo = []
    for in_p, out_p in jobs:
        rec = {"file": in_p, "out": out_p}
        try:
            size = os.path.getsize(in_p)
        except OSError as e:
            rec.update(status="error", error_type="OSError", error=f"input unreadable: {e}")
            files[in_p] = rec
            continue
        rec["size_bytes"] = size
        files[in_p] = rec
        if (not overwrite) and T.output_done(out_p):
            rec.update(status="skipped", reason="output exists (resume)")
            continue
        todo.append((size, in_p, out_p))
    todo.sort(key=lambda t: (-t[0], t[1]))          # largest first

    file_model = MemModel(initial_expansion)
    tile_model = MemModel(T.TILE_BYTES_PER_POINT, base=T.BASE_BYTES)
    scan_est = {"v": BASE_BYTES + 350 * 2**20}
    totals = {"ok": 0, "error": 0,
              "skipped": sum(1 for r in files.values() if r.get("status") == "skipped")}
    totals["error"] += sum(1 for r in files.values() if r.get("status") == "error")
    n_total = len(files)
    state = {"peak_conc": 0, "retries": 0, "pool_restarts": 0, "cap_history": [cap], "units_done": 0,
             "units_total": 0, "tiles_done": 0, "tiles_total": 0}
    st_pts = {"in": 0}
    unit_log: list = []          # (kind, job idx, start s, end s) per pool unit: concurrency timeline for diagnosis
    planned = plan_workers([t[0] for t in todo], cap, budget, file_model.expansion) if todo else 0

    # ---- decide per file: in-core vs tiled
    jobrec: dict[str, dict] = {}
    n_todo = len(todo)
    share = budget / max(1, min(cap, n_todo))
    # tiles are sized for the number of workers that can really run at once: SMT siblings add little throughput
    # (measured 16 threads on 12 cores ~ +10 % over 12), so memory is not split 16 ways to buy tiny tiles
    tile_workers = max(1, min(cap, physical_cores() or cap))
    for idx, (size, in_p, out_p) in enumerate(todo):
        J = {"idx": idx, "in": in_p, "out": out_p, "size": size, "mode": "incore", "plan": None,
             "failed": None, "stage_sec": {}, "peak": 0.0, "busy": 0.0, "t0": None, "n_out": 0,
             "scan_left": 0, "tile_left": 0, "merge_left": 0, "merge": None, "stage_n": {}, "units": 0, "tile_stats": {}}
        mode = tp.mode
        if file_fn is not None and (default_fn or mode == "always") and mode != "never":
            try:
                import laspy
                with laspy.open(in_p) as r:
                    npts = int(r.header.point_count)
                est = file_model.est(size)
                # tiling a lone big file only to occupy idle cores is a Python-engine trick: the Rust in-core run is already
                # multi-threaded (and ~4x faster than 63 fcproto launches), so it tiles only when the file does not fit
                spread = n_todo < cap and npts >= tp.min_tiled_points and getattr(cfg, "engine", "python") != "rust"
                want = mode == "always" or est > share or spread
                if want and npts > 0:
                    J["mode"] = "tiled"
                    J["plan"] = T.make_plan(in_p, out_p, cfg, tp, max(budget / tile_workers, 1.0), tile_model.expansion,
                                            cap, n_todo, total_budget=budget)
            except Exception:  # noqa: BLE001  (unreadable header -> in-core path reports the real error)
                J["mode"] = "incore"
        jobrec[in_p] = J

    seq = [0]
    heap: list = []

    def push(u: _Unit):
        seq[0] += 1
        heapq.heappush(heap, (u.prio, seq[0], u))
        state["units_total"] += 1

    def prio(J, kind, est):
        if kind == "scan" and J["idx"] > 0:
            # scan (spill) the next SCAN_LOOKAHEAD files while the current file's tiles are still being cut/processed, so
            # the tile queue never runs dry at a file boundary (spill is bounded to ~LOOKAHEAD+1 files)
            return (max(J["idx"] - SCAN_LOOKAHEAD, 0), 0.5, -est)
        return (J["idx"], _phase(kind), -est)

    for size, in_p, out_p in todo:
        J = jobrec[in_p]
        if J["mode"] == "incore":
            push(_Unit(J, "file", file_model.est(size), worker_task, (file_fn, in_p, out_p, cfg),
                       prio(J, "file", size)))
            J["units"] = 1
        else:
            try:
                T.init_work_dir(J["plan"])
            except Exception as e:  # noqa: BLE001
                J["failed"] = f"{type(e).__name__}: {e}"
                continue
            nR = len(J["plan"]["ranges"])
            J["scan_left"] = nR
            files[in_p].update(mode="tiled", tile_m=round(J["plan"]["T_m"], 1), buffer_m=round(J["plan"]["B_m"], 2),
                               n_ranges=nR)
            for k in range(nR):
                push(_Unit(J, "scan", scan_est["v"], unit_call, (T.unit_scan, (J["plan"], k, cfg)),
                           prio(J, "scan", nR - k), key=k))

    last_prog = [0.0]

    def prog(running: int, force: bool = False):
        if not progress:
            return
        now = time.perf_counter()
        if not force and now - last_prog[0] < 0.5:
            return
        last_prog[0] = now
        wall = now - t_start
        done = totals["ok"] + totals["error"] + totals["skipped"]
        rate = st_pts["in"] / wall / 1e6 if wall > 0 else 0
        tl = f" tiles {state['tiles_done']}/{state['tiles_total']} |" if state["tiles_total"] else ""
        line = (f"[{done}/{n_total}] ok {totals['ok']} err {totals['error']} skip {totals['skipped']} |{tl} "
                f"running {running}/{cap} | {st_pts['in'] / 1e6:.1f} Mpts | {rate:.2f} Mpts/s | {_fmt_t(wall)}")
        if stream.isatty():
            stream.write("\r" + line.ljust(120))
        else:
            stream.write(line + "\n")
        stream.flush()

    def complete_job(J, res):
        """Record the final result of a job (ok or error)."""
        in_p = J["in"]
        rec = files[in_p]
        rec.update(res)
        rec["size_bytes"] = J["size"]
        st = rec.get("status", "error")
        if st not in ("ok", "error"):
            st = rec["status"] = "error"
        totals[st] += 1
        if st == "ok":
            st_pts["in"] += int(rec.get("n_in") or 0)
            if J["mode"] == "incore" and rec.get("peak_rss_mb"):
                file_model.observe(J["size"], float(rec["peak_rss_mb"]) * 2**20)
        if J["mode"] == "tiled" and J["plan"] and not tp.keep_tmp:
            T.cleanup(J["plan"])

    def fail_job(J, error_type, error, extra=None):
        if J["failed"] is None:
            J["failed"] = f"{error_type}: {error}"
            r = {"status": "error", "error_type": error_type, "error": str(error)[:500], "mode": J["mode"]}
            if extra:
                r.update(extra)
            complete_job(J, r)

    def on_unit_done(u: _Unit, res: dict):
        J = u.job
        if J["failed"] is not None:
            return
        J["busy"] += float(res.get("seconds") or 0)
        J["peak"] = max(J["peak"], float(res.get("peak_rss_mb") or 0))
        if u.kind == "file":
            complete_job(J, res)
            return
        if res.get("status") != "ok":
            fail_job(J, res.get("error_type", "Error"), res.get("error", "unit failed"),
                     {"failed_unit": u.kind, "traceback": res.get("traceback")})
            return
        sec = J["stage_sec"]
        if u.kind == "scan":
            scan_est["v"] = max(scan_est["v"], 1.15 * float(res.get("peak_rss_mb") or 0) * 2**20)
            sec["scan"] = sec.get("scan", 0) + res.get("seconds", 0)
            J["scan_left"] -= 1
            if J["scan_left"] == 0:
                tiles = T.list_tiles(J["plan"])
                if not tiles:
                    fail_job(J, "EmptyInput", "no points found in any tile")
                    return
                J["tile_left"] = len(tiles)
                J["tile_stats"]["n_tiles"] = len(tiles)
                state["tiles_total"] += len(tiles)
                import numpy as np
                for t, fl in sorted(tiles.items()):
                    npts = 0
                    for p in fl:
                        try:
                            npts += int(np.load(p, mmap_mode="r").shape[0])
                        except Exception:  # noqa: BLE001
                            npts += os.path.getsize(p) // 40
                    est = min(tile_model.est(npts), max(budget, BASE_BYTES))
                    push(_Unit(J, "tile", est, unit_call, (T.unit_tile, (J["plan"], t, fl, cfg)),
                               prio(J, "tile", npts), key=(t, npts)))
        elif u.kind == "tile":
            sec["tile"] = sec.get("tile", 0) + res.get("seconds", 0)
            for k, v in (res.get("stages") or {}).items():
                sec[k] = round(sec.get(k, 0) + v.get("sec", 0), 3)
                if v.get("n") is not None:
                    J["stage_n"][k] = J["stage_n"].get(k, 0) + int(v["n"])
            J["n_out"] += int(res.get("n_out") or 0)
            J["tile_stats"]["n_candidates"] = J["tile_stats"].get("n_candidates", 0) + int(res.get("n_candidates") or 0)
            J["tile_stats"]["max_tile_rss_mb"] = max(J["tile_stats"].get("max_tile_rss_mb", 0), res.get("peak_rss_mb", 0))
            tile_model.observe(u.key[1], float(res.get("peak_rss_mb") or 0) * 2**20)
            state["tiles_done"] += 1
            J["tile_left"] -= 1
            if J["tile_left"] == 0:
                try:   # output estimate vs memory budget -> one COPC, or several parts merged as parallel units
                    pieces = T.list_pieces(J["plan"])
                    if not pieces:
                        fail_job(J, "EmptyOutput", "no points left after processing")
                        return
                    parts = T.group_parts(pieces, J["plan"]["part_points"])
                    T.remove_outputs(J["plan"]["out_path"])      # stale single file / parts of an earlier run
                except Exception as e:  # noqa: BLE001
                    fail_job(J, type(e).__name__, str(e))
                    return
                J["merge_left"] = len(parts)
                J["merge"] = {"n_out": 0, "out_bytes": 0, "peak": 0.0, "outs": []}
                sizes = dict(pieces)
                for k, grp in enumerate(parts):
                    npart = sum(sizes[p] for p in grp)
                    m_est = T.MERGE_BASE_BYTES + T.MERGE_BYTES_PER_POINT * npart
                    push(_Unit(J, "merge", m_est, unit_call, (T.unit_merge, (J["plan"], cfg, k, parts)),
                               prio(J, "merge", npart), key=k))
        elif u.kind == "merge":
            sec["merge"] = sec.get("merge", 0) + res.get("seconds", 0)
            M = J["merge"]
            M["n_out"] += int(res.get("n_out") or 0)
            M["out_bytes"] += int(res.get("out_bytes") or 0)
            M["peak"] = max(M["peak"], float(res.get("peak_rss_mb") or 0))
            M["outs"].append(res.get("out"))
            for key in ("n_candidates", "stems_error"):
                if res.get(key) is not None:
                    M[key] = res[key]
            J["merge_left"] -= 1
            if J["merge_left"] == 0:
                outs = sorted(o for o in M["outs"] if o)
                out = {"status": "ok", "mode": "tiled", "n_in": J["plan"]["n"], "n_out": M["n_out"],
                       "out_bytes": M["out_bytes"], "seconds": round(J["busy"], 2),
                       "peak_rss_mb": J["peak"], "stage_seconds": sec, "stage_counts": J["stage_n"],
                       "n_tiles": J["tile_stats"].get("n_tiles"), "max_tile_rss_mb": J["tile_stats"].get("max_tile_rss_mb"),
                       "merge_peak_rss_mb": M["peak"], "n_candidates": M.get("n_candidates"),
                       "n_parts": len(outs), "out_parts": [os.path.basename(o) for o in outs] if len(outs) > 1 else None,
                       "part_points": J["plan"]["part_points"],
                       "tile_m": round(J["plan"]["T_m"], 1), "buffer_m": round(J["plan"]["B_m"], 2)}
                if M.get("stems_error"):
                    out["stems_error"] = M["stems_error"]
                complete_job(J, out)

    for J in jobrec.values():
        if J["failed"] is not None and files[J["in"]].get("status") != "error":
            fail_job(J, "PlanError", J["failed"])

    def pop_runnable(committed, n_inflight):
        """Next unit that fits (skips units of failed jobs); None if nothing may start now."""
        while heap:
            _, _, u = heap[0]
            if u.job["failed"] is not None:
                heapq.heappop(heap)
                continue
            if n_inflight > 0:
                if n_inflight >= cap or committed + u.est > budget:
                    return None
                if available_bytes() < min(MIN_FREE_BYTES, 0.15 * budget):
                    return None
            heapq.heappop(heap)
            return u
        return None

    def run_unit_inline(u):
        return u.fn(*u.args)

    if heap and inline:
        while heap:
            u = pop_runnable(0, 0)
            if u is None:
                break
            on_unit_done(u, run_unit_inline(u))
            state["peak_conc"] = 1
            prog(0, True)
    elif heap:
        set_thread_env()
        ctx = mp.get_context("spawn")

        any_tiled = any(J["mode"] == "tiled" for J in jobrec.values())
        reuse = TILE_WORKER_REUSE if (any_tiled and fresh_worker) else 1
        os.environ["FORESTCLOUD_WORKER_REUSE"] = str(reuse)      # read by unit_call (peak-RSS accounting)

        def make_pool():
            kw = {"max_tasks_per_child": reuse} if fresh_worker else {}
            return ProcessPoolExecutor(max_workers=cap, mp_context=ctx, initializer=worker_init, **kw)

        pool = make_pool()
        inflight: dict = {}
        try:
            while heap or inflight:
                while True:
                    committed = sum(u.est for u in inflight.values())
                    u = pop_runnable(committed, len(inflight))
                    if u is None:
                        break
                    if u.job["t0"] is None:
                        u.job["t0"] = time.perf_counter()
                    u.t_sub = time.perf_counter()
                    if u.kind == "merge" and len(u.args[1]) == 4 and not heap:
                        # nothing else is waiting: lend the idle cores to this merge's LAZ compression
                        free = cap - len(inflight) - 1
                        if free >= 2:
                            u.args = (u.args[0], u.args[1] + (min(free, MERGE_HELPERS_MAX),))
                    inflight[pool.submit(u.fn, *u.args)] = u
                    state["peak_conc"] = max(state["peak_conc"], len(inflight))
                prog(len(inflight))
                if not inflight:
                    if heap:   # everything left belongs to failed jobs
                        heap.clear()
                    break
                done, _ = wait(list(inflight), timeout=0.5, return_when=FIRST_COMPLETED)
                broken = False
                for fut in done:
                    u = inflight.pop(fut)
                    try:
                        res = fut.result()
                    except BrokenProcessPool:
                        broken = True
                        res = {"status": "error", "error_type": "BrokenProcessPool",
                               "error": "worker process died (likely killed by the OS: out of memory)"}
                    except BaseException as e:  # noqa: BLE001
                        res = {"status": "error", "error_type": type(e).__name__, "error": str(e)[:500]}
                    oom = res.get("status") == "error" and res.get("error_type") in ("MemoryError", "BrokenProcessPool")
                    if oom and retry_memory and u.attempts < 1 and u.job["failed"] is None:
                        u.attempts += 1
                        state["retries"] += 1
                        cap = max(1, cap // 2)
                        state["cap_history"].append(cap)
                        model = tile_model if u.kind in ("tile", "scan", "merge") else file_model
                        model.expansion *= 1.5
                        model.max_seen = model.expansion
                        u.est *= 1.5
                        files[u.job["in"]]["retried"] = True
                        heapq.heappush(heap, ((-1,) + tuple(u.prio[1:]), seq[0] + 1, u))
                        seq[0] += 1
                        continue
                    if u.t_sub is not None:
                        unit_log.append((u.kind, u.job["idx"], round(u.t_sub - t_start, 1), round(time.perf_counter() - t_start, 1)))
                    on_unit_done(u, res)
                    state["units_done"] += 1
                if broken:
                    for fut, u in list(inflight.items()):
                        inflight.pop(fut)
                        if u.attempts < 1 and retry_memory and u.job["failed"] is None:
                            u.attempts += 1
                            state["retries"] += 1
                            heapq.heappush(heap, ((-1,) + tuple(u.prio[1:]), seq[0] + 1, u))
                            seq[0] += 1
                        else:
                            on_unit_done(u, {"status": "error", "error_type": "BrokenProcessPool",
                                             "error": "worker pool died twice"})
                    pool.shutdown(wait=False, cancel_futures=True)
                    state["pool_restarts"] += 1
                    cap = max(1, cap // 2)
                    state["cap_history"].append(cap)
                    pool = make_pool()
                prog(len(inflight))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    prog(0, True)
    if progress and stream.isatty():
        stream.write("\n")
    for J in jobrec.values():          # anything still unresolved (should not happen) is an error
        if files[J["in"]].get("status") not in ("ok", "error", "skipped"):
            fail_job(J, "Incomplete", "job did not finish")

    wall = time.perf_counter() - t_start
    ok_recs = [r for r in files.values() if r.get("status") == "ok"]
    p_in = sum(int(r.get("n_in") or 0) for r in ok_recs)
    p_out = sum(int(r.get("n_out") or 0) for r in ok_recs)
    busy = sum(float(r.get("seconds") or 0) for r in ok_recs)
    report = {
        "started": started_at,
        "wall_seconds": round(wall, 3),
        "resources": {**{k: v for k, v in res_info.items()}, "threads_per_file": int(os.environ.get("FORESTCLOUD_THREADS_PER_FILE", 1))},
        "shard": list(shard) if shard else None,
        "workers_requested": workers,
        "workers_planned": planned,
        "workers_peak_concurrent": state["peak_conc"],
        "cpus": cpus,
        "mem_budget_gb": round(budget / 2**30, 2),
        "available_gb_at_start": round(avail0 / 2**30, 2),
        "tiling": {"mode": tp.mode, "buffer_m": tp.buffer_m, "tiled_files": sum(1 for J in jobrec.values() if J["mode"] == "tiled"),
                   "tiles": state["tiles_total"]},
        "expansion_factor": {"initial": initial_expansion, "file_final": round(file_model.expansion, 2),
                             "tile_bytes_per_point_final": round(tile_model.expansion, 1),
                             "learned": file_model.learned or tile_model.learned},
        "retries": state["retries"],
        "unit_log": unit_log,
        "pool_restarts": state["pool_restarts"],
        "cap_history": state["cap_history"],
        "totals": {
            "files": n_total, **totals,
            "points_in": p_in, "points_out": p_out,
            "points_per_sec": round(p_in / wall, 1) if wall > 0 else 0.0,
            "cpu_busy_seconds": round(busy, 2),
            "utilisation": round(busy / (wall * max(1, state["peak_conc"])), 3) if wall > 0 else 0.0,
            "max_peak_rss_mb": max([float(r.get("peak_rss_mb") or 0) for r in ok_recs] or [0.0]),
        },
        "config": cfg.to_dict() if hasattr(cfg, "to_dict") else str(cfg),
        "files": [files[k] for k in files],
    }
    rp = Path(report_path) if report_path else out_dir / (
        f"report.shard{shard[0]}of{shard[1]}.json" if shard else "report.json")
    _atomic_json(rp, report)
    report["report_path"] = str(rp)
    return report


def run_batch(inputs, out_dir, cfg, workers: int | None = None, mem_budget_gb: float | None = None,
              overwrite: bool = False, **kw) -> dict:
    """Process ``inputs`` (files) into ``out_dir`` as ``<stem>.copc.laz``; see :func:`run_jobs`."""
    jobs = [(str(p), str(default_out_path(p, out_dir))) for p in inputs]
    return run_jobs(jobs, out_dir, cfg, workers=workers, mem_budget_gb=mem_budget_gb,
                    overwrite=overwrite, **kw)
