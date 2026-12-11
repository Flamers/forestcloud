"""Single-file pipeline: LAZ -> cleaned, height-normalised, thinned COPC (+ stem candidates).

``process_file`` never raises: it returns a JSON-able dict with per-stage wall time and counts,
point counts in/out and peak RSS. Stage modules are imported lazily (inside ``_stage_funcs``) so this
module imports cleanly in any process and tests can swap the stage functions.
"""
from __future__ import annotations

import os
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace


def _stage_funcs() -> SimpleNamespace:
    """Resolve the stage implementations (fixed signatures from docs/SPEC.md)."""
    import importlib
    override = os.environ.get("FORESTCLOUD_STAGE_MODULE")   # test hook: module exposing funcs() -> namespace
    if override:
        return importlib.import_module(override).funcs()
    try:
        from .lasio import read_laz, write_copc
    except ImportError:
        from .cloud import read_laz, write_copc  # type: ignore[attr-defined]
    from .noise import drop_noise_classes, find_missed_noise
    from .ground import build_ground_surface, find_missed_ground, compute_hag, clip_hag
    from .thin import thin_cloud

    def detect_stems(pc, cfg, core_bounds=None):   # lazy: stems (and its numba kernels) load only when used
        from .stems import detect_stems as _d
        return _d(pc, cfg, core_bounds=core_bounds)

    def write_candidates(cands, prefix, wkt):
        from .stems import write_candidates as _w
        return _w(cands, prefix, wkt)
    return SimpleNamespace(
        read_laz=read_laz, write_copc=write_copc,
        drop_noise_classes=drop_noise_classes, find_missed_noise=find_missed_noise,
        build_ground_surface=build_ground_surface, find_missed_ground=find_missed_ground,
        compute_hag=compute_hag, clip_hag=clip_hag, thin_cloud=thin_cloud,
        detect_stems=detect_stems, write_candidates=write_candidates)


def _jsonable(o):
    """Make stage stats JSON-safe (numpy scalars/arrays -> python)."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if np is not None:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist() if o.size <= 64 else f"<array {o.shape} {o.dtype}>"
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


class RssSampler:
    """Background thread that records the peak RSS of this process (MB)."""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._t = None
        self._proc = None

    def _sample(self):
        try:
            self.peak = max(self.peak, self._proc.memory_info().rss)
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        try:
            import psutil
            self._proc = psutil.Process()
        except ImportError:
            return self
        self._sample()

        def loop():
            while not self._stop.wait(self.interval):
                self._sample()

        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        if self._t:
            self._stop.set()
            self._t.join(timeout=1)
        if self._proc is not None:
            self._sample()
        return False

    @property
    def peak_mb(self) -> float:
        return self.peak_mb_of(True)

    def peak_mb_of(self, os_peak: bool = True) -> float:
        """Peak RSS in MB. ``os_peak=False`` ignores the OS lifetime peak (needed when a worker runs several units)."""
        peak = self.peak
        if not os_peak:
            return round(peak / 2**20, 1)
        try:  # Windows keeps an exact OS-level peak working set
            mi = self._proc.memory_info()
            peak = max(peak, getattr(mi, "peak_wset", 0))
        except Exception:  # noqa: BLE001
            pass
        return round(peak / 2**20, 1)


def stem_prefix(out_path) -> str:
    """``X.copc.laz`` -> ``X`` (stem outputs are ``X.stems.csv`` etc.)."""
    p = str(out_path)
    return p[:-len(".copc.laz")] if p.lower().endswith(".copc.laz") else os.path.splitext(p)[0]


def _crs_wkt(pc):
    try:
        crs = pc.header.parse_crs()
        return crs.to_wkt() if crs is not None else None
    except Exception:  # noqa: BLE001
        return None


def make_stage_tools(stages: dict):
    """(stage, note) helpers recording per-stage wall time / counts into ``stages`` (accumulating)."""
    def stage(name, fn, *a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        st = stages.setdefault(name, {"sec": 0.0})
        st["sec"] = round(st["sec"] + time.perf_counter() - t, 3)
        return r

    def note(name, pc, stats=None, core_bounds=None):
        """Accumulate counts; with ``core_bounds`` (tiled mode) ``n`` counts core points only (no buffer)."""
        st = stages[name]
        if core_bounds is None:
            n = len(pc)
        else:
            from .ground import n_core
            n = n_core(pc, core_bounds)
        st["n"] = st.get("n", 0) + n
        if stats and isinstance(stats, dict):
            for k, v in _jsonable(stats).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(st.get(k, 0), (int, float)):
                    st[k] = st.get(k, 0) + v
                else:
                    st[k] = v
    return stage, note


def run_clean(pc, cfg, f, stage, note, core_bounds=None):
    """Stages 2-6: drop noise, missed noise, ground model + missed ground, HAG, clip.

    ``core_bounds`` (native units; tiled mode): stage statistics count the core only, buffer points still inform
    the models."""
    kw = {} if core_bounds is None else {"core_bounds": core_bounds}
    pc, s = stage("drop_noise", f.drop_noise_classes, pc, cfg, **kw)
    note("drop_noise", pc, s, core_bounds)
    if cfg.detect_missed_noise:
        pc, s = stage("missed_noise", f.find_missed_noise, pc, cfg, **kw)
        note("missed_noise", pc, s, core_bounds)
    surface = stage("ground_surface", f.build_ground_surface, pc, cfg, **kw)
    if cfg.detect_missed_ground:
        pc, surface, s = stage("missed_ground", f.find_missed_ground, pc, surface, cfg, **kw)
        note("missed_ground", pc, s, core_bounds)
    pc = stage("hag", f.compute_hag, pc, surface, **kw)
    note("hag", pc, None, core_bounds)
    del surface
    pc, s = stage("clip_hag", f.clip_hag, pc, cfg, **kw)
    note("clip_hag", pc, s, core_bounds)
    return pc


def process_file(in_path, out_path, cfg) -> dict:
    """Run every stage on one file in memory. Output written atomically (COPC last = completion marker)."""
    t_all = time.perf_counter()
    res: dict = {"status": "ok", "mode": "incore", "file": str(in_path), "out": str(out_path), "stages": {}}
    out_path = Path(out_path)
    if getattr(cfg, "engine", "python") == "rust":
        from .rust_engine import process_file_rust
        return process_file_rust(in_path, out_path, cfg)
    with RssSampler() as rss:
        try:
            f = _stage_funcs()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            stages = res["stages"]
            stage, note = make_stage_tools(stages)

            pc = stage("read", f.read_laz, in_path, cfg)
            res["n_in"] = len(pc)
            note("read", pc)
            try:
                res["pdrf_in"] = int(pc.header.point_format.id)
            except Exception:  # noqa: BLE001
                pass
            pc = run_clean(pc, cfg, f, stage, note)
            res["n_after_clean"] = len(pc)

            if cfg.stems_enable:
                try:  # stems run on the full-density cleaned cloud, before thinning; failure is non-fatal
                    def _stems():
                        cands = f.detect_stems(pc, cfg)
                        f.write_candidates(cands, stem_prefix(out_path), _crs_wkt(pc))
                        return cands
                    cands = stage("stems", _stems)
                    stages["stems"]["n_candidates"] = len(cands)
                except Exception as e:  # noqa: BLE001
                    stages["stems"] = {"sec": stages.get("stems", {}).get("sec", 0.0), "error": f"{type(e).__name__}: {e}"}
                    res["stems_error"] = f"{type(e).__name__}: {e}"

            pc, s = stage("thin", f.thin_cloud, pc, cfg)
            note("thin", pc, s)
            res["n_out"] = len(pc)

            stage("write_copc", f.write_copc, pc, str(out_path), cfg)
            from .tiling import remove_stale_parts
            remove_stale_parts(out_path)          # parts of an earlier (larger) run would shadow this output
            try:
                res["out_bytes"] = out_path.stat().st_size
            except OSError:
                pass
        except MemoryError:
            res.update(status="error", error_type="MemoryError", error="MemoryError")
        except BaseException as e:  # noqa: BLE001 - failure isolation: one bad file must not kill the batch
            res.update(status="error", error_type=type(e).__name__, error=str(e)[:500],
                       traceback=traceback.format_exc()[-1500:])
    res["seconds"] = round(time.perf_counter() - t_all, 3)
    res["peak_rss_mb"] = rss.peak_mb
    res["pid"] = os.getpid()
    return _jsonable(res)


def __getattr__(name):  # re-export so `from forestcloud.pipeline import run_batch` works
    if name in ("run_batch", "run_jobs"):
        from . import parallel
        return getattr(parallel, name)
    raise AttributeError(name)
