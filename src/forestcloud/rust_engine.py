"""Optional Rust compute engine (``--engine rust``).

The ``fcproto`` binary runs read -> noise -> ground/HAG -> clip -> stems -> thinning on the whole file and writes a
small result file (surviving source rows, final classification, HAG).  This module applies that result to the
original point records (so every LAS dimension is preserved) and writes the COPC with the same writer as the Python
engine.  The Rust engine is in-core only; files that do not fit in memory should use the Python engine.
"""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

_MAGIC = b"FCP2"


def find_binary() -> str:
    """$FORESTCLOUD_RUST_BIN, else fcproto on PATH, else rust-proto/target/release/fcproto[.exe] in the source tree."""
    env = os.environ.get("FORESTCLOUD_RUST_BIN")
    if env:
        return env
    w = shutil.which("fcproto")
    if w:
        return w
    root = Path(__file__).resolve().parents[2] / "rust-proto" / "target" / "release"
    for name in ("fcproto.exe", "fcproto"):
        if (root / name).is_file():
            return str(root / name)
    raise FileNotFoundError("fcproto binary not found: build it (cd rust-proto && cargo build --release), put it on PATH "
                            "or set FORESTCLOUD_RUST_BIN; or use --engine python")


def _set_args(cfg) -> list[str]:
    """Config fields the Rust engine understands, as repeated --set key=value."""
    skip = {"engine", "copc_point_format", "write_hag_extradim"}
    out: list[str] = []
    for k, v in cfg.to_dict().items():
        if k in skip:
            continue
        if isinstance(v, (tuple, list)):
            v = ",".join(str(x) for x in v)
        elif v is None:
            v = "none"
        elif isinstance(v, bool):
            v = "true" if v else "false"
        out += ["--set", f"{k}={v}"]
    return out


def read_result(path):
    with open(path, "rb") as fh:
        if fh.read(4) != _MAGIC:
            raise ValueError("bad fcproto result file")
        n = int(np.frombuffer(fh.read(8), "<u8")[0])
        src = np.frombuffer(fh.read(4 * n), "<u4")
        cls = np.frombuffer(fh.read(n), "u1")
        hag = np.frombuffer(fh.read(4 * n), "<f4")
    return src, cls, hag


def process_file_rust(in_path, out_path, cfg) -> dict:
    from .pipeline import RssSampler, _jsonable, stem_prefix
    from .lasio import read_laz, write_copc
    t_all = time.perf_counter()
    out_path = Path(out_path)
    res: dict = {"status": "ok", "mode": "incore", "engine": "rust", "file": str(in_path), "out": str(out_path), "stages": {}}
    with RssSampler() as rss:
        tmp = None
        try:
            exe = find_binary()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = tempfile.mkdtemp(prefix="fcrust_", dir=str(out_path.parent))
            pre = os.path.join(tmp, "r")
            t = time.perf_counter()
            cmd = [exe, "run", str(in_path), "-o", pre, "--dump", "--quiet", "--read-threads", "1"] + _set_args(cfg)
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"fcproto failed ({p.returncode}): {(p.stderr or p.stdout).strip()[-400:]}")
            rep = json.loads(Path(pre + ".report.json").read_text(encoding="utf-8"))
            res["stages"] = rep["stages"]
            res["n_in"] = rep["n_in"]
            res["rust_peak_rss_mb"] = rep.get("peak_rss_mb")
            res["stages"]["rust_total"] = {"sec": round(time.perf_counter() - t, 3)}

            src, cls, hag = read_result(pre + ".fcout")
            t = time.perf_counter()
            pc = read_laz(in_path, cfg)
            pc.rec = pc.rec[src]                       # all original dimensions of the surviving points
            pc.rec["classification"] = cls
            pc.hag = hag.astype(np.float32)
            res["stages"]["apply_result"] = {"sec": round(time.perf_counter() - t, 3), "n": len(pc)}
            res["n_out"] = len(pc)
            res["n_after_clean"] = rep["stages"].get("thin", {}).get("n_in", len(pc))
            t = time.perf_counter()
            write_copc(pc, str(out_path), cfg)
            res["stages"]["write_copc"] = {"sec": round(time.perf_counter() - t, 3)}
            sp = stem_prefix(out_path)
            for suffix in (".stems.csv", ".stems.geojson", ".stems.review.csv"):
                if os.path.exists(pre + suffix):
                    os.replace(pre + suffix, sp + suffix)
            from .tiling import remove_stale_parts
            remove_stale_parts(out_path)
            res["out_bytes"] = out_path.stat().st_size
        except MemoryError:
            res.update(status="error", error_type="MemoryError", error="MemoryError")
        except BaseException as e:  # noqa: BLE001 - failure isolation
            res.update(status="error", error_type=type(e).__name__, error=str(e)[:500], traceback=traceback.format_exc()[-1500:])
        finally:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
    res["seconds"] = round(time.perf_counter() - t_all, 3)
    res["peak_rss_mb"] = rss.peak_mb
    res["pid"] = os.getpid()
    return _jsonable(res)
