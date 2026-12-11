"""Optional Rust compute engine (``--engine rust``).

The ``fcproto`` binary runs read -> noise -> ground/HAG -> clip -> stems -> thinning on the whole file and then, by
default, writes the COPC itself (``--copc``; Rust octree + parallel LAZ compression, every LAS dimension preserved).
With ``copc_writer="python"`` (or ``"auto"`` for a source the Rust writer does not handle, e.g. PDRF 4/5/9/10) it writes
a small result file instead (surviving source rows, final classification, HAG) that this module applies to the original
point records before writing the COPC with the Python writer.  The Rust engine is in-core only; files that do not fit
in memory should use the Python engine.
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
    skip = {"engine", "copc_writer", "copc_point_format", "write_hag_extradim"}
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


def _wkt_file(in_path, tmp) -> str | None:
    """CRS as WKT for the Rust writer when the source carries none (e.g. GeoTIFF keys only); None if not needed/derivable."""
    import laspy
    from .lasio import _wkt_of
    with laspy.open(str(in_path)) as r:
        hdr = r.header
    for v in hdr.vlrs:
        if (v.user_id, v.record_id) in (("LASF_Projection", 2112), ("LASF_Spec", 7)):
            return None
    wkt = _wkt_of(hdr)
    if not wkt:
        return None
    p = os.path.join(tmp, "crs.wkt")
    Path(p).write_text(wkt, encoding="utf-8")
    return p


def process_file_rust(in_path, out_path, cfg) -> dict:
    from .pipeline import RssSampler, _jsonable, stem_prefix
    from .lasio import read_laz, write_copc
    t_all = time.perf_counter()
    out_path = Path(out_path)
    res: dict = {"status": "ok", "mode": "incore", "engine": "rust", "file": str(in_path), "out": str(out_path), "stages": {}}
    writer = getattr(cfg, "copc_writer", "auto")
    if writer not in ("auto", "rust", "python"):
        raise ValueError(f"copc_writer must be auto/rust/python, got {writer!r}")
    with RssSampler() as rss:
        tmp = None
        try:
            exe = find_binary()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = tempfile.mkdtemp(prefix="fcrust_", dir=str(out_path.parent))
            pre = os.path.join(tmp, "r")
            tmp_out = os.path.join(tmp, "out.copc.laz")
            rust_writer = writer in ("auto", "rust")
            t = time.perf_counter()
            while True:
                cmd = [exe, "run", str(in_path), "-o", pre, "--quiet"]
                if rust_writer:
                    cmd += ["--copc", tmp_out, "--copc-format", str(int(cfg.copc_point_format)),
                            "--read-threads", str(min(os.cpu_count() or 1, 8))]
                    if not cfg.write_hag_extradim:
                        cmd.append("--no-hag")
                    wk = _wkt_file(in_path, tmp)
                    if wk:
                        cmd += ["--wkt-file", wk]
                else:
                    cmd += ["--dump", "--read-threads", "1"]
                p = subprocess.run(cmd + _set_args(cfg), capture_output=True, text=True)
                if p.returncode == 3 and rust_writer and writer == "auto":
                    rust_writer = False            # input the Rust writer does not handle -> Python writer
                    res["copc_writer_fallback"] = (p.stderr or "").strip()[-200:]
                    continue
                break
            if p.returncode != 0:
                raise RuntimeError(f"fcproto failed ({p.returncode}): {(p.stderr or p.stdout).strip()[-400:]}")
            rep = json.loads(Path(pre + ".report.json").read_text(encoding="utf-8"))
            res["stages"] = rep["stages"]
            res["n_in"] = rep["n_in"]
            res["rust_peak_rss_mb"] = rep.get("peak_rss_mb")
            res["stages"]["rust_total"] = {"sec": round(time.perf_counter() - t, 3)}
            res["copc_writer"] = "rust" if rust_writer else "python"
            res["n_after_clean"] = rep["stages"].get("thin", {}).get("n_in", rep["n_out"])

            if rust_writer:
                res["n_out"] = rep["n_out"]
                res["stages"]["write_copc"] = {"sec": rep["stages"]["copc"]["sec"], "n": rep["n_out"]}
                os.replace(tmp_out, out_path)
            else:
                src, cls, hag = read_result(pre + ".fcout")
                t = time.perf_counter()
                pc = read_laz(in_path, cfg)
                pc.rec = pc.rec[src]                       # all original dimensions of the surviving points
                pc.rec["classification"] = cls
                pc.hag = hag.astype(np.float32)
                res["stages"]["apply_result"] = {"sec": round(time.perf_counter() - t, 3), "n": len(pc)}
                res["n_out"] = len(pc)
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


def _write_min_las(rec, hdr, path):
    """Uncompressed LAS 1.4 (PDRF 6) holding only X/Y/Z/classification of ``rec`` plus the source CRS VLRs; the
    row order is preserved so the Rust result's source-row indices address ``rec`` directly."""
    import laspy
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales, h.offsets = hdr.scales, hdr.offsets
    for v in hdr.vlrs:
        try:
            h.vlrs.append(v)
        except Exception:  # noqa: BLE001
            pass
    las = laspy.LasData(h)
    n = len(rec)
    arr = np.zeros(n, dtype=las.points.array.dtype)
    for k in ("X", "Y", "Z", "classification"):
        arr[k] = rec[k]
    las.points = laspy.PackedPointRecord(arr, h.point_format)
    las.write(str(path))


def run_region(rec, hdr, cfg, core, work_dir, stages=None):
    """Clean one in-memory region with fcproto. ``core`` = (x0, y0, x1, y1) native units: only core points are output
    and only core stems are reported (buffer points inform the models). Returns (rec_out, hag_out, candidates)."""
    from .stems import StemCandidate, _REVIEW_DTYPE
    exe = find_binary()
    tmp = tempfile.mkdtemp(prefix="fcreg_", dir=str(work_dir))
    try:
        inp, pre = os.path.join(tmp, "in.las"), os.path.join(tmp, "r")
        _write_min_las(rec, hdr, inp)
        cmd = [exe, "run", inp, "-o", pre, "--dump", "--quiet", "--stems-bin", "--core", ",".join(repr(float(v)) for v in core)] + _set_args(cfg)
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"fcproto failed ({p.returncode}): {(p.stderr or p.stdout).strip()[-400:]}")
        rep = json.loads(Path(pre + ".report.json").read_text(encoding="utf-8"))
        if stages is not None:
            for name, st in rep["stages"].items():
                d = stages.setdefault(name, {"sec": 0.0})
                d["sec"] = round(d["sec"] + st.get("sec", 0.0), 3)
                for k, v in st.items():
                    if k != "sec" and isinstance(v, (int, float)) and k.startswith("n"):
                        d[k] = d.get(k, 0) + v
        src, cls, hag = read_result(pre + ".fcout")
        out = rec[src]
        out["classification"] = cls
        cands: list = []
        if cfg.stems_enable and os.path.exists(pre + ".stems.jsonl"):
            meta = [json.loads(l) for l in Path(pre + ".stems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            raw = np.fromfile(pre + ".stems.rev", dtype="u1") if meta else np.zeros(0, "u1")
            sx, sy, sz = (float(v) for v in hdr.scales)
            ox, oy, oz = (float(v) for v in hdr.offsets)
            pos = 0
            for m in meta:
                nr = m.pop("n_review")
                m.pop("id", None)
                a = np.frombuffer(raw[pos:pos + 4 * nr].tobytes(), "<u4"); pos += 4 * nr
                c_ = raw[pos:pos + nr]; pos += nr
                h_ = np.frombuffer(raw[pos:pos + 4 * nr].tobytes(), "<f4"); pos += 4 * nr
                rv = np.empty(nr, _REVIEW_DTYPE)
                rv["x"] = rec["X"][a].astype(np.float64) * sx + ox
                rv["y"] = rec["Y"][a].astype(np.float64) * sy + oy
                rv["z"] = rec["Z"][a].astype(np.float64) * sz + oz
                rv["hag"], rv["cls"] = h_, c_
                rv["intensity"] = rec["intensity"][a] if "intensity" in rec.dtype.names else 0
                cands.append(StemCandidate(id=0, review=rv if nr else None, **m))
        return out, hag.astype(np.float32), cands
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
