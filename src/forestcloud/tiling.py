"""Memory-bounded, out-of-core processing of one (possibly huge) LAZ file as spatial tiles.

Flow (each step is an independent work unit that the scheduler in parallel.py runs on any worker):

1. ``make_plan``      (parent, header only) pick tile edge T so a tile + buffer fits the per-worker budget.
2. ``scan_range``     (parallel over point ranges) stream a slice of the file, route every point to the tile it
                      belongs to AND to the neighbour tiles whose buffer (``buffer_m``) it falls in; spill as .npy.
3. ``process_tile``   (parallel over tiles) load core+buffer points, run the normal stage chain on them
                      (noise, ground, HAG, clip, stems), then DROP the buffer points, thin, save a piece.
                      A tile whose estimate still exceeds the budget (dense hotspot) is split recursively.
4. ``merge``          stream pieces into lasio.CopcWriter (records spill to disk) and write the stem outputs.
                      The COPC writer keeps ~MERGE_BYTES_PER_POINT of RAM per output point (Morton codes + sort
                      order), so when the output estimate exceeds the memory budget the output is split into several
                      spatially compact parts ``<name>.partNNofMM.copc.laz`` (one merge unit each, run in parallel).
                      Done marker: ``<name>.copc.laz`` exists, or all MM parts of ``<name>.part*ofMM.copc.laz`` do.

All user-facing lengths are METRES; they are converted once per file to CRS units (US survey feet ...) in make_plan.

Core/buffer membership is decided with one function of the integer-quantised coordinate, ``floor((x-x0)/T)``,
so every point is core in exactly one tile.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

BASE_BYTES = 256 * 2**20           # interpreter + numpy/scipy/numba/laspy per worker (measured ~200 MB)
TILE_BYTES_PER_POINT = 170.0       # prior peak RSS per *selected* (core+buffer) point of a tile; re-learned at run time
MIN_TILE_POINTS = 400_000
TILES_PER_CPU = 3.0                # aim for >= this many tiles per CPU (tail balance) ...
MAX_TILE_CORE_POINTS = 1_000_000  # cap on core points per tile: bounds the longest unit (stragglers dominate the tail)
MIN_TILE_BUFFERS = 8.0             # ... but never cut tiles below this many buffer widths (halo overhead <= ~1.56x)
SCAN_BATCH = 500_000
SPILL_FLUSH_BYTES = 64 * 2**20
MERGE_BYTES_PER_POINT = 75.0       # measured peak RSS of one COPC part per output point (see docs/RUNNING.md)
MERGE_BASE_BYTES = 450 * 2**20     # interpreter + copclib + 256 MB spill window
MERGE_BUDGET_FRACTION = 0.5        # one part may use at most this share of the whole RAM budget
MIN_PART_POINTS = 5_000_000


@dataclass
class TileParams:
    """Orchestration knobs for tiled mode (kept out of the frozen pipeline Config)."""
    mode: str = "auto"                 # auto | always | never
    buffer_m: float = 20.0             # METRES (converted to CRS units per file in make_plan)
    tile_m: float | None = None        # force tile edge (METRES); None = derive from budget
    tmp_dir: str | None = None
    min_tiled_points: int = 8_000_000  # auto: only tile a file this big when there are idle cores to use
    part_points: int | None = None     # max output points per COPC part; None = derive from the memory budget
    keep_tmp: bool = False


# ---------------------------------------------------------------------------------------------- output naming
def derive_part_points(budget_bytes: float) -> int:
    """Max output points one COPC merge unit may hold so that it stays within MERGE_BUDGET_FRACTION of the budget."""
    return int(max(MIN_PART_POINTS, (budget_bytes * MERGE_BUDGET_FRACTION - MERGE_BASE_BYTES) / MERGE_BYTES_PER_POINT))


def _out_stem(out_path) -> str:
    p = str(out_path)
    return p[:-len(".copc.laz")] if p.lower().endswith(".copc.laz") else os.path.splitext(p)[0]


def part_path(out_path, k: int, n_parts: int) -> str:
    """``X.copc.laz`` for a single part, else ``X.part<k+1>of<n>.copc.laz`` (zero-padded to >= 2 digits)."""
    if n_parts <= 1:
        return str(out_path)
    w = max(2, len(str(n_parts)))
    return f"{_out_stem(out_path)}.part{k + 1:0{w}d}of{n_parts:0{w}d}.copc.laz"


def output_files(out_path) -> list:
    """Existing output COPC file(s) of a job: the single file, or the complete set of parts ([] if incomplete)."""
    import re
    p = Path(out_path)
    if p.exists() and p.stat().st_size > 0:
        return [str(p)]
    stem = _out_stem(out_path)
    rx = re.compile(re.escape(os.path.basename(stem)) + r"\.part(\d+)of(\d+)\.copc\.laz$", re.I)
    found: dict = {}
    for q in glob.glob(glob.escape(stem) + ".part*of*.copc.laz"):
        m = rx.match(os.path.basename(q))
        if m and os.path.getsize(q) > 0:
            found.setdefault(int(m.group(2)), {})[int(m.group(1))] = q
    for n, d in found.items():
        if len(d) == n and set(d) == set(range(1, n + 1)):
            return [d[i] for i in sorted(d)]
    return []


def output_done(out_path) -> bool:
    return bool(output_files(out_path))


def remove_outputs(out_path) -> None:
    """Delete the single file and every part of a job (stale outputs of an earlier run)."""
    stem = _out_stem(out_path)
    for q in [str(out_path)] + glob.glob(glob.escape(stem) + ".part*of*.copc.laz"):
        try:
            os.remove(q)
        except OSError:
            pass


def remove_stale_parts(out_path) -> None:
    stem = _out_stem(out_path)
    for q in glob.glob(glob.escape(stem) + ".part*of*.copc.laz"):
        try:
            os.remove(q)
        except OSError:
            pass


def _cell(v, v0, T):
    return np.floor((v - v0) / T).astype(np.int64)


def _tag(in_path) -> str:
    h = hashlib.md5(str(Path(in_path).resolve()).lower().encode()).hexdigest()[:8]
    return f"{Path(in_path).stem[:40]}_{h}"


def work_dir_for(in_path, out_path, tmp_dir) -> Path:
    base = Path(tmp_dir) if tmp_dir else Path(out_path).parent / ".fc_tmp"
    return base / _tag(in_path)


# ---------------------------------------------------------------------------------------------- plan
def make_plan(in_path, out_path, cfg, tp: TileParams, per_worker_bytes: float, tile_bpp: float,
              cpus: int, n_files: int = 1, total_budget: float | None = None) -> dict:
    import laspy
    with laspy.open(str(in_path)) as r:
        h = r.header
        n = int(h.point_count)
        mins, maxs = [float(v) for v in h.mins], [float(v) for v in h.maxs]
        pdrf = int(h.point_format.id)
        chunk = int(getattr(getattr(h, "laz_vlr", None), "chunk_size", 0) or 50_000)
        from .cloud import unit_scales
        uxy, uz = unit_scales(h)                 # metres per native horizontal unit (US survey ft = 0.3048006)
    w, hh = max(maxs[0] - mins[0], 1.0), max(maxs[1] - mins[1], 1.0)
    dens = n / (w * hh)                          # points per native unit^2
    B = float(tp.buffer_m) / uxy                 # buffer in native units
    # Halo-aware sizing.  A tile of core edge T processes (T + 2B)^2 * dens points, so small tiles multiply the
    # work (T = 4B costs 2.25x, 8B 1.56x, 14B 1.3x).  Memory fixes the largest T, parallelism the smallest useful one.
    mem_sel = max(MIN_TILE_POINTS, (per_worker_bytes - BASE_BYTES) / max(tile_bpp, 1.0))      # selected points
    T_mem = math.sqrt(mem_sel / max(dens, 1e-9)) - 2.0 * B
    par_pts = max(MIN_TILE_POINTS, n / max(1.0, math.ceil(cpus * TILES_PER_CPU / max(1, n_files))))
    T_par = math.sqrt(min(par_pts, MAX_TILE_CORE_POINTS) / max(dens, 1e-9))
    T = float(tp.tile_m) / uxy if tp.tile_m else max(min(T_mem, T_par), MIN_TILE_BUFFERS * B)
    T = max(T, 4.0 * B, 1.0 / uxy)
    T = min(T, max(w, hh) * 1.01)
    x0, y0 = math.floor(mins[0]), math.floor(mins[1])
    rng = max(2_000_000, n // max(1, cpus * 2))
    rng = int(math.ceil(rng / chunk) * chunk)
    ranges = [(s, min(n, s + rng)) for s in range(0, n, rng)] or [(0, 0)]
    return {"in_path": str(in_path), "out_path": str(out_path), "n": n, "pdrf": pdrf, "x0": x0, "y0": y0, "T": T,
            "B": B, "ranges": ranges, "density": dens, "unit_xy_m": uxy, "unit_z_m": uz,
            "T_m": T * uxy, "B_m": B * uxy,
            "part_points": int(tp.part_points or derive_part_points(total_budget or per_worker_bytes * cpus)), "per_worker_bytes": float(per_worker_bytes),
            "tile_bpp": float(tile_bpp), "work_dir": str(work_dir_for(in_path, out_path, tp.tmp_dir)),
            "nx": int(math.ceil(w / T)) + 1, "ny": int(math.ceil(hh / T)) + 1}


def _dump_cands(path, cands) -> None:
    """Stem candidates -> .npz (JSON metadata + review point arrays); no pickle, loadable with allow_pickle=False."""
    import dataclasses
    meta, arrays = [], {}
    for i, c in enumerate(cands):
        if dataclasses.is_dataclass(c):
            d = {f.name: getattr(c, f.name) for f in dataclasses.fields(c) if f.name != "review"}
        else:
            d = {k: v for k, v in vars(c).items() if k != "review"}
        rev = getattr(c, "review", None)
        d["has_review"] = rev is not None
        if rev is not None:
            arrays[f"rev_{i}"] = rev
        meta.append(d)
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)


def _load_cands(path) -> list:
    import dataclasses
    from types import SimpleNamespace
    from .stems import StemCandidate
    names = {f.name for f in dataclasses.fields(StemCandidate)}
    required = {f.name for f in dataclasses.fields(StemCandidate)
                if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        out = []
        for i, d in enumerate(meta):
            has = d.pop("has_review", False)
            rev = z[f"rev_{i}"] if has else None
            out.append(StemCandidate(**d, review=rev) if required <= set(d) <= names | {"review"} else SimpleNamespace(**d, review=rev))
    return out


def init_work_dir(plan: dict) -> None:
    wd = Path(plan["work_dir"])
    shutil.rmtree(wd, ignore_errors=True)       # stale spill from an aborted run is never reused
    wd.mkdir(parents=True, mode=0o700)          # private to this user (matters when --tmp-dir is a shared temp)
    (wd / "pieces").mkdir(mode=0o700)
    (wd / "plan.json").write_text(json.dumps(plan), encoding="utf-8")


def cleanup(plan: dict) -> None:
    shutil.rmtree(plan["work_dir"], ignore_errors=True)
    try:
        os.rmdir(Path(plan["work_dir"]).parent)    # only if empty
    except OSError:
        pass


# ---------------------------------------------------------------------------------------------- scan
def scan_range(plan: dict, k: int) -> dict:
    """Stream points [start, end) of the source and spill them to every tile they touch."""
    import laspy
    from . import lasio
    t0 = time.perf_counter()
    start, end = plan["ranges"][k]
    wd = Path(plan["work_dir"])
    x0, y0, T, B = plan["x0"], plan["y0"], plan["T"], plan["B"]
    buf: dict[tuple, list] = {}
    core_flag: dict[tuple, bool] = {}
    buf_bytes = 0
    part = 0
    written = 0

    def flush():
        nonlocal buf, core_flag, buf_bytes, part, written
        for (ix, iy), arrs in buf.items():
            a = np.concatenate(arrs) if len(arrs) > 1 else arrs[0]
            name = wd / f"s{k:05d}_{ix}_{iy}_{part}_{'c' if core_flag[(ix, iy)] else 'h'}.npy"
            tmp = name.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                np.save(fh, a)
            os.replace(tmp, name)
            written += len(a)
        buf, core_flag, buf_bytes = {}, {}, 0
        part += 1

    n_seen = 0
    with laspy.open(str(plan["in_path"])) as r:
        sx, sy = float(r.header.scales[0]), float(r.header.scales[1])
        ox, oy = float(r.header.offsets[0]), float(r.header.offsets[1])
        r.seek(start)
        rem = end - start
        while rem > 0:
            pts = r.read_points(min(SCAN_BATCH, rem))
            rem -= len(pts)
            rec = pts.array
            if plan["pdrf"] < 6 or plan["pdrf"] in (9, 10):
                rec = lasio.convert_pdrf(rec, plan["pdrf"])
            n_seen += len(rec)
            x = rec["X"].astype(np.float64) * sx + ox
            y = rec["Y"].astype(np.float64) * sy + oy
            cx, cy = _cell(x, x0, T), _cell(y, y0, T)
            xl, xh = _cell(x - B, x0, T), _cell(x + B, x0, T)
            yl, yh = _cell(y - B, y0, T), _cell(y + B, y0, T)
            # every cell in [cell(x-B), cell(x+B)] needs the point; the span exceeds 2 cells when B > T/2, so loop
            # over the offsets instead of assuming only the two corner cells (that dropped points for B > T/2)
            nsx, nsy = int((xh - xl).max()) + 1, int((yh - yl).max()) + 1
            for dxo in range(nsx):
                xa = xl + dxo
                for dyo in range(nsy):
                    ya = yl + dyo
                    sel = (xa <= xh) & (ya <= yh)
                    sel &= (xa >= 0) & (ya >= 0)
                    if not sel.any():
                        continue
                    key = xa[sel] * 4_000_000 + ya[sel]
                    idx = np.nonzero(sel)[0]
                    order = np.argsort(key, kind="stable")
                    key, idx = key[order], idx[order]
                    ukeys, first = np.unique(key, return_index=True)
                    bounds = np.append(first, len(key))
                    for j, kk in enumerate(ukeys):
                        ii = idx[bounds[j]:bounds[j + 1]]
                        t = (int(kk // 4_000_000), int(kk % 4_000_000))
                        sub = rec[ii]
                        buf.setdefault(t, []).append(sub)
                        buf_bytes += sub.nbytes
                        if not core_flag.get(t):
                            core_flag[t] = bool(((cx[ii] == t[0]) & (cy[ii] == t[1])).any())
            if buf_bytes > SPILL_FLUSH_BYTES:
                flush()
    flush()
    return {"status": "ok", "points": n_seen, "spilled": written, "sec": round(time.perf_counter() - t0, 3)}


def list_tiles(plan: dict) -> dict:
    """{(ix, iy): [spill files]} for tiles that own at least one core point."""
    files: dict[tuple, list] = {}
    core: set = set()
    for p in glob.glob(os.path.join(plan["work_dir"], "s*.npy")):
        base = os.path.basename(p)[:-4].split("_")       # s00001, ix, iy, part, c|h
        t = (int(base[1]), int(base[2]))
        files.setdefault(t, []).append(p)
        if base[4] == "c":
            core.add(t)
    return {t: sorted(v) for t, v in files.items() if t in core}


# ---------------------------------------------------------------------------------------------- tiles
def _est_bytes(n_pts: int, bpp: float) -> float:
    return BASE_BYTES + n_pts * bpp


def process_tile(plan: dict, tile: tuple, files: list, cfg) -> dict:
    """Process one tile (+buffer), keep only core points; write piece files. Returns stats dict."""
    from . import pipeline
    from .cloud import PointCloud
    import laspy
    t0 = time.perf_counter()
    ix, iy = tile
    wd = Path(plan["work_dir"])
    f = pipeline._stage_funcs()
    with laspy.open(plan["in_path"]) as r:
        hdr = r.header
    recs = [np.load(p) for p in files]
    holder = [np.concatenate(recs) if len(recs) > 1 else recs[0]]     # released as soon as the single region is cut
    del recs
    n_selected = len(holder[0])
    sx, sy = float(hdr.scales[0]), float(hdr.scales[1])
    ox, oy = float(hdr.offsets[0]), float(hdr.offsets[1])
    x0, y0, T, B = plan["x0"], plan["y0"], plan["T"], plan["B"]
    bu = B / T
    stages: dict = {}
    stage, note = pipeline.make_stage_tools(stages)
    pieces: list = []
    cands_all: list = []
    counters = {"core_in": 0, "n_out": 0, "regions": 0}
    budget, bpp = plan["per_worker_bytes"], plan["tile_bpp"]

    def masks(rec_all, x_lo, x_hi, y_lo, y_hi):
        """(core, selected) boolean masks of the core rect (units of T) and core+buffer, computed in chunks so no
        full-length float64 coordinate arrays stay alive (they used to cost 16 B/pt for the whole tile pass)."""
        n = len(rec_all)
        core = np.empty(n, bool)
        sel = np.empty(n, bool)
        for a_ in range(0, n, 2_000_000):
            b_ = min(a_ + 2_000_000, n)
            ux = (rec_all["X"][a_:b_].astype(np.float64) * sx + ox - x0) / T
            uy = (rec_all["Y"][a_:b_].astype(np.float64) * sy + oy - y0) / T
            core[a_:b_] = (ux >= x_lo) & (ux < x_hi) & (uy >= y_lo) & (uy < y_hi)
            sel[a_:b_] = (ux >= x_lo - bu) & (ux < x_hi + bu) & (uy >= y_lo - bu) & (uy < y_hi + bu)
        return core, sel

    def region(x_lo, x_hi, y_lo, y_hi, depth=0):
        """Process core rect [x_lo,x_hi)x[y_lo,y_hi) (units of T) with buffer."""
        rec_all = holder[0]
        core, sel = masks(rec_all, x_lo, x_hi, y_lo, y_hi)
        n_core = int(np.count_nonzero(core))
        del core
        if n_core == 0:
            return
        n_sel = int(np.count_nonzero(sel))
        side = min(x_hi - x_lo, y_hi - y_lo) * T
        if _est_bytes(n_sel, bpp) > budget and side > 4 * B and depth < 6:
            del sel
            xm, ym = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2
            for a, b in ((x_lo, xm), (xm, x_hi)):
                for c, d in ((y_lo, ym), (ym, y_hi)):
                    region(a, b, c, d, depth + 1)
            return
        counters["regions"] += 1
        counters["core_in"] += n_core
        if depth == 0:                                  # whole tile in one pass: no second copy of the records
            sub = rec_all if n_sel == len(rec_all) else rec_all[sel]
            holder.clear()
            del rec_all
        else:
            sub = rec_all[sel]
        del sel
        cb = (x0 + x_lo * T, y0 + y_lo * T, x0 + x_hi * T, y0 + y_hi * T)     # core rectangle, native units
        if getattr(cfg, "engine", "python") == "rust":
            from .rust_engine import run_region
            out_rec, out_hag, cands = stage("rust", run_region, sub, hdr, cfg, cb, wd, stages)
            del sub
            cands_all.extend(cands)
            if len(out_rec):
                pieces.append((out_rec, out_hag))
                counters["n_out"] += len(out_rec)
            return
        pc = PointCloud(sub, hdr)
        del sub
        pc = pipeline.run_clean(pc, cfg, f, stage, note, core_bounds=cb)
        if len(pc) == 0:
            return
        if cfg.stems_enable:
            try:
                cands_all.extend(stage("stems", f.detect_stems, pc, cfg, core_bounds=cb))   # core-only candidates
            except Exception as e:  # noqa: BLE001
                stages.setdefault("stems", {"sec": 0.0})["error"] = f"{type(e).__name__}: {e}"
        px = (pc.x - x0) / T
        py = (pc.y - y0) / T
        keep = (px >= x_lo) & (px < x_hi) & (py >= y_lo) & (py < y_hi)
        del px, py
        if not keep.all():
            pc = pc.select(keep)                  # drop buffer points
        del keep
        if len(pc) == 0:
            return
        pc, s = stage("thin", f.thin_cloud, pc, cfg)
        note("thin", pc, s)
        if len(pc):
            pieces.append((pc.rec, pc.hag))
            counters["n_out"] += len(pc)

    region(float(ix), float(ix + 1), float(iy), float(iy + 1))
    tag = f"{ix}_{iy}"
    for j, (rec, hag) in enumerate(pieces):
        np.save(wd / "pieces" / f"p_{tag}_{j}.npy", rec)
        if hag is not None:
            np.save(wd / "pieces" / f"p_{tag}_{j}.hag.npy", hag)
    if cands_all:
        _dump_cands(wd / "pieces" / f"c_{tag}.npz", cands_all)
    for fp in files:                                  # spill no longer needed
        try:
            os.remove(fp)
        except OSError:
            pass
    return {"status": "ok", "tile": [ix, iy], "n_core_in": counters["core_in"], "n_out": counters["n_out"],
            "n_selected": int(n_selected), "regions": counters["regions"], "stages": stages,
            "n_candidates": len(cands_all), "sec": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------------------------------------- merge
def list_pieces(plan: dict) -> list:
    """[(path, n_points)] of the tile pieces in spatial order (tile column ix, then row iy, then sub-piece)."""
    wd = Path(plan["work_dir"])
    out = []
    for p in (wd / "pieces").glob("p_*_*.npy"):
        if p.name.endswith(".hag.npy"):
            continue
        _, ix, iy, j = p.stem.split("_")
        out.append(((int(ix), int(iy), int(j)), str(p)))
    out.sort()
    return [(p, int(np.load(p, mmap_mode="r").shape[0])) for _, p in out]


def group_parts(pieces: list, part_points: int) -> list:
    """Greedy, order-preserving grouping of [(path, n)] into parts of <= part_points points (a piece is never split).
    Pieces are in (ix, iy) order, so every part is a run of whole tile columns = a spatially compact strip."""
    total = sum(n for _, n in pieces)
    n_parts = max(1, -(-total // max(1, int(part_points))))
    target = total / n_parts                     # balance the parts instead of filling all but the last
    parts, cur, cur_n = [], [], 0
    for path, n in pieces:
        if cur and (cur_n + n > part_points or (len(parts) < n_parts - 1 and cur_n >= target)):
            parts.append(cur)
            cur, cur_n = [], 0
        cur.append(path)
        cur_n += n
    if cur:
        parts.append(cur)
    return parts


def merge_part(plan: dict, cfg, k: int = 0, parts: list | None = None, copc_workers: int | None = None) -> dict:
    """Stream the pieces of part ``k`` (of ``parts``; default: everything = one file) into one atomic COPC.
    Part 0 also writes the merged stem outputs."""
    from . import pipeline
    from .cloud import PointCloud
    import laspy
    t0 = time.perf_counter()
    wd = Path(plan["work_dir"])
    with laspy.open(plan["in_path"]) as r:
        hdr = r.header
    if parts is None:
        parts = [[p for p, _ in list_pieces(plan)]]
    f = pipeline._stage_funcs()
    res: dict = {"status": "ok", "part": k, "n_parts": len(parts)}
    pieces = [Path(p) for p in parts[k]] if parts and parts[k] else []
    if not pieces:
        return {"status": "error", "error_type": "EmptyOutput", "error": "no points left after processing"}
    out = part_path(plan["out_path"], k, len(parts))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    n_out = 0
    try:
        from .lasio import CopcWriter
        have_stream = True
    except ImportError:
        have_stream = False

    def load(p):
        hp = p.with_name(p.name[:-4] + ".hag.npy")
        return np.load(p), (np.load(hp) if hp.exists() else None)

    if have_stream:
        with CopcWriter(out, cfg, header=hdr, tmp_dir=str(wd), workers=copc_workers) as w:
            for p in pieces:
                rec, hag = load(p)
                w.add(PointCloud(rec, hdr, hag))
                n_out += len(rec)
    else:  # fallback: whole part in memory
        loaded = [load(p) for p in pieces]
        rec = np.concatenate([a for a, _ in loaded])
        hag = np.concatenate([h for _, h in loaded]) if all(h is not None for _, h in loaded) else None
        f.write_copc(PointCloud(rec, hdr, hag), out, cfg)
        n_out = len(rec)
    if k == 0 and cfg.stems_enable:
        cands = []
        for cp in sorted((wd / "pieces").glob("c_*.npz")):
            cands += _load_cands(cp)
        try:
            for i, c in enumerate(cands):          # renumber ids globally
                try:
                    c.id = i
                except Exception:  # noqa: BLE001
                    pass
            f.write_candidates(cands, pipeline.stem_prefix(plan["out_path"]),
                               pipeline._crs_wkt(PointCloud(np.zeros(0), hdr)))
            res["n_candidates"] = len(cands)
        except Exception as e:  # noqa: BLE001
            res["stems_error"] = f"{type(e).__name__}: {e}"
    res.update(n_out=n_out, out=out, sec=round(time.perf_counter() - t0, 3))
    try:
        res["out_bytes"] = os.path.getsize(out)
    except OSError:
        pass
    return res


def merge(plan: dict, cfg) -> dict:
    """Sequential merge of all pieces (one file, or several parts if the output exceeds ``plan['part_points']``)."""
    pieces = list_pieces(plan)
    if not pieces:
        return {"status": "error", "error_type": "EmptyOutput", "error": "no points left after processing"}
    parts = group_parts(pieces, plan.get("part_points") or 2**62)
    remove_outputs(plan["out_path"])
    res = {"status": "ok", "n_out": 0, "n_parts": len(parts), "outs": [], "out_bytes": 0}
    for k in range(len(parts)):
        r = merge_part(plan, cfg, k, parts)
        if r.get("status") != "ok":
            return r
        res["n_out"] += r["n_out"]
        res["outs"].append(r["out"])
        res["out_bytes"] += r.get("out_bytes", 0)
        for key in ("n_candidates", "stems_error"):
            if key in r:
                res[key] = r[key]
    return res


# ---------------------------------------------------------------------------------------------- unit entry points
# (top-level functions so they pickle into spawned workers; each returns a dict and never raises past worker_task)
def unit_scan(plan, k, cfg):
    return scan_range(plan, k)


def unit_tile(plan, tile, files, cfg):
    import gc
    try:
        return process_tile(plan, tile, files, cfg)
    finally:
        gc.collect()           # workers are reused for several units: hand memory back before the next one


def unit_merge(plan, cfg, k=0, parts=None, copc_workers=None):
    """``copc_workers`` > 1: LAZ node compression (60 % of a merge) runs in that many helper processes - the
    scheduler grants it only when cores would otherwise sit idle (tail of a batch)."""
    return merge_part(plan, cfg, k, parts, copc_workers)


def run_tiled_inline(in_path, out_path, cfg, tp: TileParams | None = None, per_worker_bytes: float = 2**30,
                     tile_bpp: float = TILE_BYTES_PER_POINT, cpus: int = 4) -> dict:
    """Sequential reference driver (tests / debugging): same units, executed in this process."""
    tp = tp or TileParams()
    plan = make_plan(in_path, out_path, cfg, tp, per_worker_bytes, tile_bpp, cpus)
    init_work_dir(plan)
    try:
        for k in range(len(plan["ranges"])):
            scan_range(plan, k)
        tiles = list_tiles(plan)
        stats = [process_tile(plan, t, fl, cfg) for t, fl in sorted(tiles.items())]
        m = merge(plan, cfg)
    finally:
        if not tp.keep_tmp:
            cleanup(plan)
    return {"plan": {k: v for k, v in plan.items() if k != "ranges"}, "tiles": stats, "merge": m,
            "n_out": m.get("n_out")}
