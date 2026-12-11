"""forestcloud command line: run | inspect | bench."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _csv_ints(s: str) -> tuple:
    return tuple(int(x) for x in s.replace(" ", "").split(",") if x != "")


def build_config(a) -> "Config":
    from .config import Config
    base = {}
    if getattr(a, "config", None):
        base = json.loads(Path(a.config).read_text(encoding="utf-8"))
    ov = {}
    m = {"voxel_cm": "thin_voxel_cm", "thin_mode": "thin_mode", "thin_max_cm": "thin_adaptive_max_cm",
         "thin_ground_cm": "thin_ground_cm", "ground_class": "ground_class", "hag_min": "hag_min",
         "hag_max": "hag_max", "pdrf": "copc_point_format", "ground_grid_m": "ground_grid_m",
         "ground_tol_m": "ground_tol_m", "noise_k": "noise_k", "noise_std_ratio": "noise_std_ratio",
         "noise_voxel_m": "noise_voxel_m", "stem_min_dbh_m": "stem_min_dbh_m", "stem_min_score": "stem_min_score"}
    for arg, key in m.items():
        v = getattr(a, arg, None)
        if v is not None:
            ov[key] = v
    if getattr(a, "noise_classes", None) is not None:
        ov["noise_classes"] = _csv_ints(a.noise_classes)
    if getattr(a, "keep_classes", None) is not None:
        ov["thin_keep_classes"] = _csv_ints(a.keep_classes)
    if getattr(a, "engine", None):
        ov["engine"] = a.engine
    if getattr(a, "copc_writer", None):
        ov["copc_writer"] = a.copc_writer
    if getattr(a, "no_stems", False):
        ov["stems_enable"] = False
    if getattr(a, "no_missed_noise", False):
        ov["detect_missed_noise"] = False
    if getattr(a, "no_missed_ground", False):
        ov["detect_missed_ground"] = False
    if getattr(a, "no_hag_extradim", False):
        ov["write_hag_extradim"] = False
    base.update(ov)
    return Config.from_dict(base)


def _add_cfg_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("pipeline configuration")
    g.add_argument("--config", help="JSON file of Config fields (flags below override it)")
    g.add_argument("--voxel-cm", type=float, help="thinning voxel edge in cm (default 1.0)")
    g.add_argument("--thin-mode", choices=("uniform", "adaptive"))
    g.add_argument("--thin-max-cm", type=float, help="adaptive mode: max voxel edge (cm)")
    g.add_argument("--thin-ground-cm", type=float, help="coarser voxel for ground points (cm)")
    g.add_argument("--keep-classes", help="comma list of classes exempt from thinning")
    g.add_argument("--noise-classes", help="comma list of classes dropped as noise (default 7,18)")
    g.add_argument("--ground-class", type=int, help="ground class code (default 2; FOR-instance uses 3)")
    g.add_argument("--hag-min", type=float)
    g.add_argument("--hag-max", type=float)
    g.add_argument("--ground-grid-m", type=float)
    g.add_argument("--ground-tol-m", type=float)
    g.add_argument("--noise-k", type=int)
    g.add_argument("--noise-std-ratio", type=float)
    g.add_argument("--noise-voxel-m", type=float)
    g.add_argument("--pdrf", type=int, choices=(6, 7, 8), help="output point format")
    g.add_argument("--engine", choices=("python", "rust"), help="compute engine: python (default, tiles big files) or rust "
                   "(fcproto binary, ~4x faster, whole file in memory; see docs/RUNNING.md)")
    g.add_argument("--copc-writer", choices=("auto", "rust", "python"), help="COPC writer used with --engine rust: auto (default: "
                   "Rust, Python fallback for unsupported inputs), rust, or python")
    g.add_argument("--no-stems", action="store_true", help="skip stem candidate detection")
    g.add_argument("--no-missed-noise", action="store_true")
    g.add_argument("--no-missed-ground", action="store_true")
    g.add_argument("--no-hag-extradim", action="store_true")
    g.add_argument("--stem-min-dbh-m", type=float)
    g.add_argument("--stem-min-score", type=float)


def _parse_shard(s):
    if not s:
        return None
    i, n = (int(x) for x in s.split("/"))
    if not (0 <= i < n):
        raise SystemExit("--shard i/n needs 0 <= i < n")
    return (i, n)


def _tile_params(a):
    from .tiling import TileParams
    mode = "always" if getattr(a, "force_tiled", False) else "never" if getattr(a, "no_tiling", False) else "auto"
    return TileParams(mode=mode, buffer_m=a.buffer_m, tile_m=a.tile_m, tmp_dir=a.tmp_dir,
                      part_points=getattr(a, "part_points", None), keep_tmp=getattr(a, "keep_tmp", False))


def _add_res_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("resources / scaling (all auto-discovered unless given)")
    g.add_argument("--workers", type=int, help="max parallel work units (default: all usable CPUs)")
    g.add_argument("--mem-budget-gb", type=float, help="RAM budget for all workers (default 85%% of available / cgroup / Slurm)")
    g.add_argument("--threads-per-file", type=int, help="BLAS/numba threads per worker (default 1)")
    g.add_argument("--tmp-dir", help="spill directory for tiled mode (default <out>/.fc_tmp)")
    g.add_argument("--buffer-m", type=float, default=20.0, help="tile buffer in metres (default 20)")
    g.add_argument("--tile-m", type=float, help="force tile edge in metres (default: derived from memory budget)")
    g.add_argument("--part-points", type=int, help="max output points per COPC part (default: derived from the memory budget)")
    g.add_argument("--force-tiled", action="store_true", help="always use the out-of-core tiled path")
    g.add_argument("--no-tiling", action="store_true", help="never tile (in-core only)")
    g.add_argument("--keep-tmp", action="store_true")


# --------------------------------------------------------------------------------------------- run
def cmd_run(a) -> int:
    from .parallel import discover_inputs, run_batch
    cfg = build_config(a)
    usable, skipped = discover_inputs(a.inputs, check_complete=not a.no_check)
    for p, why in skipped:
        print(f"skip (incomplete/unreadable) {p}: {why}", file=sys.stderr)
    if not usable:
        print("no usable input files", file=sys.stderr)
        return 2
    rep = run_batch(usable, a.output, cfg, workers=a.workers, mem_budget_gb=a.mem_budget_gb,
                    overwrite=a.overwrite, progress=not a.quiet, report_path=a.report, inline=a.inline,
                    tiling=_tile_params(a), threads_per_file=a.threads_per_file, shard=_parse_shard(a.shard),
                    tmp_dir=a.tmp_dir)
    t = rep["totals"]
    print(f"\nfiles {t['files']}: ok {t['ok']}, error {t['error']}, skipped {t['skipped']} | "
          f"{t['points_in'] / 1e6:.2f} M pts in -> {t['points_out'] / 1e6:.2f} M out | "
          f"wall {rep['wall_seconds']:.1f}s | {t['points_per_sec'] / 1e6:.3f} Mpts/s | "
          f"workers peak {rep['workers_peak_concurrent']} (planned {rep['workers_planned']}) | "
          f"max RSS {t['max_peak_rss_mb']:.0f} MB")
    for r in rep["files"]:
        if r.get("status") == "error":
            print(f"  ERROR {Path(r['file']).name}: {r.get('error_type')}: {r.get('error')}", file=sys.stderr)
    print(f"report: {rep['report_path']}")
    return 0 if t["error"] == 0 else 1


# ------------------------------------------------------------------------------------------ inspect
def inspect_file(path, chunk: int = 5_000_000) -> dict:
    import numpy as np
    import laspy
    out: dict = {"file": str(path)}
    with laspy.open(str(path)) as r:
        h = r.header
        out.update(version=f"{h.version.major}.{h.version.minor}", pdrf=h.point_format.id,
                   point_count=int(h.point_count), scales=list(map(float, h.scales)),
                   offsets=list(map(float, h.offsets)), mins=list(map(float, h.mins)), maxs=list(map(float, h.maxs)),
                   extra_dims=[d.name for d in h.point_format.extra_dimensions],
                   dimensions=list(h.point_format.dimension_names),
                   file_bytes=Path(path).stat().st_size)
        try:
            crs = h.parse_crs()
            out["crs"] = crs.name if crs is not None else None
        except Exception:  # noqa: BLE001
            out["crs"] = None
        out["copc"] = any(getattr(v, "user_id", "") == "copc" for v in h.vlrs)
        hist = np.zeros(256, dtype=np.int64)
        zmin, zmax = np.inf, -np.inf
        for pts in r.chunk_iterator(chunk):
            hist += np.bincount(np.asarray(pts.classification, dtype=np.int64), minlength=256)
            z = pts.z
            if len(z):
                zmin, zmax = min(zmin, float(z.min())), max(zmax, float(z.max()))
        out["class_hist"] = {int(c): int(n) for c, n in enumerate(hist) if n}
        out["z_range_observed"] = [zmin, zmax]
    w, d = out["maxs"][0] - out["mins"][0], out["maxs"][1] - out["mins"][1]
    out["area_km2"] = round(w * d / 1e6, 3)
    out["density_pts_m2"] = round(out["point_count"] / max(w * d, 1e-9), 2)
    return out


_ASPRS = {0: "never classified", 1: "unclassified", 2: "ground", 3: "low veg", 4: "med veg", 5: "high veg",
          6: "building", 7: "low point (noise)", 8: "reserved/model key", 9: "water", 10: "rail", 11: "road",
          12: "overlap", 13: "wire guard", 14: "wire conductor", 15: "tower", 16: "wire connector",
          17: "bridge deck", 18: "high noise"}


def cmd_inspect(a) -> int:
    rc = 0
    for f in a.files:
        try:
            info = inspect_file(f)
        except Exception as e:  # noqa: BLE001
            print(f"{f}: cannot open ({type(e).__name__}: {e})", file=sys.stderr)
            rc = 1
            continue
        if a.json:
            print(json.dumps(info, indent=2))
            continue
        print(f"{info['file']}")
        print(f"  LAS {info['version']}  PDRF {info['pdrf']}  points {info['point_count']:,}  "
              f"size {info['file_bytes'] / 2**20:.1f} MB  copc={info['copc']}")
        print(f"  bounds x[{info['mins'][0]:.2f}, {info['maxs'][0]:.2f}] y[{info['mins'][1]:.2f}, {info['maxs'][1]:.2f}] "
              f"z[{info['mins'][2]:.2f}, {info['maxs'][2]:.2f}]  area {info['area_km2']} km2  "
              f"{info['density_pts_m2']} pts/m2")
        print(f"  scale {info['scales']}  offset {info['offsets']}  crs {info['crs']}")
        if info["extra_dims"]:
            print(f"  extra dims: {', '.join(info['extra_dims'])}")
        print("  classes:")
        tot = max(1, info["point_count"])
        for c, n in info["class_hist"].items():
            print(f"    {c:3d} {_ASPRS.get(c, ''):22s} {n:>14,}  {100 * n / tot:6.2f}%")
    return rc


# ------------------------------------------------------------------------------------------- bench
def make_tiles(inputs, tile_dir, tile_points: int, n_tiles: int) -> list[Path]:
    """Cut consecutive point ranges out of the inputs (round-robin) to get many equal-sized jobs."""
    import laspy
    tile_dir = Path(tile_dir)
    tile_dir.mkdir(parents=True, exist_ok=True)
    tiles: list[Path] = []
    per = [0] * len(inputs)
    srcs = [laspy.open(str(p)) for p in inputs]
    try:
        k = 0
        while len(tiles) < n_tiles:
            progressed = False
            for i, (p, r) in enumerate(zip(inputs, srcs)):
                if len(tiles) >= n_tiles:
                    break
                start = per[i] * tile_points
                if start >= r.header.point_count:
                    continue
                progressed = True
                per[i] += 1
                out = tile_dir / f"{Path(p).stem}_t{per[i] - 1:03d}.laz"
                tiles.append(out)
                if out.exists() and out.stat().st_size > 0:
                    continue
                r.seek(start)
                pts = r.read_points(min(tile_points, r.header.point_count - start))
                hdr = laspy.LasHeader(point_format=r.header.point_format, version=r.header.version)
                hdr.scales, hdr.offsets = r.header.scales, r.header.offsets
                for v in r.header.vlrs:
                    hdr.vlrs.append(v)
                las = laspy.LasData(hdr)
                las.points = pts
                tmp = out.with_suffix(".part")
                with open(tmp, "wb") as fh:
                    las.write(fh, do_compress=True)
                tmp.replace(out)
            k += 1
            if not progressed:
                break
    finally:
        for r in srcs:
            r.close()
    return tiles


def cmd_bench(a) -> int:
    from .parallel import discover_inputs, run_jobs, default_out_path
    cfg = build_config(a)
    usable, skipped = discover_inputs(a.inputs)
    for p, why in skipped:
        print(f"skip (incomplete/unreadable) {p}: {why}", file=sys.stderr)
    if not usable:
        print("no usable input files", file=sys.stderr)
        return 2
    out_root = Path(a.output)
    if a.tile_points:
        print(f"cutting {a.tiles} tiles of {a.tile_points:,} points ...", file=sys.stderr)
        usable = make_tiles(usable, out_root / "tiles", a.tile_points, a.tiles)
    counts = [int(x) for x in a.workers.split(",")]
    rows = []
    for n in counts:
        od = out_root / f"w{n}"
        jobs = [(str(p), str(default_out_path(p, od))) for p in usable]
        print(f"--- bench: {n} workers, {len(jobs)} files", file=sys.stderr)
        rep = run_jobs(jobs, od, cfg, workers=n, mem_budget_gb=a.mem_budget_gb, overwrite=True,
                       progress=not a.quiet, report_path=od / "report.json", tiling=_tile_params(a),
                       threads_per_file=a.threads_per_file, tmp_dir=a.tmp_dir)
        t = rep["totals"]
        rows.append({"requested": n, "effective": rep["workers_peak_concurrent"], "wall": rep["wall_seconds"],
                     "points_in": t["points_in"], "pps": t["points_per_sec"], "ok": t["ok"], "error": t["error"],
                     "max_rss_mb": t["max_peak_rss_mb"], "utilisation": t["utilisation"]})
        if not a.keep_outputs:
            for r in rep["files"]:
                try:
                    Path(r["out"]).unlink(missing_ok=True)
                except OSError:
                    pass
    base = rows[0]
    print(f"\nscaling ({len(usable)} files, baseline = {base['requested']} worker(s))")
    print(f"{'req':>4} {'eff':>4} {'wall s':>9} {'Mpts/s':>8} {'speedup':>8} {'efficiency':>10} {'maxRSS MB':>10} {'ok/err':>7}")
    for r in rows:
        sp = base["wall"] / r["wall"] if r["wall"] else 0
        r["speedup"] = sp
        r["efficiency"] = sp / (r["effective"] / max(1, base["effective"])) if r["effective"] else 0
        print(f"{r['requested']:>4} {r['effective']:>4} {r['wall']:>9.1f} {r['pps'] / 1e6:>8.3f} {sp:>8.2f} "
              f"{100 * r['efficiency']:>9.0f}% {r['max_rss_mb']:>10.0f} {r['ok']:>3}/{r['error']:<3}")
    (out_root / "bench.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0 if all(r["error"] == 0 for r in rows) else 1


# ------------------------------------------------------------------------------------------- main
def _add_res_flags_bench(p):
    g = p.add_argument_group("resources")
    g.add_argument("--mem-budget-gb", type=float)
    g.add_argument("--threads-per-file", type=int)
    g.add_argument("--tmp-dir")
    g.add_argument("--buffer-m", type=float, default=20.0)
    g.add_argument("--tile-m", type=float)
    g.add_argument("--force-tiled", action="store_true")
    g.add_argument("--no-tiling", action="store_true")
    g.add_argument("--keep-tmp", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forestcloud", description="Parallel forestry point-cloud pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process LAZ files/dirs/globs into COPC")
    r.add_argument("inputs", nargs="+")
    r.add_argument("-o", "--output", required=True, help="output directory")
    r.add_argument("--shard", help="i/n: process only this deterministic share of the files (multi-machine / Slurm array)")
    _add_res_flags(r)
    r.add_argument("--overwrite", action="store_true", help="reprocess files whose output exists")
    r.add_argument("--no-check", action="store_true", help="do not pre-validate that inputs are complete")
    r.add_argument("--report", help="report JSON path (default <out>/report.json)")
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--inline", action="store_true", help="run in this process, sequentially (debugging)")
    _add_cfg_flags(r)
    r.set_defaults(fn=cmd_run)

    i = sub.add_parser("inspect", help="class histogram, bounds, point format")
    i.add_argument("files", nargs="+")
    i.add_argument("--json", action="store_true")
    i.set_defaults(fn=cmd_inspect)

    b = sub.add_parser("bench", help="scaling benchmark over N workers")
    b.add_argument("inputs", nargs="+")
    b.add_argument("-o", "--output", default="work/bench")
    b.add_argument("--workers", default="1,2,4,8,16", help="comma list of worker counts")
    b.add_argument("--tile-points", type=int, default=0, help="cut inputs into tiles of this many points")
    b.add_argument("--tiles", type=int, default=16, help="number of tiles when --tile-points is set")
    _add_res_flags_bench(b)
    b.add_argument("--keep-outputs", action="store_true")
    b.add_argument("--quiet", action="store_true")
    _add_cfg_flags(b)
    b.set_defaults(fn=cmd_bench)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
