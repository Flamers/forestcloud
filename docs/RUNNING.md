# Running forestcloud

```
python -I -m forestcloud.cli run  IN... -o OUT  [options]     # or: forestcloud run ...
python -I -m forestcloud.cli inspect FILE...  [--json]
python -I -m forestcloud.cli bench IN... -o work/bench --workers 1,2,4,8,16 [--tile-points N --tiles K]
```

`IN` may be files, directories (recursed) or globs. Inputs that fail to open (partial downloads: truncated LAZ,
last point cannot be decoded) or whose size is still changing are skipped with a message. Output is
`OUT/<name>.copc.laz`, plus `<name>.stems.{csv,geojson}` / `.stems.review.laz`, plus `OUT/report.json`.

## Typical

```
forestcloud run C:\data\*.laz -o work\out                            # all CPUs, memory-aware
forestcloud run big.laz -o out --mem-budget-gb 8 --workers 8         # cap resources
forestcloud run in\ -o out --noise-classes 4 --ground-class 3 --no-stems   # FOR-instance conventions
forestcloud run in\ -o out --shard 2/10 --tmp-dir D:\spill           # one of 10 Slurm array tasks
```

Re-running the same command resumes: a file whose `.copc.laz` exists is skipped (`--overwrite` to redo).
The COPC is written atomically (tmp + rename) and is the *last* output of a file, so its existence means "done".

## Resources (nothing is hard-coded)

Discovered at start-up (`parallel.discover_resources`): CPU affinity, cgroup v1/v2 CPU quota and memory headroom,
`SLURM_CPUS_PER_TASK/ON_NODE`, `SLURM_MEM_PER_NODE/CPU`, psutil available RAM. Budget = 85 % of available RAM unless
`--mem-budget-gb`. `--workers` caps concurrent work units, `--threads-per-file` sets BLAS/numba threads in workers
(default 1: parallelism is across files/tiles). Workers are fresh spawn processes (one unit each) so peak RSS per
unit is exact and nothing fragments.

## Two-level scheduling

Work units are *files* (small ones, in-core) or *tiles* of a big file. A file is processed **in-core** when its
estimated peak (`400 MB + size x expansion`, expansion learned from measured RSS of completed files) fits its share
of the budget (`budget / min(workers, n_files)`). Otherwise - or when there are fewer files than workers and the file
is large (>= 8 M points) - it is cut into tiles (mode `auto`; `--force-tiled` / `--no-tiling` override):

**Units**: every length option (`--buffer-m`, `--tile-m`, `--voxel-cm`, grids, tolerances) is metres/cm; files in US survey feet
(USGS) are converted per file (reported `tile_m`/`buffer_m` are metres). HAG is metres. Stem x/y/z_base are file-native
units, dbh/height metres.

1. **scan** units (parallel over point ranges) stream the LAZ in 1 M-point batches and spill each point to its tile
   and to the neighbour tiles whose `--buffer-m` (default 20 m) ring it falls in;
2. **tile** units (largest first) load core+buffer, run noise / ground / HAG / clip / stems, **drop the buffer
   points**, thin, save a piece. A tile that is still over budget (dense hotspot) is split quadtree-wise;
3. **merge** streams pieces into `lasio.CopcWriter` (records spill to disk) and writes the merged stem files.
   The COPC writer needs ~75 B of RAM per output point (measured peak: 2.9 GB for 32.6 M points), so when the
   output estimate exceeds half the memory budget (`--part-points N` overrides) the output is split into spatially
   compact strips of whole tiles, written as parallel merge units: `NAME.part01of03.copc.laz`, `NAME.part02of03...`
   (zero-padded, >= 2 digits). `NAME.copc.laz` exists only for a single-part result. A file is "done" when
   `NAME.copc.laz` exists or all `MM` parts of one `partNNofMM` set exist (resume / `--overwrite` handle stale
   sets). Tiled workers are reused for up to 8 units (spawn/import/numba-cache cost paid once per worker).

Tile edge is derived from density and the per-worker budget and is *halo aware*: a tile of core edge T processes
`(T + 2 x buffer)^2 x density` points, so tiles are as large as memory allows (budget split over the *physical* cores,
not SMT threads), never below 8 x buffer, capped at 1 M core points (bounds the longest unit, stragglers set the tail)
and cut so there are ~3 tiles per CPU. Scans of the next 2 files run ahead of the tile queue; when only a merge is left
it borrows the idle cores for LAZ compression (`copc_workers`, up to 4 helper processes). Every point is core in exactly one tile (decided on `floor((x-x0)/T)`).
The report has `unit_log` (kind, file, start s, end s per pool unit) to plot concurrency over time.
Spill goes to `--tmp-dir` (default `OUT/.fc_tmp/<file>_<hash>`), removed on success or failure.
Tiled results differ from in-core only near tile edges where the 20 m buffer cannot reproduce a global quantity
(thinning voxel grid origin, TIN hull); see the equivalence numbers in the project report.

Memory-error handling: `MemoryError` or a worker killed by the OS -> the unit is retried once with the concurrency
cap halved and the per-point estimate x1.5.

## Report (`report.json`)
`resources`, `mem_budget_gb`, `tiling` (tiled files / tile count), `expansion_factor` (learned), `retries`,
`cap_history`, `totals` (ok/error/skipped, points in/out, points/sec, cpu-busy seconds, max peak RSS) and per file:
status, mode (incore/tiled), `stages` (per-stage seconds + counts; tiled: `stage_seconds`), `peak_rss_mb`,
`max_tile_rss_mb`, errors with traceback. A failing file never stops the batch (exit code 1 if any failed).

## Shards (many machines)
`--shard i/n` keeps files with `crc32(lower(basename)) % n == i` (independent of listing order, so machines with
the same file names agree). Outputs are atomic and idempotent; each shard writes `report.shard<i>of<n>.json`.

## bench
Runs the same job list once per worker count (outputs deleted unless `--keep-outputs`), prints wall time, Mpts/s,
speedup and efficiency (`speedup / effective workers`; `eff` is the peak concurrency actually reached, which memory
can hold below the requested count). Use `--tile-points N --tiles K` to cut K equal tiles out of the inputs so there
are enough independent jobs to scale across 16 workers.

## Test hooks
`FORESTCLOUD_STAGE_MODULE=<module>` makes the pipeline use `<module>.funcs()` as the stage functions (tests use
`tests/fake_stages.py`, deterministic per-point stages).

## Choosing the engine: Python or Rust

    forestcloud run in\ -o out --engine rust      # or --engine python (default); also "engine" in a --config JSON

- **python** - the reference implementation; tiles files that do not fit in memory and scales across many files.
- **rust** - runs the cleaning stages (noise, ground/HAG, clip, stems, thinning) in the `fcproto` binary and, for whole-file
  runs, also writes the COPC in Rust (octree + parallel LAZ compression; every original LAS dimension preserved, ground
  relabelling and HAG applied). `--copc-writer auto|rust|python` picks the writer (`auto`, the default, uses Rust and falls
  back to the Python writer for sources it does not handle: point formats 4/5/9/10, unusual extra-byte types). It works with
  tiling: each buffered tile is cleaned by one `fcproto --core ...` call (buffer points inform the models, only core points and
  core stems are output), so files larger than memory and multi-file batches work as with Python, and tiled results match the
  Python engine's (same point set and classes, HAG within 1e-3 m); tiled runs still merge with the Python COPC writer. With
  `--engine rust` a file is tiled only when it does not fit in memory (not merely to occupy idle cores). Measured wall time on the
  17.85 M-point tile: python engine 48 s, rust compute + Python writer 24-25 s, rust compute + Rust writer 12.4 s.
  Whole-file runs write stem review points as `X.stems.review.csv`; tiled runs write the usual `.review.laz`.
- Build the binary once: `cd rust-proto && cargo build --release`. It is found via `$FORESTCLOUD_RUST_BIN`, `PATH`, or
  `rust-proto/target/release/`. `fcproto` can also be run on its own (see `docs/RUST_DESIGN.md`).
