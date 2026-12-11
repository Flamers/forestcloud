# forestcloud in Rust: design and performance estimate

Status: design only. No Rust code has been written and Rust is not installed on the dev box, so every
Rust figure below is an ESTIMATE derived from measured Python numbers, not a measurement.

## 1. Measured Python baseline (idle machine, i5-1340P: 4 P-cores + 8 E-cores, 16 threads, 15.7 GB)

Workload: 5 USGS Olympic tiles, 139.7 M points in, 136.1 M out, full pipeline incl. stems.

| workers | wall | CPU-seconds | peak RSS/process |
|---|---|---|---|
| 1 | 720 s | 718 | 3.3 GB |
| 4 | 390 s | 1479 | |
| 8 | 306 s | 2289 | |
| 16 | 253-280 s | 3063 | |

* Single-worker cost: ~5.1 s per million points (0.19 Mpts/s).
* Copies of the same job at once give only 2.9x at N=4 and ~4.3x at N=16, so ~4x is this CPU's ceiling for
  memory-bound work (hybrid CPU: E-cores are slow). Python 16-worker utilisation is 0.6-0.7.
* CPU split (approx., from stage logs): stems ~45%, COPC write ~20% (about 19 s of LAZ compression per 31 M pts is
  native `lazrs` already), noise+ground+HAG ~20%, thinning ~8%, read ~5%.
* Memory: ~100-170 B/pt per in-flight tile, which is what limits concurrency (about 10-12 tiles on 9 GB).

## 2. Why Rust helps, and where it cannot

Helps:
1. **Fused passes instead of numpy temporaries.** Each Python stage materialises several full-size arrays
   (masks, index arrays, float64 copies). In Rust one pass per tile computes noise flags, HAG, clip and voxel
   key together over the structure-of-arrays. Expect 3-6x less memory traffic, which is the actual bottleneck.
2. **Threads, not processes.** One address space: no spawn/import cost per worker (several seconds each), no
   pickling or spill files for tile hand-off, the ground raster and spatial grid are shared read-only across tiles.
3. **Memory per point drops** from ~100-170 B to ~40-60 B (SoA f32 offsets + u8/u16 attributes, no record copies),
   so 2-3x more tiles in flight inside the same RAM. On this box that removes the memory gate.
4. **Stems early-exit and fused raster.** 45% of Python CPU goes to a detector that finds 0 candidates on airborne
   data. Rust: a cheap vertical-coherence prefilter on a 2 m grid built during the HAG pass costs ~0.05 s/Mpt and
   skips the rest on airborne tiles. Dense (TLS/UAV) data keeps the full Hough/circle path, ~5-10x faster than numba.
5. **Streaming I/O pipeline.** Decode LAZ chunks (independent 50k-point chunks) on a thread pool straight into tile
   buckets while earlier tiles are processing; write COPC nodes as soon as a node's tile is final.

Does NOT help (floor):
* LAZ decompress and compress are already native (`lazrs` = `laz-rs`, same Rust code). Compression ~0.6 s/Mpt
  single-thread is unchanged; only parallel node compression helps, and it is the same in both. This is ~20% of
  today's CPU and becomes the largest remaining item.
* The hybrid-core memory-bandwidth ceiling of this laptop CPU (about 4-5x). Rust cannot exceed it; it only gets closer.

## 3. Architecture

```
forestcloud-rs/
  crates/
    fc-core     PointBlock (SoA: x,y,z i32 + scale/offset, intensity u16, class u8, rn/nr u8, gps f64, rgb u16, extra),
                Config (serde, same keys as Python), CrsUnits
    fc-io       LAZ read (laz crate, chunk-parallel), COPC write (own writer over laz-rs; octree hierarchy page,
                one LAZ chunk per node), LAS<=1.4 PDRF 0-10 convert; probe()
    fc-noise    class drop; statistical + isolated-voxel + below-terrain outliers on a uniform hash grid
    fc-ground   ground TIN (delaunator) -> DEM raster (f32), bilinear sample; missed-ground relabel
    fc-thin     Morton-key voxel selection (radix sort, u64 keys), uniform + adaptive
    fc-stems    HAG-slice raster -> components -> Hough/Taubin circle fit -> track -> score; StemWriter
    fc-tile     scan/partition into buffered tiles, core bounds, merge
    fc-sched    rayon pool; memory-budget semaphore (bytes), two-level work units (file, tile)
    forestcloud CLI (clap): run, inspect, bench, --shard i/n
```
Crates: `laz`, `las`/own header code, `rayon`, `delaunator`, `kiddo` or a custom uniform grid for kNN (a grid is
faster for fixed-radius queries at fixed density), `memmap2`, `clap`, `serde`, `sysinfo`, `crossbeam`. A COPC writer
is the main build risk: `copc-rs` exists but writer maturity must be verified; plan own writer (~1.5 kLOC)
reusing `laz` chunk compression. Reuse the Python test corpus as golden outputs (point counts, class histograms, HAG
percentiles, COPC validated by `copclib`/`laspy`).

Scheduling: a global byte-budget semaphore (from cgroup/RAM, overridable) admits tiles; rayon work-stealing
runs per-tile stages; per-tile peak bytes known statically (about 50 B x points), so no learned expansion factor
and no OOM-retry. Out-of-core and `--shard` behaviour identical to Python (buffered tiles, global voxel anchor,
parts for very large outputs). The Python hardware-independence requirements carry over unchanged.

## 4. Performance estimate (single-thread per million points; Python measured, Rust estimated)

| stage | Python (measured/derived) | Rust estimate | basis |
|---|---|---|---|
| read + decode | 0.07-0.1 s | 0.07 s | same laz-rs |
| noise (class drop + missed) | ~0.7 s | 0.12-0.2 s | grid fixed-radius, fused, no temporaries |
| ground surface + missed ground + HAG | ~0.5 s | 0.08-0.15 s | TIN on grid-reduced points, DEM lookup fused |
| thin | ~0.4 s | 0.08-0.12 s | radix sort on keys already computed |
| stems (airborne, early exit) | ~2.3 s | 0.05-0.1 s | prefilter; unchanged algorithm cost on dense data /5-10 |
| COPC write | ~1.0 s | 0.6-0.7 s | compression floor; octree build 3x faster |
| **total** | **~5.1 s** | **~1.1-1.4 s** | **3.6-4.6x single thread** |

Whole-batch estimate on THIS machine (5 tiles, 139.7 M points):

| | Python today | Rust estimate |
|---|---|---|
| 1 thread | 720 s | 150-200 s |
| all cores | 253-280 s | 40-70 s |

Reasoning for all-core: the hybrid-CPU ceiling is ~4.3x, but Rust's lower bytes-per-point moves the whole job
from memory-bound toward compute-bound, so it should hit the ceiling (4-4.5x over single-thread) against
Python's 2.6-2.8x effective. That gives 150-200 s / 4.2 = 36-48 s, plus a ~15% merge/tail allowance = ~40-55 s.
Quote a range of **4-6x faster wall time (about 40-70 s versus 253-280 s)**, and 3.6-4.6x per core.

On a large server (e.g. 64 cores, 256 GB) the gap should be larger, perhaps 6-10x, because Python's
process-per-tile model pays import and memory duplication costs that Rust avoids, and its memory gate
(100-170 B/pt) would otherwise cap concurrency. This is the least certain number and should be measured.

## 5. Risks and what to prototype first (in order)
1. COPC writer in Rust + validation against `copclib`/`laspy` (largest unknown, ~2 weeks).
2. Ground TIN + DEM and noise grid: port with golden tests vs Python output (HAG within 1 cm on ground points).
3. Prototype benchmark of stages 2-4 on the 31 M-point tile before committing: this checks the 3.6-4.6x claim cheaply
   (target: < 1.4 s/Mpt for noise+ground+thin combined is NOT required; aim for < 0.45 s/Mpt).
4. Stems on dense data: the Hough pipeline is the largest port; keep the Python detector as reference oracle.
Decision rule: proceed with the full port only if the stage 2-4 prototype shows >= 3x per-core gain.

## 6. Alternatives considered
* Keep Python, move hot loops to numba/Rust extension (PyO3): gets perhaps 60% of the single-thread gain,
  keeps process-based memory duplication. Reasonable intermediate step.
* PDAL/Entwine: not used; custom noise/ground/stem logic is the point of this project.

---

## Prototype results (2026-12-11, `rust-proto/`)

Single-file, in-core Rust prototype (`laz` 0.12 + `delaunator`, no unsafe, release/LTO) of: LAZ read -> drop class 7/18 ->
missed noise (isolated-voxel + vertical-support rules) -> ground TIN + DEM -> HAG -> missed-ground relabel -> clip -> 1 cm thin.
**Not prototyped:** STAT kNN noise rule, the LOW (below-terrain) rule, surface rebuild after relabel, COPC writer, stems.
Toolchain: Rust 1.100.1 GNU target + WinLibs MinGW (no MSVC on the box). Run: `fcproto FILE.laz [--read-threads N]`.

Tile USGS 46123F8116 (17.85 M pts, US-survey-feet CRS), one thread, same machine, warm cache:

| stage | Python (s) | Rust (s) | note |
|---|---|---|---|
| read (single thread) | 0.74 wall (multi-thread) | 4.45 | both use the same native LAZ decoder: ~4.4 CPU-s each; Rust `--read-threads 16` = 0.74 s, identical |
| drop class 7/18 | 0.17 | 0.03 | |
| missed noise | 10.28 | 0.84 | Rust has ISO+support only |
| ground surface | 4.62 | 0.58 | |
| missed ground + 2x HAG | 11.65 | 0.51 | Python rebuilds the surface; Rust reuses it |
| clip | 0.15 | 0.03 | |
| thin 1 cm | 8.30 | 0.69 | |
| **compute stages (excl. read/write)** | **35.2** | **2.7** | **13x as built; ~7-8x once the omitted work is added back (estimate)** |
| COPC write | 9.8 | not built | native LAZ compression in both; Rust gain here is small |
| peak RSS | 1789 MB | 879 MB | |

Agreement with Python: missed noise 448 vs 461 pts; relabelled ground 7.23 M vs 7.27 M; final points 17,440,318 vs 17,439,279
(0.006%); HAG p1/p50/p99/max -0.13/0.05/19.93/356.97 vs -0.15/0.02/19.90/356.93 m.

Scaling (34.2 M-pt tile, 1 thread each): 1 process 13.9 s; 4 concurrent tiles 12.6-15.6 s each (near-linear);
8 concurrent 24-28 s each (E-cores / memory bandwidth), so ~4x ceiling on this CPU as with Python.

### Verdict against the 3x go/no-go rule
- Compute stages: **passes by a wide margin** (13x as built, estimated 7-8x with the omitted rules).
- Whole pipeline per core: only ~2.7-3x, because LAZ decode (~4.4 CPU-s) and COPC encode (~8-10 s) are native in both and become
  ~half of the Rust runtime. Stems (45% of Python CPU) are not prototyped; a numba->Rust port is expected to gain 2-3x.
- Recommendation: proceed with the Rust port of the compute stages first (call it from Python via PyO3/CLI), keep LAZ/COPC IO as is
  until a COPC writer is validated.

---

## Stem-detector prototype results (2026-12-11, `rust-proto/src/stems.rs`)

Port of `stems.py` (both passes: 0.5 m chained bins + one thick slice): vertical-coherence gate, multi-scale ring-Hough
(**direct sparse voting only - no FFT path**), RANSAC+Taubin refine, chaining, pooled de-leaned fit, 12-sector tracking,
scoring, cross-chain NMS. Not ported: review-point export, `core_bounds`/tiling, FFT correlation for dense windows.
Run: `fcproto FILE.las --m-per-unit 1 --no-noise-classes --stems [--stems-out f.csv]`.
The Rust run uses its own cleaning stages for HAG, so both sides use their own pipeline HAG.

Speed, stem stage only, one thread (Python = numba + scipy FFT):

| input | Python | Rust | gain |
|---|---|---|---|
| FOR-instance CULS plot_1 (1.8 M pts) | 0.41 s | 0.08 s | 5.4x |
| SCION plot_31 (3.0 M) | 0.50 s | 0.19 s | 2.6x |
| NIBIO plot_1 (5.0 M) | 1.55 s | 0.67 s | 2.3x |
| NIBIO plot_12 (7.9 M) | 1.56 s | 0.93 s | 1.7x |
| 4 plots total | 4.02 s | 1.86 s | **2.2x** |
| USGS airborne tile 46123F8116 (17.9 M pts, 0 stems found by both) | 87.6 s | 74.2 s | **1.2x** |

Detection quality vs FOR-instance ground-truth stems (dbh >= 0.30 m, 0.3 m match radius, 4 plots, 54 GT stems):
Python recall 0.68 / precision 0.23; Rust recall 0.80 / precision 0.23. Candidate sets overlap 72-100% (RNG, gate
details and NMS tie-breaking differ), diameters agree to a median of < 1 cm. So the port is behaviourally equivalent for
validation purposes, not bit-identical.

Findings:
1. **The stem stage is already near-native in Python** (numba kernels, pocketfft), so Rust gains only ~2x on UAV/TLS plots,
   not the 2-3x assumed above for "numba -> Rust", and ~1.2x on airborne data.
2. **On airborne tiles the stem stage is the largest cost and finds nothing**: 87.6 of 164 s (53%) for tile 46123F8116 in
   Python, dominated by Hough voting on dense windows. Porting does not fix this; an algorithmic pre-filter does. Candidates:
   skip the stage when the 0.5-3 m slice has airborne-like density/vertical structure; cap occupied cells per window;
   or run the Hough only at centres passing a cheap local ring-support test. This helps Python immediately.
3. Revised whole-pipeline outlook per core (USGS tile, Python 164 s incl. stems): Rust compute stages + native LAZ IO
   (~17-19 s) + Rust stems (~74 s unoptimised) ~ 95 s (1.7x). With a pre-filter that cuts stems to a few seconds on airborne
   data, both implementations drop to the 20-50 s range and the Rust advantage returns to the 2.7-3x seen in the stage table.

---

## Stem prefilter (added to the Python detector, 2026-12-11)

`stems._column_gate` / `Config.stem_col_min_pts` (default 8, 0 = off): a trunk is a vertical cylinder, so within a 3x3 block of
0.25 m cells at least 3 of the 5 HAG bins must each hold >= 8 returns. It is ANDed into the existing vertical-coherence gate
and computed in 64 m stripes (memory bounded by tile width).

| | before | after |
|---|---|---|
| USGS tile 46123F8116, stem stage (0 stems both ways) | 87.6 s in pipeline (56.7 s standalone) | **3.0 s** in pipeline (2.7 s standalone) |
| whole pipeline on that tile (stems on) | 164 s | **54 s** |
| FOR-instance CULS1 / NIBIO12 / SCION31 / NIBIO1 candidate lists | - | identical (all columns compared) |
| tests | 70 | 71 (new gate test) pass |

Basis for the default 8: on the airborne tile the 0.25 m-cell metric (3rd-largest bin count in a 3x3 block) is >= 6 for 5 of
26 M cells and >= 8 for none, while every Python and Rust candidate on the four FOR-instance plots has a metric >= 12
(min 12 on SCION 31; 15-74 elsewhere). Caveat: stems seen with fewer than ~8 returns per 0.5 m bin in a 0.75 m block (very
sparse ULS/ALS) are no longer searched for - lower `stem_col_min_pts` for such data. The Rust port should adopt the same gate.

### Prefilter in the Rust prototype
`stems.rs::column_gate` is a direct port (`--col-min-pts`, default 8, 0 = off). Airborne tile 46123F8116, stem stage, one thread:
Python 2.7 s -> **Rust 1.06 s** (was 74.2 s without the gate); whole Rust run (read, clean, stems) 7.8 s, peak 650 MB.
FOR-instance CULS1 / NIBIO12 / SCION31 / NIBIO1: Rust candidate lists identical with and without the gate (11 / 92 / 39 / 94).
Stem stage on those plots is unchanged at 0.07-0.78 s (about 2.2x faster than Python in aggregate).

## Rust port of the prototyped modules (complete)

`rust-proto/` now holds a module-for-module port of the Python cleaning stages. It reads LAS/LAZ and runs
drop-noise -> missed noise -> TIN ground (+ missed-ground relabel and rebuild) -> true-ground HAG -> clip ->
stems -> thinning, and writes a JSON stage report, stem CSV/GeoJSON/review CSV and an optional raw dump.

    fcproto run FILE.laz -o PREFIX [--set key=value]... [--read-threads N] [--dump] [--quiet]

`--set` takes the Python `Config` names (`noise_classes=`, `thin_voxel_cm=2`, `thin_mode=adaptive`, `stems_enable=false`, ...).

| module | Python source | notes |
|---|---|---|
| `config.rs`, `cloud.rs`, `lasio.rs` | config, cloud, lasio | CRS-unit detection (WKT, VERT_CS, GeoKey 3076); parallel LAZ chunk decode |
| `noise.rs`, `knn.rs` | noise | LOW / ISO / STAT rules, density-adaptive voxel, vertical-support protection, classes 9/17/20 protected |
| `ground.rs` | ground | TIN surface, missed-ground relabel + rebuild, HAG in metres, clip |
| `thin.rs` | thin | uniform + adaptive pyramid, ground/non-ground split, keep classes, absolute-origin grid, core bounds |
| `stems.rs` | stems | detector + column prefilter, core bounds, review-cylinder export |

Parity (tile 46123F8116, 17.85 M points): drop-noise 409,017 (identical); missed-noise removes 455 vs Python 461
(low 390 and isolated 33 identical, statistical 32 vs 38, because the reference windows come from a different RNG);
relabelled ground 7,268,681 (identical); clip 6 (identical); thinned output 17,439,285 vs 17,439,279 (the 6-point
noise difference). CULS plot 1: output 1,802,540 points (identical) and 10 stems, 9 within 0.3 m of the Python ones.
Whole pipeline on the tile: ~12 s and 1.7 GB peak in Rust, one thread, versus ~54 s and ~1.8 GB in Python.

Known differences: nearest-fill of the DEM uses a BFS instead of the exact EDT; the reference-window sampling uses
its own RNG, so results are deterministic but not bit-identical to numpy's.
Still Python-only: the COPC writer (`--engine rust` hands the result to it), tile planning/spilling/merging (the Rust engine plugs into it, one `fcproto --core` call per tile), the parallel multi-file runner and the review LAZ output.
Run `cargo test --release` in `rust-proto/` for the 18 unit tests.


## Rust COPC writer (`rust-proto/src/copc.rs`)

`fcproto run FILE --copc OUT.copc.laz [--copc-format 6|7|8] [--no-hag] [--wkt-file F]` keeps the source's raw records
while it cleans, then writes a COPC 1.0 file directly: same octree as the Python writer (21-bit Morton order in a cube
anchored at the data min corner, 128^3 LOD sub-grid per node, leaf cap 60 000, depth <= 14), each node one variable-size
LAZ 1.4 chunk compressed independently in parallel (rayon, `laz` crate), then chunk table, hierarchy EVLR, copc-info VLR,
laszip VLR, extra-bytes VLR (source descriptors + float32 `HeightAboveGround`) and WKT. Source PDRF 0-3 are converted to
6/7 exactly like `convert_pdrf`; 6/7/8 pass through; 4/5/9/10 or odd extra-byte types exit with code 3 so the Python
engine can fall back to its own writer. Not written: the optional COPC extents VLR. Tiled merges still use the Python writer.

Verification: on CULS plot 1 (PDRF 2 + 2 extra dims, GeoTIFF CRS) and the 17.85 M-point tile the records are identical
field by field to the Python writer's output from the same Rust compute result, with the same octree (107 and 802
nodes, same depth/root/centre/half-size); both files load in copclib and laspy.

Measured on the 17.85 M-point tile (16 logical cores), COPC write only: Python 10.0-10.7 s, Rust 1.93 s (prepare 0.29 s,
octree + compression 1.48 s, finish 0.15 s), ~5.3x faster; output size 206.50 MB vs 206.51 MB. End to end (`--no-tiling`):
python engine 47.7 s; rust compute + Python writer 23.7-25.1 s; all-Rust 12.4 s (two runs, 11.4 s inside fcproto).
Rust process peak RSS 2.25 GB (raw records kept) vs 1.8 GB with the dump path. Auto mode used to tile this file into 63
`fcproto` calls (170 s); with `--engine rust` it now stays in-core unless the file does not fit in memory.
