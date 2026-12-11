# forestcloud – build spec (v1, Python)

Goal: `*.laz` in -> `*.copc.laz` out, many files in parallel.
Per-file stages, in order:
1. read  2. drop noise classes  3. find missed noise  4. ground model + find missed ground
5. height above ground (HAG)  6. clip HAG to [-5, 360] m  7. dynamic thinning  8. write COPC
Plus: stem/trunk candidate detector (separate output, for human validation).

## Data container (src/forestcloud/cloud.py – owned by IO agent, others import it)
```python
@dataclass
class PointCloud:
    rec: np.ndarray          # numpy structured array = raw LAS point record (all original dims, native dtype)
    header: "laspy.LasHeader"  # scales/offsets/CRS/VLRs of the source
    hag: np.ndarray | None = None   # float32, same length as rec, NaN until computed
    # properties (read-only views/computed, float64): x, y, z  (scaled real coordinates)
    # classification -> rec["classification"] (uint8, writable view)
    def __len__(self); def select(self, mask_or_idx) -> "PointCloud"   # new PointCloud, hag sliced too
    @property xyz -> (N,3) float64
```
All stage functions are PURE w.r.t. file system, take/return PointCloud + a small stats dict, and are
picklable/top-level (they run in worker processes).

## Config (src/forestcloud/config.py – IO agent)
`@dataclass(frozen=True) class Config` with defaults:
- noise_classes=(7,18)   # configurable: FOR-instance uses ground=2, 4=stem (so run it with noise_classes=())
- ground_class=2         # FOR-instance also uses 2 (terrain)
- detect_missed_noise=True, noise_k=8, noise_std_ratio=3.0 (statistical outlier), noise_voxel_m=1.0
  (isolated-voxel test) – exact meaning in noise.py docstring
- detect_missed_ground=True, ground_grid_m=1.0, ground_tol_m=0.15 (unclassified/veg pts within tol of
  ground surface get relabelled to ground_class)
- hag_min=-5.0, hag_max=360.0
- thin_voxel_cm=1.0 (default: keep >=1 point per cm^3 occupied voxel = remove redundancy only), thin_mode="uniform"|"adaptive",
  thin_adaptive_max_cm=10.0, thin_ground_cm=None (optional coarser voxel for ground), thin_keep_classes=()
- copc_point_format=6 (6/7/8 – 7/8 if RGB present), write_hag_extradim=True
- stems_enable=True, stem_* tunables (see stems.py)
Config has `from_dict`, `to_dict`; CLI maps flags onto it.

## Module contracts (signatures are FIXED; add optional kwargs only)
cloud.py / lasio.py  (IO agent)
- `read_laz(path, cfg) -> PointCloud`
- `write_copc(pc: PointCloud, path, cfg) -> None`  # valid COPC 1.0 (LAS 1.4, PDRF 6/7/8), keeps all original
  dims + extra-byte dim "HeightAboveGround" float32; atomic write (tmp then rename). Library: copclib.
  Must verify result re-opens with laspy AND copclib and that point count/xyz round-trip.
- `convert_pdrf(...)` helper if source PDRF<6 (0-5 -> 6/7/8: keep RGB, gps_time, return info; scan angle rank->scan angle).
noise.py (NOISE/GROUND agent)
- `drop_noise_classes(pc, cfg) -> (pc, stats)`
- `find_missed_noise(pc, cfg) -> (pc, stats)`   # statistical + isolated-voxel; removes (does NOT only flag) points; stats counts
ground.py (NOISE/GROUND agent)
- `build_ground_surface(pc, cfg) -> GroundSurface` # true terrain from ground-class pts: TIN/natural-neighbour-ish
  linear interpolation (scipy Delaunay/LinearNDInterpolator or gridded min + IDW) with nearest fallback outside hull;
  if too few ground pts (<~50) fall back to lowest-percentile grid; NEVER a single best-fit plane.
- `find_missed_ground(pc, surface, cfg) -> (pc, surface, stats)` # relabel to ground_class, rebuild surface once
- `GroundSurface.height_at(x, y) -> float32 array`
- `compute_hag(pc, surface) -> pc` (sets pc.hag = z - surface.height_at(x,y))
- `clip_hag(pc, cfg) -> (pc, stats)`   # keep hag_min <= hag <= hag_max
thin.py (THIN agent)
- `thin_cloud(pc, cfg) -> (pc, stats)` # integer voxel hashing (sort-based, int64 keys, no python loops),
  uniform and adaptive modes (adaptive: voxel grows with local redundancy e.g. planarity/ground/open-sky, capped
  at thin_adaptive_max_cm; never thins below cfg.thin_voxel_cm). Representative = point closest to voxel centroid
  (deterministic ties). Keep priority: never merge across ground/non-ground; thin_keep_classes pass through untouched.
  Must be numba- or numpy-vectorised; benchmark on 5M+ pts.
stems.py (STEM agent)
- `detect_stems(pc, cfg) -> list[StemCandidate]` and `write_candidates(cands, path_prefix, crs_wkt)`
  StemCandidate: id, x, y, z_base, height_extent, dbh_m, n_points, circle_fit_rmse, arc_coverage (0..1), score (0..1).
  Approach: HAG slice (default 0.5–3.0 m) -> 2D voxel/raster density -> cluster -> per-height-bin circle fit
  (algebraic/Taubin + RANSAC) -> verticality across bins -> score. Large stems: dbh >= stem_min_dbh_m (default 0.30).
  Outputs for human validation: `<name>.stems.csv`, `<name>.stems.geojson` (points, CRS-agnostic props),
  and `<name>.stems.review.laz` containing only points within each candidate cylinder with candidate id in point_source_id.
  Validate against FOR-instance labels (class 4 = stem there): report precision/recall of candidate vs treeID stems.
pipeline.py / parallel.py / cli.py (RUNNER agent)
- `process_file(in_path, out_path, cfg) -> dict` run all stages, per-stage wall time + counts + peak RSS, never raises (returns {"status":"error",...}).
- `run_batch(inputs, out_dir, cfg, workers=None, mem_budget_gb=None, overwrite=False) -> report dict`
  ProcessPoolExecutor("spawn"), largest files first, worker count = min(cpus, floor(mem_budget / est_mem_per_file)),
  est from file size * expansion factor learnt from first completed files; set OMP/NUMBA/MKL threads=1 inside workers;
  skip existing outputs (resume), atomic outputs, JSON batch report (per-file + totals + points/sec), live progress line.
- CLI `forestcloud run IN... -o OUT [--workers N] [--voxel-cm 1.0] [--thin-mode] [--noise-classes 7,18] [--ground-class 2] [--no-stems] ...`
  also `forestcloud inspect FILE` (class histogram, bounds, PDRF) and `forestcloud bench`.
  Runner agent codes against the signatures above (stubs allowed until the other modules land; replace stubs by imports).

## Test data (read-only; DO NOT modify; run python with -I)
- Large airborne (LAZ, ASPRS classes): <testdata>/usgs-olympic/*.laz  (more arriving slowly; a
  file whose size is still growing or that fails to open is a partial download – skip it)
- Labelled, tiny plots (LAS, FOR-instance; class 2=terrain, 4=stem, ...; treeID):
  <testdata>/for-instance\{NIBIO,CULS,...}\*.las
Scratch/outputs go to <repo>/work/ (git-ignored), never into the data dirs.

## Rules for agents
- Own ONLY your listed files (+ your tests/test_<module>.py). Do not edit others' files; if you need an interface change, say so in your final report.
- Install is `pip install -e .` already done by lead; run tests with `python -I -m pytest tests/test_<yours>.py`.
- Real-data checks required, not just synthetic. Report measured numbers (points in/out, seconds, MB).
- Python 3.12, Windows, 16 logical CPUs, 15.7 GB RAM. No PDAL. copclib/laspy/numba/scipy installed.
- Final report <= 250 words: what exists, how verified, measured perf, known limits.

## Addendum (lead): canonical record layout
`config.py` and `cloud.py` already exist (lead wrote them; IO agent may extend cloud.py compatibly).
`PointCloud.rec` MUST always be in the LAS 1.4 PDRF 6/7/8 raw layout (laspy `points.array`), so that fields
`X,Y,Z,intensity,return_number? ...,classification,scan_angle,user_data,point_source_id,gps_time[,red,green,blue]`
are directly addressable by name (classification is an 8-bit field, flags separate). `read_laz` converts PDRF 0-5 on read.
Because bit-packed fields (return_number/number_of_returns share a byte in laspy's raw array) are not directly addressable,
other agents needing them must use the helper `PointCloud`-level accessors added by the IO agent:
`pc.return_number`, `pc.number_of_returns` (uint8 arrays). IO agent: add these.

## Addendum 2 (lead, user requirement): NOT limited by this machine's specs
The 16 CPU / 15.7 GB figures are only the dev box. Nothing may hard-code them. Required:
1. Resources are discovered at runtime (os.cpu_count / psutil, cgroup/container limits, Slurm env) and overridable
   (--workers, --mem-budget-gb, --threads-per-file). Same code must work on a 4-core laptop and a 128-core/1 TB node.
2. Memory per file is BOUNDED, independent of file size: any stage must work on a file bigger than RAM.
   -> Out-of-core path: read LAZ in chunks (laspy chunk_iterator), spill/process in spatial tiles with a buffer
   (default 20 m, configurable) so edge effects (ground surface, outlier detection, stems) are correct, stitch results
   by dropping buffer points, write COPC from tile pieces (copclib node-wise). In-core fast path is used only when
   estimated peak (file points x bytes/pt x expansion) fits the per-worker budget; otherwise auto-switch to tiled mode.
3. Scheduling is two-level and adaptive: many small files -> one worker per file; few/huge files -> fewer files at once
   with multiple tiles of the same file processed in parallel. Worker count = f(cpus, mem budget, measured per-file RSS),
   never a constant. Work-stealing granularity = tile, so one giant file still uses all cores.
4. No algorithm may be O(N^2) or need all points in one KD-tree for unbounded N; use tile-local structures.
5. Distributed-ready: `forestcloud run --shard i/n` (deterministic file partition) so many machines/Slurm array jobs
   can share a directory; outputs atomic & idempotent so reruns/resume are safe. Temp/spill dir configurable (--tmp-dir).
6. Tests must include a forced low-memory run (e.g. --mem-budget-gb 0.5 on a 150 MB tile) proving tiled mode gives
   output equivalent to in-core (same point count within buffer-edge tolerance, HAG diff small), plus a scaling bench
   across worker counts. Report peak RSS to show boundedness.

## Addendum 3 (integration): units
All user-facing lengths are METRES (thinning voxel in cm): voxel, buffer, tile edge, ground grid/tolerance, noise
voxel, HAG limits, stem dbh/height.  Each stage converts to the file's CRS unit (`cloud.unit_scales(header)` /
`ground.crs_units`: US survey foot = 0.3048006 m) once and works consistently; the HAG extra dimension is always
metres.  Stem x/y/z_base are in file-native units, dbh/height in metres.
