# forestcloud

Parallel point-cloud cleaning for large-scale forestry data: `.laz` in, `.copc.laz` out.

Per file it: drops noise classes (7/18), finds missed noise and missed ground, computes height above the true ground
surface (TIN of ground points, never a plane), clips to -5..360 m, thins redundant points (default 1 point per cm^3, tunable),
and writes COPC. A separate detector flags likely large stems/trunks for human validation. Files run in parallel with
memory-aware scheduling, tiling for files bigger than RAM, and `--shard i/n` for multi-machine use.

```
pip install -e .
forestcloud run IN1.laz IN2.laz -o OUT_DIR
forestcloud inspect FILE.laz
```

- `src/forestcloud/` - Python implementation (laspy, numpy, scipy, numba)
- `docs/RUNNING.md` - usage and tuning; `docs/SPEC.md` - build spec; `docs/RUST_DESIGN.md` - Rust design, prototype benchmarks
- `rust-proto/` - Rust port of the cleaning stages (read, noise, ground/HAG, stems, thinning); no COPC writer or tiling yet
- Tests: `python -m pytest -q` (set `FORINSTANCE_DIR` to the FOR-instance dataset root to include its real-data test)

Status: working prototype. See `docs/RUST_DESIGN.md` for measured results and known limitations.

Licensed under the Apache License 2.0 - see [LICENSE](LICENSE). Copyright 2026 Flamers.
