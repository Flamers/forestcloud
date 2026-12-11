# forestcloud

Parallel point-cloud cleaning for large-scale forestry data: `.laz` in, `.copc.laz` out.

Per file it: drops noise classes (7/18), finds missed noise and missed ground, computes height above the true ground
surface (TIN of ground points, never a plane), clips to -5..360 m, thins redundant points (default 1 point per cm^3, tunable),
and writes COPC. A separate detector flags likely large stems/trunks for human validation. Files run in parallel with
memory-aware scheduling, tiling for files bigger than RAM, and `--shard i/n` for multi-machine use.

```
pip install -e .
forestcloud run IN1.laz IN2.laz -o OUT_DIR
forestcloud run IN.laz -o OUT_DIR --engine rust   # Rust compute (build rust-proto first)
forestcloud inspect FILE.laz
```

Two engines, chosen with `--engine python|rust` (default `python`). Both produce the same `.copc.laz` and both work with tiling.
The Rust engine (`fcproto`) computes and, for whole files, writes the COPC itself (`--copc-writer auto|rust|python`).
On a 17.85 M-point airborne tile: python engine 48 s, rust compute + Python writer 24 s, all-Rust 12 s (COPC write 10 s -> 1.9 s).

- `src/forestcloud/` - Python implementation (laspy, numpy, scipy, numba)
- `docs/RUNNING.md` - usage and tuning; `docs/SPEC.md` - build spec; `docs/RUST_DESIGN.md` - Rust design, prototype benchmarks
- `rust-proto/` - Rust port of all cleaning stages (read, noise, ground/HAG, stems, thinning) as the `fcproto` binary: `cargo build --release` there; found via `$FORESTCLOUD_RUST_BIN`, `PATH` or `rust-proto/target/release`. Also writes the COPC (`--copc`); tiled runs still merge with the Python writer
- Tests: `python -m pytest -q` (set `FORINSTANCE_DIR` to the FOR-instance dataset root to include its real-data test)

Status: working prototype. See `docs/RUST_DESIGN.md` for measured results and known limitations.

Licensed under the Apache License 2.0 - see [LICENSE](LICENSE). Copyright 2026 Flamers.
