"""Pipeline configuration (single frozen dataclass, picklable)."""
from __future__ import annotations
from dataclasses import dataclass, asdict, fields


@dataclass(frozen=True)
class Config:
    # classification conventions (ASPRS defaults; FOR-instance: ground=2, noise_classes=() - its class 4 is stem)
    # ALL lengths below are metres (thin_voxel_cm: cm) whatever the CRS unit; stages convert to native units
    noise_classes: tuple = (7, 18)
    ground_class: int = 2
    # missed-noise detection
    detect_missed_noise: bool = True
    noise_k: int = 8
    noise_std_ratio: float = 3.0
    noise_voxel_m: float = 1.0
    # ground / missed ground
    detect_missed_ground: bool = True
    ground_grid_m: float = 1.0
    ground_tol_m: float = 0.15
    # height clip (metres above true ground)
    hag_min: float = -5.0
    hag_max: float = 360.0
    # thinning
    thin_voxel_cm: float = 1.0
    thin_mode: str = "uniform"          # "uniform" | "adaptive"
    thin_adaptive_max_cm: float = 10.0
    thin_ground_cm: float | None = None
    thin_keep_classes: tuple = ()
    # compute engine: "python" (default; tiling, any size) or "rust" (fcproto binary; in-core only, ~4x faster)
    engine: str = "python"
    # COPC writer for engine="rust": "auto" (Rust, falling back to Python for unsupported inputs), "rust" or "python"
    copc_writer: str = "auto"
    # output
    copc_point_format: int = 6
    write_hag_extradim: bool = True
    # stems
    stems_enable: bool = True
    stem_slice_min_m: float = 0.5
    stem_slice_max_m: float = 3.0
    stem_min_dbh_m: float = 0.30
    stem_max_dbh_m: float = 3.0
    stem_min_score: float = 0.4
    # stems (STEM agent, appended): see stems.py
    stem_bin_m: float = 0.5
    stem_cell_m: float = 0.03
    stem_min_bins: int = 3
    stem_min_arc: float = 0.30
    stem_min_ring_pts: int = 12
    stem_track_max_m: float = 12.0
    stem_hough_min: float = 0.22
    stem_max_lean_deg: float = 15.0
    stem_review_max_pts: int = 20000
    stem_multipass: bool = True
    stem_hough_min_b: float = 0.15
    stem_cell_b_m: float = 0.05
    stem_min_cont: float = 0.5
    stem_min_cont_b: float = 0.7
    stem_b_max_interior: float = 0.30
    stem_b_min_arc: float = 0.40
    stem_gate_pts: float = 14.0
    stem_gate_pts_b: float = 24.0
    stem_gate_vert_pts: float = 8.0
    stem_b_max_dbh_m: float = 1.2
    stem_min_pts_per_arc_m: float = 25.0
    stem_col_min_pts: float = 8.0     # airborne prefilter: >=3 HAG bins with >= this many pts in a 0.75 m block (0 = off)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        d = dict(d)
        for k in ("noise_classes", "thin_keep_classes"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)
