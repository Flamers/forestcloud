"""Deterministic, per-point stage doubles (so tiled and in-core results must agree exactly).

Selected with env FORESTCLOUD_STAGE_MODULE=fake_stages (inherited by spawned workers).
"""
import os
from types import SimpleNamespace

import numpy as np


class _Surface:
    def height_at(self, x, y):
        return (0.01 * np.asarray(x)).astype(np.float32)      # a plane: independent of which points are present


def _drop_noise(pc, cfg, core_bounds=None):
    keep = ~np.isin(pc.rec["classification"], cfg.noise_classes)
    return pc.select(keep), {"dropped": int((~keep).sum())}


def _missed_noise(pc, cfg, core_bounds=None):
    if os.environ.get("FAKE_NOISE_FAIL"):
        raise RuntimeError("boom in missed noise")
    return pc, {"removed": 0}


def _build_ground(pc, cfg, core_bounds=None):
    return _Surface()


def _missed_ground(pc, surface, cfg, core_bounds=None):
    return pc, surface, {"relabelled": 0}


def _hag(pc, surface, core_bounds=None):
    pc.hag = (pc.z - surface.height_at(pc.x, pc.y)).astype(np.float32)
    return pc


def _clip(pc, cfg, core_bounds=None):
    k = (pc.hag >= cfg.hag_min) & (pc.hag <= cfg.hag_max)
    return pc.select(k), {"clipped": int((~k).sum())}


def _thin(pc, cfg):
    return pc, {"thinned": 0}


class _Cand:
    def __init__(self, x, y):
        self.id, self.x, self.y = 0, float(x), float(y)


def _stems(pc, cfg, core_bounds=None):
    # one candidate per ~1/5000 of points, deterministic on the point's own coordinates
    X = pc.rec["X"]
    sel = np.nonzero(X % 5000 == 0)[0]
    out = [_Cand(pc.x[i], pc.y[i]) for i in sel]
    if core_bounds is not None:
        x0, y0, x1, y1 = core_bounds
        out = [c for c in out if x0 <= c.x < x1 and y0 <= c.y < y1]
    return out


def _write_candidates(cands, prefix, wkt):
    with open(prefix + ".stems.csv", "w") as f:
        f.write("id,x,y\n")
        for i, c in enumerate(cands):
            f.write(f"{i},{c.x},{c.y}\n")


def funcs():
    from forestcloud import lasio
    return SimpleNamespace(
        read_laz=lasio.read_laz, write_copc=lasio.write_copc,
        drop_noise_classes=_drop_noise, find_missed_noise=_missed_noise,
        build_ground_surface=_build_ground, find_missed_ground=_missed_ground,
        compute_hag=_hag, clip_hag=_clip, thin_cloud=_thin,
        detect_stems=_stems, write_candidates=_write_candidates)
