"""PointCloud container shared by all stages."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def unit_scales(header) -> tuple[float, float]:
    """(metres per horizontal CRS unit, metres per vertical CRS unit) of a LAS header (1, 1 if unknown).

    Every user-facing length (thinning voxel in cm, buffer / tile edge / grid / tolerances in m) is in METRES
    and converted to the file's native units once with this helper: ``native = metres / scale``.  HAG is always
    stored in metres.  USGS tiles are typically in US survey feet (0.3048006 m).
    """
    from .ground import crs_units
    return crs_units(header)


@dataclass
class PointCloud:
    rec: np.ndarray                 # raw LAS point record (structured array, all original dims)
    header: object                  # laspy.LasHeader of source (scales/offsets/CRS/VLRs)
    hag: np.ndarray | None = None   # float32 height above ground, same length as rec

    @property
    def unit_scales(self) -> tuple[float, float]:
        return unit_scales(self.header)

    def __len__(self) -> int:
        return len(self.rec)

    @property
    def x(self):
        h = self.header
        return self.rec["X"].astype(np.float64) * h.scales[0] + h.offsets[0]

    @property
    def y(self):
        h = self.header
        return self.rec["Y"].astype(np.float64) * h.scales[1] + h.offsets[1]

    @property
    def z(self):
        h = self.header
        return self.rec["Z"].astype(np.float64) * h.scales[2] + h.offsets[2]

    @property
    def xyz(self) -> np.ndarray:
        return np.column_stack((self.x, self.y, self.z))

    @property
    def classification(self) -> np.ndarray:
        return self.rec["classification"]

    @property
    def return_number(self) -> np.ndarray:
        """uint8 return number (1..15); works for canonical PDRF 6/7/8 records."""
        return (self.rec["bit_fields"] & 0x0F).astype(np.uint8)

    @property
    def number_of_returns(self) -> np.ndarray:
        return (self.rec["bit_fields"] >> 4).astype(np.uint8)

    def select(self, sel) -> "PointCloud":
        """New cloud from boolean mask or integer index array (hag sliced alongside)."""
        return PointCloud(self.rec[sel], self.header,
                          None if self.hag is None else self.hag[sel])
