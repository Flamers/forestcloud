import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))


def make_laz(path, n=60_000, extent=600.0, seed=0, pdrf=6):
    import laspy
    rng = np.random.default_rng(seed)
    hdr = laspy.LasHeader(point_format=pdrf, version="1.4")
    hdr.scales = np.array([0.01, 0.01, 0.01])
    hdr.offsets = np.array([1000.0, 2000.0, 0.0])
    las = laspy.LasData(hdr)
    las.x = 1000.0 + rng.uniform(0, extent, n)
    las.y = 2000.0 + rng.uniform(0, extent, n)
    las.z = rng.uniform(0, 40, n)
    las.classification = rng.choice([1, 2, 7], n, p=[0.8, 0.15, 0.05]).astype(np.uint8)
    las.write(str(path))
    return path


@pytest.fixture
def fake_stages(monkeypatch):
    monkeypatch.setenv("FORESTCLOUD_STAGE_MODULE", "fake_stages")
    return "fake_stages"


@pytest.fixture
def small_laz(tmp_path):
    return make_laz(tmp_path / "small.laz")


FT = 0.3048006096012192
FEET_WKT = ('PROJCS["NAD83 / Washington North (ftUS)",GEOGCS["NAD83",DATUM["North_American_Datum_1983",'
            'SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
            'PROJECTION["Lambert_Conformal_Conic_2SP"],UNIT["US survey foot",0.3048006096012192]]')


def feet_header(pdrf=6):
    """LAS 1.4 header whose CRS WKT says US survey feet (like the USGS tiles)."""
    import laspy
    hdr = laspy.LasHeader(point_format=pdrf, version="1.4")
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.offsets = np.array([0.0, 0.0, 0.0])
    hdr.vlrs.append(laspy.VLR(user_id="LASF_Projection", record_id=2112, description="wkt",
                              record_data=FEET_WKT.encode()))
    return hdr


def make_feet_laz(path, n=80_000, extent_m=120.0, seed=0, canopy_ft=30.0):
    """Synthetic forest tile in feet: flat ground at z=100 ft (class 2) + canopy returns up to ``canopy_ft`` above."""
    import laspy
    rng = np.random.default_rng(seed)
    hdr = feet_header()
    las = laspy.LasData(hdr)
    ext = extent_m / FT
    las.x = 5000.0 + rng.uniform(0, ext, n)
    las.y = 7000.0 + rng.uniform(0, ext, n)
    ground = rng.random(n) < 0.4
    las.z = np.where(ground, 100.0 + rng.normal(0, 0.01, n), 100.0 + rng.uniform(1.0, canopy_ft, n))
    las.classification = np.where(ground, 2, 1).astype(np.uint8)
    las.write(str(path))
    return path
