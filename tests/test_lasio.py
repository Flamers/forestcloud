import os
import numpy as np
import pytest
import laspy
import copclib as copc

from forestcloud import lasio
from forestcloud.cloud import PointCloud
from forestcloud.config import Config


def _make_las(path, n, pdrf=3, seed=0, extra=False):
    rng = np.random.default_rng(seed)
    hdr = laspy.LasHeader(point_format=pdrf, version="1.2" if pdrf < 6 else "1.4")
    hdr.scales = [0.01, 0.01, 0.01]
    hdr.offsets = [1000.0, 2000.0, 0.0]
    if extra:
        hdr.add_extra_dim(laspy.ExtraBytesParams("treeID", np.int32))
    las = laspy.LasData(hdr)
    las.x = 1000 + rng.uniform(0, 120, n)
    las.y = 2000 + rng.uniform(0, 80, n)
    las.z = rng.uniform(0, 40, n)
    las.classification = rng.integers(0, 6, n).astype(np.uint8)
    las.return_number = rng.integers(1, 4, n).astype(np.uint8)
    las.number_of_returns = np.full(n, 3, np.uint8)
    las.intensity = rng.integers(0, 60000, n).astype(np.uint16)
    if "gps_time" in las.point_format.dimension_names:
        las.gps_time = rng.uniform(1e5, 1e6, n)
    if "red" in las.point_format.dimension_names:
        las.red = rng.integers(0, 65535, n).astype(np.uint16)
    if extra:
        las.treeID = rng.integers(0, 99, n).astype(np.int32)
    las.write(str(path))
    return path


def _check_roundtrip(src_pc, out, with_hag=True):
    r = laspy.read(str(out))
    assert r.header.point_count == len(src_pc) == len(r.points)
    key_s = np.lexsort((src_pc.rec["gps_time"], src_pc.rec["Z"], src_pc.rec["Y"], src_pc.rec["X"]))
    a = r.points.array
    key_r = np.lexsort((a["gps_time"], a["Z"], a["Y"], a["X"]))
    for f in ("X", "Y", "Z", "classification", "gps_time", "intensity", "bit_fields"):
        assert np.array_equal(src_pc.rec[f][key_s], a[f][key_r]), f
    if with_hag:
        assert "HeightAboveGround" in [d.name for d in r.header.point_format.extra_dimensions]
        assert np.array_equal(np.asarray(r["HeightAboveGround"])[key_r], src_pc.hag[key_s])
    rd = copc.FileReader(str(out))
    assert rd.ValidateSpatialBounds(False)
    nodes = rd.GetAllNodes()
    assert sum(n.point_count for n in nodes) == len(src_pc)
    pts = rd.GetAllPoints()                      # decodes every node through copclib
    assert len(pts.x) == len(src_pc)
    return r, rd, nodes


@pytest.mark.parametrize("n", [1000, 70_000, 250_000])
def test_multinode_roundtrip_pdrf6(tmp_path, n):
    """Regression: >LEAF_CAP points (multi-node octree) must re-read with laspy AND copclib."""
    p = _make_las(tmp_path / "a.las", n, pdrf=6)
    pc = lasio.read_laz(p, Config())
    pc.hag = (pc.z * 0.5).astype(np.float32)
    out = tmp_path / "a.copc.laz"
    lasio.write_copc(pc, out, Config())
    _, rd, nodes = _check_roundtrip(pc, out)
    if n > lasio.LEAF_CAP:
        assert len(nodes) > 1
    assert not [f for f in os.listdir(tmp_path) if ".tmp" in f]
    # laspy COPC reader works too
    with laspy.CopcReader.open(str(out)) as cr:
        assert len(cr.query()) == n


@pytest.mark.parametrize("pdrf", [0, 1, 2, 3])
def test_pdrf_conversion(tmp_path, pdrf):
    p = _make_las(tmp_path / "o.las", 5000, pdrf=pdrf, extra=True)
    src = laspy.read(str(p))
    pc = lasio.read_laz(p, Config())
    assert pc.rec.dtype.names[:3] == ("X", "Y", "Z") and "classification_flags" in pc.rec.dtype.names
    assert np.array_equal(pc.classification, src.classification)
    assert np.array_equal(pc.return_number, src.return_number)
    assert np.array_equal(pc.number_of_returns, src.number_of_returns)
    assert np.allclose(pc.xyz, np.column_stack((src.x, src.y, src.z)))
    if "red" in src.point_format.dimension_names:
        assert np.array_equal(pc.rec["red"], src.red)
    assert np.array_equal(pc.rec["treeID"], src.treeID)
    pc.hag = np.full(len(pc), 2.0, np.float32)
    out = tmp_path / "o.copc.laz"
    lasio.write_copc(pc, out, Config())
    r = laspy.read(str(out))
    assert r.header.point_format.id == (7 if "red" in src.point_format.dimension_names else 6)
    assert sorted(np.asarray(r.treeID)) == sorted(src.treeID)
    assert set(np.asarray(r["HeightAboveGround"])) == {2.0}
    assert copc.FileReader(str(out)).ValidateSpatialBounds(False)


def test_chunks_probe_bounds(tmp_path):
    p = _make_las(tmp_path / "c.las", 30_000, pdrf=3)
    info = lasio.probe_laz(p)
    assert info["count"] == 30_000 and info["pdrf"] == 3
    chunks = list(lasio.iter_laz_chunks(p, Config(), 7000))
    assert [len(c) for c in chunks] == [7000] * 4 + [2000]
    full = lasio.read_laz(p)
    assert np.array_equal(np.concatenate([c.rec for c in chunks]), full.rec)
    sub = lasio.read_laz_bounds(p, (1000, 2000, 1060, 2040), Config(), chunk_points=7000)
    m = (full.x >= 1000) & (full.x < 1060) & (full.y >= 2000) & (full.y < 2040)
    assert len(sub) == m.sum()


def test_streaming_writer_and_spill(tmp_path):
    p = _make_las(tmp_path / "s.las", 200_000, pdrf=6)
    full = lasio.read_laz(p)
    full.hag = np.arange(len(full), dtype=np.float32)
    out = tmp_path / "s.copc.laz"
    with lasio.CopcWriter(out, Config(), tmp_dir=str(tmp_path), spill_bytes=1 << 20) as w:   # forces spill
        for lo in range(0, len(full), 30_000):
            w.add(full.select(slice(lo, lo + 30_000)))
    _check_roundtrip(full, out)
    assert not [f for f in os.listdir(tmp_path) if f.startswith("fcspill") or ".tmp" in f]


def test_writer_abort_leaves_nothing(tmp_path):
    p = _make_las(tmp_path / "x.las", 2000, pdrf=6)
    pc = lasio.read_laz(p)
    out = tmp_path / "x.copc.laz"
    with pytest.raises(RuntimeError):
        with lasio.CopcWriter(out, Config(), tmp_dir=str(tmp_path)) as w:
            w.add(pc)
            raise RuntimeError("boom")
    assert os.listdir(tmp_path) == ["x.las"]


def test_no_hag_dim(tmp_path):
    p = _make_las(tmp_path / "n.las", 3000, pdrf=6)
    pc = lasio.read_laz(p)
    out = tmp_path / "n.copc.laz"
    lasio.write_copc(pc, out, Config(write_hag_extradim=False))
    r = laspy.read(str(out))
    assert len(r.points) == 3000 and not list(r.header.point_format.extra_dimensions)
    assert copc.FileReader(str(out)).ValidateSpatialBounds(False)
