"""LAZ/LAS reading (canonical PDRF 6/7/8 layout), chunked reading and COPC writing.

Canonical layout
----------------
``PointCloud.rec`` is always laspy's raw record layout of PDRF 6, 7 or 8 (+ the source's extra-byte dims as trailing
fields).  Source PDRF 0-5 (and 9/10) are converted on read (see :func:`convert_pdrf`).

COPC writer
-----------
copclib's Python binding cannot describe a float32 extra-byte dimension (``EbField`` is opaque), so the file is
written with ``n`` uint8 placeholder extra-byte fields and the extra-bytes VLR is rewritten in place afterwards
(padding VLR fills the slack, so every absolute offset stays valid).  The octree is built by this module (sort on a
21-bit/axis Morton code, LOD by a 128^3 sub-grid per node, as PDAL/untwine do) and nodes are streamed into
``copclib.FileWriter.AddNode``; the point record bytes are produced per node, so no second full copy exists.

Memory of the writer: record data are held in RAM only up to ``spill_bytes`` (default 256 MiB), then spilled to a
temp file (np.memmap, pages are reclaimable).  Finalisation keeps an in-RAM *index* of ~24 B/point (Morton code,
sort order, sorted code) plus ~40 B/point of transient arrays on the first (largest) octree level, i.e. roughly
60-90 B/point peak (31 M-point tile: ~2.9 GB RSS measured, ~1 GB of that is reclaimable memmap pages).  Out-of-core
for the records, NOT for the index: a 1 G-point COPC would need ~70 GB RAM, so larger inputs must be split into
several COPC files upstream (tile-level), as the tiled pipeline does.  Compression is serial by default
(set ``FORESTCLOUD_COPC_WORKERS=N`` or ``workers=`` for a process pool; leave at 1 when already inside a worker).
"""
from __future__ import annotations

import os
import struct
import tempfile
import uuid

import numpy as np

from .cloud import PointCloud
from .config import Config

__all__ = ["probe_laz", "read_laz", "iter_laz_chunks", "read_laz_bounds", "write_copc", "CopcWriter",
           "convert_pdrf", "HAG_NAME"]

HAG_NAME = "HeightAboveGround"
_BASE_NAMES = {"X", "Y", "Z", "intensity", "bit_fields", "classification_flags", "classification", "user_data",
               "scan_angle", "point_source_id", "gps_time", "red", "green", "blue", "nir",
               # legacy names
               "raw_classification", "scan_angle_rank"}
_DT_CODE = {"u1": 1, "i1": 2, "u2": 3, "i2": 4, "u4": 5, "i4": 6, "u8": 7, "i8": 8, "f4": 9, "f8": 10}


# --------------------------------------------------------------------------------------------- probing
def probe_laz(path) -> dict:
    """Cheap header probe: count, bounds, pdrf, file size (no point decompression)."""
    import laspy
    with laspy.open(str(path)) as r:
        h = r.header
        return {"path": str(path), "count": int(h.point_count), "pdrf": int(h.point_format.id),
                "version": str(h.version), "size_bytes": os.path.getsize(path),
                "mins": [float(v) for v in h.mins], "maxs": [float(v) for v in h.maxs],
                "bounds": (float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]), float(h.maxs[1])),
                "scales": [float(v) for v in h.scales], "offsets": [float(v) for v in h.offsets],
                "extra_dims": [d.name for d in h.point_format.extra_dimensions]}


# --------------------------------------------------------------------------------------------- conversion
def _target_pdrf(src_id: int) -> int:
    return {0: 6, 1: 6, 2: 7, 3: 7, 4: 6, 5: 7, 6: 6, 7: 7, 8: 8, 9: 6, 10: 8}[src_id]


def _extra_fields(dtype: np.dtype):
    return [(n, dtype.fields[n][0]) for n in dtype.names if n not in _BASE_NAMES]


def _canon_dtype(pdrf: int, extras) -> np.dtype:
    import laspy
    base = laspy.PointFormat(pdrf).dtype()
    return np.dtype(list(base.descr) + [(n, dt) for n, dt in extras])


def convert_pdrf(arr: np.ndarray, src_pdrf: int) -> np.ndarray:
    """Convert a laspy raw record array of PDRF 0-5 / 9 / 10 to canonical 6/7/8 (RGB, gps_time, return info,
    flags, scan angle rank -> scan angle (0.006 deg), extra bytes kept).  PDRF 6/7/8 returned unchanged."""
    if src_pdrf in (6, 7, 8):
        return arr
    tgt = _target_pdrf(src_pdrf)
    out = np.zeros(len(arr), dtype=_canon_dtype(tgt, _extra_fields(arr.dtype)))
    names = arr.dtype.names
    for n in ("X", "Y", "Z", "intensity", "user_data", "point_source_id", "red", "green", "blue", "gps_time"):
        if n in names and n in out.dtype.names:
            out[n] = arr[n]
    for n, _ in _extra_fields(arr.dtype):
        out[n] = arr[n]
    if src_pdrf <= 5:
        bf = arr["bit_fields"]
        out["bit_fields"] = (bf & 0x07) | (((bf >> 3) & 0x07) << 4)          # return no / number of returns
        rc = arr["raw_classification"]
        out["classification"] = rc & 0x1F
        # flags nibble: synthetic(b0) key-point(b1) withheld(b2) overlap(b3) | scanner ch(b4-5) | dir(b6) edge(b7)
        fl = ((rc >> 5) & 0x07).astype(np.uint8)
        fl |= (((bf >> 6) & 1) << 6).astype(np.uint8)
        fl |= (((bf >> 7) & 1) << 7).astype(np.uint8)
        out["classification_flags"] = fl
        out["scan_angle"] = np.rint(arr["scan_angle_rank"].astype(np.float32) / 0.006).astype(np.int16)
    else:  # 9/10 (wave packets dropped)
        for n in ("bit_fields", "classification_flags", "classification", "scan_angle"):
            out[n] = arr[n]
        if "nir" in names and "nir" in out.dtype.names:
            out["nir"] = arr["nir"]
    return out


def _canon(arr: np.ndarray, pdrf: int) -> np.ndarray:
    if pdrf in (6, 7, 8):
        return arr
    return convert_pdrf(arr, pdrf)


# --------------------------------------------------------------------------------------------- reading
def read_laz(path, cfg: Config | None = None) -> PointCloud:
    """Read a LAS/LAZ fully into memory as a canonical PointCloud (one copy of the records)."""
    import laspy
    las = laspy.read(str(path))
    pdrf = int(las.header.point_format.id)
    rec = _canon(las.points.array, pdrf)
    hdr = las.header
    del las
    return PointCloud(rec, hdr)


def iter_laz_chunks(path, cfg: Config | None = None, chunk_points: int = 4_000_000):
    """Yield PointClouds of at most ``chunk_points`` points in file order; memory bounded by the chunk."""
    import laspy
    with laspy.open(str(path)) as r:
        hdr = r.header
        pdrf = int(hdr.point_format.id)
        for pts in r.chunk_iterator(int(chunk_points)):
            yield PointCloud(_canon(pts.array, pdrf), hdr)


def read_laz_bounds(path, bounds, cfg: Config | None = None, chunk_points: int = 4_000_000) -> PointCloud:
    """Points with xmin<=x<xmax and ymin<=y<ymax (``bounds=(xmin,ymin,xmax,ymax)``); streams the file."""
    xmin, ymin, xmax, ymax = bounds
    parts, hdr = [], None
    for pc in iter_laz_chunks(path, cfg, chunk_points):
        hdr = pc.header
        x, y = pc.x, pc.y
        m = (x >= xmin) & (x < xmax) & (y >= ymin) & (y < ymax)
        if m.any():
            parts.append(pc.rec[m])
    if hdr is None:
        import laspy
        with laspy.open(str(path)) as r:
            hdr = r.header
        import laspy as _l
        return PointCloud(np.zeros(0, dtype=_canon_dtype(_target_pdrf(int(hdr.point_format.id)), [])), hdr)
    rec = np.concatenate(parts) if parts else pc.rec[:0]
    return PointCloud(rec, hdr)


# --------------------------------------------------------------------------------------------- COPC helpers
def _spread(v):
    v = v & np.uint64(0x1FFFFF)
    v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
    return v


def _morton_chunk(X, Y, Z, scales, offsets, cmin, inv):
    """21-bit/axis Morton codes of integer records (numba kernel when available; identical arithmetic to numpy)."""
    return _morton_nb(X, Y, Z, scales[0], scales[1], scales[2], offsets[0], offsets[1], offsets[2],
                      cmin[0], cmin[1], cmin[2], inv)


def _make_morton_nb():
    try:
        import numba as nb
    except ImportError:  # pragma: no cover
        return None

    @nb.njit(cache=True)
    def spread(v):
        v = v & np.uint64(0x1FFFFF)
        v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
        v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
        v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
        v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
        return v

    @nb.njit(cache=True)
    def kern(X, Y, Z, sx, sy, sz, ox, oy, oz, cx, cy, cz, inv):
        n = X.shape[0]
        out = np.empty(n, np.uint64)
        top = float((1 << 21) - 1)
        for i in range(n):
            qx = np.floor((np.float64(X[i]) * sx + ox - cx) * inv)
            qy = np.floor((np.float64(Y[i]) * sy + oy - cy) * inv)
            qz = np.floor((np.float64(Z[i]) * sz + oz - cz) * inv)
            qx = min(max(qx, 0.0), top)
            qy = min(max(qy, 0.0), top)
            qz = min(max(qz, 0.0), top)
            out[i] = spread(np.uint64(qx)) | (spread(np.uint64(qy)) << np.uint64(1)) | (spread(np.uint64(qz)) << np.uint64(2))
        return out
    return kern


_morton_nb = _make_morton_nb()


def _decode_cell(cc: int, d: int):
    x = y = z = 0
    for i in range(d):
        x |= ((cc >> (3 * i)) & 1) << i
        y |= ((cc >> (3 * i + 1)) & 1) << i
        z |= ((cc >> (3 * i + 2)) & 1) << i
    return x, y, z


def _wkt_of(header) -> str:
    try:
        for v in header.vlrs:
            if v.record_id == 2112 and v.user_id == "LASF_Projection":
                return bytes(v.record_data_bytes()).rstrip(b"\x00").decode("utf-8", "replace")
    except Exception:
        pass
    try:
        return header.parse_crs().to_wkt()
    except Exception:
        return ""


def _eb_descriptor(name: str, dt: np.dtype, src_structs: dict, scale_off=None) -> bytes:
    if name in src_structs:
        b = bytes(src_structs[name])
        if len(b) == 192:
            return b
    code = _DT_CODE[dt.str[1:]]
    return struct.pack("<2sBB32s4s24s24s24s24s24s32s", b"\0\0", code, 0, name.encode()[:32], b"\0" * 4,
                       b"\0" * 24, b"\0" * 24, b"\0" * 24, b"\0" * 24, b"\0" * 24, b"\0" * 32)


def _src_eb_structs(header) -> dict:
    out = {}
    try:
        for v in header.vlrs:
            if v.record_id == 4 and v.user_id == "LASF_Spec":
                for s in v.extra_bytes_structs:
                    nm = bytes(s.name).split(b"\0")[0].decode()
                    out[nm] = s
    except Exception:
        pass
    return out


def _patch_vlrs(path: str, descriptors: list[bytes], n_placeholder: int):
    """Replace the n_placeholder uint8 EB descriptors by ``descriptors`` keeping all offsets (padding VLR)."""
    with open(path, "r+b") as f:
        hdr = bytearray(f.read(375))
        hsize, = struct.unpack_from("<H", hdr, 94)
        point_off, nvlr = struct.unpack_from("<II", hdr, 96)
        f.seek(hsize)
        region = f.read(point_off - hsize)
        vlrs, pos = [], 0
        for _ in range(nvlr):
            h = bytearray(region[pos:pos + 54])
            ln, = struct.unpack_from("<H", h, 20)
            vlrs.append([h, bytearray(region[pos + 54:pos + 54 + ln])])
            pos += 54 + ln
        n_desc = len(descriptors)
        for h, p in vlrs:
            rid, = struct.unpack_from("<H", h, 18)
            uid = bytes(h[2:18]).split(b"\0")[0]
            if uid == b"LASF_Spec" and rid == 4:
                p[:] = b"".join(descriptors)
            elif uid == b"copc" and rid == 10000:                       # extents: 16 bytes per dimension
                drop = (n_placeholder - n_desc) * 16
                if drop > 0 and len(p) >= drop:
                    del p[len(p) - drop:]
            struct.pack_into("<H", h, 20, len(p))
        used = sum(54 + len(p) for _, p in vlrs)
        slack = (point_off - hsize) - used
        if slack:
            assert slack >= 54, slack
            h = bytearray(54)
            h[2:2 + 11] = b"forestcloud"
            struct.pack_into("<H", h, 18, 1)
            struct.pack_into("<H", h, 20, slack - 54)
            h[22:22 + 7] = b"padding"
            vlrs.append([h, bytearray(slack - 54)])
        blob = b"".join(bytes(h) + bytes(p) for h, p in vlrs)
        assert len(blob) == point_off - hsize
        f.seek(hsize)
        f.write(blob)
        struct.pack_into("<I", hdr, 100, len(vlrs))
        f.seek(0)
        f.write(hdr[:375])


def _patch_header(path: str, n: int, mins, maxs, by_return, rec_len: int):
    with open(path, "r+b") as f:
        f.seek(0)
        hdr = bytearray(f.read(375))
        struct.pack_into("<H", hdr, 105, rec_len)
        struct.pack_into("<I", hdr, 107, 0)                               # legacy count (0 for PDRF>=6)
        struct.pack_into("<5I", hdr, 111, 0, 0, 0, 0, 0)
        struct.pack_into("<6d", hdr, 179, maxs[0], mins[0], maxs[1], mins[1], maxs[2], mins[2])
        struct.pack_into("<Q", hdr, 247, n)
        struct.pack_into("<15Q", hdr, 255, *[int(v) for v in by_return])
        f.seek(0)
        f.write(hdr)


class _Store:
    """Record container: in-memory list of batches, spilled to a temp file past ``spill_bytes``."""

    def __init__(self, dtype, tmp_dir, spill_bytes):
        self.dtype, self.tmp_dir, self.spill = dtype, tmp_dir, spill_bytes
        self.mem, self.mem_bytes, self.fh, self.fname, self.n = [], 0, None, None, 0

    def add(self, arr):
        self.n += len(arr)
        if self.fh is None:
            self.mem.append(arr)
            self.mem_bytes += arr.nbytes
            if self.mem_bytes > self.spill:
                fd, self.fname = tempfile.mkstemp(prefix="fcspill_", suffix=".bin", dir=self.tmp_dir)
                self.fh = os.fdopen(fd, "wb")
                for a in self.mem:
                    self.fh.write(a.tobytes())
                self.mem, self.mem_bytes = [], 0
        else:
            self.fh.write(arr.tobytes())

    def array(self):
        if self.fh is None:
            return np.concatenate(self.mem) if len(self.mem) != 1 else self.mem[0]
        self.fh.close()
        self.fh = None
        return np.memmap(self.fname, dtype=self.dtype, mode="r", shape=(self.n,))

    def cleanup(self):
        try:
            if self.fh is not None:
                self.fh.close()
        finally:
            self.mem = []
            if self.fname and os.path.exists(self.fname):
                try:
                    os.remove(self.fname)
                except OSError:
                    pass  # memmap may still be open on Windows; leave to OS tmp cleanup


def _store_dtype(rec_dtype: np.dtype, cfg: Config, with_hag: bool) -> tuple[np.dtype, int, list]:
    """(out record dtype incl. HAG field, out pdrf, extras)"""
    names = rec_dtype.names
    need = 8 if "nir" in names else 7 if "red" in names else 6
    pdrf = max(need, int(getattr(cfg, "copc_point_format", 6)))
    if pdrf not in (6, 7, 8):
        raise ValueError(f"copc_point_format must be 6/7/8, got {pdrf}")
    extras = _extra_fields(rec_dtype)
    if with_hag:
        extras = extras + [(HAG_NAME, np.dtype("<f4"))]
    return _canon_dtype(pdrf, extras), pdrf, extras


def _fill(out: np.ndarray, rec: np.ndarray, hag: np.ndarray | None):
    for n in out.dtype.names:
        if n == HAG_NAME:
            out[n] = hag if hag is not None else np.float32("nan")
        elif n in rec.dtype.names:
            out[n] = rec[n]
    return out


class CopcWriter:
    """Streaming COPC writer: ``add(pc)`` batches (any order/tiles), ``close()`` builds the octree and writes.

    Atomic: data are written to ``<path>.tmp<uuid>`` and renamed on success; ``abort()`` / exceptions remove it.
    """

    def __init__(self, path, cfg: Config | None = None, header=None, tmp_dir=None, spill_bytes=256 << 20,
                 workers: int | None = None):
        self.path, self.cfg = str(path), cfg or Config()
        self.workers = workers
        self.header, self.tmp_dir, self.spill = header, tmp_dir, int(spill_bytes)
        self._store = None
        self._mins = np.full(3, np.iinfo(np.int64).max, np.int64)
        self._maxs = np.full(3, np.iinfo(np.int64).min, np.int64)
        self._by_ret = np.zeros(15, np.int64)
        self._closed = False

    def add(self, pc: PointCloud):
        if len(pc) == 0:
            return
        if self.header is None:
            self.header = pc.header
        has_hag = self.cfg.write_hag_extradim and pc.hag is not None
        if self._store is None:
            self._dtype, self._pdrf, self._extras = _store_dtype(pc.rec.dtype, self.cfg, has_hag)
            self._has_hag = has_hag
            self._store = _Store(self._dtype, self.tmp_dir, self.spill)
        out = _fill(np.empty(len(pc), self._dtype), pc.rec, pc.hag if self._has_hag else None)
        _acc_stats(out, self._mins, self._maxs, self._by_ret)
        self._store.add(out)

    def abort(self):
        self._closed = True
        if self._store:
            self._store.cleanup()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._store is None:
                raise ValueError("CopcWriter.close(): no points were added")
            arr = self._store.array()
            _write_octree(self.path, self.header, self.cfg, self._dtype, self._pdrf, self._extras, len(arr),
                          lambda lo, hi: (arr["X"][lo:hi], arr["Y"][lo:hi], arr["Z"][lo:hi]),
                          lambda idx: arr[idx],
                          self._mins, self._maxs, self._by_ret, workers=self.workers)
            del arr
        finally:
            self._store.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            self.close()
        else:
            self.abort()


def _acc_stats(a, mins, maxs, by_ret):
    for i, n in enumerate(("X", "Y", "Z")):
        c = a[n]
        mins[i] = min(mins[i], int(c.min()))
        maxs[i] = max(maxs[i], int(c.max()))
    by_ret += np.bincount(a["bit_fields"] & 0x0F, minlength=16)[1:16]


def write_copc(pc: PointCloud, path, cfg: Config | None = None) -> None:
    """Write a valid COPC 1.0 file (LAS 1.4, PDRF 6/7/8) with all original dims + HeightAboveGround float32.

    Atomic (tmp + rename).  No full second copy of the records is made (records are gathered per octree node)."""
    cfg = cfg or Config()
    if len(pc) == 0:
        raise ValueError("write_copc: empty point cloud")
    has_hag = cfg.write_hag_extradim and pc.hag is not None
    dtype, pdrf, extras = _store_dtype(pc.rec.dtype, cfg, has_hag)
    rec, hag = pc.rec, pc.hag
    mins = np.array([int(rec[n].min()) for n in ("X", "Y", "Z")], np.int64)
    maxs = np.array([int(rec[n].max()) for n in ("X", "Y", "Z")], np.int64)
    by_ret = np.zeros(15, np.int64)
    for lo in range(0, len(rec), 8_000_000):
        by_ret += np.bincount(rec["bit_fields"][lo:lo + 8_000_000] & 0x0F, minlength=16)[1:16]

    def gather(idx):
        return _fill(np.empty(len(idx), dtype), rec[idx], hag[idx] if has_hag else None)

    _write_octree(str(path), pc.header, cfg, dtype, pdrf, extras, len(rec),
                  lambda lo, hi: (rec["X"][lo:hi], rec["Y"][lo:hi], rec["Z"][lo:hi]), gather, mins, maxs, by_ret)


_VLR_CACHE = {}


def _lz_compress(buf: bytes, pdrf: int, n_eb: int) -> bytes:
    """One LAZ chunk (layered point14 codec, byte-identical to laz-perf's) via lazrs; ~2x faster than copclib's."""
    import io
    import lazrs
    vlr = _VLR_CACHE.get((pdrf, n_eb))
    if vlr is None:
        rd = bytearray(lazrs.LazVlr.new_for_compression(pdrf, n_eb).record_data())
        struct.pack_into("<I", rd, 12, 0x7FFFFFFF)       # chunk_size: never split a COPC node into >1 LAZ chunk
        vlr = _VLR_CACHE[(pdrf, n_eb)] = lazrs.LazVlr(bytes(rd))
    b = io.BytesIO()
    cm = lazrs.LasZipCompressor(b, vlr)
    cm.compress_many(np.frombuffer(buf, np.uint8))
    cm.done()
    raw = b.getvalue()
    off, = struct.unpack_from("<q", raw, 0)          # [8 byte table offset][chunk][chunk table]
    return raw[8:off]


LEAF_CAP = 60_000     # a cell with <= this many remaining points becomes a leaf node holding all of them
SUB_GRID_LOG2 = 7     # LOD sub-grid per node: 128^3
DMAX = 14             # max octree depth (DMAX + SUB_GRID_LOG2 <= 21 Morton bits)


def _write_octree(path, header, cfg, dtype, pdrf, extras, n, get_xyz, gather, mins, maxs, by_ret, workers=None):
    import copclib as copc
    scales = np.asarray(header.scales, np.float64)
    offsets = np.asarray(header.offsets, np.float64)
    lo_w = mins * scales + offsets
    hi_w = maxs * scales + offsets
    # cube anchored at the data min corner (matches copclib's header-based node boxes AND the copc_info cube)
    half = float(max((hi_w - lo_w).max() / 2, 1e-3))
    cmin = lo_w.copy()
    center = cmin + half
    inv = (1 << 21) / (2 * half)

    # ---- Morton codes (chunked), sort order
    codes = np.empty(n, np.uint64)
    step = 4_000_000
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        X, Y, Z = get_xyz(lo, hi)
        if _morton_nb is not None:
            codes[lo:hi] = _morton_chunk(np.ascontiguousarray(X), np.ascontiguousarray(Y), np.ascontiguousarray(Z),
                                         scales, offsets, cmin, inv)
            continue
        g = []
        for c, s, o, cm in zip((X, Y, Z), scales, offsets, cmin):
            q = np.floor((c.astype(np.float64) * s + o - cm) * inv)
            g.append(np.clip(q, 0, (1 << 21) - 1).astype(np.uint64))
        codes[lo:hi] = _spread(g[0]) | (_spread(g[1]) << np.uint64(1)) | (_spread(g[2]) << np.uint64(2))
    order = np.argsort(codes, kind="stable")
    codes = codes[order]                       # sorted codes (in place semantics: temp copy freed after)
    ipos = np.int32 if n < 2**31 - 1 else np.int64

    # ---- writer set-up
    n_eb = sum(dt.itemsize for _, dt in extras)
    wkt = _wkt_of(header)
    eb = copc.EbVlr(n_eb)
    cfgw = copc.CopcConfigWriter(pdrf, copc.Vector3(*[float(v) for v in scales]),
                                 copc.Vector3(*[float(v) for v in offsets]), wkt, eb)
    info = cfgw.copc_info
    info.center_x, info.center_y, info.center_z = [float(v) for v in center]
    info.halfsize = half
    info.spacing = 2 * half / 128
    tmp = f"{path}.tmp{uuid.uuid4().hex[:8]}"
    try:
        w = copc.FileWriter(tmp, cfgw)
        if workers is None:
            workers = int(os.environ.get("FORESTCLOUD_COPC_WORKERS", "1"))
        _build_nodes(w, copc, codes, order, ipos, gather, dtype, n, pdrf, n_eb, workers)
        w.Close()
        structs = _src_eb_structs(header)
        descs = [_eb_descriptor(nm, np.dtype(dt), structs) for nm, dt in extras]
        if n_eb:
            _patch_vlrs(tmp, descs, n_eb)
        _patch_header(tmp, n, lo_w, hi_w, by_ret, dtype.itemsize)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _build_nodes(w, copc, cs, order, ipos, gather, dtype, n, pdrf, n_eb, workers=1):
    from collections import deque
    pool = None
    pend = deque()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(workers)

    def flush(limit):
        while len(pend) > limit:
            key, cnt, fut = pend.popleft()
            w.AddNodeCompressed(key, copc.VectorChar(np.frombuffer(fut.result(), np.int8)), cnt)

    try:
        _build_nodes_inner(w, copc, cs, order, ipos, gather, dtype, n, pdrf, n_eb, pool, pend, flush)
        flush(0)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


def _build_nodes_inner(w, copc, cs, order, ipos, gather, dtype, n, pdrf, n_eb, pool, pend, flush):
    ridx = np.arange(n, dtype=ipos)
    for d in range(DMAX + 1):
        if len(ridx) == 0:
            break
        sh_c = np.uint64(3 * (21 - d))
        cur = cs[ridx]
        cell = cur >> sh_c
        newg = np.empty(len(cell), bool)
        newg[0] = True
        np.not_equal(cell[1:], cell[:-1], out=newg[1:])
        gstart = np.flatnonzero(newg)
        gcount = np.diff(np.append(gstart, len(cell)))
        gid = np.cumsum(newg) - 1
        if d == DMAX:
            sel = np.ones(len(cell), bool)
        else:
            big = (gcount > LEAF_CAP)[gid]
            fine = cur >> np.uint64(3 * (21 - d - SUB_GRID_LOG2))
            first = np.empty(len(cell), bool)
            first[0] = True
            np.not_equal(fine[1:], fine[:-1], out=first[1:])
            sel = first | ~big
            del fine, first, big
        S = ridx[sel]
        cS = cell[sel]
        rest = ridx[~sel]
        del cur, cell, newg, gid, sel
        b = np.flatnonzero(cS[1:] != cS[:-1]) + 1
        starts = np.concatenate(([0], b))
        ends = np.concatenate((b, [len(S)]))
        for s, e in zip(starts, ends):
            x, y, z = _decode_cell(int(cS[s]), d)
            node = gather(order[S[s:e]])
            key = copc.VoxelKey(d, x, y, z)
            if pool is None:
                w.AddNodeCompressed(key, copc.VectorChar(np.frombuffer(_lz_compress(node.tobytes(), pdrf, n_eb),
                                                                       np.int8)), len(node))
            else:
                pend.append((key, len(node), pool.submit(_lz_compress, node.tobytes(), pdrf, n_eb)))
                flush(2 * pool._max_workers)
        ridx = rest
