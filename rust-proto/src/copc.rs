//! COPC 1.0 writer (LAS 1.4, PDRF 6/7/8, LAZ 1.4 layered chunks) built straight from the source records.
//!
//! Same layout as the Python writer (`forestcloud/lasio.py::_write_octree`): 21-bit/axis Morton order inside a cube
//! anchored at the data min corner; a cell with more than `LEAF_CAP` points left keeps one point per 128^3 sub-cell
//! (LOD) and passes the rest to its 8 children, a smaller cell becomes a leaf holding everything; max depth `DMAX`.
//! Each node is one LAZ chunk, compressed on its own (rayon) and stitched into the file in level order.
//!
//! Output record = source record converted to canonical PDRF 6/7/8 (legacy 0-3 converted like `convert_pdrf`), with the
//! pipeline's final classification, source extra bytes kept, and an optional float32 `HeightAboveGround` extra byte.
use crate::lasio::SrcInfo;
use laz::laszip::{ChunkTable, ChunkTableEntry};
use laz::{LasZipCompressor, LazVlr, LazVlrBuilder};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Cursor, Seek, SeekFrom, Write};

pub const LEAF_CAP: usize = 60_000;
pub const SUB_GRID_LOG2: u32 = 7;
pub const DMAX: u32 = 14;
const HAG_NAME: &str = "HeightAboveGround";

pub struct Opts {
    /// minimum output point format (6/7/8), like Config.copc_point_format
    pub pdrf_min: u8,
    pub hag: bool,
    /// WKT CRS to embed; None = use the source's WKT VLR if it has one
    pub wkt: Option<String>,
}

pub struct Stats {
    pub n: usize,
    pub nodes: usize,
    pub levels: usize,
    pub bytes: u64,
    pub sec_prepare: f64,
    pub sec_nodes: f64,
    pub sec_finish: f64,
}

/// `Unsupported`: this writer cannot convert the source (caller may fall back to the Python writer)
pub enum Error { Unsupported(String), Failed(String) }
impl From<std::io::Error> for Error { fn from(e: std::io::Error) -> Self { Error::Failed(e.to_string()) } }
impl From<laz::LasZipError> for Error { fn from(e: laz::LasZipError) -> Self { Error::Failed(e.to_string()) } }

fn base_len(fmt: u8) -> Option<usize> {
    Some(match fmt { 0 => 20, 1 => 28, 2 => 26, 3 => 34, 6 => 30, 7 => 36, 8 => 38, _ => return None })
}

/// byte size of one extra-bytes descriptor (LAS 1.4 R15 table 24); None if unsupported
fn eb_size(desc: &[u8]) -> Option<usize> {
    let (ty, opt) = (desc[2], desc[3]);
    Some(match ty { 0 => opt as usize, 1 | 2 => 1, 3 | 4 => 2, 5 | 6 => 4, 7 | 8 => 8, 9 => 4, 10 => 8, _ => return None })
}

#[allow(dead_code)]
struct Plan {
    sfmt: u8,
    src_base: usize,
    extra: usize,
    pdrf: u8,
    out_base: usize,
    out_len: usize,
    hag: bool,
    rec_len: usize,
}

#[inline]
fn fill(p: &Plan, s: &[u8], out: &mut [u8], cls: u8, hag: f32) {
    if p.sfmt >= 6 {
        let m = p.src_base.min(p.out_base);
        out[..m].copy_from_slice(&s[..m]);
        out[16] = cls;
    } else {
        out[..14].copy_from_slice(&s[..14]); // xyz + intensity
        let (bf, rc) = (s[14], s[15]);
        out[14] = (bf & 7) | (((bf >> 3) & 7) << 4);
        out[15] = ((rc >> 5) & 7) | (((bf >> 6) & 1) << 6) | (((bf >> 7) & 1) << 7);
        out[16] = cls;
        out[17] = s[17];
        let ang = ((s[16] as i8) as f32 / 0.006f32).round_ties_even() as i16;
        out[18..20].copy_from_slice(&ang.to_le_bytes());
        out[20..22].copy_from_slice(&s[18..20]);
        match p.sfmt {
            1 => out[22..30].copy_from_slice(&s[20..28]),
            2 => out[30..36].copy_from_slice(&s[20..26]),
            3 => { out[22..30].copy_from_slice(&s[20..28]); out[30..36].copy_from_slice(&s[28..34]); }
            _ => {}
        }
    }
    if p.extra > 0 { out[p.out_base..p.out_base + p.extra].copy_from_slice(&s[p.src_base..p.src_base + p.extra]); }
    if p.hag { out[p.out_base + p.extra..p.out_base + p.extra + 4].copy_from_slice(&hag.to_le_bytes()); }
}

#[inline]
fn row_of<'a>(raw: &'a [u8], rl: usize, src: &[u32], i: u32) -> &'a [u8] {
    let r = src[i as usize] as usize * rl;
    &raw[r..r + rl]
}

#[inline]
fn spread(v: u64) -> u64 {
    let mut v = v & 0x1F_FFFF;
    v = (v | (v << 32)) & 0x1F00000000FFFF;
    v = (v | (v << 16)) & 0x1F0000FF0000FF;
    v = (v | (v << 8)) & 0x100F00F00F00F00F;
    v = (v | (v << 4)) & 0x10C30C30C30C30C3;
    v = (v | (v << 2)) & 0x1249249249249249;
    v
}

fn vlr_bytes(user: &str, rid: u16, desc: &str, data: &[u8]) -> Vec<u8> {
    let mut h = vec![0u8; 54];
    h[2..2 + user.len()].copy_from_slice(user.as_bytes());
    h[18..20].copy_from_slice(&rid.to_le_bytes());
    h[20..22].copy_from_slice(&(data.len() as u16).to_le_bytes());
    h[22..22 + desc.len()].copy_from_slice(desc.as_bytes());
    h.extend_from_slice(data);
    h
}

fn hag_descriptor() -> Vec<u8> {
    let mut d = vec![0u8; 192];
    d[2] = 9; // float32
    d[4..4 + HAG_NAME.len()].copy_from_slice(HAG_NAME.as_bytes());
    d
}

/// One COPC node -> the bytes of its single LAZ chunk (no 8-byte table offset, no chunk table).
fn compress_node(vlr: &LazVlr, buf: &[u8]) -> Result<Vec<u8>, Error> {
    let mut c = LasZipCompressor::new(Cursor::new(Vec::with_capacity(buf.len() / 4 + 64)), vlr.clone())?;
    c.compress_many(buf)?;
    c.done()?;
    let raw = c.into_inner().into_inner();
    let off = i64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    Ok(raw[8..off].to_vec())
}

fn decode_cell(cc: u64, d: u32) -> (i32, i32, i32) {
    let (mut x, mut y, mut z) = (0i32, 0i32, 0i32);
    for i in 0..d {
        x |= (((cc >> (3 * i)) & 1) as i32) << i;
        y |= (((cc >> (3 * i + 1)) & 1) as i32) << i;
        z |= (((cc >> (3 * i + 2)) & 1) as i32) << i;
    }
    (x, y, z)
}

/// Write `out_path` from the kept points: `keep[i]` over the pipeline cloud rows, `src[i]` the source record row,
/// `cls[i]` the final class, `hag[i]` the height above ground.
pub fn write(info: &SrcInfo, src: &[u32], cls: &[u8], hag: &[f32], keep: &[bool], scale: [f64; 3], offs: [f64; 3],
             o: &Opts, out_path: &str) -> Result<Stats, Error> {
    let t0 = std::time::Instant::now();
    // ---------------------------------------------------------------- plan
    let sbase = base_len(info.fmt).ok_or_else(|| Error::Unsupported(format!("source point format {} (copc writer handles 0-3, 6-8)", info.fmt)))?;
    if info.rec_len < sbase { return Err(Error::Unsupported("record shorter than its point format".into())); }
    let extra = info.rec_len - sbase;
    let mut eb_desc: Vec<u8> = Vec::new();
    if extra > 0 {
        let d = info.vlrs.iter().find(|(u, r, _)| u == "LASF_Spec" && *r == 4)
            .ok_or_else(|| Error::Unsupported("extra bytes without an extra-bytes VLR".into()))?;
        if d.2.len() % 192 != 0 { return Err(Error::Unsupported("malformed extra-bytes VLR".into())); }
        let mut tot = 0;
        for c in d.2.chunks(192) { tot += eb_size(c).ok_or_else(|| Error::Unsupported("extra-byte data type".into()))?; }
        if tot != extra { return Err(Error::Unsupported("extra-bytes VLR does not match the record length".into())); }
        eb_desc = d.2.clone();
    }
    let need = match info.fmt { 8 => 8, 2 | 3 | 7 => 7, _ => 6 };
    let pdrf = need.max(o.pdrf_min);
    if !(6..=8).contains(&pdrf) { return Err(Error::Failed(format!("copc point format must be 6/7/8, got {pdrf}"))); }
    let out_base = base_len(pdrf).unwrap();
    let n_eb = extra + if o.hag { 4 } else { 0 };
    let plan = Plan { sfmt: info.fmt, src_base: sbase, extra, pdrf, out_base, out_len: out_base + n_eb, hag: o.hag, rec_len: info.rec_len };
    if n_eb > u16::MAX as usize { return Err(Error::Unsupported("too many extra bytes".into())); }

    let kept: Vec<u32> = (0..keep.len() as u32).filter(|&i| keep[i as usize]).collect();
    let nk = kept.len();
    if nk == 0 { return Err(Error::Failed("no points to write".into())); }
    let (raw, rl) = (&info.raw[..], plan.rec_len);
    let row = |i: u32| row_of(raw, rl, src, i);

    // ---------------------------------------------------------------- stats
    let gps_off: Option<usize> = match info.fmt { 1 | 3 => Some(20), 6 | 7 | 8 => Some(22), _ => None };
    let rn_mask: u8 = if info.fmt >= 6 { 0x0F } else { 0x07 };
    struct Acc { mn: [i32; 3], mx: [i32; 3], ret: [u64; 16], g0: f64, g1: f64 }
    let id = || Acc { mn: [i32::MAX; 3], mx: [i32::MIN; 3], ret: [0; 16], g0: f64::INFINITY, g1: f64::NEG_INFINITY };
    let acc = kept.par_chunks(1 << 18).map(|ch| {
        let mut a = id();
        for &i in ch {
            let s = row(i);
            for k in 0..3 {
                let v = i32::from_le_bytes(s[4 * k..4 * k + 4].try_into().unwrap());
                a.mn[k] = a.mn[k].min(v); a.mx[k] = a.mx[k].max(v);
            }
            a.ret[(s[14] & rn_mask) as usize] += 1;
            if let Some(g) = gps_off { let t = f64::from_le_bytes(s[g..g + 8].try_into().unwrap()); a.g0 = a.g0.min(t); a.g1 = a.g1.max(t); }
        }
        a
    }).reduce(id, |mut a, b| {
        for k in 0..3 { a.mn[k] = a.mn[k].min(b.mn[k]); a.mx[k] = a.mx[k].max(b.mx[k]); }
        for k in 0..16 { a.ret[k] += b.ret[k]; }
        a.g0 = a.g0.min(b.g0); a.g1 = a.g1.max(b.g1);
        a
    });
    let lo_w: Vec<f64> = (0..3).map(|k| acc.mn[k] as f64 * scale[k] + offs[k]).collect();
    let hi_w: Vec<f64> = (0..3).map(|k| acc.mx[k] as f64 * scale[k] + offs[k]).collect();
    let half = ((0..3).map(|k| hi_w[k] - lo_w[k]).fold(0.0f64, f64::max) / 2.0).max(1e-3);
    let center = [lo_w[0] + half, lo_w[1] + half, lo_w[2] + half];
    let inv = (1u64 << 21) as f64 / (2.0 * half);

    // ---------------------------------------------------------------- morton order
    let mut keyed: Vec<(u64, u32)> = kept.par_iter().enumerate().map(|(k, &i)| {
        let s = row(i);
        let mut q = [0u64; 3];
        for a in 0..3 {
            let v = i32::from_le_bytes(s[4 * a..4 * a + 4].try_into().unwrap()) as f64 * scale[a] + offs[a];
            q[a] = ((v - lo_w[a]) * inv).floor().clamp(0.0, ((1u64 << 21) - 1) as f64) as u64;
        }
        (spread(q[0]) | (spread(q[1]) << 1) | (spread(q[2]) << 2), k as u32)
    }).collect();
    keyed.par_sort_unstable();
    let codes: Vec<u64> = keyed.par_iter().map(|p| p.0).collect();
    let order: Vec<u32> = keyed.par_iter().map(|p| p.1).collect();
    drop(keyed);
    let sec_prepare = t0.elapsed().as_secs_f64();

    // ---------------------------------------------------------------- file head (written last, space reserved now)
    let vlr = LazVlrBuilder::default().with_point_format(pdrf, n_eb as u16)?.with_variable_chunk_size().build();
    let mut vlr_rec = Vec::new();
    vlr.write_to(&mut vlr_rec)?;
    let wkt: Option<String> = o.wkt.clone().or_else(|| {
        info.vlrs.iter().find(|(u, r, _)| (u == "LASF_Projection" && *r == 2112) || (u == "LASF_Spec" && *r == 7))
            .map(|(_, _, d)| String::from_utf8_lossy(d).trim_end_matches('\0').to_string())
    }).filter(|w| !w.is_empty());
    let mut eb_all = eb_desc.clone();
    if o.hag { eb_all.extend_from_slice(&hag_descriptor()); }
    let copc_info_len = 54 + 160;
    let laz_vlr_len = 54 + vlr_rec.len();
    let eb_len = if eb_all.is_empty() { 0 } else { 54 + eb_all.len() };
    let wkt_bytes: Vec<u8> = wkt.as_ref().map(|w| { let mut b = w.as_bytes().to_vec(); b.push(0); b }).unwrap_or_default();
    let wkt_len = if wkt.is_some() { 54 + wkt_bytes.len() } else { 0 };
    let nvlr = 2 + (eb_len > 0) as u32 + wkt.is_some() as u32;
    let head_len = 375 + copc_info_len + laz_vlr_len + eb_len + wkt_len;

    let tmp = format!("{out_path}.tmp{:08x}", std::process::id());
    let res = (|| -> Result<Stats, Error> {
        let mut f = BufWriter::with_capacity(4 << 20, File::create(&tmp)?);
        f.write_all(&vec![0u8; head_len])?;
        f.write_all(&(-1i64).to_le_bytes())?; // chunk table offset, patched below
        let mut pos = head_len as u64 + 8;

        // ------------------------------------------------------------ octree levels
        let t1 = std::time::Instant::now();
        struct Entry { d: i32, x: i32, y: i32, z: i32, off: u64, size: u32, count: u32 }
        let mut entries: Vec<Entry> = Vec::new();
        let mut table = ChunkTable::default();
        let mut ridx: Vec<u32> = (0..nk as u32).collect();
        let mut levels = 0;
        for d in 0..=DMAX {
            if ridx.is_empty() { break; }
            levels += 1;
            let shc = 3 * (21 - d);
            let shf = 3 * (21 - d - SUB_GRID_LOG2.min(21 - d));
            let m = ridx.len();
            let mut s_idx: Vec<u32> = Vec::with_capacity(m);
            let mut rest: Vec<u32> = Vec::new();
            let mut nodes: Vec<(u64, usize, usize)> = Vec::new(); // (cell, start, end) into s_idx
            let mut a = 0;
            while a < m {
                let cell = codes[ridx[a] as usize] >> shc;
                let mut b = a + 1;
                while b < m && codes[ridx[b] as usize] >> shc == cell { b += 1; }
                let start = s_idx.len();
                if d == DMAX || b - a <= LEAF_CAP {
                    s_idx.extend_from_slice(&ridx[a..b]);
                } else {
                    let mut prev = u64::MAX;
                    for &r in &ridx[a..b] {
                        let fine = codes[r as usize] >> shf;
                        if fine != prev { s_idx.push(r); prev = fine; } else { rest.push(r); }
                    }
                }
                nodes.push((cell, start, s_idx.len()));
                a = b;
            }
            let outs: Vec<Result<(Vec<u8>, usize), Error>> = nodes.par_iter().with_min_len(1).map(|&(_, s, e)| {
                let mut buf = vec![0u8; (e - s) * plan.out_len];
                for (j, &r) in s_idx[s..e].iter().enumerate() {
                    let i = kept[order[r as usize] as usize];
                    fill(&plan, row(i), &mut buf[j * plan.out_len..(j + 1) * plan.out_len], cls[i as usize], hag[i as usize]);
                }
                Ok((compress_node(&vlr, &buf)?, e - s))
            }).collect();
            for (&(cell, _, _), o) in nodes.iter().zip(outs) {
                let (bytes, cnt) = o?;
                let (x, y, z) = decode_cell(cell, d);
                f.write_all(&bytes)?;
                entries.push(Entry { d: d as i32, x, y, z, off: pos, size: bytes.len() as u32, count: cnt as u32 });
                table.push(ChunkTableEntry { point_count: cnt as u64, byte_count: bytes.len() as u64 });
                pos += bytes.len() as u64;
            }
            ridx = rest;
        }
        let sec_nodes = t1.elapsed().as_secs_f64();

        // ------------------------------------------------------------ chunk table, EVLR hierarchy, head
        let t2 = std::time::Instant::now();
        let table_off = pos;
        let mut tb = Vec::new();
        table.write_to(&mut tb, &vlr)?;
        f.write_all(&tb)?;
        pos += tb.len() as u64;

        let evlr_off = pos;
        let mut ev = vec![0u8; 60];
        ev[2..6].copy_from_slice(b"copc");
        ev[18..20].copy_from_slice(&1000u16.to_le_bytes());
        ev[20..28].copy_from_slice(&((entries.len() * 32) as u64).to_le_bytes());
        ev[28..28 + 9].copy_from_slice(b"EPT Hiera");
        for e in &entries {
            ev.extend_from_slice(&e.d.to_le_bytes()); ev.extend_from_slice(&e.x.to_le_bytes());
            ev.extend_from_slice(&e.y.to_le_bytes()); ev.extend_from_slice(&e.z.to_le_bytes());
            ev.extend_from_slice(&e.off.to_le_bytes()); ev.extend_from_slice(&(e.size as i32).to_le_bytes());
            ev.extend_from_slice(&(e.count as i32).to_le_bytes());
        }
        f.write_all(&ev)?;
        f.flush()?;
        let mut f = f.into_inner().map_err(|e| Error::Failed(e.to_string()))?;

        // header (LAS 1.4, 375 bytes)
        let mut h = vec![0u8; 375];
        h[0..4].copy_from_slice(b"LASF");
        h[4..6].copy_from_slice(&info.hdr[4..6]);
        let ge = u16::from_le_bytes([info.hdr[6], info.hdr[7]]) | 0x10; // COPC requires the WKT bit (copclib refuses files without it), even when the source has no CRS
        h[6..8].copy_from_slice(&ge.to_le_bytes());
        h[8..24].copy_from_slice(&info.hdr[8..24]);
        h[24] = 1; h[25] = 4;
        h[26..26 + 11].copy_from_slice(b"forestcloud");
        h[58..58 + 16].copy_from_slice(b"forestcloud fcp ");
        h[90..94].copy_from_slice(&info.hdr[90..94]);
        h[94..96].copy_from_slice(&375u16.to_le_bytes());
        h[96..100].copy_from_slice(&(head_len as u32).to_le_bytes());
        h[100..104].copy_from_slice(&nvlr.to_le_bytes());
        h[104] = pdrf | 0x80;
        h[105..107].copy_from_slice(&(plan.out_len as u16).to_le_bytes());
        for k in 0..3 { h[131 + 8 * k..139 + 8 * k].copy_from_slice(&scale[k].to_le_bytes()); h[155 + 8 * k..163 + 8 * k].copy_from_slice(&offs[k].to_le_bytes()); }
        let bounds = [hi_w[0], lo_w[0], hi_w[1], lo_w[1], hi_w[2], lo_w[2]];
        for (k, v) in bounds.iter().enumerate() { h[179 + 8 * k..187 + 8 * k].copy_from_slice(&v.to_le_bytes()); }
        h[235..243].copy_from_slice(&evlr_off.to_le_bytes());
        h[243..247].copy_from_slice(&1u32.to_le_bytes());
        h[247..255].copy_from_slice(&(nk as u64).to_le_bytes());
        for k in 1..16 { h[255 + 8 * (k - 1)..263 + 8 * (k - 1)].copy_from_slice(&acc.ret[k].to_le_bytes()); }

        let mut ci = vec![0u8; 160];
        for (k, v) in [center[0], center[1], center[2], half, 2.0 * half / 128.0].iter().enumerate() { ci[8 * k..8 * k + 8].copy_from_slice(&v.to_le_bytes()); }
        ci[40..48].copy_from_slice(&(evlr_off + 60).to_le_bytes());
        ci[48..56].copy_from_slice(&((entries.len() * 32) as u64).to_le_bytes());
        let (g0, g1) = if gps_off.is_some() && acc.g0.is_finite() { (acc.g0, acc.g1) } else { (0.0, 0.0) };
        ci[56..64].copy_from_slice(&g0.to_le_bytes());
        ci[64..72].copy_from_slice(&g1.to_le_bytes());

        let mut head = h;
        head.extend(vlr_bytes("copc", 1, "COPC info", &ci));
        head.extend(vlr_bytes("laszip encoded", 22204, "laz-rs", &vlr_rec));
        if eb_len > 0 { head.extend(vlr_bytes("LASF_Spec", 4, "Extra Bytes", &eb_all)); }
        if wkt.is_some() { head.extend(vlr_bytes("LASF_Projection", 2112, "WKT", &wkt_bytes)); }
        debug_assert_eq!(head.len(), head_len);
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&head)?;
        f.seek(SeekFrom::Start(head_len as u64))?;
        f.write_all(&(table_off as i64).to_le_bytes())?;
        f.sync_all().ok();
        Ok(Stats { n: nk, nodes: entries.len(), levels, bytes: evlr_off + ev.len() as u64, sec_prepare, sec_nodes, sec_finish: t2.elapsed().as_secs_f64() })
    })();
    match res {
        Ok(st) => { std::fs::rename(&tmp, out_path)?; Ok(st) }
        Err(e) => { let _ = std::fs::remove_file(&tmp); Err(e) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn morton_decode_roundtrip() {
        for &(x, y, z) in &[(0u64, 0u64, 0u64), (5, 3, 9), (1000, 2047, 17)] {
            let code = spread(x) | (spread(y) << 1) | (spread(z) << 2);
            let d = 11; // cell at depth 11 = code >> 3*(21-11)
            let cell = code >> (3 * (21 - d));
            let (cx, cy, cz) = decode_cell(cell, d);
            assert_eq!((cx as u64, cy as u64, cz as u64), (x >> 10, y >> 10, z >> 10));
        }
    }
    #[test]
    fn legacy_record_conversion() {
        // PDRF 3: xyz(12) intensity(2) bits(1) class/flags(1) angle(1) user(1) psid(2) gps(8) rgb(6)
        let mut s = vec![0u8; 34];
        s[..4].copy_from_slice(&7i32.to_le_bytes());
        s[14] = 0b1100_1010; // return 2 of 1... bits: ret=2, n=1, edge+dir set
        s[15] = 0b0110_0010; // class 2 + flags (keypoint, withheld)
        s[16] = 30u8;
        s[20..28].copy_from_slice(&1.5f64.to_le_bytes());
        s[28..34].copy_from_slice(&[1, 0, 2, 0, 3, 0]);
        let p = Plan { sfmt: 3, src_base: 34, extra: 0, pdrf: 7, out_base: 36, out_len: 36, hag: false, rec_len: 34 };
        let mut out = vec![0u8; 36];
        fill(&p, &s, &mut out, 2, 0.0);
        assert_eq!(out[14], 0b0001_0010);
        assert_eq!(out[15] & 0x07, 0b011);
        assert_eq!(out[15] & 0xC0, 0xC0);
        assert_eq!(out[16], 2);
        assert_eq!(i16::from_le_bytes([out[18], out[19]]), 5000);
        assert_eq!(f64::from_le_bytes(out[22..30].try_into().unwrap()), 1.5);
        assert_eq!(&out[30..36], &[1, 0, 2, 0, 3, 0]);
    }
}
