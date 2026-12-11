//! LAS / LAZ reader into the SoA `Cloud` (streaming single-thread LAZ decode, or parallel chunk decode).
//! `read_full` can also keep the raw point records + header/VLRs (`SrcInfo`) for the COPC writer (copc.rs).
use crate::cloud::{crs_units, Cloud};
use laz::{LasZipDecompressor, LazVlr};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

fn rd<T: Read>(r: &mut T, n: usize) -> std::io::Result<Vec<u8>> { let mut b = vec![0u8; n]; r.read_exact(&mut b)?; Ok(b) }
fn u16le(b: &[u8], o: usize) -> u16 { u16::from_le_bytes(b[o..o + 2].try_into().unwrap()) }
fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn u64le(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }
fn f64le(b: &[u8], o: usize) -> f64 { f64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

fn unpack(raw: &[u8], m: usize, rec_len: usize, cls_off: usize, cls_mask: u8, c: &mut Cloud) {
    for i in 0..m {
        let r = &raw[i * rec_len..];
        c.x.push(i32::from_le_bytes([r[0], r[1], r[2], r[3]]));
        c.y.push(i32::from_le_bytes([r[4], r[5], r[6], r[7]]));
        c.z.push(i32::from_le_bytes([r[8], r[9], r[10], r[11]]));
        c.cls.push(r[cls_off] & cls_mask);
    }
}

/// Source file description kept for the COPC writer: the undecoded point records (rec_len bytes each, file order),
/// point format, the first 227 header bytes and all VLRs.
pub struct SrcInfo {
    pub raw: Vec<u8>,
    pub rec_len: usize,
    pub fmt: u8,
    pub hdr: Vec<u8>,
    pub vlrs: Vec<(String, u16, Vec<u8>)>,
}

/// Read a .las / .laz file. `threads > 1` decodes LAZ chunks in parallel (needs the whole file in memory).
#[allow(dead_code)]
pub fn read(path: &str, threads: usize) -> Result<Cloud, String> {
    read_full(path, threads, false).map(|(c, _)| c)
}

/// Like `read`, and with `keep_raw` also returns the raw records and header info (for writing a COPC from the source records).
pub fn read_full(path: &str, threads: usize, keep_raw: bool) -> Result<(Cloud, SrcInfo), String> {
    read_inner(path, threads, keep_raw).map_err(|e| format!("{path}: {e}"))
}

fn read_inner(path: &str, threads: usize, keep_raw: bool) -> Result<(Cloud, SrcInfo), Box<dyn std::error::Error>> {
    let (mut c, info) = read_raw(path, threads, keep_raw)?;
    c.src = (0..c.len() as u32).collect();
    Ok((c, info))
}

fn read_raw(path: &str, threads: usize, keep_raw: bool) -> Result<(Cloud, SrcInfo), Box<dyn std::error::Error>> {
    let mut f = BufReader::with_capacity(1 << 20, File::open(path)?);
    let h = rd(&mut f, 227)?;
    if &h[0..4] != b"LASF" { return Err("not a LAS/LAZ file".into()); }
    let (vmaj, vmin) = (h[24], h[25]);
    let hsize = u16le(&h, 94) as u64;
    let off_pts = u32le(&h, 96) as u64;
    let nvlr = u32le(&h, 100);
    let fmt = h[104] & 0x3F;
    let rec_len = u16le(&h, 105) as usize;
    let mut n = u32le(&h, 107) as u64;
    let scale = [f64le(&h, 131), f64le(&h, 139), f64le(&h, 147)];
    let off = [f64le(&h, 155), f64le(&h, 163), f64le(&h, 171)];
    if vmaj == 1 && vmin >= 4 {
        f.seek(SeekFrom::Start(247))?;
        let n14 = u64le(&rd(&mut f, 8)?, 0);
        if n == 0 || n14 > 0 { n = n14; }
    }
    f.seek(SeekFrom::Start(hsize))?;
    let mut vlr: Option<LazVlr> = None;
    let mut vlrs: Vec<(String, u16, Vec<u8>)> = Vec::new();
    for _ in 0..nvlr {
        let vh = rd(&mut f, 54)?;
        let len = u16le(&vh, 20) as usize;
        let data = rd(&mut f, len)?;
        let uid = String::from_utf8_lossy(&vh[2..18]).trim_end_matches('\0').to_string();
        let rid = u16le(&vh, 18);
        if uid.starts_with("laszip encoded") && rid == 22204 { vlr = Some(LazVlr::from_buffer(&data)?); }
        vlrs.push((uid, rid, data));
    }
    let (uxy, uz) = crs_units(&vlrs);
    let mut info = SrcInfo { raw: Vec::new(), rec_len, fmt, hdr: h[..227].to_vec(), vlrs: vlrs.clone() };
    let n = n as usize;
    let cls_off = if fmt >= 6 { 16 } else { 15 };
    let cls_mask: u8 = if fmt >= 6 { 0xFF } else { 0x1F };
    let mut c = Cloud { x: Vec::with_capacity(n), y: Vec::with_capacity(n), z: Vec::with_capacity(n), cls: Vec::with_capacity(n), src: Vec::new(), scale, off, uxy, uz };
    f.seek(SeekFrom::Start(off_pts))?;
    let batch = 1 << 16;
    let Some(vlr) = vlr else {
        // plain (uncompressed) LAS
        let mut left = n;
        while left > 0 {
            let m = left.min(batch);
            let buf = rd(&mut f, m * rec_len)?;
            unpack(&buf, m, rec_len, cls_off, cls_mask, &mut c);
            if keep_raw { info.raw.extend_from_slice(&buf); }
            left -= m;
        }
        return Ok((c, info));
    };
    if threads > 1 {
        let tbl_off = u64le(&rd(&mut f, 8)?, 0);
        f.seek(SeekFrom::Start(off_pts))?;
        let table = laz::laszip::ChunkTable::read_from(&mut f, &vlr)?;
        f.seek(SeekFrom::Start(off_pts + 8))?;
        let mut comp = vec![0u8; (tbl_off - off_pts - 8) as usize];
        f.read_exact(&mut comp)?;
        let mut fixed: Vec<_> = table.as_ref().to_vec();
        if !vlr.uses_variable_size_chunks() {
            let cs = vlr.chunk_size() as u64;
            fixed.last_mut().ok_or("empty chunk table")?.point_count = n as u64 - cs * (fixed.len() as u64 - 1);
        }
        let mut raw = vec![0u8; n * rec_len];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
        pool.install(|| laz::par_decompress(&comp, &mut raw, &vlr, &fixed))?;
        drop(comp);
        unpack(&raw, n, rec_len, cls_off, cls_mask, &mut c);
        if keep_raw { info.raw = raw; }
        return Ok((c, info));
    }
    if keep_raw { info.raw.reserve_exact(n * rec_len); }
    let mut dec = LasZipDecompressor::new(f, vlr)?;
    let mut buf = vec![0u8; batch * rec_len];
    let mut left = n;
    while left > 0 {
        let m = left.min(batch);
        dec.decompress_many(&mut buf[..m * rec_len])?;
        unpack(&buf, m, rec_len, cls_off, cls_mask, &mut c);
        if keep_raw { info.raw.extend_from_slice(&buf[..m * rec_len]); }
        left -= m;
    }
    Ok((c, info))
}
