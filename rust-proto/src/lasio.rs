//! LAS / LAZ reader into the SoA `Cloud` (streaming single-thread LAZ decode, or parallel chunk decode).
//! Writer: not part of this port (COPC output stays in the Python implementation).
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

/// Read a .las / .laz file. `threads > 1` decodes LAZ chunks in parallel (needs the whole file in memory).
pub fn read(path: &str, threads: usize) -> Result<Cloud, String> {
    read_inner(path, threads).map_err(|e| format!("{path}: {e}"))
}

fn read_inner(path: &str, threads: usize) -> Result<Cloud, Box<dyn std::error::Error>> {
    let mut c = read_raw(path, threads)?;
    c.src = (0..c.len() as u32).collect();
    Ok(c)
}

fn read_raw(path: &str, threads: usize) -> Result<Cloud, Box<dyn std::error::Error>> {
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
            left -= m;
        }
        return Ok(c);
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
        return Ok(c);
    }
    let mut dec = LasZipDecompressor::new(f, vlr)?;
    let mut buf = vec![0u8; batch * rec_len];
    let mut left = n;
    while left > 0 {
        let m = left.min(batch);
        dec.decompress_many(&mut buf[..m * rec_len])?;
        unpack(&buf, m, rec_len, cls_off, cls_mask, &mut c);
        left -= m;
    }
    Ok(c)
}
