//! fcproto - Rust prototype of the forestcloud hot stages (single thread, in-core), to test the "3x per core" claim.
//!
//! Stages (timed separately, same order as the Python pipeline):
//!   read -> drop_noise -> missed_noise (ISO voxel + vertical support) -> ground_surface (TIN + DEM)
//!   -> missed_ground (class relabel) -> hag (bilinear) -> clip -> thin (1 cm voxel)
//! NOT included: STAT kNN noise rule, COPC writer, stems.  Usage: fcproto FILE.laz [--m-per-unit 0.3048006]
use delaunator::{triangulate, Point};
use laz::{LasZipDecompressor, LazVlr};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::time::Instant;
mod stems;

// ------------------------------------------------------------------ memory (Windows peak working set)
#[repr(C)]
struct Pmc { cb: u32, pf: u32, peak_ws: usize, ws: usize, a: usize, b: usize, c: usize, d: usize, pagefile: usize, peak_pagefile: usize }
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn K32GetProcessMemoryInfo(h: isize, p: *mut Pmc, cb: u32) -> i32;
}
fn peak_mb() -> f64 {
    unsafe {
        let mut p: Pmc = std::mem::zeroed();
        p.cb = std::mem::size_of::<Pmc>() as u32;
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb);
        p.peak_ws as f64 / 1048576.0
    }
}

static THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

struct Cloud {
    x: Vec<i32>,
    y: Vec<i32>,
    z: Vec<i32>,
    cls: Vec<u8>,
    scale: [f64; 3],
    off: [f64; 3],
}
impl Cloud {
    fn len(&self) -> usize { self.x.len() }
    #[inline] fn fx(&self, i: usize) -> f64 { self.x[i] as f64 * self.scale[0] + self.off[0] }
    #[inline] fn fy(&self, i: usize) -> f64 { self.y[i] as f64 * self.scale[1] + self.off[1] }
    #[inline] fn fz(&self, i: usize) -> f64 { self.z[i] as f64 * self.scale[2] + self.off[2] }
    /// keep rows where keep[i]; also compacts `extra`
    fn retain(&mut self, keep: &[bool], extra: &mut Vec<f32>) {
        let mut w = 0;
        for i in 0..keep.len() {
            if keep[i] {
                self.x[w] = self.x[i]; self.y[w] = self.y[i]; self.z[w] = self.z[i]; self.cls[w] = self.cls[i];
                if !extra.is_empty() { extra[w] = extra[i]; }
                w += 1;
            }
        }
        self.x.truncate(w); self.y.truncate(w); self.z.truncate(w); self.cls.truncate(w);
        if !extra.is_empty() { extra.truncate(w); }
    }
}

fn rd<T: Read>(r: &mut T, n: usize) -> Vec<u8> { let mut b = vec![0u8; n]; r.read_exact(&mut b).unwrap(); b }
fn u16le(b: &[u8], o: usize) -> u16 { u16::from_le_bytes(b[o..o + 2].try_into().unwrap()) }
fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn u64le(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }
fn f64le(b: &[u8], o: usize) -> f64 { f64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

/// Stream-decompress straight into SoA (never holds the raw record buffer for the whole file).
fn read_laz(path: &str) -> Cloud {
    let mut f = BufReader::with_capacity(1 << 20, File::open(path).unwrap());
    let h = rd(&mut f, 227);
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
        f.seek(SeekFrom::Start(247)).unwrap();
        let b = rd(&mut f, 8);
        let n14 = u64le(&b, 0);
        if n == 0 || n14 > 0 { n = n14; }
    }
    f.seek(SeekFrom::Start(hsize)).unwrap();
    let mut vlr: Option<LazVlr> = None;
    for _ in 0..nvlr {
        let vh = rd(&mut f, 54);
        let len = u16le(&vh, 20) as usize;
        let data = rd(&mut f, len);
        if vh[2..16].starts_with(b"laszip encoded") && u16le(&vh, 18) == 22204 {
            vlr = Some(LazVlr::from_buffer(&data).unwrap());
        }
    }
    let n = n as usize;
    let Some(vlr) = vlr else {
        // plain (uncompressed) LAS
        f.seek(SeekFrom::Start(off_pts)).unwrap();
        let cls_off = if fmt >= 6 { 16 } else { 15 };
        let cls_mask: u8 = if fmt >= 6 { 0xFF } else { 0x1F };
        let mut c = Cloud { x: Vec::with_capacity(n), y: Vec::with_capacity(n), z: Vec::with_capacity(n), cls: Vec::with_capacity(n), scale, off };
        let batch = 1 << 16;
        let mut left = n;
        while left > 0 {
            let m = left.min(batch);
            let buf = rd(&mut f, m * rec_len);
            for i in 0..m {
                let r = &buf[i * rec_len..];
                c.x.push(i32::from_le_bytes([r[0], r[1], r[2], r[3]]));
                c.y.push(i32::from_le_bytes([r[4], r[5], r[6], r[7]]));
                c.z.push(i32::from_le_bytes([r[8], r[9], r[10], r[11]]));
                c.cls.push(r[cls_off] & cls_mask);
            }
            left -= m;
        }
        return c;
    };
    f.seek(SeekFrom::Start(off_pts)).unwrap();
    let threads = THREADS.load(std::sync::atomic::Ordering::Relaxed);
    if threads > 1 {
        // parallel chunk decode: whole compressed payload in memory + raw record buffer (memory-hungry, fastest)
        let tbl_off = u64le(&rd(&mut f, 8), 0);
        f.seek(SeekFrom::Start(off_pts)).unwrap();
        let table = laz::laszip::ChunkTable::read_from(&mut f, &vlr).unwrap();
        f.seek(SeekFrom::Start(off_pts + 8)).unwrap();
        let mut comp = vec![0u8; (tbl_off - off_pts - 8) as usize];
        f.read_exact(&mut comp).unwrap();
        let mut fixed: Vec<_> = table.as_ref().to_vec();
        if !vlr.uses_variable_size_chunks() {
            let cs = vlr.chunk_size() as u64;
            let k = fixed.len() as u64;
            fixed.last_mut().unwrap().point_count = n as u64 - cs * (k - 1);
        }
        let mut raw = vec![0u8; n * rec_len];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| laz::par_decompress(&comp, &mut raw, &vlr, &fixed).unwrap());
        drop(comp);
        let cls_off = if fmt >= 6 { 16 } else { 15 };
        let cls_mask: u8 = if fmt >= 6 { 0xFF } else { 0x1F };
        let mut c = Cloud { x: Vec::with_capacity(n), y: Vec::with_capacity(n), z: Vec::with_capacity(n), cls: Vec::with_capacity(n), scale, off };
        for i in 0..n {
            let r = &raw[i * rec_len..];
            c.x.push(i32::from_le_bytes([r[0], r[1], r[2], r[3]]));
            c.y.push(i32::from_le_bytes([r[4], r[5], r[6], r[7]]));
            c.z.push(i32::from_le_bytes([r[8], r[9], r[10], r[11]]));
            c.cls.push(r[cls_off] & cls_mask);
        }
        return c;
    }
    let mut dec = LasZipDecompressor::new(f, vlr).unwrap();
    let mut c = Cloud { x: Vec::with_capacity(n), y: Vec::with_capacity(n), z: Vec::with_capacity(n), cls: Vec::with_capacity(n), scale, off };
    let cls_off = if fmt >= 6 { 16 } else { 15 };
    let cls_mask: u8 = if fmt >= 6 { 0xFF } else { 0x1F };
    let batch = 1 << 16;
    let mut buf = vec![0u8; batch * rec_len];
    let mut left = n;
    while left > 0 {
        let m = left.min(batch);
        dec.decompress_many(&mut buf[..m * rec_len]).unwrap();
        for i in 0..m {
            let r = &buf[i * rec_len..];
            c.x.push(i32::from_le_bytes([r[0], r[1], r[2], r[3]]));
            c.y.push(i32::from_le_bytes([r[4], r[5], r[6], r[7]]));
            c.z.push(i32::from_le_bytes([r[8], r[9], r[10], r[11]]));
            c.cls.push(r[cls_off] & cls_mask);
        }
        left -= m;
    }
    c
}

// ------------------------------------------------------------------ noise
const B: u64 = 1 << 21;
#[inline] fn vkey(ix: i64, iy: i64, iz: i64) -> u64 { ((ix as u64 * B + iy as u64) * B) + iz as u64 }

/// Isolated-voxel noise with vertical-support protection. Returns keep mask.
fn missed_noise(c: &Cloud, vox: f64, ground_class: u8) -> Vec<bool> {
    let n = c.len();
    let o = [
        (0..n).map(|i| c.x[i]).min().unwrap() as f64 * c.scale[0] + c.off[0],
        (0..n).map(|i| c.y[i]).min().unwrap() as f64 * c.scale[1] + c.off[1],
        (0..n).map(|i| c.z[i]).min().unwrap() as f64 * c.scale[2] + c.off[2],
    ];
    let mut kv: Vec<(u64, u32)> = (0..n)
        .map(|i| {
            let ix = ((c.fx(i) - o[0]) / vox).floor() as i64 + 2;
            let iy = ((c.fy(i) - o[1]) / vox).floor() as i64 + 2;
            let iz = ((c.fz(i) - o[2]) / vox).floor() as i64 + 2;
            (vkey(ix, iy, iz), i as u32)
        })
        .collect();
    kv.sort_unstable();
    // unique keys + counts
    let mut uk: Vec<u64> = Vec::new();
    let mut uc: Vec<u32> = Vec::new();
    for (j, &(k, _)) in kv.iter().enumerate() {
        if j == 0 || k != kv[j - 1].0 { uk.push(k); uc.push(1); } else { *uc.last_mut().unwrap() += 1; }
    }
    let cnt = |k: u64| -> u32 { match uk.binary_search(&k) { Ok(p) => uc[p], Err(_) => 0 } };
    let mut keep = vec![true; n];
    for j in 0..uk.len() {
        if uc[j] != 1 { continue; }
        let k = uk[j] as i64;
        let (iz, iy, ix) = (k % B as i64, (k / B as i64) % B as i64, k / (B as i64 * B as i64));
        let mut block = 0u32;
        'o: for dx in -1..=1i64 { for dy in -1..=1i64 { for dz in -1..=1i64 {
            if dx == 0 && dy == 0 && dz == 0 { continue; }
            block += cnt(vkey(ix + dx, iy + dy, iz + dz));
            if block > 0 { break 'o; }
        }}}
        if block > 0 { continue; }
        // vertical support: >=2 points in the column below (+-2 voxels, 1..3 voxels down)
        let mut sup = 0u32;
        for dx in -2..=2i64 { for dy in -2..=2i64 { for dz in -3..=-1i64 { sup += cnt(vkey(ix + dx, iy + dy, iz + dz)); } } }
        if sup >= 2 { continue; }
        // find the point
        let idx = kv[kv.partition_point(|e| e.0 < uk[j])].1 as usize;
        if c.cls[idx] == ground_class { continue; }
        keep[idx] = false;
    }
    keep
}

// ------------------------------------------------------------------ ground surface
struct Dem { x0: f64, y0: f64, cs: f64, nx: usize, ny: usize, v: Vec<f32> }

fn build_dem(c: &Cloud, ground_class: u8, grid: f64, dem_cs: f64) -> Dem {
    let n = c.len();
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for i in 0..n {
        let (x, y) = (c.fx(i), c.fy(i));
        x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y);
    }
    // grid-reduce ground to min-z per cell
    let (gx, gy) = (((x1 - x0) / grid) as usize + 2, ((y1 - y0) / grid) as usize + 2);
    let mut zmin = vec![f32::MAX; gx * gy];
    let mut pos = vec![(0f64, 0f64); gx * gy];
    for i in 0..n {
        if c.cls[i] != ground_class { continue; }
        let (x, y, z) = (c.fx(i), c.fy(i), c.fz(i) as f32);
        let k = ((y - y0) / grid) as usize * gx + ((x - x0) / grid) as usize;
        if z < zmin[k] { zmin[k] = z; pos[k] = (x, y); }
    }
    let mut pts: Vec<Point> = Vec::new();
    let mut zs: Vec<f32> = Vec::new();
    for k in 0..zmin.len() {
        if zmin[k] != f32::MAX { pts.push(Point { x: pos[k].0, y: pos[k].1 }); zs.push(zmin[k]); }
    }
    let nx = ((x1 - x0) / dem_cs) as usize + 1;
    let ny = ((y1 - y0) / dem_cs) as usize + 1;
    let mut v = vec![f32::NAN; nx * ny];
    if pts.len() < 50 {
        // fallback: flat 3rd percentile
        let mut zz: Vec<f32> = (0..n).map(|i| c.fz(i) as f32).collect();
        let k = zz.len() * 3 / 100;
        zz.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap());
        v.fill(zz[k]);
        return Dem { x0, y0, cs: dem_cs, nx, ny, v };
    }
    let tri = triangulate(&pts);
    for t in tri.triangles.chunks_exact(3) {
        let (a, b, d) = (t[0], t[1], t[2]);
        let (pa, pb, pd) = (&pts[a], &pts[b], &pts[d]);
        let (minx, maxx) = (pa.x.min(pb.x).min(pd.x), pa.x.max(pb.x).max(pd.x));
        let (miny, maxy) = (pa.y.min(pb.y).min(pd.y), pa.y.max(pb.y).max(pd.y));
        let (i0, i1) = ((((minx - x0) / dem_cs - 0.5).ceil().max(0.0)) as usize, (((maxx - x0) / dem_cs - 0.5).floor().max(-1.0) + 1.0) as usize);
        let (j0, j1) = ((((miny - y0) / dem_cs - 0.5).ceil().max(0.0)) as usize, (((maxy - y0) / dem_cs - 0.5).floor().max(-1.0) + 1.0) as usize);
        let den = (pb.y - pd.y) * (pa.x - pd.x) + (pd.x - pb.x) * (pa.y - pd.y);
        if den.abs() < 1e-12 { continue; }
        for j in j0..j1.min(ny) {
            let cy = y0 + (j as f64 + 0.5) * dem_cs;
            for i in i0..i1.min(nx) {
                let cx = x0 + (i as f64 + 0.5) * dem_cs;
                let l1 = ((pb.y - pd.y) * (cx - pd.x) + (pd.x - pb.x) * (cy - pd.y)) / den;
                let l2 = ((pd.y - pa.y) * (cx - pd.x) + (pa.x - pd.x) * (cy - pd.y)) / den;
                let l3 = 1.0 - l1 - l2;
                if l1 >= -1e-9 && l2 >= -1e-9 && l3 >= -1e-9 {
                    v[j * nx + i] = (l1 * zs[a] as f64 + l2 * zs[b] as f64 + l3 * zs[d] as f64) as f32;
                }
            }
        }
    }
    // fill uncovered cells with nearest covered (multi-source BFS)
    let mut q: Vec<u32> = (0..v.len() as u32).filter(|&k| !v[k as usize].is_nan()).collect();
    let mut h = 0;
    while h < q.len() {
        let k = q[h] as usize; h += 1;
        let (i, j) = (k % nx, k / nx);
        let val = v[k];
        let mut push = |ii: usize, jj: usize, v: &mut Vec<f32>, q: &mut Vec<u32>| {
            let kk = jj * nx + ii;
            if v[kk].is_nan() { v[kk] = val; q.push(kk as u32); }
        };
        if i > 0 { push(i - 1, j, &mut v, &mut q); }
        if i + 1 < nx { push(i + 1, j, &mut v, &mut q); }
        if j > 0 { push(i, j - 1, &mut v, &mut q); }
        if j + 1 < ny { push(i, j + 1, &mut v, &mut q); }
    }
    Dem { x0, y0, cs: dem_cs, nx, ny, v }
}

fn hag(c: &Cloud, d: &Dem, m_per_unit: f64) -> Vec<f32> {
    (0..c.len())
        .map(|i| {
            let fx = ((c.fx(i) - d.x0) / d.cs - 0.5).clamp(0.0, (d.nx - 1) as f64);
            let fy = ((c.fy(i) - d.y0) / d.cs - 0.5).clamp(0.0, (d.ny - 1) as f64);
            let (i0, j0) = (fx as usize, fy as usize);
            let (i1, j1) = ((i0 + 1).min(d.nx - 1), (j0 + 1).min(d.ny - 1));
            let (tx, ty) = ((fx - i0 as f64) as f32, (fy - j0 as f64) as f32);
            let g = |a: usize, b: usize| d.v[b * d.nx + a];
            let g0 = g(i0, j0) * (1.0 - tx) + g(i1, j0) * tx;
            let g1 = g(i0, j1) * (1.0 - tx) + g(i1, j1) * tx;
            ((c.fz(i) as f32) - (g0 * (1.0 - ty) + g1 * ty)) * m_per_unit as f32
        })
        .collect()
}

/// relabel unclassified points within tol of the surface that have ground within `support` of them
fn missed_ground(c: &mut Cloud, h: &[f32], ground_class: u8, tol: f64, support: f64) -> usize {
    let n = c.len();
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for i in 0..n { let (x, y) = (c.fx(i), c.fy(i)); x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y); }
    let (gx, gy) = (((x1 - x0) / support) as usize + 3, ((y1 - y0) / support) as usize + 3);
    let mut cnt = vec![0u16; gx * gy];
    for i in 0..n {
        if c.cls[i] == ground_class {
            let k = (((c.fy(i) - y0) / support) as usize + 1) * gx + ((c.fx(i) - x0) / support) as usize + 1;
            cnt[k] = cnt[k].saturating_add(1);
        }
    }
    let mut moved = 0;
    for i in 0..n {
        if c.cls[i] == ground_class || (h[i] as f64).abs() > tol { continue; }
        let (cx, cy) = (((c.fx(i) - x0) / support) as usize + 1, ((c.fy(i) - y0) / support) as usize + 1);
        let mut s = 0u32;
        for dy in 0..3 { for dx in 0..3 { s += cnt[(cy + dy - 1) * gx + cx + dx - 1] as u32; } }
        if s > 0 { c.cls[i] = ground_class; moved += 1; }
    }
    moved
}

// ------------------------------------------------------------------ thinning (first point per voxel, open-addressing set)
fn thin(c: &Cloud, vox: f64) -> Vec<bool> {
    let n = c.len();
    let mn = |v: &Vec<i32>| *v.iter().min().unwrap() as f64;
    let (mx, my, mz) = (mn(&c.x), mn(&c.y), mn(&c.z));
    let cap = (n * 2).next_power_of_two();
    let mask = cap - 1;
    let mut tab = vec![0u64; cap];
    let mut keep = vec![false; n];
    for i in 0..n {
        let ix = (((c.x[i] as f64 - mx) * c.scale[0]) / vox) as u64;
        let iy = (((c.y[i] as f64 - my) * c.scale[1]) / vox) as u64;
        let iz = (((c.z[i] as f64 - mz) * c.scale[2]) / vox) as u64;
        let key = (((ix << 21) | iy) << 21 | iz) + 1;
        let mut s = (key.wrapping_mul(0x9E3779B97F4A7C15) >> 20) as usize & mask;
        loop {
            let t = tab[s];
            if t == 0 { tab[s] = key; keep[i] = true; break; }
            if t == key { break; }
            s = (s + 1) & mask;
        }
    }
    keep
}

fn no_noise_flag(_a: &[String], _c: u8) -> bool { false }

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let mut m_per_unit = 0.3048006; // USGS tiles are US survey feet
    if let Some(p) = args.iter().position(|a| a == "--m-per-unit") { m_per_unit = args[p + 1].parse().unwrap(); }
    if let Some(p) = args.iter().position(|a| a == "--read-threads") { THREADS.store(args[p + 1].parse().unwrap(), std::sync::atomic::Ordering::Relaxed); }
    let to_native = |m: f64| m / m_per_unit;
    let mut times: Vec<(&str, f64)> = Vec::new();
    let mut t = Instant::now();
    let mut lap = |name: &'static str, times: &mut Vec<(&'static str, f64)>| { times.push((name, t.elapsed().as_secs_f64())); t = Instant::now(); };

    let mut c = read_laz(path);
    let n_in = c.len();
    lap("read", &mut times);

    // drop noise classes 7/18
    let no_noise = args.iter().any(|a| a == "--no-noise-classes");
    let keep: Vec<bool> = c.cls.iter().map(|&k| no_noise || (k != 7 && k != 18)).collect();
    let mut none = Vec::new();
    c.retain(&keep, &mut none);
    let n_dropped = n_in - c.len();
    lap("drop_noise", &mut times);

    let keep = missed_noise(&c, to_native(1.0), 2);
    let n_before = c.len();
    c.retain(&keep, &mut none);
    let n_missed_noise = n_before - c.len();
    lap("missed_noise", &mut times);

    let dem = build_dem(&c, 2, to_native(1.0), to_native(1.0));
    lap("ground_surface", &mut times);

    let mut h = hag(&c, &dem, m_per_unit);
    lap("hag_1", &mut times);
    let moved = missed_ground(&mut c, &h, 2, 0.15, to_native(4.0));
    lap("missed_ground", &mut times);
    // Python recomputes HAG after the (rebuilt) surface; we reuse the surface (documented simplification)
    h = hag(&c, &dem, m_per_unit);
    lap("hag_2", &mut times);

    let keep: Vec<bool> = h.iter().map(|&v| v >= -5.0 && v <= 360.0).collect();
    c.retain(&keep, &mut h);
    lap("clip_hag", &mut times);

    if args.iter().any(|a| a == "--stems") {
        let mut pp = stems::Params::default();
        if let Some(p) = args.iter().position(|a| a == "--col-min-pts") { pp.col_min_pts = args[p + 1].parse().unwrap(); }
        let n = c.len();
        let mut w = stems::Win { x: vec![], y: vec![], z: vec![], h: vec![] };
        let (mut x0, mut y0) = (f64::MAX, f64::MAX);
        for i in 0..n { x0 = x0.min(c.fx(i)); y0 = y0.min(c.fy(i)); }
        for i in 0..n {
            let hh = h[i] as f64;
            if hh >= -0.5 && hh <= pp.track_max && c.cls[i] != 2 && !(c.cls[i] == 7 || c.cls[i] == 18) && !no_noise_flag(&args, c.cls[i]) {
                w.x.push((c.fx(i) - x0) * m_per_unit); w.y.push((c.fy(i) - y0) * m_per_unit);
                w.z.push(c.fz(i) * m_per_unit); w.h.push(hh);
            }
        }
        lap("stems_prep", &mut times);
        let cands = stems::detect(&w, &pp);
        lap("stems", &mut times);
        let mut csv = String::from("x,y,dbh_m,score,n_points,rmse,arc_coverage,lean_deg,n_bins,extent,pass\n");
        for k in &cands { csv += &format!("{:.3},{:.3},{:.3},{:.3},{},{:.4},{:.3},{:.1},{},{:.2},{}\n", k.x / m_per_unit + x0, k.y / m_per_unit + y0, k.dbh, k.score, k.n, k.rmse, k.cov, k.lean, k.nbins, k.extent, k.pass); }
        if let Some(p) = args.iter().position(|a| a == "--stems-out") { std::fs::write(&args[p + 1], csv).unwrap(); }
        println!("stem candidates: {}", cands.len());
        { use std::sync::atomic::Ordering::Relaxed; println!("  hough {:.3}s (vote {:.3}s peaks {:.3}s) refine {:.3}s", stems::T_HOUGH.load(Relaxed) as f64/1e9, stems::T_VOTE.load(Relaxed) as f64/1e9, stems::T_PEAK.load(Relaxed) as f64/1e9, stems::T_REFINE.load(Relaxed) as f64/1e9); }
        let mut tot = 0.0;
        for (k, v) in &times { println!("{k:16} {v:8.3} s"); tot += v; }
        println!("{:16} {:8.3} s   peak RSS {:.0} MB", "TOTAL", tot, peak_mb());
        return;
    }
    let keep = thin(&c, to_native(0.01)); // vox in metres: coords scaled to native then /m_per_unit below
    let n_pre = c.len();
    let kept = keep.iter().filter(|&&k| k).count();
    lap("thin", &mut times);

    let mut hs: Vec<f32> = h.iter().zip(&keep).filter(|(_, &k)| k).map(|(&v, _)| v).collect();
    hs.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| hs[((hs.len() - 1) as f64 * p) as usize];
    println!("file {}", path);
    println!("n_in {n_in}  dropped_class {n_dropped}  missed_noise {n_missed_noise}  relabel_ground {moved}  clip_n {n_pre}  thin_out {kept}");
    println!("hag min {:.2} p1 {:.2} p50 {:.2} p99 {:.2} max {:.2} (metres: units*{m_per_unit})", hs[0], q(0.01), q(0.5), q(0.99), hs[hs.len() - 1]);
    let mut tot = 0.0;
    for (k, v) in &times { println!("{k:16} {v:8.3} s"); tot += v; }
    println!("{:16} {:8.3} s   peak RSS {:.0} MB", "TOTAL", tot, peak_mb());
}
