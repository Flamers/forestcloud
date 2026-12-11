//! Dynamic point-cloud thinning. Port of forestcloud/thin.py.
//!
//! Uniform: one representative per occupied voxel of `thin_voxel_cm` - the point closest to the voxel centroid
//! (ties -> lowest index, deterministic). Adaptive: nested voxel pyramid v0*2^k (k = 0..K); top-down a coarse cell is
//! collapsed to one representative only if it is dense (>= min_pts), planar (smallest PCA std <= planar_tol * edge),
//! not linear (mid/major std ratio >= linearity_min) and interior (all 8 horizontal neighbour columns occupied).
//! Level 0 is the plain uniform voxel, so the result is never thinner than `thin_voxel_cm`.
//! Ground and non-ground are thinned independently; `thin_keep_classes` pass through; `thin_ground_cm` overrides the
//! ground voxel. The voxel grid is anchored at the absolute origin, so tiled and whole-file results are identical.
//! Sorting is on Morton (bit-interleaved) keys per aligned 2^20-cell tile; adaptive tiles load an xy halo.
use crate::cloud::Cloud;
use crate::config::Config;
use crate::ground::Stats;
use std::collections::HashMap;

const TILE_BITS: u32 = 20;
const Z_BIAS: i64 = 1 << 19;

pub struct ThinParams { pub min_pts: usize, pub planar_tol: f64, pub lin_min: f64, pub protect_edges: bool }
impl Default for ThinParams {
    fn default() -> Self { ThinParams { min_pts: 4, planar_tol: 0.15, lin_min: 0.15, protect_edges: true } }
}

#[inline]
fn spread3(v: u64) -> u64 {
    let mut v = v & 0x1FFFFF;
    v = (v | (v << 32)) & 0x1F00000000FFFF;
    v = (v | (v << 16)) & 0x1F0000FF0000FF;
    v = (v | (v << 8)) & 0x100F00F00F00F00F;
    v = (v | (v << 4)) & 0x10C30C30C30C30C3;
    v = (v | (v << 2)) & 0x1249249249249249;
    v
}
#[inline] fn morton(ix: u64, iy: u64, iz: u64) -> u64 { (spread3(ix) << 2) | (spread3(iy) << 1) | spread3(iz) }

/// eigenvalues (descending) of a symmetric 3x3 matrix, closed form
fn eig3(a00: f64, a01: f64, a02: f64, a11: f64, a12: f64, a22: f64) -> (f64, f64, f64) {
    let p1 = a01 * a01 + a02 * a02 + a12 * a12;
    let q = (a00 + a11 + a22) / 3.0;
    if p1 < 1e-30 {
        let mut v = [a00, a11, a22];
        v.sort_by(|a, b| b.partial_cmp(a).unwrap());
        return (v[0], v[1], v[2]);
    }
    let p2 = (a00 - q).powi(2) + (a11 - q).powi(2) + (a22 - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    let (b00, b11, b22, b01, b02, b12) = ((a00 - q) / p, (a11 - q) / p, (a22 - q) / p, a01 / p, a02 / p, a12 / p);
    let det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
    let r = (det / 2.0).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;
    let e0 = q + 2.0 * p * phi.cos();
    let e2 = q + 2.0 * p * (phi + 2.0943951023931953).cos();
    (e0, 3.0 * q - e0 - e2, e2)
}

struct Seg { rep: usize, cnt: usize, s1: f64, s2: f64, s3: f64 }

/// per segment (starts into xs/ys/zs): representative closest to the centroid, count, PCA std-devs
fn segments(xs: &[f64], ys: &[f64], zs: &[f64], starts: &[usize], want_eig: bool) -> Vec<Seg> {
    let n = xs.len();
    (0..starts.len()).map(|s| {
        let a = starts[s];
        let b = if s + 1 < starts.len() { starts[s + 1] } else { n };
        let m = b - a;
        if m == 1 { return Seg { rep: a, cnt: 1, s1: 0.0, s2: 0.0, s3: 0.0 }; }
        let (ox, oy, oz) = (xs[a], ys[a], zs[a]);
        let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
        for i in a..b { sx += xs[i] - ox; sy += ys[i] - oy; sz += zs[i] - oz; }
        let (cx, cy, cz) = (sx / m as f64, sy / m as f64, sz / m as f64);
        let (mut best, mut bi) = (f64::INFINITY, a);
        let (mut cxx, mut cxy, mut cxz, mut cyy, mut cyz, mut czz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for i in a..b {
            let (dx, dy, dz) = (xs[i] - ox - cx, ys[i] - oy - cy, zs[i] - oz - cz);
            let d = dx * dx + dy * dy + dz * dz;
            if d < best { best = d; bi = i; }
            if want_eig { cxx += dx * dx; cxy += dx * dy; cxz += dx * dz; cyy += dy * dy; cyz += dy * dz; czz += dz * dz; }
        }
        let mut seg = Seg { rep: bi, cnt: m, s1: 0.0, s2: 0.0, s3: 0.0 };
        if want_eig {
            let mf = m as f64;
            let (e0, e1, e2) = eig3(cxx / mf, cxy / mf, cxz / mf, cyy / mf, cyz / mf, czz / mf);
            seg.s1 = e0.max(0.0).sqrt(); seg.s2 = e1.max(0.0).sqrt(); seg.s3 = e2.max(0.0).sqrt();
        }
        seg
    }).collect()
}

/// cells at level k whose 8 horizontal neighbour columns are occupied (columns taken over ALL points of the tile)
fn interior(ms: &[u64], lxs: &[i64], lys: &[i64], k: u32, cx: &[i64], cy: &[i64]) -> Vec<bool> {
    let mut cols: Vec<u64> = Vec::new();
    for i in 0..ms.len() {
        if i == 0 || (ms[i] >> (3 * k)) != (ms[i - 1] >> (3 * k)) {
            cols.push((((lxs[i] >> k) + 1) as u64) << 22 | (((lys[i] >> k) + 1) as u64));
        }
    }
    cols.sort_unstable();
    cols.dedup();
    (0..cx.len()).map(|j| {
        for dx in -1i64..=1 { for dy in -1i64..=1 {
            if dx == 0 && dy == 0 { continue; }
            let q = ((cx[j] + 1 + dx) as u64) << 22 | ((cy[j] + 1 + dy) as u64);
            if cols.binary_search(&q).is_err() { return false; }
        }}
        true
    }).collect()
}

/// one tile pass over `n` points; `cell(i)` gives the fine voxel indices (< 2^20) and `coord(i)` the metric coordinates
/// of point i. Returns positions (0..n) of kept points. Sorted copies are the only O(n) f64 storage.
#[allow(clippy::too_many_arguments)]
fn thin_tile(n: usize, cell: &dyn Fn(usize) -> (u64, u64, u64), coord: &dyn Fn(usize) -> (f64, f64, f64), kmax: u32, adaptive: bool,
             p: &ThinParams, v0: f64, levels: &mut HashMap<u32, usize>) -> Vec<usize> {
    let mut keyed: Vec<(u64, u32)> = (0..n).map(|i| { let (a, b, c) = cell(i); (morton(a, b, c), i as u32) }).collect();
    keyed.sort_unstable();
    let order: Vec<u32> = keyed.iter().map(|k| k.1).collect();
    let ms: Vec<u64> = keyed.iter().map(|k| k.0).collect();
    drop(keyed);
    let (lxs, lys): (Vec<i64>, Vec<i64>) = if adaptive {
        (order.iter().map(|&i| cell(i as usize).0 as i64).collect(), order.iter().map(|&i| cell(i as usize).1 as i64).collect())
    } else { (vec![], vec![]) };
    let (mut xs, mut ys, mut zs) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for &i in &order { let (x, y, z) = coord(i as usize); xs.push(x); ys.push(y); zs.push(z); }
    let mut kept: Vec<usize> = Vec::new(); // positions in sorted order
    let mut alive: Option<Vec<bool>> = None;
    let levels_iter: Vec<u32> = if adaptive { (0..=kmax).rev().collect() } else { vec![0] };
    for k in levels_iter {
        let pos: Option<Vec<usize>> = alive.as_ref().map(|a| (0..n).filter(|&i| a[i]).collect());
        let starts: Vec<usize>;
        let segs: Vec<Seg>;
        let ncell: usize;
        match &pos {
            None => {
                starts = (0..n).filter(|&i| i == 0 || (ms[i] >> (3 * k)) != (ms[i - 1] >> (3 * k))).collect();
                segs = segments(&xs, &ys, &zs, &starts, k > 0);
                ncell = n;
            }
            Some(pv) => {
                if pv.is_empty() { break; }
                starts = (0..pv.len()).filter(|&i| i == 0 || (ms[pv[i]] >> (3 * k)) != (ms[pv[i - 1]] >> (3 * k))).collect();
                let (sx, sy, sz): (Vec<f64>, Vec<f64>, Vec<f64>) = (pv.iter().map(|&i| xs[i]).collect(), pv.iter().map(|&i| ys[i]).collect(), pv.iter().map(|&i| zs[i]).collect());
                segs = segments(&sx, &sy, &sz, &starts, k > 0);
                ncell = pv.len();
            }
        }
        let map = |i: usize| match &pos { None => i, Some(pv) => pv[i] };
        if k == 0 {
            let sel: Vec<usize> = segs.iter().map(|s| map(s.rep)).collect();
            *levels.entry(0).or_insert(0) += sel.len();
            kept.extend(sel);
            break;
        }
        let vk = v0 * (1u64 << k) as f64;
        let mut ok: Vec<bool> = segs.iter().map(|s| s.cnt >= p.min_pts && s.s3 <= p.planar_tol * vk && s.s2 >= p.lin_min * s.s1).collect();
        if p.protect_edges && ok.iter().any(|&o| o) {
            let ok_idx: Vec<usize> = (0..ok.len()).filter(|&j| ok[j]).collect();
            let first: Vec<usize> = ok_idx.iter().map(|&j| map(starts[j])).collect();
            let cx: Vec<i64> = first.iter().map(|&f| lxs[f] >> k).collect();
            let cy: Vec<i64> = first.iter().map(|&f| lys[f] >> k).collect();
            let inter = interior(&ms, &lxs, &lys, k, &cx, &cy);
            for (t, &j) in ok_idx.iter().enumerate() { if !inter[t] { ok[j] = false; } }
        }
        if !ok.iter().any(|&o| o) { levels.entry(k).or_insert(0); continue; }
        let sel: Vec<usize> = (0..segs.len()).filter(|&j| ok[j]).map(|j| map(segs[j].rep)).collect();
        *levels.entry(k).or_insert(0) += sel.len();
        kept.extend(sel);
        let a = alive.get_or_insert_with(|| vec![true; n]);
        for j in 0..segs.len() {
            if !ok[j] { continue; }
            let end = if j + 1 < starts.len() { starts[j + 1] } else { ncell };
            for i in starts[j]..end { a[map(i)] = false; }
        }
    }
    kept.into_iter().map(|i| order[i] as usize).collect()
}

/// indices (ascending) of kept points. `coord(i)` returns metric (x, y, z) of point i of `n`.
#[allow(clippy::too_many_arguments)]
pub fn thin_indices(n: usize, coord: &dyn Fn(usize) -> (f64, f64, f64), v0: f64, vmax: Option<f64>, adaptive: bool, p: &ThinParams,
                    core: Option<(f64, f64, f64, f64)>, levels: &mut HashMap<u32, usize>) -> Vec<usize> {
    if n == 0 { return vec![]; }
    let kmax = match vmax { Some(v) if adaptive && v > v0 => ((v / v0).log2() + 1e-9).floor() as u32, _ => 0 };
    let ad = adaptive && kmax > 0;
    let (mut fx, mut fy, mut fz) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let (x, y, z) = coord(i);
        fx.push((x / v0).floor() as i32); fy.push((y / v0).floor() as i32); fz.push(((z / v0).floor() as i64 + Z_BIAS) as i32);
    }
    let tile = |i: usize| ((fx[i] >> TILE_BITS) as i64, (fy[i] >> TILE_BITS) as i64, (fz[i] >> TILE_BITS) as i64);
    let al = (1i64 << kmax) - 1;
    let run = |idx: Option<&[usize]>, levels: &mut HashMap<u32, usize>| -> Vec<usize> {
        let m = idx.map_or(n, |v| v.len());
        let at = |j: usize| idx.map_or(j, |v| v[j]);
        let (mut mx, mut my, mut mz) = (i64::MAX, i64::MAX, i64::MAX);
        for j in 0..m { let i = at(j); mx = mx.min(fx[i] as i64); my = my.min(fy[i] as i64); mz = mz.min(fz[i] as i64); }
        let (ox, oy, oz) = (mx & !al, my & !al, mz & !al);
        let cell = |j: usize| { let i = at(j); ((fx[i] as i64 - ox) as u64, (fy[i] as i64 - oy) as u64, (fz[i] as i64 - oz) as u64) };
        let cd = |j: usize| coord(at(j));
        thin_tile(m, &cell, &cd, kmax, ad, p, v0, levels).into_iter().map(at).collect()
    };
    let t0 = tile(0);
    let single = (0..n).all(|i| tile(i) == t0);
    let mut out: Vec<usize> = if single {
        run(None, levels)
    } else {
        let mut groups: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        for i in 0..n { groups.entry(tile(i)).or_default().push(i); }
        let mut out = Vec::new();
        for (&(cx, cy, cz), own) in &groups {
            let mut idx = own.clone();
            if ad && p.protect_edges {
                for dx in -1..=1i64 { for dy in -1..=1i64 {
                    if dx != 0 || dy != 0 { if let Some(g) = groups.get(&(cx + dx, cy + dy, cz)) { idx.extend(g); } }
                }}
            }
            let sel = run(Some(&idx), levels);
            out.extend(sel.into_iter().filter(|&i| tile(i) == (cx, cy, cz)));
        }
        out
    };
    out.sort_unstable();
    if let Some((x0, y0, x1, y1)) = core { out.retain(|&i| { let (x, y, _) = coord(i); x >= x0 && x < x1 && y >= y0 && y < y1 }); }
    out
}

/// Thin the cloud per config. Returns the keep mask (original point order is preserved) and stats.
/// `core` (native units, half-open) restricts the output to tile cores while all points inform the decisions.
pub fn thin_cloud(c: &Cloud, cfg: &Config, p: &ThinParams, core: Option<(f64, f64, f64, f64)>) -> Result<(Vec<bool>, Stats), String> {
    let n = c.len();
    if cfg.thin_mode != "uniform" && cfg.thin_mode != "adaptive" { return Err(format!("thin_mode must be 'uniform' or 'adaptive', got {:?}", cfg.thin_mode)); }
    if cfg.thin_voxel_cm <= 0.0 { return Err("thin_voxel_cm must be > 0".into()); }
    let v0 = cfg.thin_voxel_cm / 100.0;
    let vmax = (cfg.thin_adaptive_max_cm / 100.0).max(v0);
    let core_m = core.map(|(a, b, cc, d)| (a * c.uxy, b * c.uxy, cc * c.uxy, d * c.uxy));
    let mut keep = vec![false; n];
    let mut levels: HashMap<u32, usize> = HashMap::new();
    let (mut gin, mut gout, mut oin, mut oout, mut pass) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let in_core = |i: usize| match core_m {
        None => true,
        Some((x0, y0, x1, y1)) => { let (x, y) = (c.fx(i) * c.uxy, c.fy(i) * c.uxy); x >= x0 && x < x1 && y >= y0 && y < y1 }
    };
    let mut groups: [Vec<usize>; 2] = [vec![], vec![]];
    for i in 0..n {
        if cfg.thin_keep_classes.contains(&c.cls[i]) { if in_core(i) { keep[i] = true; pass += 1; } }
        else if c.cls[i] == cfg.ground_class { groups[0].push(i); } else { groups[1].push(i); }
    }
    for (gi, idx) in groups.iter().enumerate() {
        if idx.is_empty() { continue; }
        let coord = |j: usize| { let i = idx[j]; (c.fx(i) * c.uxy, c.fy(i) * c.uxy, c.fz(i) * c.uz) };
        let sel = if gi == 0 && cfg.thin_ground_cm.is_some() {
            thin_indices(idx.len(), &coord, (cfg.thin_ground_cm.unwrap() / 100.0).max(v0), None, false, p, core_m, &mut HashMap::new())
        } else {
            thin_indices(idx.len(), &coord, v0, Some(vmax), cfg.thin_mode == "adaptive", p, core_m, &mut levels)
        };
        for &j in &sel { keep[idx[j]] = true; }
        if gi == 0 { gin += idx.len(); gout += sel.len(); } else { oin += idx.len(); oout += sel.len(); }
    }
    let n_out = keep.iter().filter(|&&k| k).count();
    let mut st: Stats = vec![("n_in", n as f64), ("n_out", n_out as f64), ("ratio", n as f64 / n_out.max(1) as f64),
        ("n_ground_in", gin as f64), ("n_ground_out", gout as f64), ("n_nonground_in", oin as f64), ("n_nonground_out", oout as f64), ("n_passthrough", pass as f64)];
    let mut lv: Vec<_> = levels.into_iter().collect();
    lv.sort();
    for (k, v) in lv { st.push((["level0", "level1", "level2", "level3", "level4", "level5", "level6", "level7", "level8"][(k as usize).min(8)], v as f64)); }
    Ok((keep, st))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cloud(pts: &[(f64, f64, f64, u8)]) -> Cloud {
        Cloud { x: pts.iter().map(|p| (p.0 * 1000.0).round() as i32).collect(), y: pts.iter().map(|p| (p.1 * 1000.0).round() as i32).collect(),
                z: pts.iter().map(|p| (p.2 * 1000.0).round() as i32).collect(), cls: pts.iter().map(|p| p.3).collect(), src: vec![],
                scale: [0.001; 3], off: [0.0; 3], uxy: 1.0, uz: 1.0 }
    }
    fn cfg(cm: f64, mode: &str) -> Config { let mut c = Config::default(); c.thin_voxel_cm = cm; c.thin_mode = mode.into(); c }

    #[test]
    fn uniform_keeps_one_point_closest_to_centroid() {
        // three points in one 10 cm voxel [0,0.1): centroid x = 0.04; the point at 0.04 is closest
        let c = cloud(&[(0.01, 0.05, 0.05, 1), (0.04, 0.05, 0.05, 1), (0.07, 0.05, 0.05, 1), (0.25, 0.05, 0.05, 1)]);
        let (keep, st) = thin_cloud(&c, &cfg(10.0, "uniform"), &ThinParams::default(), None).unwrap();
        assert_eq!(keep, vec![false, true, false, true]);
        assert!(st.contains(&("n_out", 2.0)));
    }
    #[test]
    fn ground_and_nonground_never_merge() {
        let c = cloud(&[(0.01, 0.01, 0.01, 2), (0.02, 0.02, 0.02, 1)]);   // same voxel, different class
        let (keep, _) = thin_cloud(&c, &cfg(10.0, "uniform"), &ThinParams::default(), None).unwrap();
        assert_eq!(keep, vec![true, true]);
    }
    #[test]
    fn keep_classes_pass_through_and_ground_voxel_override() {
        let mut cf = cfg(10.0, "uniform");
        cf.thin_keep_classes = vec![6];
        cf.thin_ground_cm = Some(50.0);
        let c = cloud(&[(0.01, 0.0, 0.0, 6), (0.02, 0.0, 0.0, 6), (0.1, 0.0, 0.0, 2), (0.3, 0.0, 0.0, 2), (0.6, 0.0, 0.0, 2)]);
        let (keep, _) = thin_cloud(&c, &cf, &ThinParams::default(), None).unwrap();
        assert!(keep[0] && keep[1]);                   // class 6 untouched
        assert_eq!(keep[2..].iter().filter(|&&k| k).count(), 2); // ground: 0.1,0.3 share a 50 cm voxel; 0.6 alone
    }
    #[test]
    fn deterministic_and_tile_independent() {
        let mut v = vec![];
        let mut s = 7u64;
        for _ in 0..4000 { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            v.push((((s >> 33) % 3000) as f64 / 1000.0, ((s >> 13) % 3000) as f64 / 1000.0, ((s >> 43) % 2000) as f64 / 1000.0, 1u8)); }
        let c = cloud(&v);
        let a = thin_cloud(&c, &cfg(5.0, "uniform"), &ThinParams::default(), None).unwrap().0;
        let b = thin_cloud(&c, &cfg(5.0, "uniform"), &ThinParams::default(), None).unwrap().0;
        assert_eq!(a, b);
        // shifting the whole cloud by 2^20 voxels (multi-tile) must not change which relative points survive
        let shift = 52_428.8; // 2^20 * 0.05 m
        let c2 = cloud(&v.iter().map(|p| (p.0 + shift, p.1, p.2, p.3)).collect::<Vec<_>>());
        let mut both = v.clone();
        both.extend(v.iter().map(|p| (p.0 + shift, p.1, p.2, p.3)));
        let cb = cloud(&both);
        let kb = thin_cloud(&cb, &cfg(5.0, "uniform"), &ThinParams::default(), None).unwrap().0;
        assert_eq!(&kb[..v.len()], &a[..]);
        let _ = c2;
    }
    #[test]
    fn adaptive_collapses_flat_dense_patch_but_keeps_fine_resolution_at_edges() {
        // dense flat patch 3x3 m at 1 cm spacing (z=0): interior collapses, border cells stay fine
        let mut v = vec![];
        for i in 0..300 { for j in 0..300 { v.push(((i as f64 + 0.5) * 0.01, (j as f64 + 0.5) * 0.01, 0.005, 1u8)); } }
        let c = cloud(&v);
        let uni = thin_cloud(&c, &cfg(1.0, "uniform"), &ThinParams::default(), None).unwrap().0.iter().filter(|&&k| k).count();
        let mut ca = cfg(1.0, "adaptive");
        ca.thin_adaptive_max_cm = 8.0;
        let ada = thin_cloud(&c, &ca, &ThinParams::default(), None).unwrap().0.iter().filter(|&&k| k).count();
        assert_eq!(uni, 90_000);
        assert!(ada < uni / 4, "adaptive {ada} vs uniform {uni}");
        assert!(ada > 2000, "borders keep fine detail: {ada}");
    }
    #[test]
    fn core_bounds_limit_output_only() {
        let c = cloud(&[(0.01, 0.0, 0.0, 1), (5.01, 0.0, 0.0, 1)]);
        let (keep, _) = thin_cloud(&c, &cfg(10.0, "uniform"), &ThinParams::default(), Some((0.0, -1.0, 1.0, 1.0))).unwrap();
        assert_eq!(keep, vec![true, false]);
    }
}
