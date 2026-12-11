//! Noise handling: drop pre-classified noise, then find *missed* noise. Port of forestcloud/noise.py.
//!
//! Rules (non-ground points only; ground and protected classes 9/17/20 are never touched):
//!   LOW  z below a coarse true-terrain surface by more than 2 m
//!   ISO  the 3x3x3 voxel block holds only the point itself
//!   STAT the block holds <= k points and the mean distance to the k nearest neighbours exceeds a robust threshold
//! ISO/STAT candidates are kept when >= 2 points lie in the column below OR above them (0.5..3 m), which protects
//! canopy-top returns and tall thin tree tips.  The voxel adapts to point density (>= 1.5x the median kNN spacing
//! measured on reference windows), so sparse airborne and dense TLS data share the same defaults.
use crate::cloud::Cloud;
use crate::config::Config;
use crate::ground::{build_surface, Stats};
use crate::knn::Grid3;

const B: u64 = 1 << 21;
const ZR: u64 = 1 << 16;
const ZQ_M: f64 = 0.25;

pub fn drop_noise_classes(c: &mut Cloud, hag: &mut Vec<f32>, cfg: &Config) -> Stats {
    let n_in = c.len();
    let keep: Vec<bool> = c.cls.iter().map(|k| !cfg.noise_classes.contains(k)).collect();
    if keep.iter().any(|&k| !k) { c.retain(&keep, hag); }
    vec![("n_in", n_in as f64), ("n_removed", (n_in - c.len()) as f64), ("n_out", c.len() as f64)]
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27; self.0.wrapping_mul(0x2545F4914F6CDD1D) }
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// (median, MAD) of the mean kNN distance on up to 3 random windows of the tile (non-ground inner points)
fn reference_spacing(c: &Cloud, k: usize, is_ground: &[bool], unit: f64) -> Option<(f64, f64)> {
    let n = c.len();
    let step = (n / 200_000).max(1);
    let cand: Vec<usize> = (0..n).step_by(step).filter(|&i| !is_ground[i]).collect();
    if cand.is_empty() { return None; }
    let mut rng = Rng(12345 * 2654435761 + 1);
    let mut chosen: Vec<usize> = Vec::new();
    while chosen.len() < 3.min(cand.len()) {
        let i = cand[(rng.next() % cand.len() as u64) as usize];
        if !chosen.contains(&i) { chosen.push(i); }
    }
    let (x0, y0, x1, y1) = c.extent();
    let dens = n as f64 / ((x1 - x0) * (y1 - y0)).max(1.0);
    let win = (120_000.0 / dens).sqrt().clamp(6.0 * unit, 40.0 * unit);
    let edge = (4.0 * unit).min(win / 4.0);
    let mut meds: Vec<f64> = Vec::new();
    for &ci in &chosen {
        let (wx, wy) = (c.fx(ci), c.fy(ci));
        let mut pts: Vec<[f64; 3]> = Vec::new();
        let mut ng: Vec<bool> = Vec::new();
        for i in 0..n {
            let (x, y) = (c.fx(i), c.fy(i));
            if (x - wx).abs() < win / 2.0 && (y - wy).abs() < win / 2.0 { pts.push([x, y, c.fz(i)]); ng.push(!is_ground[i]); }
        }
        if pts.len() < k + 2 { continue; }
        let cell = (win * win / pts.len() as f64).sqrt().max(1e-3) * 2.0; // ~2 point spacings
        let g = Grid3::new(pts.clone(), cell);
        let mut inner_d = Vec::new();
        let mut cnt = 0;
        for (j, p) in pts.iter().enumerate() {
            if (p[0] - wx).abs() < win / 2.0 - edge && (p[1] - wy).abs() < win / 2.0 - edge && ng[j] { cnt += 1; }
        }
        if cnt <= 50 { continue; }
        for (j, p) in pts.iter().enumerate() {
            if (p[0] - wx).abs() < win / 2.0 - edge && (p[1] - wy).abs() < win / 2.0 - edge && ng[j] {
                inner_d.push(g.mean_knn(*p, k, f64::INFINITY, None));
            }
        }
        meds.extend(inner_d);
    }
    if meds.is_empty() { return None; }
    let med = median(&mut meds.clone());
    let mut dev: Vec<f64> = meds.iter().map(|d| (d - med).abs()).collect();
    Some((med, median(&mut dev)))
}

/// per unique voxel: points in its 3x3x3 neighbourhood (9 monotone two-pointer sweeps over sorted unique keys)
fn block_counts(uk: &[u64], uc: &[u32]) -> Vec<u32> {
    let u = uk.len();
    let mut out = vec![0u32; u];
    for dx in -1i64..=1 { for dy in -1i64..=1 {
        let off = dx * (B * B) as i64 + dy * B as i64;
        let mut j = 0usize;
        for i in 0..u {
            let lo = (uk[i] as i64 + off - 1) as u64;
            let hi = (uk[i] as i64 + off + 1) as u64;
            while j < u && uk[j] < lo { j += 1; }
            let mut k = j;
            while k < u && uk[k] <= hi { out[i] += uc[k]; k += 1; }
        }
    }}
    out
}

/// detect and REMOVE missed noise; returns stats
pub fn find_missed_noise(c: &mut Cloud, hag: &mut Vec<f32>, cfg: &Config) -> Stats {
    let n = c.len();
    let n_in = n;
    let mut st: Stats = vec![("n_in", n_in as f64)];
    if !cfg.detect_missed_noise || n == 0 {
        st.push(("n_removed", 0.0));
        return st;
    }
    let k = cfg.noise_k;
    let (mx, mz) = (1.0 / c.uxy, 1.0 / c.uz); // metres -> native
    let (noise_low, noise_min_hag, gap) = (2.0 * mz, 1.0 * mz, 3.0 * mz);
    let support_cell = 2.0 * mx;
    let need = 2u32;
    let iso_max = 1u32;
    let protect: &[u8] = if cfg.ground_class == 2 { &[9, 17, 20] } else { &[] };
    let is_ground: Vec<bool> = c.cls.iter().map(|&q| q == cfg.ground_class || protect.contains(&q)).collect();
    let rf = reference_spacing(c, k, &is_ground, mx);
    let mut vox = cfg.noise_voxel_m * mx;
    if let Some((med, _)) = rf { vox = vox.max(1.5 * med); }
    st.push(("voxel_m", vox * c.uxy));
    // voxel grid origin = min corner of the data (native units)
    let o = [
        (0..n).map(|i| c.x[i]).min().unwrap() as f64 * c.scale[0] + c.off[0],
        (0..n).map(|i| c.y[i]).min().unwrap() as f64 * c.scale[1] + c.off[1],
        (0..n).map(|i| c.z[i]).min().unwrap() as f64 * c.scale[2] + c.off[2],
    ];
    let vkey = |x: f64, y: f64, z: f64| -> u64 {
        let ix = ((x - o[0]) / vox).floor() as i64 + 2;
        let iy = ((y - o[1]) / vox).floor() as i64 + 2;
        let iz = ((z - o[2]) / vox).floor() as i64 + 2;
        ((ix as u64 * B + iy as u64) * B) + iz as u64
    };
    let mut kv: Vec<(u64, u32)> = (0..n).map(|i| (vkey(c.fx(i), c.fy(i), c.fz(i)), i as u32)).collect();
    kv.sort_unstable();
    let (mut uk, mut uc) = (Vec::<u64>::new(), Vec::<u32>::new());
    let mut run_of = vec![0u32; n];
    for (j, &(key, idx)) in kv.iter().enumerate() {
        if j == 0 || key != kv[j - 1].0 { uk.push(key); uc.push(1); } else { *uc.last_mut().unwrap() += 1; }
        run_of[idx as usize] = (uk.len() - 1) as u32;
    }
    drop(kv);
    let n27u = block_counts(&uk, &uc);
    drop((uk, uc));
    // terrain floor: coarse true surface
    let surf = build_surface(c, cfg, Some(3.0f64.max(3.0 * cfg.ground_grid_m)));
    let (mut low, mut iso, mut sparse) = (vec![false; n], vec![false; n], vec![false; n]);
    for i in 0..n {
        if is_ground[i] { continue; }
        let hag_e = c.fz(i) - surf.height_at(c.fx(i), c.fy(i)) as f64;
        low[i] = hag_e < -noise_low;
        if low[i] || hag_e < noise_min_hag { continue; }
        let n27 = n27u[run_of[i] as usize];
        iso[i] = n27 <= iso_max;
        sparse[i] = !iso[i] && n27 <= k as u32;
    }
    drop((n27u, run_of));
    let cand: Vec<usize> = (0..n).filter(|&i| iso[i] || sparse[i]).collect();
    st.push(("n_candidates_sparse", cand.len() as f64));

    // ---- vertical-support protection: >= need points 0.25-3 m below or above in the +-1 cell column
    let zres = ZQ_M * mz;
    let cellkey = |x: f64, y: f64| -> u64 {
        (((x - o[0]) / support_cell).floor() as i64 + 2) as u64 * B + (((y - o[1]) / support_cell).floor() as i64 + 2) as u64
    };
    let zq = |z: f64| -> u64 { (((z - o[2]) / zres).floor() as i64 + 2).clamp(0, ZR as i64 - 1) as u64 };
    let nbr: Vec<i64> = (-1i64..=1).flat_map(|dx| (-1i64..=1).map(move |dy| dx * B as i64 + dy)).collect();
    let cks: Vec<u64> = cand.iter().map(|&i| cellkey(c.fx(i), c.fy(i))).collect();
    let mut wanted: Vec<u64> = cks.iter().flat_map(|&q| nbr.iter().map(move |&d| (q as i64 + d) as u64)).collect();
    wanted.sort_unstable();
    wanted.dedup();
    let mut allk: Vec<u64> = Vec::new();
    if !wanted.is_empty() {
        for i in 0..n {
            let kk = cellkey(c.fx(i), c.fy(i));
            if wanted.binary_search(&kk).is_ok() { allk.push(kk * ZR + zq(c.fz(i))); }
        }
    }
    allk.sort_unstable();
    let count = |lo: u64, hi: u64| -> u32 { (allk.partition_point(|&v| v <= hi) - allk.partition_point(|&v| v < lo)) as u32 };
    let span = (gap / zres).ceil() as i64;
    let mut protected = vec![false; cand.len()];
    for (ci, &i) in cand.iter().enumerate() {
        let z = zq(c.fz(i)) as i64;
        let cl = |v: i64| v.clamp(0, ZR as i64 - 1) as u64;
        let (lo_q, hi_q, lo_a, hi_a) = (cl(z - span), cl(z - 2), cl(z + 2), cl(z + span));
        let (mut below, mut above) = (0u32, 0u32);
        for &d in &nbr {
            let base = (cks[ci] as i64 + d) as u64 * ZR;
            below += count(base + lo_q, base + hi_q);
            above += count(base + lo_a, base + hi_a);
        }
        protected[ci] = below >= need || above >= need;
    }
    drop((allk, wanted));

    // ---- statistical outlier test for unsupported sparse candidates
    let mut stat = vec![false; n];
    let ci_list: Vec<usize> = (0..cand.len()).filter(|&j| !protected[j] && !iso[cand[j]]).map(|j| cand[j]).collect();
    if let (false, Some((med, mad))) = (ci_list.is_empty(), rf) {
        let thr = (med + cfg.noise_std_ratio * 1.4826 * mad).max(1.5 * med).min(1.5 * vox);
        let cap = 2.0 * vox;
        st.push(("stat_threshold_m", thr * c.uxy));
        st.push(("ref_median_m", med * c.uxy));
        let ccell = |x: f64, y: f64, z: f64| -> [i64; 3] { [((x - o[0]) / cap).floor() as i64, ((y - o[1]) / cap).floor() as i64, ((z - o[2]) / cap).floor() as i64] };
        let pack = |q: [i64; 3]| ((q[0] + 4) as u64) << 42 | ((q[1] + 4) as u64) << 21 | (q[2] + 4) as u64;
        let mut cells: Vec<u64> = ci_list.iter().flat_map(|&i| {
            let q = ccell(c.fx(i), c.fy(i), c.fz(i));
            (-1..=1).flat_map(move |dx| (-1..=1).flat_map(move |dy| (-1..=1).map(move |dz| pack([q[0] + dx, q[1] + dy, q[2] + dz]))))
        }).collect();
        cells.sort_unstable();
        cells.dedup();
        let mut pts: Vec<[f64; 3]> = Vec::new();
        for i in 0..n {
            let (x, y, z) = (c.fx(i), c.fy(i), c.fz(i));
            if cells.binary_search(&pack(ccell(x, y, z))).is_ok() { pts.push([x, y, z]); }
        }
        let g = Grid3::new(pts, cap);
        for &i in &ci_list {
            let d = g.mean_knn([c.fx(i), c.fy(i), c.fz(i)], k, cap, Some(cap));
            if d > thr { stat[i] = true; }
        }
    }
    // ---- removal
    let mut rm = low.clone();
    let (mut n_iso, mut n_stat, mut n_prot) = (0, 0, 0);
    for (j, &i) in cand.iter().enumerate() {
        if protected[j] { n_prot += 1; }
        if !protected[j] && iso[i] { rm[i] = true; n_iso += 1; }
    }
    for i in 0..n { if stat[i] && !iso[i] { rm[i] = true; n_stat += 1; } }
    let n_low = low.iter().filter(|&&v| v).count();
    let keep: Vec<bool> = rm.iter().map(|&r| !r).collect();
    c.retain(&keep, hag);
    st.push(("n_low", n_low as f64));
    st.push(("n_isolated", n_iso as f64));
    st.push(("n_statistical", n_stat as f64));
    st.push(("n_protected", n_prot as f64));
    st.push(("n_removed", (n_in - c.len()) as f64));
    st.push(("n_out", c.len() as f64));
    st
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cloud(pts: &[(f64, f64, f64, u8)]) -> Cloud {
        Cloud { x: pts.iter().map(|p| (p.0 * 1000.0) as i32).collect(), y: pts.iter().map(|p| (p.1 * 1000.0) as i32).collect(),
                z: pts.iter().map(|p| (p.2 * 1000.0) as i32).collect(), cls: pts.iter().map(|p| p.3).collect(), src: vec![],
                scale: [0.001; 3], off: [0.0; 3], uxy: 1.0, uz: 1.0 }
    }
    #[test]
    fn drops_classes_7_and_18() {
        let mut c = cloud(&[(0.0, 0.0, 0.0, 2), (1.0, 0.0, 0.0, 7), (2.0, 0.0, 0.0, 18), (3.0, 0.0, 0.0, 1)]);
        let st = drop_noise_classes(&mut c, &mut vec![], &Config::default());
        assert_eq!(c.len(), 2);
        assert!(st.contains(&("n_removed", 2.0)));
    }
    /// ground plane + dense canopy blob + a floating point above the canopy gap + a point below ground
    fn scene() -> Cloud {
        let mut v = vec![];
        for i in 0..60 { for j in 0..60 { v.push((i as f64, j as f64, 0.0, 2u8)); } }          // ground
        for i in 0..200 { v.push((20.0 + (i % 10) as f64 * 0.3, 20.0 + (i / 10) as f64 * 0.3, 10.0 + (i % 7) as f64 * 0.2, 1u8)); } // canopy
        v.push((45.0, 45.0, 40.0, 1));   // floating bird: nothing below within 3 m
        v.push((30.0, 30.0, -8.0, 1));   // below ground
        cloud(&v)
    }
    #[test]
    fn removes_floating_and_below_ground_but_keeps_canopy() {
        let mut c = scene();
        let n0 = c.len();
        let cfg = Config::default();
        let st = find_missed_noise(&mut c, &mut vec![], &cfg);
        assert!(n0 - c.len() >= 2, "{st:?}");
        assert!(!c.cls.iter().zip(&c.z).any(|(&k, &z)| k == 1 && z < -1000), "below-ground point must go");
        assert!(!c.cls.iter().zip(&c.z).any(|(&k, &z)| k == 1 && z > 30_000), "floating point must go");
        assert_eq!(c.cls.iter().filter(|&&k| k == 1).count(), 200, "canopy intact");
        assert_eq!(c.cls.iter().filter(|&&k| k == 2).count(), 3600, "ground untouched");
    }
    #[test]
    fn tall_tip_over_canopy_is_protected_by_vertical_support() {
        let mut v: Vec<(f64, f64, f64, u8)> = vec![];
        for i in 0..60 { for j in 0..60 { v.push((i as f64, j as f64, 0.0, 2u8)); } }
        for i in 0..200 { v.push((20.0 + (i % 10) as f64 * 0.3, 20.0 + (i / 10) as f64 * 0.3, 10.0 + (i % 7) as f64 * 0.2, 1u8)); }
        v.push((22.0, 22.0, 12.5, 1)); // tip 1 m above the crown top, canopy directly below
        let mut c = cloud(&v);
        find_missed_noise(&mut c, &mut vec![], &Config::default());
        assert!(c.z.iter().any(|&z| z == 12_500), "supported tip must be protected");
    }
}
