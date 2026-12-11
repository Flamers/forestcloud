//! Small exact k-nearest-neighbour helper (3-D hash grid), used by the noise stage in place of scipy's cKDTree.
use std::collections::HashMap;

pub struct Grid3 {
    pub pts: Vec<[f64; 3]>,
    cell: f64,
    o: [f64; 3],
    ranges: HashMap<u64, (u32, u32)>,
    order: Vec<u32>,
}

#[inline]
fn ck(c: [i64; 3]) -> u64 { ((c[0] as u64 & 0x1FFFFF) << 42) | ((c[1] as u64 & 0x1FFFFF) << 21) | (c[2] as u64 & 0x1FFFFF) }

impl Grid3 {
    pub fn new(pts: Vec<[f64; 3]>, cell: f64) -> Grid3 {
        let mut o = [f64::MAX; 3];
        for p in &pts { for d in 0..3 { o[d] = o[d].min(p[d]); } }
        let cellof = |p: &[f64; 3]| ck([((p[0] - o[0]) / cell) as i64, ((p[1] - o[1]) / cell) as i64, ((p[2] - o[2]) / cell) as i64]);
        let mut keyed: Vec<(u64, u32)> = pts.iter().enumerate().map(|(i, p)| (cellof(p), i as u32)).collect();
        keyed.sort_unstable();
        let mut ranges = HashMap::new();
        let mut a = 0;
        while a < keyed.len() {
            let mut b = a;
            while b < keyed.len() && keyed[b].0 == keyed[a].0 { b += 1; }
            ranges.insert(keyed[a].0, (a as u32, b as u32));
            a = b;
        }
        let order = keyed.iter().map(|k| k.1).collect();
        Grid3 { pts, cell, o, ranges, order }
    }

    /// Distances of the k nearest neighbours of `p` EXCLUDING one zero-distance match (p itself, assumed in the grid);
    /// neighbours farther than `ub` count as `cap` (or are dropped if cap is None). Returns the mean distance.
    pub fn mean_knn(&self, p: [f64; 3], k: usize, ub: f64, cap: Option<f64>) -> f64 {
        let c0 = [((p[0] - self.o[0]) / self.cell).floor() as i64, ((p[1] - self.o[1]) / self.cell).floor() as i64, ((p[2] - self.o[2]) / self.cell).floor() as i64];
        let mut best: Vec<f64> = Vec::with_capacity(k + 2); // ascending distances, at most k+1
        let mut r = 0i64;
        let rmax = if ub.is_finite() { (ub / self.cell).ceil() as i64 } else { i64::MAX };
        loop {
            for dx in -r..=r { for dy in -r..=r { for dz in -r..=r {
                if dx.abs().max(dy.abs()).max(dz.abs()) != r { continue; }
                if let Some(&(a, b)) = self.ranges.get(&ck([c0[0] + dx, c0[1] + dy, c0[2] + dz])) {
                    for j in a..b {
                        let q = &self.pts[self.order[j as usize] as usize];
                        let d = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt();
                        if d > ub { continue; }
                        if best.len() < k + 1 || d < *best.last().unwrap() {
                            let pos = best.partition_point(|&v| v <= d);
                            best.insert(pos, d);
                            best.truncate(k + 1);
                        }
                    }
                }
            }}}
            if best.len() == k + 1 && best[k] <= r as f64 * self.cell { break; }
            r += 1;
            if r > rmax || (r as usize) > 4096 { break; }
            if r > 1 && best.is_empty() && self.ranges.is_empty() { break; }
        }
        let mut d: Vec<f64> = if best.is_empty() { vec![] } else { best[1..].to_vec() };
        if let Some(c) = cap { while d.len() < k { d.push(c); } }
        if d.is_empty() { return f64::INFINITY; }
        d.iter().sum::<f64>() / d.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_brute_force() {
        let mut s = 12345u64;
        let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s % 100_000) as f64 / 1000.0 };
        let pts: Vec<[f64; 3]> = (0..500).map(|_| [rnd(), rnd() / 3.0, rnd() / 5.0]).collect();
        let g = Grid3::new(pts.clone(), 3.0);
        for q in pts.iter().take(40) {
            let mut d: Vec<f64> = pts.iter().map(|p| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()).collect();
            d.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let want = d[1..9].iter().sum::<f64>() / 8.0;
            assert!((g.mean_knn(*q, 8, f64::INFINITY, None) - want).abs() < 1e-9);
        }
    }
    #[test]
    fn upper_bound_pads_with_cap() {
        let pts = vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
        let g = Grid3::new(pts, 2.0);
        // k=3: one real neighbour at 0.5, two missing -> cap 2.0 -> mean (0.5+2+2)/3
        assert!((g.mean_knn([0.0, 0.0, 0.0], 3, 2.0, Some(2.0)) - 1.5).abs() < 1e-12);
    }
}
