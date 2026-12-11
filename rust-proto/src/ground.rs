//! True-ground surface (grid-reduced ground -> Delaunay TIN -> DEM raster), missed-ground relabelling, HAG, clip.
//! Port of forestcloud/ground.py. The surface is never a plane (flat only if fewer than 3 reduced points exist).
use crate::cloud::Cloud;
use crate::config::Config;
use delaunator::{triangulate, Point};

pub type Stats = Vec<(&'static str, f64)>;
const MIN_GROUND_POINTS: usize = 50;

pub struct Surface {
    pub x0: f64,
    pub y0: f64,
    pub res: f64,
    pub nx: usize,
    pub ny: usize,
    pub dem: Vec<f32>, // (ny, nx); node (i, j) at (x0 + j*res, y0 + i*res)
    pub n_ground: usize,
    pub mode: &'static str, // "tin" | "fallback" | "flat"
    pub gx: Vec<f64>,       // reduced ground xy (support queries)
    pub gy: Vec<f64>,
}

impl Surface {
    /// bilinear terrain height (native units), edge-clamped outside the raster; f32 arithmetic like the Python original
    #[inline]
    pub fn height_at(&self, x: f64, y: f64) -> f32 {
        let (nx, ny) = (self.nx, self.ny);
        let fx = ((x - self.x0) / self.res).clamp(0.0, (nx - 1) as f64);
        let fy = ((y - self.y0) / self.res).clamp(0.0, (ny - 1) as f64);
        let j0 = (fx as usize).min(nx.saturating_sub(2));
        let i0 = (fy as usize).min(ny.saturating_sub(2));
        let (tx, ty) = ((fx - j0 as f64) as f32, (fy - i0 as f64) as f32);
        let (j1, i1) = ((j0 + 1).min(nx - 1), (i0 + 1).min(ny - 1));
        let d = &self.dem;
        let h0 = d[i0 * nx + j0] * (1.0 - tx) + d[i0 * nx + j1] * tx;
        let h1 = d[i1 * nx + j0] * (1.0 - tx) + d[i1 * nx + j1] * tx;
        h0 * (1.0 - ty) + h1 * ty
    }
}

/// mean (x, y, z) of the ground points per `cell` XY cell via a dense accumulation grid (area-bound memory)
fn grid_reduce_ground(c: &Cloud, gclass: u8, ext: (f64, f64, f64, f64), mut cell: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (x0, y0, x1, y1) = ext;
    let dims = |cell: f64| (((x1 - x0) / cell) as usize + 1, ((y1 - y0) / cell) as usize + 1);
    let (mut nx, mut ny) = dims(cell);
    while nx * ny > 30_000_000 { cell *= 1.5; (nx, ny) = dims(cell); }
    let mut cnt = vec![0u32; nx * ny];
    let (mut sx, mut sy, mut sz) = (vec![0f64; nx * ny], vec![0f64; nx * ny], vec![0f64; nx * ny]);
    for i in 0..c.len() {
        if c.cls[i] != gclass { continue; }
        let (x, y, z) = (c.fx(i), c.fy(i), c.fz(i));
        let k = (((y - y0) / cell) as usize).min(ny - 1) * nx + (((x - x0) / cell) as usize).min(nx - 1);
        cnt[k] += 1; sx[k] += x - x0; sy[k] += y - y0; sz[k] += z;
    }
    let (mut rx, mut ry, mut rz) = (vec![], vec![], vec![]);
    for k in 0..nx * ny {
        if cnt[k] > 0 { let n = cnt[k] as f64; rx.push(sx[k] / n + x0); ry.push(sy[k] / n + y0); rz.push(sz[k] / n); }
    }
    (rx, ry, rz)
}

/// fallback ground proxy: 3rd-percentile z per coarse cell of *all* points (strided subsample of huge clouds)
fn lowest_percentile_points(c: &Cloud, cell: f64, q: f64, max_pts: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let step = (c.len() / max_pts).max(1);
    let idx: Vec<usize> = (0..c.len()).step_by(step).collect();
    let xm = idx.iter().map(|&i| c.fx(i)).fold(f64::MAX, f64::min);
    let ym = idx.iter().map(|&i| c.fy(i)).fold(f64::MAX, f64::min);
    let mut v: Vec<(i64, i64, f64, f64, f64)> = idx.iter().map(|&i| {
        let (x, y, z) = (c.fx(i), c.fy(i), c.fz(i));
        (((x - xm) / cell) as i64, ((y - ym) / cell) as i64, z, x, y)
    }).collect();
    v.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.partial_cmp(&b.2).unwrap()));
    let (mut rx, mut ry, mut rz) = (vec![], vec![], vec![]);
    let mut a = 0;
    while a < v.len() {
        let mut b = a;
        while b < v.len() && (v[b].0, v[b].1) == (v[a].0, v[a].1) { b += 1; }
        let p = &v[a + ((q * (b - a) as f64) as usize).min(b - a - 1)];
        rx.push(p.3); ry.push(p.4); rz.push(p.2);
        a = b;
    }
    (rx, ry, rz)
}

/// scan-convert the Delaunay triangles into a DEM raster, fill nodes outside the hull with the nearest covered value
fn raster_from_points(gx: &[f64], gy: &[f64], gz: &[f64], ext: (f64, f64, f64, f64), res: f64, max_nodes: f64)
    -> (f64, f64, f64, usize, usize, Vec<f32>) {
    let (mut x0, mut y0, mut x1, mut y1) = ext;
    x0 -= res; y0 -= res; x1 += res; y1 += res;
    let (w, h) = (x1 - x0, y1 - y0);
    let res = res.max((w * h / max_nodes).sqrt());
    let (nx, ny) = ((w / res).ceil() as usize + 1, (h / res).ceil() as usize + 1);
    let mut dem = vec![f32::NAN; nx * ny];
    let pts: Vec<Point> = gx.iter().zip(gy).map(|(&x, &y)| Point { x: x - x0, y: y - y0 }).collect();
    let tri = triangulate(&pts);
    let eps = -1e-9;
    for t in tri.triangles.chunks_exact(3) {
        let (a, b, c) = (t[0], t[1], t[2]);
        let (ax, ay, bx, by, cx, cy) = (pts[a].x, pts[a].y, pts[b].x, pts[b].y, pts[c].x, pts[c].y);
        let den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
        if den == 0.0 { continue; }
        let jmin = ((ax.min(bx).min(cx)) / res).ceil().max(0.0) as usize;
        let jmax = (((ax.max(bx).max(cx)) / res).floor().min((nx - 1) as f64)).max(-1.0);
        let imin = ((ay.min(by).min(cy)) / res).ceil().max(0.0) as usize;
        let imax = (((ay.max(by).max(cy)) / res).floor().min((ny - 1) as f64)).max(-1.0);
        if jmax < 0.0 || imax < 0.0 { continue; }
        for i in imin..=(imax as usize) {
            let qy = i as f64 * res;
            for j in jmin..=(jmax as usize) {
                let qx = j as f64 * res;
                let l1 = ((by - cy) * (qx - cx) + (cx - bx) * (qy - cy)) / den;
                let l2 = ((cy - ay) * (qx - cx) + (ax - cx) * (qy - cy)) / den;
                let l3 = 1.0 - l1 - l2;
                if l1 >= eps && l2 >= eps && l3 >= eps { dem[i * nx + j] = (l1 * gz[a] + l2 * gz[b] + l3 * gz[c]) as f32; }
            }
        }
    }
    // nearest-covered fill (multi-source BFS; the Python original uses an exact Euclidean distance transform)
    let mut q: Vec<u32> = (0..dem.len() as u32).filter(|&k| !dem[k as usize].is_nan()).collect();
    if q.is_empty() {
        let m = (gz.iter().sum::<f64>() / gz.len().max(1) as f64) as f32;
        dem.iter_mut().for_each(|v| *v = m);
    }
    let mut head = 0;
    while head < q.len() {
        let k = q[head] as usize; head += 1;
        let (i, j) = (k / nx, k % nx);
        let v = dem[k];
        let push = |ii: usize, jj: usize, dem: &mut Vec<f32>, q: &mut Vec<u32>| {
            let kk = ii * nx + jj;
            if dem[kk].is_nan() { dem[kk] = v; q.push(kk as u32); }
        };
        if j > 0 { push(i, j - 1, &mut dem, &mut q); }
        if j + 1 < nx { push(i, j + 1, &mut dem, &mut q); }
        if i > 0 { push(i - 1, j, &mut dem, &mut q); }
        if i + 1 < ny { push(i + 1, j, &mut dem, &mut q); }
    }
    (x0, y0, res, nx, ny, dem)
}

/// True terrain surface from ground-class points. `grid_m` (metres) overrides `cfg.ground_grid_m`.
pub fn build_surface(c: &Cloud, cfg: &Config, grid_m: Option<f64>) -> Surface {
    let grid = grid_m.unwrap_or(cfg.ground_grid_m) / c.uxy; // native units
    let n_g = c.cls.iter().filter(|&&k| k == cfg.ground_class).count();
    let ext = c.extent();
    if c.len() == 0 {
        return Surface { x0: 0.0, y0: 0.0, res: grid, nx: 2, ny: 2, dem: vec![0.0; 4], n_ground: 0, mode: "flat", gx: vec![], gy: vec![] };
    }
    let (mut mode, rx, ry, rz);
    if n_g >= MIN_GROUND_POINTS {
        mode = "tin";
        let mut cell = grid;
        loop {
            let r = grid_reduce_ground(c, cfg.ground_class, ext, cell);
            if r.0.len() <= 1_000_000 { (rx, ry, rz) = r; break; }
            cell *= 1.5;
        }
    } else {
        mode = "fallback";
        (rx, ry, rz) = lowest_percentile_points(c, (5.0 / c.uxy).max(5.0 * grid), 0.03, 4_000_000);
    }
    if rx.len() < 3 {
        let n = c.len().min(1 << 19);
        let mut z: Vec<f64> = (0..n).map(|i| c.fz(i)).collect();
        z.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = z[((z.len() - 1) as f64 * 0.02) as usize] as f32;
        mode = "flat";
        return Surface { x0: ext.0, y0: ext.1, res: grid, nx: 2, ny: 2, dem: vec![m; 4], n_ground: n_g, mode, gx: vec![], gy: vec![] };
    }
    let (x0, y0, res, nx, ny, dem) = raster_from_points(&rx, &ry, &rz, ext, grid * 0.5, 16_000_000.0);
    Surface { x0, y0, res, nx, ny, dem, n_ground: n_g, mode, gx: rx, gy: ry }
}

/// uniform grid over the reduced ground points answering "is any ground point within `r` of (x, y)?" exactly
struct Near { x0: f64, y0: f64, r: f64, nx: usize, ny: usize, starts: Vec<u32>, px: Vec<f64>, py: Vec<f64> }
impl Near {
    fn new(gx: &[f64], gy: &[f64], r: f64) -> Near {
        let x0 = gx.iter().cloned().fold(f64::MAX, f64::min) - 1e-6;
        let y0 = gy.iter().cloned().fold(f64::MAX, f64::min) - 1e-6;
        let nx = ((gx.iter().cloned().fold(f64::MIN, f64::max) - x0) / r) as usize + 1;
        let ny = ((gy.iter().cloned().fold(f64::MIN, f64::max) - y0) / r) as usize + 1;
        let key = |i: usize| (((gy[i] - y0) / r) as usize) * nx + ((gx[i] - x0) / r) as usize;
        let mut starts = vec![0u32; nx * ny + 1];
        for i in 0..gx.len() { starts[key(i) + 1] += 1; }
        for k in 0..nx * ny { starts[k + 1] += starts[k]; }
        let mut pos = starts.clone();
        let (mut px, mut py) = (vec![0.0; gx.len()], vec![0.0; gx.len()]);
        for i in 0..gx.len() { let k = key(i); px[pos[k] as usize] = gx[i]; py[pos[k] as usize] = gy[i]; pos[k] += 1; }
        Near { x0, y0, r, nx, ny, starts, px, py }
    }
    fn within(&self, x: f64, y: f64) -> bool {
        let (cx, cy) = (((x - self.x0) / self.r).floor() as i64, ((y - self.y0) / self.r).floor() as i64);
        for dy in -1..=1i64 { for dx in -1..=1i64 {
            let (xx, yy) = (cx + dx, cy + dy);
            if xx < 0 || yy < 0 || xx >= self.nx as i64 || yy >= self.ny as i64 { continue; }
            let k = yy as usize * self.nx + xx as usize;
            for j in self.starts[k] as usize..self.starts[k + 1] as usize {
                if (self.px[j] - x).hypot(self.py[j] - y) <= self.r { return true; }
            }
        }}
        false
    }
}

/// Relabel non-ground points on the terrain surface (within ground_tol_m, with real ground within support_m in XY).
/// Classification is modified in place; the surface is rebuilt once afterwards if anything changed.
pub fn find_missed_ground(c: &mut Cloud, surf: Surface, cfg: &Config) -> (Surface, Stats) {
    let before = c.cls.iter().filter(|&&k| k == cfg.ground_class).count();
    let mut st: Stats = vec![("ground_before", before as f64)];
    if !cfg.detect_missed_ground || c.len() == 0 || surf.gx.is_empty() {
        st.push(("n_relabelled", 0.0));
        st.push(("ground_after", before as f64));
        return (surf, st);
    }
    let tol = cfg.ground_tol_m / c.uz;
    let sup = (4.0f64).max(4.0 * cfg.ground_grid_m) / c.uxy;
    let mut skip = [false; 256];
    for &k in &cfg.noise_classes { skip[k as usize] = true; }
    skip[cfg.ground_class as usize] = true;
    if cfg.ground_class == 2 { for k in [6u8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18] { skip[k as usize] = true; } }
    let near = Near::new(&surf.gx, &surf.gy, sup);
    let (mut n_rel, mut n_cand) = (0usize, 0usize);
    for i in 0..c.len() {
        if skip[c.cls[i] as usize] { continue; }
        n_cand += 1;
        let (x, y) = (c.fx(i), c.fy(i));
        let dz = c.fz(i) - surf.height_at(x, y) as f64;
        if dz >= -tol && dz <= tol && near.within(x, y) { c.cls[i] = cfg.ground_class; n_rel += 1; }
    }
    st.push(("n_candidates", n_cand as f64));
    st.push(("n_relabelled", n_rel as f64));
    st.push(("pct_relabelled_of_candidates", 100.0 * n_rel as f64 / n_cand.max(1) as f64));
    st.push(("ground_after", (before + n_rel) as f64));
    let surf = if n_rel > 0 { build_surface(c, cfg, None) } else { surf };
    (surf, st)
}

/// height above the surface in METRES (f32)
pub fn compute_hag(c: &Cloud, surf: &Surface) -> Vec<f32> {
    (0..c.len()).map(|i| ((c.fz(i) - surf.height_at(c.fx(i), c.fy(i)) as f64) * c.uz) as f32).collect()
}

/// keep hag_min <= hag <= hag_max (NaN removed)
pub fn clip_hag(c: &mut Cloud, hag: &mut Vec<f32>, cfg: &Config) -> Stats {
    let n_in = c.len();
    let keep: Vec<bool> = hag.iter().map(|&h| h as f64 >= cfg.hag_min && h as f64 <= cfg.hag_max).collect();
    let below = hag.iter().filter(|&&h| (h as f64) < cfg.hag_min).count();
    c.retain(&keep, hag);
    vec![("n_in", n_in as f64), ("n_removed", (n_in - c.len()) as f64), ("n_below_min", below as f64), ("n_out", c.len() as f64)]
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tilted_cloud() -> Cloud {
        // ground on a 10% slope (z = 0.1 x), 2 m grid over 100x100 m, plus tree points 10 m above it
        let (mut x, mut y, mut z, mut cls) = (vec![], vec![], vec![], vec![]);
        for i in 0..50 { for j in 0..50 {
            let (px, py) = (i as f64 * 2.0, j as f64 * 2.0);
            x.push((px * 1000.0) as i32); y.push((py * 1000.0) as i32); z.push((px * 0.1 * 1000.0) as i32); cls.push(2);
        }}
        for i in 0..20 { let px = 10.0 + i as f64 * 4.0;
            x.push((px * 1000.0) as i32); y.push(50_000); z.push(((px * 0.1 + 10.0) * 1000.0) as i32); cls.push(1); }
        Cloud { x, y, z, cls, src: vec![], scale: [0.001; 3], off: [0.0; 3], uxy: 1.0, uz: 1.0 }
    }
    #[test]
    fn hag_is_relative_to_true_ground_not_a_plane() {
        let c = tilted_cloud();
        let s = build_surface(&c, &Config::default(), None);
        assert_eq!(s.mode, "tin");
        let h = compute_hag(&c, &s);
        for i in 0..2500 { assert!(h[i].abs() < 0.05, "ground hag {}", h[i]); }
        for i in 2500..2520 { assert!((h[i] - 10.0).abs() < 0.2, "tree hag {}", h[i]); }
    }
    #[test]
    fn units_scale_hag_to_metres() {
        let mut c = tilted_cloud();
        c.uz = 0.3048;
        let s = build_surface(&c, &Config::default(), None);
        let h = compute_hag(&c, &s);
        assert!((h[2510] - 10.0 * 0.3048).abs() < 0.2);
    }
    #[test]
    fn missed_ground_relabels_only_points_on_surface() {
        let mut c = tilted_cloud();
        // unclassified point on the surface near ground, and one 1 m above it
        for (px, dz) in [(40.0f64, 0.05f64), (40.0, 1.0)] {
            c.x.push((px * 1000.0) as i32); c.y.push(41_000); c.z.push(((px * 0.1 + dz) * 1000.0) as i32); c.cls.push(1);
        }
        let n = c.len();
        let cfg = Config::default();
        let s = build_surface(&c, &cfg, None);
        let (_, st) = find_missed_ground(&mut c, s, &cfg);
        assert_eq!(c.cls[n - 2], 2);
        assert_eq!(c.cls[n - 1], 1);
        assert!(st.iter().any(|(k, v)| *k == "n_relabelled" && *v >= 1.0));
    }
    #[test]
    fn clip_removes_out_of_range() {
        let mut c = tilted_cloud();
        let mut h: Vec<f32> = (0..c.len()).map(|i| if i % 100 == 0 { -9.0 } else if i % 101 == 0 { 400.0 } else { 1.0 }).collect();
        let n = c.len();
        let st = clip_hag(&mut c, &mut h, &Config::default());
        assert!(c.len() < n && c.len() == h.len());
        assert!(st.iter().any(|(k, v)| *k == "n_below_min" && *v > 0.0));
    }
}
