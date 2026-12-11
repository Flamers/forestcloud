//! Rust port of forestcloud/stems.py (large stem / trunk candidate detector).
//! Same structure: HAG slice bins -> gated multi-scale ring-Hough (sparse voting) -> RANSAC+Taubin refine ->
//! chaining across bins -> pooled de-leaned Taubin fit -> 12-sector tracking -> score -> cross-chain NMS.
//! Both passes (A: 0.5 m bins chained, B: one thick slice) are ported.  Not ported: review-point export, core_bounds.
//! All lengths in metres; coordinates are local (any origin).

use std::f64::consts::PI;

const N_SECT: usize = 36;

#[derive(Clone, Debug)]
pub struct Params {
    pub slice_min: f64,
    pub slice_max: f64,
    pub bin: f64,
    pub cell: f64,
    pub min_bins: usize,
    pub min_arc: f64,
    pub min_ring: usize,
    pub track_max: f64,
    pub hough_min: f64,
    pub max_lean: f64,
    pub min_dbh: f64,
    pub max_dbh: f64,
    pub min_score: f64,
    pub multipass: bool,
    pub hough_min_b: f64,
    pub cell_b: f64,
    pub min_cont: f64,
    pub min_cont_b: f64,
    pub gate: f64,
    pub gate_b: f64,
    pub gate_vert: f64,
    pub b_max_interior: f64,
    pub b_min_arc: f64,
    pub b_max_dbh: f64,
    pub pts_per_m: f64,
    pub col_min_pts: f64,
    pub review_max_pts: usize,
}
impl Default for Params {
    fn default() -> Self {
        Params {
            slice_min: 0.5, slice_max: 3.0, bin: 0.5, cell: 0.03, min_bins: 3, min_arc: 0.30, min_ring: 12,
            track_max: 12.0, hough_min: 0.22, max_lean: 15.0, min_dbh: 0.30, max_dbh: 3.0, min_score: 0.4,
            multipass: true, hough_min_b: 0.15, cell_b: 0.05, min_cont: 0.5, min_cont_b: 0.7, gate: 14.0,
            gate_b: 24.0, gate_vert: 8.0, b_max_interior: 0.30, b_min_arc: 0.40, b_max_dbh: 1.2, pts_per_m: 25.0, col_min_pts: 8.0, review_max_pts: 20000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Cand {
    pub x: f64, pub y: f64, pub dbh: f64, pub score: f64, pub n: usize, pub rmse: f64, pub cov: f64,
    pub lean: f64, pub nbins: usize, pub extent: f64, pub pass: char,
    pub z_base: f64, pub interior: f64, pub continuity: f64,
    /// indices (into `Win::src`, i.e. original cloud rows) of the points inside the stem cylinder, for human review
    pub review: Vec<u32>,
    r: f64, ax: f64, ay: f64, bx: f64, by: f64, h_top: f64,
}

/// window points (HAG -0.5..track_max, non-ground), local metres
pub struct Win { pub x: Vec<f64>, pub y: Vec<f64>, pub z: Vec<f64>, pub h: Vec<f64>, pub src: Vec<u32> }

// ------------------------------------------------------------------ rng (xorshift64*)
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1) }
    #[inline] fn next(&mut self) -> u64 { self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27; self.0.wrapping_mul(0x2545F4914F6CDD1D) }
    #[inline] fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

// ------------------------------------------------------------------ circle fitting
fn taubin(px: &[f64], py: &[f64]) -> Option<(f64, f64, f64)> {
    let n = px.len();
    if n < 3 { return None; }
    let nf = n as f64;
    let (mut mx, mut my) = (0.0, 0.0);
    for i in 0..n { mx += px[i]; my += py[i]; }
    mx /= nf; my /= nf;
    let (mut mxx, mut myy, mut mxy, mut mxz, mut myz, mut mzz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let u = px[i] - mx; let v = py[i] - my; let z = u * u + v * v;
        mxx += u * u; myy += v * v; mxy += u * v; mxz += u * z; myz += v * z; mzz += z * z;
    }
    mxx /= nf; myy /= nf; mxy /= nf; mxz /= nf; myz /= nf; mzz /= nf;
    let mz = mxx + myy;
    let cov_xy = mxx * myy - mxy * mxy;
    let var_z = mzz - mz * mz;
    let a3 = 4.0 * mz;
    let a2 = -3.0 * mz * mz - mzz;
    let a1 = var_z * mz + 4.0 * cov_xy * mz - mxz * mxz - myz * myz;
    let a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var_z * cov_xy;
    let a22 = a2 + a2;
    let a33 = a3 + a3 + a3;
    let mut x = 0.0;
    let mut y = a0;
    for _ in 0..25 {
        let dy = a1 + x * (a22 + x * a33);
        if dy == 0.0 { break; }
        let xnew = x - y / dy;
        if xnew == x || !xnew.is_finite() { break; }
        let ynew = a0 + xnew * (a1 + xnew * (a2 + xnew * a3));
        if ynew.abs() >= y.abs() { break; }
        x = xnew; y = ynew;
    }
    let det = x * x - x * mz + cov_xy;
    if det.abs() < 1e-18 { return None; }
    let xc = (mxz * (myy - x) - myz * mxy) / det / 2.0;
    let yc = (myz * (mxx - x) - mxz * mxy) / det / 2.0;
    let rr = xc * xc + yc * yc + mz - 2.0 * x;
    if rr <= 0.0 || !rr.is_finite() { return None; }
    Some((xc + mx, yc + my, rr.sqrt()))
}

fn circ3(x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64) -> Option<(f64, f64, f64)> {
    let (a, b, c, d) = (x2 - x1, y2 - y1, x3 - x1, y3 - y1);
    let e = a * (x1 + x2) + b * (y1 + y2);
    let f = c * (x1 + x3) + d * (y1 + y3);
    let g = 2.0 * (a * (y3 - y2) - b * (x3 - x2));
    if g.abs() < 1e-9 { return None; }
    let cx = (d * e - b * f) / g;
    let cy = (a * f - c * e) / g;
    Some((cx, cy, (x1 - cx).hypot(y1 - cy)))
}

#[inline]
fn sector(dy: f64, dx: f64, n: usize) -> usize {
    let a = dy.atan2(dx);
    (((a + PI) / (2.0 * PI) * n as f64) as usize).min(n - 1)
}

// ------------------------------------------------------------------ 1 m CSR grid
struct Grid { gx0: f64, gy0: f64, nx: usize, ny: usize, cell: f64, starts: Vec<usize>, order: Vec<usize> }
impl Grid {
    fn new(x: &[f64], y: &[f64], cell: f64) -> Grid {
        let (mut xm, mut ym, mut xmx, mut ymx) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for i in 0..x.len() { xm = xm.min(x[i]); ym = ym.min(y[i]); xmx = xmx.max(x[i]); ymx = ymx.max(y[i]); }
        let (gx0, gy0) = (xm - 1e-6, ym - 1e-6);
        let nx = ((xmx - gx0) / cell) as usize + 1;
        let ny = ((ymx - gy0) / cell) as usize + 1;
        let key = |i: usize| (((y[i] - gy0) / cell) as usize) * nx + ((x[i] - gx0) / cell) as usize;
        let mut cnt = vec![0usize; nx * ny + 1];
        for i in 0..x.len() { cnt[key(i) + 1] += 1; }
        for c in 0..nx * ny { cnt[c + 1] += cnt[c]; }
        let starts = cnt.clone();
        let mut pos = cnt;
        let mut order = vec![0usize; x.len()];
        for i in 0..x.len() { let k = key(i); order[pos[k]] = i; pos[k] += 1; }
        Grid { gx0, gy0, nx, ny, cell, starts, order }
    }
    #[inline] fn range(&self, cx: f64, cy: f64, r: f64) -> (usize, usize, usize, usize) {
        let nr = (r / self.cell).ceil() as i64;
        let ix0 = ((cx - self.gx0) / self.cell) as i64;
        let iy0 = ((cy - self.gy0) / self.cell) as i64;
        ((ix0 - nr).max(0) as usize, (ix0 + nr).min(self.nx as i64 - 1) as usize, (iy0 - nr).max(0) as usize, (iy0 + nr).min(self.ny as i64 - 1) as usize)
    }
}

// ------------------------------------------------------------------ Hough
fn radii(rmin: f64, rmax: f64, ratio: f64) -> Vec<f64> {
    let n = (((rmax / rmin).ln() / ratio.ln()).ceil() as usize + 1).max(2);
    (0..n).map(|i| rmin * (rmax / rmin).powf(i as f64 / (n - 1) as f64)).collect()
}
fn groups(r: &[f64], cell0: f64) -> Vec<(Vec<f64>, f64)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < r.len() {
        let lo = r[i];
        let mut j = i;
        while j < r.len() && r[j] < 2.0 * lo { j += 1; }
        j = j.max(i + 1);
        out.push((r[i..j].to_vec(), cell0.max(lo / 3.5)));
        i = j;
    }
    out
}
struct Kern { dy_r: Vec<i32>, dx_r: Vec<i32>, w_r: f32, dy_d: Vec<i32>, dx_d: Vec<i32>, w_d: f32 }
fn ring_kernel(r: f64, cell: f64) -> Kern {
    let hw = (0.6 * cell).max(0.03 + 0.05 * r);
    let kr = ((r + hw) / cell).ceil() as i32 + 1;
    let (mut dy_r, mut dx_r, mut dy_d, mut dx_d) = (vec![], vec![], vec![], vec![]);
    for y in -kr..=kr { for x in -kr..=kr {
        let d = ((x as f64 * cell).powi(2) + (y as f64 * cell).powi(2)).sqrt();
        if (d - r).abs() <= hw { dy_r.push(y); dx_r.push(x); }
        if d <= r - hw - 0.02 { dy_d.push(y); dx_d.push(x); }
    }}
    let w_r = 1.0 / dy_r.len().max(1) as f32;
    let w_d = if dy_d.is_empty() { 0.0 } else { -0.6 / dy_d.len() as f32 };
    Kern { dy_r, dx_r, w_r, dy_d, dx_d, w_d }
}

/// returns peaks (cx, cy, r, score)
#[allow(clippy::too_many_arguments)]
fn hough_block(px: &[f64], py: &[f64], x0f: f64, y0f: f64, wxf: f64, wyf: f64, grp: &[(Vec<f64>, f64)],
               core: (f64, f64, f64, f64), thr: f64, max_peaks: usize, pad: f64) -> Vec<(f64, f64, f64, f64)> {
    let mut pk: Vec<(f64, f64, f64, f64)> = Vec::new();
    for (rad, cell) in grp {
        let sh = (pad - (1.2 * rad[rad.len() - 1] + 0.2)).max(0.0);
        let (x0, y0) = (x0f + sh, y0f + sh);
        let (wx, wy) = (wxf - 2.0 * sh, wyf - 2.0 * sh);
        let w = (wx / cell) as usize + 2;
        let h = (wy / cell) as usize + 2;
        let mut occ = vec![false; w * h];
        let mut cells: Vec<u32> = Vec::new();
        for i in 0..px.len() {
            let ix = ((px[i] - x0) / cell).floor();
            let iy = ((py[i] - y0) / cell).floor();
            if ix >= 0.0 && (ix as usize) < w && iy >= 0.0 && (iy as usize) < h {
                let k = iy as usize * w + ix as usize;
                if !occ[k] { occ[k] = true; cells.push(k as u32); }
            }
        }
        if cells.len() < 8 { continue; }
        let mut best = vec![-1.0f32; w * h];
        let mut bidx = vec![0u16; w * h];
        let mut acc = vec![0f32; w * h];
        for (ri, &r) in rad.iter().enumerate() {
            let k = ring_kernel(r, *cell);
            acc.iter_mut().for_each(|v| *v = 0.0);
            for &c in &cells {
                let (y0c, x0c) = ((c as usize / w) as i32, (c as usize % w) as i32);
                for t in 0..k.dy_r.len() {
                    let (y, x) = (y0c - k.dy_r[t], x0c - k.dx_r[t]);
                    if y >= 0 && (y as usize) < h && x >= 0 && (x as usize) < w { acc[y as usize * w + x as usize] += k.w_r; }
                }
                for t in 0..k.dy_d.len() {
                    let (y, x) = (y0c - k.dy_d[t], x0c - k.dx_d[t]);
                    if y >= 0 && (y as usize) < h && x >= 0 && (x as usize) < w { acc[y as usize * w + x as usize] += k.w_d; }
                }
            }
            for i in 0..w * h { if acc[i] > best[i] { best[i] = acc[i]; bidx[i] = ri as u16; } }
        }
        let nms = ((rad[0] * 1.2 / cell).round().max(3.0) as usize) | 1;
        let hw = (nms / 2) as i64;
        let thr32 = thr as f32;
        for y in 0..h { for x in 0..w {
            let b = best[y * w + x];
            if b < thr32 { continue; }
            let (cx, cy) = (x0 + (x as f64 + 0.5) * cell, y0 + (y as f64 + 0.5) * cell);
            if !(cx >= core.0 && cx < core.2 && cy >= core.1 && cy < core.3) { continue; }
            let mut is_max = true;
            'n: for dy in -hw..=hw { for dx in -hw..=hw {
                let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 { continue; }
                if best[yy as usize * w + xx as usize] > b { is_max = false; break 'n; }
            }}
            if is_max { pk.push((cx, cy, rad[bidx[y * w + x] as usize], b as f64)); }
        }}
    }
    if pk.is_empty() { return pk; }
    pk.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
    pk.truncate(max_peaks);
    let mut keep = vec![true; pk.len()];
    for i in 0..pk.len() {
        if !keep[i] { continue; }
        let lim = 0.7 * pk[i].2 + 0.04;
        for j in i + 1..pk.len() {
            if keep[j] && (pk[j].0 - pk[i].0).hypot(pk[j].1 - pk[i].1) <= lim { keep[j] = false; }
        }
    }
    pk.into_iter().zip(keep).filter(|(_, k)| *k).map(|(p, _)| p).collect()
}

// ------------------------------------------------------------------ refine (RANSAC + Taubin)
struct Refined { cx: f64, cy: f64, r: f64, rmse: f64, cov: f64, n: f64, intr: f64 }
fn refine(cx: f64, cy: f64, r0: f64, g: &Grid, sx: &[f64], sy: &[f64], min_pts: usize, seed: u64, n_iter: usize) -> Option<Refined> {
    let mut rng = Rng::new(seed.wrapping_add((cx * 50.0).round() as i64 as u64 * 7919).wrapping_add((cy * 50.0).round() as i64 as u64 * 104729).wrapping_add((r0 * 100.0).round() as u64));
    let rmax_s = 1.4 * r0 + 0.1;
    let rmin_a = 0.75 * r0 - 0.03;
    let rmax_p = 1.3 * r0 + 0.05;
    let (xa, xb, ya, yb) = g.range(cx, cy, rmax_s);
    let (mut bx, mut by) = (Vec::new(), Vec::new());
    for gy in ya..=yb { for gx in xa..=xb {
        let c = gy * g.nx + gx;
        for j in g.starts[c]..g.starts[c + 1] {
            let (x, y) = (sx[j], sy[j]);
            if (x - cx).hypot(y - cy) <= rmax_s { bx.push(x); by.push(y); }
        }
    }}
    let m = bx.len();
    if m < min_pts { return None; }
    let pool: Vec<usize> = (0..m).filter(|&j| { let d = (bx[j] - cx).hypot(by[j] - cy); d >= rmin_a && d <= rmax_p }).collect();
    let np = pool.len();
    if np < min_pts { return None; }
    let (mut best_n, mut bcx, mut bcy, mut br) = (0usize, 0.0, 0.0, 0.0);
    for _ in 0..n_iter {
        let (i1, i2, i3) = (pool[rng.below(np)], pool[rng.below(np)], pool[rng.below(np)]);
        if i1 == i2 || i2 == i3 || i1 == i3 { continue; }
        let Some((ccx, ccy, rr)) = circ3(bx[i1], by[i1], bx[i2], by[i2], bx[i3], by[i3]) else { continue };
        if rr < 0.75 * r0 || rr > 1.3 * r0 { continue; }
        if (ccx - cx).hypot(ccy - cy) > 0.4 * r0 + 0.05 { continue; }
        let tol = 0.02 + 0.03 * rr;
        let cnt = pool.iter().filter(|&&j| ((bx[j] - ccx).hypot(by[j] - ccy) - rr).abs() <= tol).count();
        if cnt > best_n { best_n = cnt; bcx = ccx; bcy = ccy; br = rr; }
    }
    if best_n < min_pts { return None; }
    let (mut ix, mut iy) = (Vec::with_capacity(np), Vec::with_capacity(np));
    let mut ni = 0;
    for _ in 0..2 {
        let tol = 0.02 + 0.03 * br;
        ix.clear(); iy.clear();
        for &j in &pool { if ((bx[j] - bcx).hypot(by[j] - bcy) - br).abs() <= tol { ix.push(bx[j]); iy.push(by[j]); } }
        ni = ix.len();
        match taubin(&ix, &iy) {
            Some((a, b, r)) if r >= 0.6 * r0 && r <= 1.6 * r0 => { bcx = a; bcy = b; br = r; }
            _ => { ni = 0; break; }
        }
    }
    if ni < min_pts { return None; }
    let tol = 0.02 + 0.03 * br;
    let (mut n_in, mut ss, mut nint) = (0usize, 0.0, 0usize);
    let mut hit = [false; N_SECT];
    for j in 0..m {
        let d = (bx[j] - bcx).hypot(by[j] - bcy);
        let e = d - br;
        if e.abs() <= tol { n_in += 1; ss += e * e; hit[sector(by[j] - bcy, bx[j] - bcx, N_SECT)] = true; }
        else if d < 0.6 * br { nint += 1; }
    }
    if n_in < min_pts { return None; }
    Some(Refined { cx: bcx, cy: bcy, r: br, rmse: (ss / n_in as f64).sqrt(), cov: hit.iter().filter(|&&h| h).count() as f64 / N_SECT as f64, n: n_in as f64, intr: nint as f64 / n_in as f64 })
}

// ------------------------------------------------------------------ pooled fit, tracking
struct Pooled { cx: f64, cy: f64, r: f64, rmse: f64, cov: f64, n: f64, intr: f64 }
#[allow(clippy::too_many_arguments)]
fn pooled(ax: f64, ay: f64, bx: f64, by: f64, r0: f64, hlo: f64, hhi: f64, w: &Win, g: &Grid, tolfac: f64) -> Option<Pooled> {
    let hm = 0.5 * (hlo + hhi);
    let (cxm, cym) = (ax + bx * hm, ay + by * hm);
    let lean = bx.abs().max(by.abs()) * (hhi - hlo) * 0.5;
    let rs = r0 * 1.3 + 0.12 + lean;
    let (xa, xb, ya, yb) = g.range(cxm, cym, rs);
    let (mut ux, mut uy) = (Vec::new(), Vec::new());
    for gy in ya..=yb { for gx in xa..=xb {
        let c = gy * g.nx + gx;
        for jj in g.starts[c]..g.starts[c + 1] {
            let j = g.order[jj];
            let h = w.h[j];
            if h < hlo || h > hhi { continue; }
            ux.push(w.x[j] - bx * h); uy.push(w.y[j] - by * h);
        }
    }}
    let mm = ux.len();
    let (mut ox, mut oy, mut r) = (ax, ay, r0);
    let (mut ix, mut iy) = (Vec::with_capacity(mm), Vec::with_capacity(mm));
    for _ in 0..3 {
        let tol = tolfac * (0.02 + 0.03 * r);
        ix.clear(); iy.clear();
        for j in 0..mm { if ((ux[j] - ox).hypot(uy[j] - oy) - r).abs() <= tol { ix.push(ux[j]); iy.push(uy[j]); } }
        let (ccx, ccy, rr) = taubin(&ix, &iy)?;
        if rr < 0.6 * r0 || rr > 1.6 * r0 || (ccx - ox).hypot(ccy - oy) > 0.6 * r0 + 0.1 { return None; }
        ox = ccx; oy = ccy; r = rr;
    }
    let tol = tolfac * (0.02 + 0.03 * r);
    let (mut ni, mut ss, mut nint) = (0usize, 0.0, 0usize);
    let mut hit = [false; N_SECT];
    for j in 0..mm {
        let d = (ux[j] - ox).hypot(uy[j] - oy);
        let e = d - r;
        if e.abs() <= tol { ni += 1; ss += e * e; hit[sector(uy[j] - oy, ux[j] - ox, N_SECT)] = true; }
        else if d < 0.6 * r { nint += 1; }
    }
    if ni < 3 { return None; }
    Some(Pooled { cx: ox, cy: oy, r, rmse: (ss / ni as f64).sqrt(), cov: hit.iter().filter(|&&h| h).count() as f64 / N_SECT as f64, n: ni as f64, intr: nint as f64 / ni as f64 })
}

#[allow(clippy::too_many_arguments)]
fn track(ax: f64, ay: f64, bx: f64, by: f64, r: f64, w: &Win, g: &Grid, hmax: f64, dh: f64) -> (Vec<u32>, f64) {
    let hbase = -0.5;
    let nbn = ((hmax - hbase) / dh) as usize + 1;
    let mut sup = vec![[false; 12]; nbn];
    let rs = r + 0.3 + bx.abs().max(by.abs()) * hmax;
    let (xa, xb, ya, yb) = g.range(ax + bx * 1.3, ay + by * 1.3, rs);
    let (mut gsum, mut gn) = (0.0, 0usize);
    for gy in ya..=yb { for gx in xa..=xb {
        let c = gy * g.nx + gx;
        for jj in g.starts[c]..g.starts[c + 1] {
            let j = g.order[jj];
            let h = w.h[j];
            if h < hbase || h > hmax { continue; }
            let (cx, cy) = (ax + bx * h, ay + by * h);
            let d = (w.x[j] - cx).hypot(w.y[j] - cy);
            if h < 0.6 && d < r + 1.5 { gsum += w.z[j] - h; gn += 1; }
            let tol = 0.04 + 0.06 * r + 0.012 * h.max(0.0);
            if (d - r).abs() <= tol {
                let b = ((h - hbase) / dh) as i64;
                if b < 0 || b as usize >= nbn { continue; }
                sup[b as usize][sector(w.y[j] - cy, w.x[j] - cx, 12)] = true;
            }
        }
    }}
    (sup.iter().map(|s| s.iter().filter(|&&v| v).count() as u32).collect(), if gn > 0 { gsum / gn as f64 } else { f64::NAN })
}

// ------------------------------------------------------------------ detector
struct Row { bin: usize, cx: f64, cy: f64, r: f64, rmse: f64, cov: f64, n: f64, intr: f64, hough: f64 }

fn wcount(px: &[f64], py: &[f64], nx: usize, ny: usize) -> Vec<f32> {
    let mut cnt = vec![0f32; nx * ny];
    for i in 0..px.len() { cnt[py[i] as usize * nx + px[i] as usize] += 1.0; }
    // 2x2 window sum over cells [i-1,i] x [j-1,j] (scipy uniform_filter size=2, constant 0 padding) -> value stored at (i,j)
    let mut out = vec![0f32; nx * ny];
    for y in 0..ny { for x in 0..nx {
        let mut s = cnt[y * nx + x];
        if x > 0 { s += cnt[y * nx + x - 1]; }
        if y > 0 { s += cnt[(y - 1) * nx + x]; if x > 0 { s += cnt[(y - 1) * nx + x - 1]; } }
        out[y * nx + x] = s;
    }}
    out
}

/// Fine-scale vertical-column prefilter (port of stems._column_gate): >= min(3,nb) HAG bins with >= min_pts returns in a 3x3 block
/// of 0.25 m cells, reduced to the 1 m gate grid and dilated by one cell. Stripes keep memory bounded by tile width.
fn column_gate(qxs: &[f64], qys: &[f64], bid: &[usize], nb: usize, gnx: usize, gny: usize, min_pts: f64) -> Vec<bool> {
    if min_pts <= 0.0 { return vec![true; gnx * gny]; }
    const K: usize = 4;
    let need = nb.min(3);
    let w = gnx * K;
    let stripe = 64usize;
    let mut out = vec![false; gnx * gny];
    let mut order: Vec<usize> = (0..qys.len()).collect();
    order.sort_by(|&a, &b| qys[a].partial_cmp(&qys[b]).unwrap());
    let mut y0 = 0;
    while y0 < gny {
        let y1 = (y0 + stripe).min(gny);
        let lo = order.partition_point(|&i| qys[i] < y0 as f64 - 1.0);
        let hi = order.partition_point(|&i| qys[i] < y1 as f64 + 1.0);
        if ((hi - lo) as f64) >= min_pts * need as f64 {
            let rows = (y1 - y0 + 2) * K;
            let mut cnt = vec![vec![0f32; rows * w]; nb];
            for &i in &order[lo..hi] {
                let iy = ((qys[i] - (y0 as f64 - 1.0)) * K as f64) as i64;
                let ix = (qxs[i] * K as f64) as i64;
                if iy >= 0 && (iy as usize) < rows && ix >= 0 && (ix as usize) < w { cnt[bid[i]][iy as usize * w + ix as usize] += 1.0; }
            }
            // 3x3 box sums per bin
            let mut sums = vec![vec![0f32; rows * w]; nb];
            for b in 0..nb {
                for y in 0..rows { for x in 0..w {
                    let mut v = 0.0;
                    for dy in -1i64..=1 { for dx in -1i64..=1 {
                        let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                        if yy >= 0 && xx >= 0 && (yy as usize) < rows && (xx as usize) < w { v += cnt[b][yy as usize * w + xx as usize]; }
                    }}
                    sums[b][y * w + x] = v;
                }}
            }
            let mut tmp = vec![0f32; nb];
            for y in K..K + (y1 - y0) * K { for x in 0..w {
                for b in 0..nb { tmp[b] = sums[b][y * w + x]; }
                tmp.sort_by(|a, b| b.partial_cmp(a).unwrap());
                if tmp[need - 1] as f64 >= min_pts {
                    out[(y0 + (y - K) / K) * gnx + x / K] = true;
                }
            }}
        }
        y0 += stripe;
    }
    let mut dil = vec![false; gnx * gny];
    for y in 0..gny { for x in 0..gnx { if out[y * gnx + x] {
        for dy in -1i64..=1 { for dx in -1i64..=1 {
            let (yy, xx) = (y as i64 + dy, x as i64 + dx);
            if yy >= 0 && xx >= 0 && (yy as usize) < gny && (xx as usize) < gnx { dil[yy as usize * gnx + xx as usize] = true; }
        }}
    }}}
    dil
}

pub fn detect(w: &Win, p: &Params, core_in: Option<(f64, f64, f64, f64)>) -> Vec<Cand> {
    let core_all = core_in.unwrap_or((-1e18, -1e18, 1e18, 1e18));
    // slice points
    let sel: Vec<usize> = (0..w.h.len()).filter(|&i| w.h[i] >= p.slice_min && w.h[i] < p.slice_max).collect();
    if sel.len() < p.min_ring * 3 { return vec![]; }
    let qx: Vec<f64> = sel.iter().map(|&i| w.x[i]).collect();
    let qy: Vec<f64> = sel.iter().map(|&i| w.y[i]).collect();
    let qh: Vec<f64> = sel.iter().map(|&i| w.h[i]).collect();
    let (qxm, qym) = (qx.iter().cloned().fold(f64::MAX, f64::min), qy.iter().cloned().fold(f64::MAX, f64::min));
    let qxs: Vec<f64> = qx.iter().map(|v| v - qxm).collect();
    let qys: Vec<f64> = qy.iter().map(|v| v - qym).collect();
    let gnx = qxs.iter().cloned().fold(0.0, f64::max) as usize + 2;
    let gny = qys.iter().cloned().fold(0.0, f64::max) as usize + 2;
    let rmin = (0.8 * p.min_dbh / 2.0).max(0.03);
    let rmax = (1.2 * p.max_dbh / 2.0).min(1.8);
    let pad = rmax * 1.2 + 0.3;

    // vertical coherence gate
    let nb_a = (((p.slice_max - p.slice_min) / p.bin).round() as usize).max(1);
    let mut vert = vec![0i8; gnx * gny];
    for b in 0..nb_a {
        let idx: Vec<usize> = (0..qh.len()).filter(|&i| (((qh[i] - p.slice_min) / p.bin) as usize).min(nb_a - 1) == b).collect();
        if (idx.len() as f64) < p.gate_vert { continue; }
        let px: Vec<f64> = idx.iter().map(|&i| qxs[i]).collect();
        let py: Vec<f64> = idx.iter().map(|&i| qys[i]).collect();
        let wc = wcount(&px, &py, gnx, gny);
        for k in 0..gnx * gny { if wc[k] as f64 >= p.gate_vert { vert[k] += 1; } }
    }
    let need = 3.min(nb_a) as i8;
    let bid_a: Vec<usize> = qh.iter().map(|&h| (((h - p.slice_min) / p.bin) as usize).min(nb_a - 1)).collect();
    let colok = column_gate(&qxs, &qys, &bid_a, nb_a, gnx, gny, p.col_min_pts);
    let vert_ok: Vec<bool> = vert.iter().zip(&colok).map(|(&v, &c)| v >= need && c).collect();
    let thick = wcount(&qxs, &qys, gnx, gny);
    let tg = p.gate_b.min(p.gate);
    if !(0..gnx * gny).any(|k| vert_ok[k] && thick[k] as f64 >= tg) { return vec![]; }

    // window grid
    let g = Grid::new(&w.x, &w.y, 1.0);
    let wgrid_pts = Win {
        x: g.order.iter().map(|&i| w.x[i]).collect(), y: g.order.iter().map(|&i| w.y[i]).collect(),
        z: g.order.iter().map(|&i| w.z[i]).collect(), h: g.order.iter().map(|&i| w.h[i]).collect(),
        src: vec![],
    };
    // after reorder g.order must be identity for the sorted copy
    let g = Grid { order: (0..w.h.len()).collect(), ..g };
    let wsorted = wgrid_pts;

    let run_pass = |binm: f64, min_bins_cfg: usize, thr: f64, cell0: f64, min_cont: f64, gate: f64| -> Vec<Cand> {
        let nb_bins = (((p.slice_max - p.slice_min) / binm).round() as usize).max(1);
        let grp = groups(&radii(rmin, rmax, 1.10), cell0);
        let mut rows: Vec<Row> = Vec::new();
        for b in 0..nb_bins {
            let sel_b: Vec<usize> = (0..qh.len()).filter(|&i| (((qh[i] - p.slice_min) / binm) as usize).min(nb_bins - 1) == b).collect();
            if sel_b.len() < p.min_ring { continue; }
            let bx: Vec<f64> = sel_b.iter().map(|&i| qx[i]).collect();
            let by: Vec<f64> = sel_b.iter().map(|&i| qy[i]).collect();
            let bxs: Vec<f64> = sel_b.iter().map(|&i| qxs[i]).collect();
            let bys: Vec<f64> = sel_b.iter().map(|&i| qys[i]).collect();
            let wc = wcount(&bxs, &bys, gnx, gny);
            let mut act: Vec<bool> = (0..gnx * gny).map(|k| wc[k] as f64 >= gate && vert_ok[k]).collect();
            if !act.iter().any(|&a| a) { continue; }
            // 3x3 dilation
            let mut dil = vec![false; gnx * gny];
            for y in 0..gny { for x in 0..gnx { if act[y * gnx + x] {
                for dy in -1i64..=1 { for dx in -1i64..=1 {
                    let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                    if yy >= 0 && xx >= 0 && (yy as usize) < gny && (xx as usize) < gnx { dil[yy as usize * gnx + xx as usize] = true; }
                }}
            }}}
            act = dil;
            let bgrid = Grid::new(&bx, &by, 1.0);
            let bsx: Vec<f64> = bgrid.order.iter().map(|&i| bx[i]).collect();
            let bsy: Vec<f64> = bgrid.order.iter().map(|&i| by[i]).collect();
            // 1 m raster of this bin's points for window extraction
            let t = 24usize;
            let padc = pad.ceil() as usize + 1;
            let mut ys = 0;
            while ys < gny {
                let ye = (ys + t).min(gny);
                let mut xs = 0;
                while xs < gnx {
                    let xe = (xs + t).min(gnx);
                    let any = (ys..ye).any(|y| (xs..xe).any(|x| act[y * gnx + x]));
                    let (cx0, cy0) = (qxm + xs as f64, qym + ys as f64);
                    let (cx1, cy1) = (qxm + xe as f64, qym + ye as f64);
                    let outside = cx1 <= core_all.0 || cx0 >= core_all.2 || cy1 <= core_all.1 || cy0 >= core_all.3;
                    if any && !outside {
                        let (xlo, xhi) = (xs.saturating_sub(padc), (xe + padc).min(gnx));
                        let (ylo, yhi) = (ys.saturating_sub(padc), (ye + padc).min(gny));
                        let (mut px, mut py) = (Vec::new(), Vec::new());
                        for i in 0..bxs.len() {
                            let (ix, iy) = (bxs[i] as usize, bys[i] as usize);
                            if ix >= xlo && ix < xhi && iy >= ylo && iy < yhi { px.push(bx[i]); py.push(by[i]); }
                        }
                        if px.len() >= p.min_ring {
                            let pk = hough_block(&px, &py, cx0 - pad, cy0 - pad, (cx1 - cx0) + 2.0 * pad, (cy1 - cy0) + 2.0 * pad,
                                                 &grp, (cx0.max(core_all.0), cy0.max(core_all.1), cx1.min(core_all.2), cy1.min(core_all.3)), thr, 4000, pad);
                            for (pcx, pcy, pr, ps) in pk {
                                if let Some(r) = refine(pcx, pcy, pr, &bgrid, &bsx, &bsy, p.min_ring, 12345, 150) {
                                    rows.push(Row { bin: b, cx: r.cx, cy: r.cy, r: r.r, rmse: r.rmse, cov: r.cov, n: r.n, intr: r.intr, hough: ps });
                                }
                            }
                        }
                    }
                    xs += t;
                }
                ys += t;
            }
        }
        if rows.is_empty() { return vec![]; }
        rows.retain(|c| c.cov >= p.min_arc * 0.8 && c.rmse <= 0.30 * c.r + 0.01 && c.intr <= 0.8 && c.r >= rmin * 0.9 && c.r <= rmax * 1.1);
        if rows.is_empty() { return vec![]; }
        let min_bins = min_bins_cfg.min(nb_bins);
        let qual = |c: &Row| c.cov * (1.0 - (c.rmse / (0.3 * c.r + 0.01)).min(1.0)) * (1.0 - 0.5 * c.intr.min(1.0)) + 0.1 * c.hough.min(1.0);
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by(|&a, &b| qual(&rows[b]).partial_cmp(&qual(&rows[a])).unwrap());
        let mut used = vec![false; rows.len()];
        let mut bins_idx: Vec<Vec<usize>> = vec![vec![]; nb_bins];
        for (i, c) in rows.iter().enumerate() { bins_idx[c.bin].push(i); }
        let find = |cxp: f64, cyp: f64, rm: f64, b: usize, used: &Vec<bool>| -> Option<usize> {
            let tol = 0.08 + 0.4 * rm;
            let mut bestc = (f64::MAX, None);
            for &i in &bins_idx[b] {
                if used[i] { continue; }
                let d = (rows[i].cx - cxp).hypot(rows[i].cy - cyp);
                let dr = (rows[i].r - rm).abs();
                if d <= tol && dr <= 0.35 * rm + 0.03 {
                    let cost = d / tol + dr / (0.35 * rm + 0.03);
                    if cost < bestc.0 { bestc = (cost, Some(i)); }
                }
            }
            bestc.1
        };
        let mut chains: Vec<Vec<(usize, usize)>> = Vec::new(); // (bin, row)
        for &s in &order {
            if used[s] { continue; }
            let mut members: Vec<(usize, usize)> = vec![(rows[s].bin, s)];
            used[s] = true;
            for dir in [1i64, -1] {
                let mut b = rows[s].bin as i64 + dir;
                let mut gaps = 0;
                let mut last = s;
                while b >= 0 && (b as usize) < nb_bins && gaps < 2 {
                    let mut rs: Vec<f64> = members.iter().map(|&(_, i)| rows[i].r).collect();
                    rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let rm = if rs.len() % 2 == 1 { rs[rs.len() / 2] } else { 0.5 * (rs[rs.len() / 2 - 1] + rs[rs.len() / 2]) };
                    if let Some(j) = find(rows[last].cx, rows[last].cy, rm, b as usize, &used) {
                        members.push((b as usize, j)); used[j] = true; last = j; gaps = 0;
                    } else { gaps += 1; }
                    b += dir;
                }
            }
            if members.len() >= min_bins { chains.push(members); }
        }
        let mut out = Vec::new();
        for mut members in chains {
            members.sort();
            let nbm = members.len();
            let hh: Vec<f64> = members.iter().map(|&(b, _)| p.slice_min + (b as f64 + 0.5) * binm).collect();
            let rr: Vec<&Row> = members.iter().map(|&(_, i)| &rows[i]).collect();
            let wts: Vec<f64> = rr.iter().map(|c| c.cov * c.n).collect();
            let ws: f64 = wts.iter().sum();
            let wn: Vec<f64> = wts.iter().map(|v| v / ws).collect();
            let mut rv: Vec<f64> = rr.iter().map(|c| c.r).collect();
            rv.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let r0 = if rv.len() % 2 == 1 { rv[rv.len() / 2] } else { 0.5 * (rv[rv.len() / 2 - 1] + rv[rv.len() / 2]) };
            let (ax, bx, ay, by);
            if nbm >= 3 {
                // weighted least squares  c = a + b*h
                let (sw, sh, shh) = (wn.iter().sum::<f64>(), (0..nbm).map(|i| wn[i] * hh[i]).sum::<f64>(), (0..nbm).map(|i| wn[i] * hh[i] * hh[i]).sum::<f64>());
                let det = sw * shh - sh * sh;
                let solve = |v: &dyn Fn(usize) -> f64| -> (f64, f64) {
                    let (sv, shv) = ((0..nbm).map(|i| wn[i] * v(i)).sum::<f64>(), (0..nbm).map(|i| wn[i] * hh[i] * v(i)).sum::<f64>());
                    ((shh * sv - sh * shv) / det, (sw * shv - sh * sv) / det)
                };
                let (a1, b1) = solve(&|i| rr[i].cx);
                let (a2, b2) = solve(&|i| rr[i].cy);
                ax = a1; bx = b1; ay = a2; by = b2;
            } else {
                ax = (0..nbm).map(|i| wn[i] * rr[i].cx).sum::<f64>(); ay = (0..nbm).map(|i| wn[i] * rr[i].cy).sum::<f64>();
                bx = 0.0; by = 0.0;
            }
            let lean = bx.hypot(by).atan().to_degrees();
            if lean > p.max_lean * 1.5 { continue; }
            let Some(pf) = pooled(ax, ay, bx, by, r0, p.slice_min, p.slice_max, &wsorted, &g, 1.0) else { continue };
            let dbh = 2.0 * pf.r;
            if dbh < p.min_dbh || dbh > p.max_dbh { continue; }
            let (cxh, cyh) = (pf.cx + bx * 1.3, pf.cy + by * 1.3);
            if !(cxh >= core_all.0 && cxh < core_all.2 && cyh >= core_all.1 && cyh < core_all.3) { continue; }
            let (sup, zb) = track(pf.cx, pf.cy, bx, by, pf.r, &wsorted, &g, p.track_max, 0.25);
            let supported: Vec<bool> = sup.iter().map(|&s| s >= 3).collect();
            let hb = -0.5;
            let b15 = ((1.5 - hb) / 0.25) as usize;
            let (mut lo, mut hi) = (b15, b15);
            if !supported[b15] {
                let cb = ((p.slice_min - hb) / 0.25) as usize..((p.slice_max - hb) / 0.25) as usize;
                match cb.into_iter().find(|&bb| supported[bb]) { Some(bb) => { lo = bb; hi = bb; } None => continue }
            }
            let mut k = hi + 1; let mut gaps = 0;
            while k < supported.len() && gaps < 2 { if supported[k] { hi = k; gaps = 0; } else { gaps += 1; } k += 1; }
            let mut k = lo as i64 - 1; gaps = 0;
            while k >= 0 && gaps < 2 { if supported[k as usize] { lo = k as usize; gaps = 0; } else { gaps += 1; } k -= 1; }
            let h_bot = (hb + lo as f64 * 0.25).max(0.0);
            let h_top = hb + (hi + 1) as f64 * 0.25;
            let extent = (h_top - h_bot).max(0.0);
            let s_bins = if nb_bins > 1 { (nbm as f64 / nb_bins as f64).min(1.0) } else { 0.5 };
            let nsl = ((p.slice_max - p.slice_min) / 0.25).round() as usize;
            let b0 = ((p.slice_min - hb) / 0.25).round() as usize;
            let cont = supported[b0..b0 + nsl].iter().filter(|&&s| s).count() as f64 / nsl as f64;
            if cont < min_cont { continue; }
            let s_arc = (pf.cov / 0.75).min(1.0);
            let s_fit = (1.0 - (pf.rmse / pf.r) / 0.15).max(0.0);
            let s_vert = (1.0 - lean / p.max_lean).max(0.0);
            let s_int = (1.0 - 2.0 * pf.intr).max(0.0);
            let s_ext = 0.5 * (extent / 2.5).min(1.0) + 0.5 * cont;
            let score = 0.15 * s_bins + 0.25 * s_arc + 0.15 * s_fit + 0.10 * s_vert + 0.10 * s_int + 0.25 * s_ext;
            if nb_bins == 1 && (pf.intr > p.b_max_interior || pf.cov < p.b_min_arc || dbh > p.b_max_dbh) { continue; }
            if pf.n < p.pts_per_m * pf.cov * 2.0 * PI * pf.r { continue; }
            if pf.cov < p.min_arc || pf.n < (p.min_ring * 2) as f64 || score < p.min_score { continue; }
            let zbase = if zb.is_finite() { zb } else { let mut d: Vec<f64> = (0..w.z.len()).map(|i| w.z[i] - w.h[i]).collect(); d.sort_by(|a, b| a.partial_cmp(b).unwrap()); d[d.len() / 2] };
            out.push(Cand { x: cxh, y: cyh, dbh, score, n: pf.n as usize, rmse: pf.rmse, cov: pf.cov, lean, nbins: nbm, extent, pass: if nb_bins > 1 { 'A' } else { 'B' },
                            z_base: zbase, interior: pf.intr, continuity: cont, review: vec![], r: pf.r, ax: pf.cx, ay: pf.cy, bx, by, h_top });
        }
        out
    };

    let mut out = run_pass(p.bin, p.min_bins, p.hough_min, p.cell, p.min_cont, p.gate);
    if p.multipass {
        out.extend(run_pass(p.slice_max - p.slice_min, 1, p.hough_min_b, p.cell.max(p.cell_b), p.min_cont_b, p.gate_b));
    }
    out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut keep: Vec<Cand> = Vec::new();
    for d in out {
        if keep.iter().all(|k| (d.x - k.x).hypot(d.y - k.y) > 1.0 * d.r.max(k.r) + 0.1) { keep.push(d); }
    }
    keep.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap().then(a.y.partial_cmp(&b.y).unwrap()));
    if p.review_max_pts > 0 {
        for d in keep.iter_mut() {
            let hhi = (d.h_top + 0.25).min(p.track_max);
            let rad = d.r + 0.12;
            let (xa, xb, ya, yb) = g.range(d.ax + d.bx * 0.5 * (hhi - 0.5), d.ay + d.by * 0.5 * (hhi - 0.5), rad + d.bx.abs().max(d.by.abs()) * (hhi + 0.5) * 0.5);
            let mut idx: Vec<u32> = Vec::new();
            for gy in ya..=yb { for gx in xa..=xb {
                let c = gy * g.nx + gx;
                for jj in g.starts[c]..g.starts[c + 1] {
                    let j = g.order[jj];
                    let h = w.h[j];
                    if h < -0.5 || h > hhi { continue; }
                    if (w.x[j] - (d.ax + d.bx * h)).hypot(w.y[j] - (d.ay + d.by * h)) <= rad { idx.push(j as u32); }
                }
            }}
            idx.sort_unstable();
            if idx.len() > p.review_max_pts {
                let n = idx.len();
                idx = (0..p.review_max_pts).map(|t| idx[(t as f64 * (n - 1) as f64 / (p.review_max_pts - 1).max(1) as f64) as usize]).collect();
            }
            d.review = idx.into_iter().map(|j| w.src[j as usize]).collect();
        }
    }
    keep
}
