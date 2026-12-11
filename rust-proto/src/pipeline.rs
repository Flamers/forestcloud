//! End-to-end per-file pipeline (same stage order as forestcloud/pipeline.py, minus the COPC writer):
//! read -> drop noise -> missed noise -> ground surface -> missed ground -> HAG -> clip -> stems -> thin.
use crate::cloud::Cloud;
use crate::config::Config;
use crate::ground::{self, Stats};
use crate::stems::{self, Cand, Win};
use crate::thin::{self, ThinParams};
use std::time::Instant;

pub struct Report {
    pub cloud: Cloud,
    pub hag: Vec<f32>,
    pub keep: Vec<bool>,
    pub n_in: usize,
    pub stages: Vec<(&'static str, f64, Stats)>,
    pub cands: Vec<Cand>,
    /// origin (native units) of the local frame the stem detector worked in
    pub stem_origin: (f64, f64),
    /// source records/header (only when run with `keep_raw`)
    pub src_info: Option<crate::lasio::SrcInfo>,
}

/// `core` (native units, half-open x0,y0,x1,y1): tile mode - every stage sees the whole (buffered) cloud, but stems and
/// the thinned output are restricted to the core rectangle.
pub fn run(path: &str, cfg: &Config, read_threads: usize, core: Option<(f64, f64, f64, f64)>, keep_raw: bool) -> Result<Report, String> {
    let mut stages: Vec<(&'static str, f64, Stats)> = Vec::new();
    let mut t = Instant::now();
    let mut lap = |name: &'static str, st: Stats, stages: &mut Vec<(&'static str, f64, Stats)>| { stages.push((name, t.elapsed().as_secs_f64(), st)); t = Instant::now(); };

    let (mut c, src_info) = crate::lasio::read_full(path, read_threads, keep_raw)?;
    let n_in = c.len();
    lap("read", vec![("n", n_in as f64)], &mut stages);
    if n_in == 0 { return Err("empty point cloud".into()); }

    let mut none: Vec<f32> = Vec::new();
    let st = crate::noise::drop_noise_classes(&mut c, &mut none, cfg);
    lap("drop_noise", st, &mut stages);
    if cfg.detect_missed_noise {
        let st = crate::noise::find_missed_noise(&mut c, &mut none, cfg);
        lap("missed_noise", st, &mut stages);
    }
    let surf = ground::build_surface(&c, cfg, None);
    lap("ground_surface", vec![("n_ground", surf.n_ground as f64), ("tin_mode_is_tin", (surf.mode == "tin") as i32 as f64)], &mut stages);
    let surf = if cfg.detect_missed_ground {
        let (s, st) = ground::find_missed_ground(&mut c, surf, cfg);
        lap("missed_ground", st, &mut stages);
        s
    } else { surf };
    let mut hag = ground::compute_hag(&c, &surf);
    drop(surf);
    lap("hag", vec![("n", c.len() as f64)], &mut stages);
    let st = ground::clip_hag(&mut c, &mut hag, cfg);
    lap("clip_hag", st, &mut stages);

    // stems (before thinning, like the Python pipeline)
    let mut cands = Vec::new();
    let (mut ox, mut oy) = (0.0, 0.0);
    if cfg.stems_enable {
        let sp = &cfg.stems;
        let mut w = Win { x: vec![], y: vec![], z: vec![], h: vec![], src: vec![] };
        let (x0, y0, _, _) = c.extent();
        ox = x0; oy = y0;
        for i in 0..c.len() {
            let h = hag[i] as f64;
            if h >= -0.5 && h <= sp.track_max && c.cls[i] != cfg.ground_class && !cfg.noise_classes.contains(&c.cls[i]) {
                w.x.push((c.fx(i) - x0) * c.uxy); w.y.push((c.fy(i) - y0) * c.uxy);
                w.z.push(c.fz(i) * c.uz); w.h.push(h); w.src.push(i as u32);
            }
        }
        let core_local = core.map(|(a, b, cc, d)| ((a - x0) * c.uxy, (b - y0) * c.uxy, (cc - x0) * c.uxy, (d - y0) * c.uxy));
        cands = stems::detect(&w, sp, core_local);
        lap("stems", vec![("n_candidates", cands.len() as f64), ("n_window_points", w.h.len() as f64)], &mut stages);
    }

    let (keep, st) = thin::thin_cloud(&c, cfg, &ThinParams::default(), core)?;
    lap("thin", st, &mut stages);
    Ok(Report { cloud: c, hag, keep, n_in, stages, cands, stem_origin: (ox, oy), src_info: if keep_raw { Some(src_info) } else { None } })
}

// ------------------------------------------------------------------ outputs
fn num(v: f64) -> String { if v.is_finite() { if v == v.trunc() && v.abs() < 1e15 { format!("{}", v as i64) } else { format!("{v:.6}") } } else { "null".into() } }

pub fn report_json(r: &Report, path: &str, peak_mb: f64) -> String {
    let mut s = format!("{{\n \"file\": {:?},\n \"n_in\": {},\n \"n_out\": {},\n \"peak_rss_mb\": {:.0},\n \"stages\": {{\n", path, r.n_in, r.keep.iter().filter(|&&k| k).count(), peak_mb);
    for (i, (name, sec, st)) in r.stages.iter().enumerate() {
        s += &format!("  \"{name}\": {{\"sec\": {sec:.3}");
        for (k, v) in st { s += &format!(", \"{k}\": {}", num(*v)); }
        s += if i + 1 < r.stages.len() { "},\n" } else { "}\n" };
    }
    s + " }\n}\n"
}

pub fn stems_csv(r: &Report) -> String {
    let c = &r.cloud;
    let mut s = String::from("id,x,y,z_base,height_extent,dbh_m,n_points,circle_fit_rmse,arc_coverage,score,lean_deg,n_bins\n");
    for (i, k) in r.cands.iter().enumerate() {
        s += &format!("{},{:.3},{:.3},{:.3},{:.2},{:.3},{},{:.4},{:.3},{:.3},{:.1},{}\n", i + 1,
            k.x / c.uxy + r.stem_origin.0, k.y / c.uxy + r.stem_origin.1, k.z_base / c.uz, k.extent, k.dbh, k.n, k.rmse, k.cov, k.score, k.lean, k.nbins);
    }
    s
}

pub fn stems_geojson(r: &Report) -> String {
    let c = &r.cloud;
    let mut s = String::from("{\"type\":\"FeatureCollection\",\"features\":[\n");
    for (i, k) in r.cands.iter().enumerate() {
        s += &format!("{}{{\"type\":\"Feature\",\"geometry\":{{\"type\":\"Point\",\"coordinates\":[{:.3},{:.3},{:.3}]}},\"properties\":{{\"id\":{},\"dbh_m\":{:.3},\"score\":{:.3},\"height_extent\":{:.2},\"n_points\":{},\"arc_coverage\":{:.3},\"lean_deg\":{:.1}}}}}",
            if i > 0 { ",\n" } else { "" }, k.x / c.uxy + r.stem_origin.0, k.y / c.uxy + r.stem_origin.1, k.z_base / c.uz + 1.3 / c.uz, i + 1, k.dbh, k.score, k.extent, k.n, k.cov, k.lean);
    }
    s + "\n]}\n"
}

pub fn stems_review_csv(r: &Report) -> String {
    let c = &r.cloud;
    let mut s = String::from("stem_id,x,y,z,hag,classification\n");
    for (i, k) in r.cands.iter().enumerate() {
        for &j in &k.review {
            let j = j as usize;
            s += &format!("{},{:.3},{:.3},{:.3},{:.2},{}\n", i + 1, c.fx(j), c.fy(j), c.fz(j), r.hag[j], c.cls[j]);
        }
    }
    s
}

/// Dump of the thinned result for the Python COPC writer: "FCP2", n (u64), then per kept point
/// src row (u32, index into the source file), classification (u8, ground relabelling applied), hag (f32 metres)
pub fn dump(r: &Report, path: &str) -> std::io::Result<()> {
    use std::io::Write;
    let c = &r.cloud;
    let idx: Vec<usize> = (0..c.len()).filter(|&i| r.keep[i]).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"FCP2")?;
    f.write_all(&(idx.len() as u64).to_le_bytes())?;
    for &i in &idx { f.write_all(&c.src[i].to_le_bytes())?; }
    for &i in &idx { f.write_all(&[c.cls[i]])?; }
    for &i in &idx { f.write_all(&r.hag[i].to_le_bytes())?; }
    Ok(())
}

/// machine-readable stems for the Python tiler: one JSON object per line (native-unit x/y/z_base, metres elsewhere)
/// plus a binary file with, per candidate in order, its review points: src row (u32), class (u8), hag (f32).
pub fn stems_jsonl(r: &Report) -> String {
    let c = &r.cloud;
    let mut s = String::new();
    for (i, k) in r.cands.iter().enumerate() {
        s += &format!("{{\"id\":{},\"x\":{:.4},\"y\":{:.4},\"z_base\":{:.4},\"height_extent\":{:.3},\"dbh_m\":{:.4},\"n_points\":{},\"circle_fit_rmse\":{:.5},\"arc_coverage\":{:.4},\"score\":{:.4},\"lean_deg\":{:.3},\"n_bins\":{},\"interior_ratio\":{:.4},\"continuity\":{:.4},\"pass_id\":\"{}\",\"n_review\":{}}}\n",
            i, k.x / c.uxy + r.stem_origin.0, k.y / c.uxy + r.stem_origin.1, k.z_base / c.uz, k.extent, k.dbh, k.n, k.rmse, k.cov, k.score, k.lean, k.nbins, k.interior, k.continuity, k.pass, k.review.len());
    }
    s
}

pub fn stems_rev(r: &Report, path: &str) -> std::io::Result<()> {
    use std::io::Write;
    let c = &r.cloud;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for k in &r.cands {
        for &j in &k.review { f.write_all(&c.src[j as usize].to_le_bytes())?; }
        for &j in &k.review { f.write_all(&[c.cls[j as usize]])?; }
        for &j in &k.review { f.write_all(&r.hag[j as usize].to_le_bytes())?; }
    }
    Ok(())
}
