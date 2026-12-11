//! fcproto - Rust port of the forestcloud cleaning stages (noise, ground/HAG, stems, thinning).
//! Tiling and the multi-file runner remain in the Python implementation; `--copc OUT` writes the COPC from Rust.
//!
//!   fcproto run FILE.laz|.las [-o PREFIX] [--set key=value]... [--read-threads N] [--dump] [--quiet]
//! Writes PREFIX.report.json, PREFIX.stems.csv/.geojson/.review.csv and (with --dump) PREFIX.fcout.
mod cloud;
mod config;
mod copc;
mod ground;
mod knn;
mod lasio;
mod noise;
mod pipeline;
mod stems;
mod thin;

#[repr(C)]
struct Pmc { cb: u32, pf: u32, peak_ws: usize, ws: usize, a: usize, b: usize, c: usize, d: usize, pagefile: usize, peak_pagefile: usize }
#[cfg(windows)]
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn K32GetProcessMemoryInfo(h: isize, p: *mut Pmc, cb: u32) -> i32;
}
#[cfg(windows)]
fn peak_mb() -> f64 {
    unsafe {
        let mut p: Pmc = std::mem::zeroed();
        p.cb = std::mem::size_of::<Pmc>() as u32;
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb);
        p.peak_ws as f64 / 1048576.0
    }
}
#[cfg(not(windows))]
fn peak_mb() -> f64 { std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))).map(|kb| kb / 1024.0).unwrap_or(0.0) }

fn usage() -> ! {
    eprintln!("usage: fcproto run FILE.laz [-o PREFIX] [--set key=value]... [--read-threads N] [--dump] [--core x0,y0,x1,y1] [--stems-bin] [--copc OUT.copc.laz [--copc-format 6|7|8] [--no-hag] [--wkt-file F]] [--quiet]\n       keys: same names as the Python Config (noise_classes=7,18  thin_voxel_cm=1  stems_enable=false ...)");
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.iter().peekable();
    if it.peek().map(|a| a.as_str()) == Some("run") { it.next(); }
    let (mut path, mut prefix, mut dump, mut quiet, mut threads) = (None, None, false, false, 1usize);
    let (mut core, mut stems_bin) = (None, false);
    let (mut copc_out, mut copc_fmt, mut copc_hag, mut wkt_file): (Option<String>, u8, bool, Option<String>) = (None, 6, true, None);
    let mut cfg = config::Config::default();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-o" => prefix = it.next().cloned(),
            "--set" => {
                let kv = it.next().unwrap_or_else(|| usage());
                let (k, v) = kv.split_once('=').unwrap_or_else(|| usage());
                if let Err(e) = cfg.set(k, v) { eprintln!("{e}"); std::process::exit(2); }
            }
            "--read-threads" => threads = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--dump" => dump = true,
            "--stems-bin" => stems_bin = true,
            "--core" => {
                let v: Vec<f64> = it.next().unwrap_or_else(|| usage()).split(',').filter_map(|t| t.parse().ok()).collect();
                if v.len() != 4 { usage() }
                core = Some((v[0], v[1], v[2], v[3]));
            }
            "--copc" => copc_out = Some(it.next().unwrap_or_else(|| usage()).clone()),
            "--copc-format" => copc_fmt = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--no-hag" => copc_hag = false,
            "--wkt-file" => wkt_file = Some(it.next().unwrap_or_else(|| usage()).clone()),
            "--quiet" => quiet = true,
            s if s.starts_with('-') => usage(),
            _ => path = Some(a.clone()),
        }
    }
    let path = path.unwrap_or_else(|| usage());
    let prefix = prefix.unwrap_or_else(|| path.trim_end_matches(".laz").trim_end_matches(".las").to_string());
    let mut r = match pipeline::run(&path, &cfg, threads, core, copc_out.is_some()) { Ok(r) => r, Err(e) => { eprintln!("error: {e}"); std::process::exit(1); } };
    if let Some(out) = &copc_out {
        let t = std::time::Instant::now();
        let info = r.src_info.take().expect("raw records kept");
        let wkt = wkt_file.as_ref().and_then(|p| std::fs::read(p).ok()).map(|w| String::from_utf8_lossy(&w).trim_end_matches('\0').to_string()).filter(|w| !w.is_empty());
        let c = &r.cloud;
        let o = copc::Opts { pdrf_min: copc_fmt, hag: copc_hag, wkt };
        match copc::write(&info, &c.src, &c.cls, &r.hag, &r.keep, c.scale, c.off, &o, out) {
            Ok(s) => r.stages.push(("copc", t.elapsed().as_secs_f64(), vec![("n", s.n as f64), ("nodes", s.nodes as f64), ("levels", s.levels as f64),
                ("bytes", s.bytes as f64), ("sec_prepare", s.sec_prepare), ("sec_nodes", s.sec_nodes), ("sec_finish", s.sec_finish)])),
            Err(copc::Error::Unsupported(m)) => { eprintln!("unsupported: {m}"); std::process::exit(3); }
            Err(copc::Error::Failed(m)) => { eprintln!("copc write failed: {m}"); std::process::exit(1); }
        }
    }
    let json = pipeline::report_json(&r, &path, peak_mb());
    let w = |name: &str, body: String| std::fs::write(format!("{prefix}{name}"), body).unwrap_or_else(|e| eprintln!("cannot write {prefix}{name}: {e}"));
    w(".report.json", json.clone());
    if cfg.stems_enable {
        w(".stems.csv", pipeline::stems_csv(&r));
        w(".stems.geojson", pipeline::stems_geojson(&r));
        w(".stems.review.csv", pipeline::stems_review_csv(&r));
    }
    if stems_bin && cfg.stems_enable {
        w(".stems.jsonl", pipeline::stems_jsonl(&r));
        pipeline::stems_rev(&r, &format!("{prefix}.stems.rev")).unwrap_or_else(|e| eprintln!("stems.rev failed: {e}"));
    }
    if dump { pipeline::dump(&r, &format!("{prefix}.fcout")).unwrap_or_else(|e| eprintln!("dump failed: {e}")); }
    if !quiet {
        let tot: f64 = r.stages.iter().map(|s| s.1).sum();
        for (name, sec, _) in &r.stages { println!("{name:16} {sec:8.3} s"); }
        println!("{:16} {:8.3} s   peak RSS {:.0} MB   in {} -> out {}   stem candidates {}", "TOTAL", tot, peak_mb(), r.n_in, r.keep.iter().filter(|&&k| k).count(), r.cands.len());
    }
}
