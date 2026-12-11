//! Pipeline configuration; field names and defaults mirror `forestcloud.config.Config` (Python).
//! All lengths are metres (thin_voxel_cm: centimetres) whatever the CRS unit; stages convert to native units.

#[derive(Clone, Debug)]
pub struct Config {
    // classes
    pub noise_classes: Vec<u8>,
    pub ground_class: u8,
    // missed noise
    pub detect_missed_noise: bool,
    pub noise_k: usize,
    pub noise_std_ratio: f64,
    pub noise_voxel_m: f64,
    // ground / missed ground
    pub detect_missed_ground: bool,
    pub ground_grid_m: f64,
    pub ground_tol_m: f64,
    // HAG clip
    pub hag_min: f64,
    pub hag_max: f64,
    // thinning
    pub thin_voxel_cm: f64,
    pub thin_mode: String, // "uniform" | "adaptive"
    pub thin_adaptive_max_cm: f64,
    pub thin_ground_cm: Option<f64>,
    pub thin_keep_classes: Vec<u8>,
    // stems
    pub stems_enable: bool,
    pub stems: crate::stems::Params,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            noise_classes: vec![7, 18],
            ground_class: 2,
            detect_missed_noise: true,
            noise_k: 8,
            noise_std_ratio: 3.0,
            noise_voxel_m: 1.0,
            detect_missed_ground: true,
            ground_grid_m: 1.0,
            ground_tol_m: 0.15,
            hag_min: -5.0,
            hag_max: 360.0,
            thin_voxel_cm: 1.0,
            thin_mode: "uniform".into(),
            thin_adaptive_max_cm: 10.0,
            thin_ground_cm: None,
            thin_keep_classes: vec![],
            stems_enable: true,
            stems: crate::stems::Params::default(),
        }
    }
}

fn list(v: &str) -> Vec<u8> {
    v.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().expect("class list: comma separated integers")).collect()
}
fn b(v: &str) -> bool { matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on") }
fn f(v: &str) -> f64 { v.parse().unwrap_or_else(|_| panic!("expected a number, got {v:?}")) }

impl Config {
    /// apply one `key=value` override (same keys as the Python Config, `stem_*` keys included)
    pub fn set(&mut self, key: &str, v: &str) -> Result<(), String> {
        let s = &mut self.stems;
        match key {
            "noise_classes" => self.noise_classes = list(v),
            "ground_class" => self.ground_class = f(v) as u8,
            "detect_missed_noise" => self.detect_missed_noise = b(v),
            "noise_k" => self.noise_k = f(v) as usize,
            "noise_std_ratio" => self.noise_std_ratio = f(v),
            "noise_voxel_m" => self.noise_voxel_m = f(v),
            "detect_missed_ground" => self.detect_missed_ground = b(v),
            "ground_grid_m" => self.ground_grid_m = f(v),
            "ground_tol_m" => self.ground_tol_m = f(v),
            "hag_min" => self.hag_min = f(v),
            "hag_max" => self.hag_max = f(v),
            "thin_voxel_cm" => self.thin_voxel_cm = f(v),
            "thin_mode" => self.thin_mode = v.to_string(),
            "thin_adaptive_max_cm" => self.thin_adaptive_max_cm = f(v),
            "thin_ground_cm" => self.thin_ground_cm = if v == "none" { None } else { Some(f(v)) },
            "thin_keep_classes" => self.thin_keep_classes = list(v),
            "stems_enable" => self.stems_enable = b(v),
            "stem_slice_min_m" => s.slice_min = f(v),
            "stem_slice_max_m" => s.slice_max = f(v),
            "stem_min_dbh_m" => s.min_dbh = f(v),
            "stem_max_dbh_m" => s.max_dbh = f(v),
            "stem_min_score" => s.min_score = f(v),
            "stem_bin_m" => s.bin = f(v),
            "stem_cell_m" => s.cell = f(v),
            "stem_min_bins" => s.min_bins = f(v) as usize,
            "stem_min_arc" => s.min_arc = f(v),
            "stem_min_ring_pts" => s.min_ring = f(v) as usize,
            "stem_track_max_m" => s.track_max = f(v),
            "stem_hough_min" => s.hough_min = f(v),
            "stem_max_lean_deg" => s.max_lean = f(v),
            "stem_review_max_pts" => s.review_max_pts = f(v) as usize,
            "stem_multipass" => s.multipass = b(v),
            "stem_hough_min_b" => s.hough_min_b = f(v),
            "stem_cell_b_m" => s.cell_b = f(v),
            "stem_min_cont" => s.min_cont = f(v),
            "stem_min_cont_b" => s.min_cont_b = f(v),
            "stem_b_max_interior" => s.b_max_interior = f(v),
            "stem_b_min_arc" => s.b_min_arc = f(v),
            "stem_gate_pts" => s.gate = f(v),
            "stem_gate_pts_b" => s.gate_b = f(v),
            "stem_gate_vert_pts" => s.gate_vert = f(v),
            "stem_b_max_dbh_m" => s.b_max_dbh = f(v),
            "stem_min_pts_per_arc_m" => s.pts_per_m = f(v),
            "stem_col_min_pts" => s.col_min_pts = f(v),
            _ => return Err(format!("unknown config key {key:?}")),
        }
        Ok(())
    }
}
