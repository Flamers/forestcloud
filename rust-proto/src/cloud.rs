//! Point container (structure of arrays) + CRS unit detection.
//! Only the dimensions the ported stages need are kept: raw X/Y/Z, classification.

pub struct Cloud {
    pub x: Vec<i32>,
    pub y: Vec<i32>,
    pub z: Vec<i32>,
    pub cls: Vec<u8>,
    /// original row index of each point in the source file (empty = not tracked)
    pub src: Vec<u32>,
    pub scale: [f64; 3],
    pub off: [f64; 3],
    /// metres per native horizontal / vertical unit (US survey foot = 0.3048006096)
    pub uxy: f64,
    pub uz: f64,
}

impl Cloud {
    pub fn len(&self) -> usize { self.x.len() }
    #[inline] pub fn fx(&self, i: usize) -> f64 { self.x[i] as f64 * self.scale[0] + self.off[0] }
    #[inline] pub fn fy(&self, i: usize) -> f64 { self.y[i] as f64 * self.scale[1] + self.off[1] }
    #[inline] pub fn fz(&self, i: usize) -> f64 { self.z[i] as f64 * self.scale[2] + self.off[2] }

    /// native-unit XY extent (x0, y0, x1, y1) from the integer records
    pub fn extent(&self) -> (f64, f64, f64, f64) {
        let (mut a, mut b, mut c, mut d) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for i in 0..self.len() { a = a.min(self.x[i]); c = c.max(self.x[i]); b = b.min(self.y[i]); d = d.max(self.y[i]); }
        (a as f64 * self.scale[0] + self.off[0], b as f64 * self.scale[1] + self.off[1],
         c as f64 * self.scale[0] + self.off[0], d as f64 * self.scale[1] + self.off[1])
    }

    /// keep rows where keep[i], compacting in place; `extra` (same length, may be empty) is compacted alongside
    pub fn retain(&mut self, keep: &[bool], extra: &mut Vec<f32>) {
        let mut w = 0;
        for i in 0..keep.len() {
            if keep[i] {
                self.x[w] = self.x[i]; self.y[w] = self.y[i]; self.z[w] = self.z[i]; self.cls[w] = self.cls[i];
                if !self.src.is_empty() { self.src[w] = self.src[i]; }
                if !extra.is_empty() { extra[w] = extra[i]; }
                w += 1;
            }
        }
        self.x.truncate(w); self.y.truncate(w); self.z.truncate(w); self.cls.truncate(w);
        if !self.src.is_empty() { self.src.truncate(w); }
        if !extra.is_empty() { extra.truncate(w); }
    }
}

/// (metres per horizontal unit, metres per vertical unit) from the LAS CRS VLRs - port of `ground.crs_units`.
/// Understands OGC WKT (LASF_Spec 7 / LASF_Projection 2111, 2112) and the GeoTIFF key ProjLinearUnitsGeoKey (3076).
pub fn crs_units(vlrs: &[(String, u16, Vec<u8>)]) -> (f64, f64) {
    let (mut mxy, mut mz) = (1.0, 1.0);
    for (uid, rid, data) in vlrs {
        if (*rid == 7 || *rid == 2111 || *rid == 2112) && (uid == "LASF_Spec" || uid == "LASF_Projection") {
            let txt = String::from_utf8_lossy(data).to_string();
            let units = unit_values(&txt);
            if let Some(&u) = units.first() {
                mxy = u; mz = u;
                if let Some(p) = txt.find("VERT_CS[").or_else(|| txt.find("VERTCRS[")) {
                    if let Some(&vz) = unit_values(&txt[p..]).first() { mz = vz; }
                }
            }
            return (mxy, mz);
        }
        if uid == "LASF_Projection" && *rid == 34735 && data.len() >= 8 {
            let nkeys = u16::from_le_bytes([data[6], data[7]]) as usize;
            for k in 0..nkeys {
                let o = 8 + k * 8;
                if o + 8 > data.len() { break; }
                let g = |j: usize| u16::from_le_bytes([data[o + j], data[o + j + 1]]);
                if g(0) == 3076 && g(2) == 0 {
                    let u = match g(6) { 9001 => 1.0, 9002 => 0.3048, 9003 => 0.3048006096012192, _ => 1.0 };
                    mxy = u; mz = u;
                }
            }
        }
    }
    (mxy, mz)
}

/// all numbers > 0.1 that follow `UNIT["name",` in a WKT string
fn unit_values(txt: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let b = txt.as_bytes();
    let mut i = 0;
    while let Some(p) = txt[i..].find("UNIT[\"") {
        let mut j = i + p + 6;
        while j < b.len() && b[j] != b'"' { j += 1; }
        j += 1;
        while j < b.len() && (b[j] == b',' || b[j] == b' ') { j += 1; }
        let s = j;
        while j < b.len() && (b[j].is_ascii_digit() || b[j] == b'.') { j += 1; }
        if let Ok(v) = txt[s..j].parse::<f64>() { if v > 0.1 { out.push(v); } }
        i = j.max(i + p + 6);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wkt_us_survey_foot() {
        let wkt = r#"PROJCS["NAD83 / UTM",UNIT["US survey foot",0.3048006096012192,AUTHORITY["EPSG","9003"]],VERT_CS["NAVD88",UNIT["US survey foot",0.3048006096012192]]]"#;
        let (a, b) = crs_units(&[("LASF_Projection".into(), 2112, wkt.as_bytes().to_vec())]);
        assert!((a - 0.3048006096012192).abs() < 1e-12 && (b - a).abs() < 1e-12);
    }
    #[test]
    fn metre_wkt_and_default() {
        let wkt = r#"PROJCS["x",UNIT["metre",1.0]]"#;
        assert_eq!(crs_units(&[("LASF_Projection".into(), 2112, wkt.as_bytes().to_vec())]), (1.0, 1.0));
        assert_eq!(crs_units(&[]), (1.0, 1.0));
    }
    #[test]
    fn geokey_foot() {
        // header (1,1,0,1 key) + key 3076, loc 0, count 1, value 9003
        let mut d = vec![1, 0, 1, 0, 0, 0, 1, 0];
        for v in [3076u16, 0, 1, 9003] { d.extend_from_slice(&v.to_le_bytes()); }
        let (a, _) = crs_units(&[("LASF_Projection".into(), 34735, d)]);
        assert!((a - 0.3048006096012192).abs() < 1e-12);
    }
}
