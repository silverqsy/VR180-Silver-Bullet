//! Color pipeline math.
//!
//! Phase 0.7 deliverable: `.cube` 3D LUT parser (the headline feature
//! — every user-facing color grade in this app starts with a LUT).
//!
//! Deferred to 0.7.5:
//!   - 1D CDL LUT builder (lift/gamma/gain/shadow/highlight + the
//!     smoothstep tonal-zone masks)
//!   - temp/tint per-channel multiply
//!   - mid-detail clarity (Gaussian-blur-of-downsample-upsample,
//!     multi-pass, weighted by midtone bell curve)
//!
//! Order (from Python `apply_export_post`), for when those land:
//!   1. 1D LUT (lift/gamma/gain + shadow/highlight zone masks)
//!   2. 3D LUT (this phase) ← creative grade
//!   3. temp / tint
//!   4. mid-detail clarity
//!   5. saturation

use std::path::Path;

/// A 3D color lookup table loaded from a `.cube` file.
///
/// Stored as a flat `Vec<f32>` in slowest-to-fastest axis order
/// **R → G → B**, with **B varying fastest** — which matches the
/// `.cube` file spec (per-line is one R,G,B triplet, and the file
/// lists triplets in B-then-G-then-R nested-loop order, i.e. for
/// each R: for each G: for each B: write R,G,B). That same memory
/// layout uploads cleanly to a wgpu `TextureDimension::D3` texture
/// where the texel at coordinate `(b, g, r)` (texture coords are
/// always XYZ = innermost-to-outermost) is what we sample.
///
/// Each entry is one f32 RGB triplet; total length = `size³ × 3`.
#[derive(Debug, Clone)]
pub struct Cube3DLut {
    /// Per-axis cube length. Typical: 16, 32, 33, 64.
    pub size: u32,
    /// `size³ × 3` floats. See struct doc for layout.
    pub data: Vec<f32>,
    pub title: Option<String>,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
}

impl Cube3DLut {
    /// Parse a `.cube` file from disk. Permissive: ignores comments,
    /// blank lines, and unknown header keywords. Recognises
    /// `LUT_3D_SIZE`, `TITLE`, `DOMAIN_MIN`, `DOMAIN_MAX`. Returns an
    /// error if no `LUT_3D_SIZE` line is found and the data length
    /// isn't a perfect cube.
    pub fn from_file(path: &Path) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_str(&text).map_err(|e| std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("parse {}: {e}", path.display())
        ))
    }

    /// Parse a `.cube` file from a string buffer.
    pub fn from_str(text: &str) -> Result<Self, String> {
        let mut size: Option<u32> = None;
        let mut title: Option<String> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut data = Vec::<f32>::new();

        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                size = rest.trim().parse::<u32>().ok();
                continue;
            }
            if let Some(rest) = line.strip_prefix("TITLE") {
                title = Some(rest.trim().trim_matches('"').to_string());
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                let parts: Vec<f32> = rest.split_whitespace()
                    .filter_map(|s| s.parse::<f32>().ok())
                    .collect();
                if parts.len() == 3 { domain_min = [parts[0], parts[1], parts[2]]; }
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                let parts: Vec<f32> = rest.split_whitespace()
                    .filter_map(|s| s.parse::<f32>().ok())
                    .collect();
                if parts.len() == 3 { domain_max = [parts[0], parts[1], parts[2]]; }
                continue;
            }
            // Data row. Skip silently on parse failure (some .cube files
            // have stray header keywords we don't recognise).
            let parts: Vec<f32> = line.split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if parts.len() >= 3 {
                data.push(parts[0]);
                data.push(parts[1]);
                data.push(parts[2]);
            }
        }

        let triplet_count = data.len() / 3;
        let resolved_size = match size {
            Some(n) => n,
            None => {
                // Derive from cube root of triplet count.
                let n = (triplet_count as f64).cbrt().round() as u32;
                if (n as usize).pow(3) != triplet_count {
                    return Err(format!(
                        "no LUT_3D_SIZE and {triplet_count} triplets is not a perfect cube"
                    ));
                }
                n
            }
        };
        let want = (resolved_size as usize).pow(3) * 3;
        if data.len() != want {
            return Err(format!(
                "LUT_3D_SIZE={resolved_size} expects {want} floats, got {}", data.len()
            ));
        }
        Ok(Cube3DLut {
            size: resolved_size,
            data,
            title,
            domain_min,
            domain_max,
        })
    }

    /// Repack this LUT for a wgpu 3D texture upload.
    ///
    /// wgpu storage / sampled 3D textures take `Rgba8Unorm` (no RGB-
    /// only 3-byte format), so we widen each f32 triplet to RGBA u8
    /// by saturating cast to `[0, 255]`. Alpha is 255.
    ///
    /// Returns `(rgba_bytes, size)` ready for `Queue::write_texture`.
    pub fn to_rgba8_for_upload(&self) -> Vec<u8> {
        let n = (self.size as usize).pow(3);
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..n {
            let r = (self.data[i * 3]    .clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (self.data[i * 3 + 1].clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (self.data[i * 3 + 2].clamp(0.0, 1.0) * 255.0).round() as u8;
            out.push(r); out.push(g); out.push(b); out.push(255);
        }
        out
    }

    /// The same repack at 16 bits a channel (little-endian `u16`, alpha
    /// 65535), for an `Rgba16Unorm` 3D texture. At 8 bits every lattice
    /// value is off by up to half a step of 255, two whole codes of a
    /// 10-bit picture, and the three channels round apart; at 16 the cube
    /// is stored as written (to 1 / 65535).
    pub fn to_rgba16_for_upload(&self) -> Vec<u8> {
        let n = (self.size as usize).pow(3);
        let mut out = Vec::with_capacity(n * 8);
        for i in 0..n {
            for c in 0..3 {
                let v = (self.data[i * 3 + c].clamp(0.0, 1.0) * 65535.0).round() as u16;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&u16::MAX.to_le_bytes());
        }
        out
    }
}

/// A camera's log encoding of scene light, in the form most of them share:
/// a straight toe joined to a logarithm. With `x` the scene-linear value of
/// one channel (0.18 = an 18 % grey) and `u` its code (0..1):
///
/// ```text
/// u = lin_slope · x + lin_offset                    x <= lin_cut
/// u = log_offset + log_scale · log10(x + log_bias)  x >  lin_cut
/// ```
///
/// Knowing the curve is what lets an exposure change be made in the light
/// the sensor recorded ([`LogCurve::expose`]) instead of on the code values,
/// where it is only right along the logarithmic part.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogCurve {
    pub lin_slope: f64,
    pub lin_offset: f64,
    /// The scene value where the toe ends.
    pub lin_cut: f64,
    /// The code where the toe ends, as the curve's definition states it.
    pub code_cut: f64,
    pub log_scale: f64,
    pub log_offset: f64,
    pub log_bias: f64,
}

impl LogCurve {
    /// Insta360 I-Log (10-bit), from Insta360's "I-Log White Paper" of June
    /// 2026, section "Conversion Specification". Black is code 0.0906, an
    /// 18 % grey 0.422, and code 1.0 is 22× the 100 % white; the primaries
    /// are BT.2020. The code is the normalised R'G'B' a decoder arrives at
    /// after the file's own matrix and range expansion.
    pub const INSTA360_ILOG: LogCurve = LogCurve {
        lin_slope: 5.77837328,
        lin_offset: 0.09055934,
        lin_cut: 0.01104854,
        code_cut: 0.154402,
        log_scale: 0.280055,
        log_offset: 0.623992,
        log_bias: 0.01,
    };

    /// Blackmagic Design Film, colour science generation 5, from
    /// Blackmagic's "Generation 5 Color Science" (2021):
    /// `A·ln(x + B) + C` above a straight toe `D·x + E` that ends at 0.005.
    /// Black is code 0.0925, an 18 % grey 0.3836 (the midpoint the
    /// Blackmagic RAW SDK states for this gamma) and code 1.0 is 223× the
    /// 100 % white.
    pub const BLACKMAGIC_FILM_GEN5: LogCurve = LogCurve {
        lin_slope: 8.283605932402494,
        lin_offset: 0.09246575342465753,
        lin_cut: 0.005,
        code_cut: 0.13388378308667,
        log_scale: 0.08692876065491224 * std::f64::consts::LN_10,
        log_offset: 0.5300133392291939,
        log_bias: 0.005494072432257808,
    };

    /// DaVinci Intermediate, from Blackmagic's "Wide Gamut Intermediate
    /// DaVinci Resolve" (2020): `C·(log2(x + A) + B)` above a straight toe
    /// `M·x` through zero. An 18 % grey is code 0.336 and code 1.0 is 100×
    /// the 100 % white.
    pub const DAVINCI_INTERMEDIATE: LogCurve = LogCurve {
        lin_slope: 10.44426855,
        lin_offset: 0.0,
        lin_cut: 0.00262409,
        code_cut: 0.02740668,
        log_scale: 0.07329248 / std::f64::consts::LOG10_2,
        log_offset: 0.07329248 * 7.0,
        log_bias: 0.0075,
    };

    /// GoPro GP-Log: `log(399·x + 1) / log(400)`, a logarithm of base 400
    /// through zero, with no toe. GoPro publishes no paper on it: the curve
    /// is the one its "GP-Log to Rec.709 Technical" LUT of the MAX2 undoes
    /// (every node of that LUT is this curve's inverse, the Rec.709 curve
    /// and one matrix, to 0.000002), and the base its Labs pages give for
    /// GP-Log. No light is code 0, an 18 % grey code 0.716 and the 100 %
    /// white code 1: there is nothing above white. The straight piece is
    /// the curve's tangent at zero, for light under zero only (a colour a
    /// matrix puts outside the primaries).
    pub const GOPRO_GP_LOG: LogCurve = LogCurve {
        lin_slope: 66.59473603871915,
        lin_offset: 0.0,
        lin_cut: 0.0,
        code_cut: 0.0,
        log_scale: 0.38431089342012037,
        log_offset: 0.9995822173028919,
        log_bias: 1.0 / 399.0,
    };

    /// Scene-linear value to code.
    pub fn encode(&self, x: f64) -> f64 {
        if x <= self.lin_cut {
            self.lin_slope * x + self.lin_offset
        } else {
            self.log_offset + self.log_scale * (x + self.log_bias).log10()
        }
    }

    /// Code to scene-linear value. Codes below black decode to negative
    /// light, as the straight toe continues: noise around black keeps its
    /// mean.
    pub fn decode(&self, u: f64) -> f64 {
        if u < self.code_cut {
            (u - self.lin_offset) / self.lin_slope
        } else {
            10f64.powf((u - self.log_offset) / self.log_scale) - self.log_bias
        }
    }

    /// The code the same scene would have had with `stops` more exposure
    /// (negative: less). Black stays where it is.
    pub fn expose(&self, u: f64, stops: f64) -> f64 {
        self.encode(self.decode(u) * 2f64.powf(stops))
    }
}

/// The curve a clip's codes hold the scene's light in, of either of the two
/// forms the cameras here record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SceneCurve {
    /// A straight toe joined to a logarithm.
    Log(LogCurve),
    /// Hybrid Log-Gamma (ITU-R BT.2100): a square root joined to a
    /// logarithm. No light is code 0, the light at the two pieces' joint
    /// (a twelfth of the peak) is code 0.5 and the peak, 1.0, is code 1.
    Hlg,
}

impl SceneCurve {
    /// BT.2100's constants `a`, `b` = 1 − 4a and `c` = 0.5 − a·ln(4a).
    pub const HLG_A: f64 = 0.17883277;
    pub const HLG_B: f64 = 0.28466892;
    pub const HLG_C: f64 = 0.55991073;
    /// The light where HLG's square root ends, and its code.
    pub const HLG_CUT: f64 = 1.0 / 12.0;
    pub const HLG_CODE_CUT: f64 = 0.5;

    /// Scene-linear value to code. HLG has no code under black: light
    /// below zero is code 0.
    pub fn encode(&self, x: f64) -> f64 {
        match self {
            SceneCurve::Log(curve) => curve.encode(x),
            SceneCurve::Hlg if x <= Self::HLG_CUT => (3.0 * x.max(0.0)).sqrt(),
            SceneCurve::Hlg => Self::HLG_A * (12.0 * x - Self::HLG_B).ln() + Self::HLG_C,
        }
    }

    /// Code to scene-linear value.
    pub fn decode(&self, u: f64) -> f64 {
        match self {
            SceneCurve::Log(curve) => curve.decode(u),
            SceneCurve::Hlg if u <= Self::HLG_CODE_CUT => u.max(0.0) * u.max(0.0) / 3.0,
            SceneCurve::Hlg => (((u - Self::HLG_C) / Self::HLG_A).exp() + Self::HLG_B) / 12.0,
        }
    }
}

#[cfg(test)]
mod log_curve_tests {
    use super::{LogCurve, SceneCurve};

    const C: LogCurve = LogCurve::INSTA360_ILOG;

    /// The table of the white paper ("Mapping Between Scene Reflectance and
    /// Digital Code Values"): 0 %, 18 % and 2200 %.
    #[test]
    fn ilog_reference_points() {
        for (x, code, ten_bit) in [(0.0, 0.0905593, 93.0), (0.18, 0.422003, 432.0), (22.0, 1.0, 1023.0)] {
            let u = C.encode(x);
            assert!((u - code).abs() < 2e-6, "E({x}) = {u}, the paper says {code}");
            assert_eq!((u * 1023.0).round(), ten_bit, "10-bit code of {x}");
        }
    }

    /// The two pieces meet in value and in slope, on both sides of the
    /// definition (the paper gives the cut once per direction).
    #[test]
    fn ilog_pieces_join() {
        let below = C.encode(C.lin_cut);
        let above = C.log_offset + C.log_scale * (C.lin_cut + C.log_bias).log10();
        assert!((below - above).abs() < 1e-7, "{below} vs {above}");
        assert!((below - C.code_cut).abs() < 1e-6, "{below} vs the stated {}", C.code_cut);
        let log_slope = C.log_scale / (std::f64::consts::LN_10 * (C.lin_cut + C.log_bias));
        assert!((log_slope / C.lin_slope - 1.0).abs() < 1e-6, "{log_slope} vs {}", C.lin_slope);
    }

    /// GP-Log is a logarithm of base 400 through zero: its three numbers
    /// here are that curve's, and the straight piece meets it at zero in
    /// value and in slope.
    #[test]
    fn gp_log_is_a_base_400_logarithm() {
        let g = LogCurve::GOPRO_GP_LOG;
        for i in 0..=1000 {
            let x = i as f64 / 1000.0;
            let want = (399.0 * x + 1.0).ln() / 400f64.ln();
            assert!((g.encode(x) - want).abs() < 1e-12, "E({x}) = {} for {want}", g.encode(x));
            assert!((g.decode(want) - x).abs() < 1e-12, "D({want}) = {} for {x}", g.decode(want));
        }
        assert!((g.encode(0.18) - 0.715683).abs() < 1e-6 && g.encode(1.0) == 1.0 && g.encode(0.0).abs() < 1e-15);
        assert!((g.encode(-1e-6) - -66.59473603871915e-6).abs() < 1e-15, "under zero: the tangent");
        let slope = (g.encode(1e-7) - g.encode(0.0)) / 1e-7;
        assert!((slope / g.lin_slope - 1.0).abs() < 1e-4, "{slope} against {}", g.lin_slope);
    }

    #[test]
    fn decode_undoes_encode() {
        for i in 0..=2000 {
            let u = i as f64 / 2000.0;
            let back = C.encode(C.decode(u));
            assert!((back - u).abs() < 1e-6, "u = {u}: {back}");
        }
    }

    #[test]
    fn expose_moves_light_by_stops() {
        // Zero is the identity.
        for i in 0..=1000 {
            let u = i as f64 / 1000.0;
            assert!((C.expose(u, 0.0) - u).abs() < 1e-6, "u = {u}");
        }
        // Two stops down brings a 72 % patch to the 18 % grey...
        assert!((C.expose(C.encode(0.72), -2.0) - C.encode(0.18)).abs() < 1e-9);
        // ...and any number of stops leaves black where it is.
        for stops in [-3.0, -2.0, -1.0, 1.0, 2.5] {
            assert!((C.expose(C.encode(0.0), stops) - C.encode(0.0)).abs() < 1e-12, "{stops} stops");
        }
        // Along the logarithm a stop is a constant step of the code, less
        // the pull of the bias: the reason an offset alone is not enough.
        let step = C.expose(0.6, -1.0) - 0.6;
        assert!((step + C.log_scale * 2f64.log10()).abs() < 2e-3, "step {step}");
        let toe = C.expose(0.12, -1.0) - 0.12;
        assert!(toe.abs() < step.abs() / 4.0, "the toe moves {toe}, the logarithm {step}");
    }

    #[test]
    fn expose_keeps_the_order_of_codes() {
        for stops in [-3.0, -2.0, -1.0, 1.0] {
            let mut prev = f64::NEG_INFINITY;
            for i in 0..=4095 {
                let v = C.expose(i as f64 / 4095.0, stops);
                assert!(v > prev, "{stops} stops, code {i}: {v} after {prev}");
                prev = v;
            }
        }
    }

    /// Blackmagic's two published curves: the points their papers and the
    /// Blackmagic RAW SDK state, the two pieces of each meeting in value
    /// and in slope, and decoding undoing encoding.
    #[test]
    fn the_blackmagic_curves_are_the_published_ones() {
        let film = LogCurve::BLACKMAGIC_FILM_GEN5;
        // An 18 % grey: the midpoint the SDK states for its Film gamma.
        assert!((film.encode(0.18) - 0.383562).abs() < 1e-6, "{}", film.encode(0.18));
        assert_eq!(film.encode(0.0), 0.09246575342465753);
        // The paper writes a natural logarithm: A ln(x + B) + C.
        let paper = |x: f64| 0.08692876065491224 * (x + 0.005494072432257808).ln() + 0.5300133392291939;
        for x in [0.005, 0.18, 1.0, 40.0, 222.0] {
            assert!((film.encode(x) - paper(x)).abs() < 1e-12, "{x}: {} for {}", film.encode(x), paper(x));
        }
        assert!((film.decode(1.0) - 222.86).abs() < 0.01, "code 1 is {} times white", film.decode(1.0));
        let di = LogCurve::DAVINCI_INTERMEDIATE;
        // C (log2(x + A) + B): an 18 % grey and 100 times white.
        assert!((di.encode(0.18) - 0.336043).abs() < 1e-6, "{}", di.encode(0.18));
        assert!((di.encode(100.0) - 1.0).abs() < 1e-6, "{}", di.encode(100.0));
        assert_eq!(di.encode(0.0), 0.0);
        for (name, c) in [("Film", film), ("Intermediate", di)] {
            let below = c.lin_slope * c.lin_cut + c.lin_offset;
            let above = c.log_offset + c.log_scale * (c.lin_cut + c.log_bias).log10();
            assert!((below - above).abs() < 1e-6 && (below - c.code_cut).abs() < 1e-6, "{name}: {below} vs {above}, stated {}", c.code_cut);
            let log_slope = c.log_scale / (std::f64::consts::LN_10 * (c.lin_cut + c.log_bias));
            assert!((log_slope / c.lin_slope - 1.0).abs() < 1e-5, "{name}: {log_slope} vs {}", c.lin_slope);
            for i in 0..=2000 {
                let u = i as f64 / 2000.0;
                assert!((c.encode(c.decode(u)) - u).abs() < 1e-6, "{name}, u = {u}");
            }
        }
    }

    /// Hybrid Log-Gamma as BT.2100 writes it: black, the joint of its two
    /// pieces and the peak; the reference white of BT.2408 (75 % signal is
    /// 26.5 % of the peak's light); the pieces meeting in value and slope.
    #[test]
    fn hlg_is_bt2100s() {
        let hlg = SceneCurve::Hlg;
        assert_eq!(hlg.encode(0.0), 0.0);
        assert!((hlg.encode(1.0 / 12.0) - 0.5).abs() < 1e-12);
        // (The constants are given to eight decimals.)
        assert!((hlg.encode(1.0) - 1.0).abs() < 1e-7, "{}", hlg.encode(1.0));
        assert!((hlg.decode(0.75) - 0.265).abs() < 5e-4, "{}", hlg.decode(0.75));
        assert!((SceneCurve::HLG_B - (1.0 - 4.0 * SceneCurve::HLG_A)).abs() < 1e-8);
        assert!((SceneCurve::HLG_C - (0.5 - SceneCurve::HLG_A * (4.0 * SceneCurve::HLG_A).ln())).abs() < 1e-8);
        let (x, d) = (SceneCurve::HLG_CUT, 1e-7);
        assert!((hlg.encode(x + d) - hlg.encode(x - d)).abs() < 1e-6, "one value at the joint");
        let (below, above) = ((hlg.encode(x) - hlg.encode(x - d)) / d, (hlg.encode(x + 2.0 * d) - hlg.encode(x + d)) / d);
        assert!((below - 3.0).abs() < 1e-3 && (above - 3.0).abs() < 1e-3, "slopes {below} and {above}");
        for i in 0..=2000 {
            let u = i as f64 / 2000.0;
            assert!((hlg.encode(hlg.decode(u)) - u).abs() < 1e-7, "u = {u}");
        }
        // Light under zero has no code of its own.
        assert_eq!(hlg.encode(-0.01), 0.0);
        // The other form is the curve it wraps.
        let ilog = SceneCurve::Log(C);
        assert_eq!((ilog.encode(0.18), ilog.decode(0.5)), (C.encode(0.18), C.decode(0.5)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Identity LUT_3D_SIZE=2: each corner is its own input coord.
    #[test]
    fn parses_identity_2x2x2() {
        let s = r#"
LUT_3D_SIZE 2
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
"#;
        let lut = Cube3DLut::from_str(s).unwrap();
        assert_eq!(lut.size, 2);
        assert_eq!(lut.data.len(), 8 * 3);
        // 1st triplet = (0,0,0), last = (1,1,1)
        assert_eq!(&lut.data[0..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&lut.data[21..24], &[1.0, 1.0, 1.0]);
    }

    #[test]
    fn skips_comments_blank_lines_and_title() {
        let s = "# comment\nTITLE \"hello\"\nLUT_3D_SIZE 2\n\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        let lut = Cube3DLut::from_str(s).unwrap();
        assert_eq!(lut.size, 2);
        assert_eq!(lut.title.as_deref(), Some("hello"));
    }

    #[test]
    fn errors_on_truncated_data() {
        let s = "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n";
        let err = Cube3DLut::from_str(s).unwrap_err();
        assert!(err.contains("expects 24 floats, got 6"), "err: {err}");
    }

    #[test]
    fn rgba16_upload_keeps_the_cube_to_one_part_in_65535() {
        let s = "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0.2 0.4 0.6\n1 1 1\n";
        let lut = Cube3DLut::from_str(s).unwrap();
        let bytes = lut.to_rgba16_for_upload();
        assert_eq!(bytes.len(), 8 * 8);
        let px = |i: usize, c: usize| u16::from_le_bytes([bytes[i * 8 + c * 2], bytes[i * 8 + c * 2 + 1]]);
        assert_eq!([px(1, 0), px(1, 1), px(1, 2), px(1, 3)], [65535, 0, 0, 65535]);
        assert_eq!([px(6, 0), px(6, 1), px(6, 2)], [13107, 26214, 39321]);
    }

    #[test]
    fn rgba8_upload_buffer_size_matches_cube() {
        let s = "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        let lut = Cube3DLut::from_str(s).unwrap();
        let bytes = lut.to_rgba8_for_upload();
        assert_eq!(bytes.len(), 8 * 4);
    }

    /// Smoke test against the actual bundled LUT.
    #[test]
    fn parses_bundled_gplog_lut() {
        let path = std::path::Path::new("../../assets/Recommended Lut GPLOG.cube");
        if !path.exists() {
            // CI / out-of-tree run: skip.
            eprintln!("skipping bundled-LUT test, file not found");
            return;
        }
        let lut = Cube3DLut::from_file(path).expect("parse bundled LUT");
        // GoPro GP-Log LUTs are typically 33-cubed.
        assert!([16, 17, 32, 33, 64].contains(&lut.size),
            "bundled LUT size {} is unusual", lut.size);
        assert_eq!(lut.data.len(), (lut.size as usize).pow(3) * 3);
    }
}
