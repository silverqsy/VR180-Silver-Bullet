//! A log clip rendered for a display from what its camera publishes: the
//! log curve and the primaries of the light the codes hold.
//!
//! A log clip is usually rendered by a 3D LUT, and the LUT a camera maker
//! ships ends in Rec.709: whatever the scene held beyond those primaries is
//! cut off inside it. A clip rendered as HDR is written in P3, so its
//! picture is made this way instead, in the place the LUT has in the stack:
//!
//! 1. The codes become the scene's light, each channel through the camera's
//!    curve ([`vr180_core::SceneCurve`]), as the camera's maker describes
//!    the clip ([`SceneCoding`]: the curve and the primaries of the light
//!    it holds).
//! 2. The light goes from the camera's primaries to the picture's
//!    ([`crate::raw_color::Primaries`]): one matrix, the same light for
//!    every colour both hold. What the picture's primaries cannot hold is
//!    cut off at them, as a raw development cuts it off.
//! 3. The light is rendered for the display by the NEUTRAL curve of the
//!    clip's own LUT ([`neutral_table`]: what the LUT shows for a grey of
//!    each code), so a grey comes out exactly as the LUT renders it and the
//!    picture keeps the tones the LUT gives it. A colour goes through that
//!    curve the way the tone curves of a raw development do
//!    ([`crate::raw_tone`], after the DNG reference rendering): its largest
//!    and its smallest channel through the curve, the middle one keeping
//!    its place between them, so its hue stays and nothing passes white.
//!
//! What the LUT does to colours beside that (a maker's LUT is a look: it
//! draws saturated highlights toward white and turns some hues) is not
//! taken over: the colours are the scene's, as the camera's primaries state
//! them.
//!
//! Without a LUT the neutral curve is the identity and the picture is the
//! clip's codes, in the picture's primaries.

use crate::raw_color::{apply, convert_primaries, Primaries, Xy, M3, P3_PRIMARIES, REC2020_PRIMARIES, REC709_PRIMARIES};
use vr180_core::{LogCurve, SceneCurve};

/// Blackmagic Wide Gamut of colour science generation 5: the primaries of
/// Blackmagic's "Generation 5 Color Science" (2021). Its white is D65 as
/// that paper rounds it (0.3127170, 0.3290312), taken here as the D65 of
/// every other set, so a grey stays a grey.
pub const BLACKMAGIC_WIDE_GAMUT_GEN5: [Xy; 3] =
    [Xy { x: 0.7177215, y: 0.3171181 }, Xy { x: 0.2280410, y: 0.8615690 }, Xy { x: 0.1005841, y: -0.0820452 }];

/// DaVinci Wide Gamut: the primaries of Blackmagic's "DaVinci Wide Gamut"
/// (2020), with a D65 white.
pub const DAVINCI_WIDE_GAMUT: [Xy; 3] = [Xy { x: 0.8000, y: 0.3130 }, Xy { x: 0.1682, y: 0.9877 }, Xy { x: 0.0790, y: -0.1155 }];

/// GoPro's own rendering of a MAX2 GP-Log clip for a Rec.709 display, its
/// "GP-Log to Rec.709 Technical" LUT, is exactly this (every node of the
/// LUT, to 0.000002): each channel's light ([`LogCurve::GOPRO_GP_LOG`]) on
/// the Rec.709 curve, then this matrix on those CODES. The rows are in
/// 1024ths and each sums to one: a grey stays a grey. No matrix on the light
/// itself fits that LUT, so GP-Log has no primaries to state: what it has is
/// this rendering.
pub const GOPRO_MAX2_TECHNICAL: M3 = [
    [1734.0 / 1024.0, -622.0 / 1024.0, -88.0 / 1024.0],
    [-194.0 / 1024.0, 1558.0 / 1024.0, -340.0 / 1024.0],
    [48.0 / 1024.0, -694.0 / 1024.0, 1670.0 / 1024.0],
];

/// The Rec.709 curve: light to code. Under zero it is the same curve
/// mirrored, as xvYCC (IEC 61966-2-4) continues it for colours outside the
/// primaries.
pub fn rec709_code(x: f64) -> f64 {
    let a = x.abs();
    (if a < 0.018 { 4.5 * a } else { 1.099 * a.powf(0.45) - 0.099 }).copysign(x)
}

/// [`rec709_code`] undone: code to light, mirrored under zero.
pub fn rec709_light(v: f64) -> f64 {
    let a = v.abs();
    (if a < 0.081 { a / 4.5 } else { ((a + 0.099) / 1.099).powf(1.0 / 0.45) }).copysign(v)
}

/// The light of a clip whose maker renders it by a matrix on Rec.709 codes
/// ([`SceneCoding::coded`]), as Rec.709 light: the camera's light on the
/// Rec.709 curve, through the matrix, and off the curve again. Inside
/// Rec.709 that is the maker's rendering, to the letter. A code the matrix
/// puts under 0 or over 1 is a colour Rec.709 cannot hold; read by the
/// mirrored curve it is light under zero or above the peak, which primaries
/// that hold the colour then show. (That reading of the codes outside 0 to
/// 1 is the convention for Rec.709 codes, not a statement of GoPro's.)
pub fn maker_light(m: &M3, scene: [f64; 3]) -> [f64; 3] {
    apply(m, scene.map(rec709_code)).map(rec709_light)
}

/// How a clip's codes hold the scene, as the camera's maker states it: the
/// curve, and the primaries of the light (D65 white).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneCoding {
    pub curve: SceneCurve,
    pub primaries: [Xy; 3],
    /// A maker that states no primaries, but a rendering for Rec.709 that
    /// is a matrix on the Rec.709 CODES of the light: that matrix. The
    /// light goes through it first ([`maker_light`]) and `primaries` are
    /// Rec.709's. `None` for a camera whose primaries are published.
    pub coded: Option<M3>,
}

impl SceneCoding {
    /// Insta360 I-Log: the curve and the BT.2020 primaries of Insta360's
    /// "I-Log White Paper" (June 2026).
    pub const INSTA360_ILOG: SceneCoding = SceneCoding { curve: SceneCurve::Log(LogCurve::INSTA360_ILOG), primaries: REC2020_PRIMARIES, coded: None };
    /// Hybrid Log-Gamma in BT.2020 primaries (ITU-R BT.2100): what a
    /// stream tagged `arib-std-b67` / `bt2020` is.
    pub const HLG_BT2020: SceneCoding = SceneCoding { curve: SceneCurve::Hlg, primaries: REC2020_PRIMARIES, coded: None };
    /// Blackmagic Design Film in Blackmagic Wide Gamut, both of generation
    /// 5: a Blackmagic RAW clip of that generation as it is shot.
    pub const BLACKMAGIC_FILM_GEN5: SceneCoding =
        SceneCoding { curve: SceneCurve::Log(LogCurve::BLACKMAGIC_FILM_GEN5), primaries: BLACKMAGIC_WIDE_GAMUT_GEN5, coded: None };
    /// DaVinci Intermediate in DaVinci Wide Gamut.
    pub const DAVINCI_INTERMEDIATE: SceneCoding =
        SceneCoding { curve: SceneCurve::Log(LogCurve::DAVINCI_INTERMEDIATE), primaries: DAVINCI_WIDE_GAMUT, coded: None };
    /// GoPro GP-Log as a MAX2 records it: the curve, and GoPro's own
    /// rendering of it for Rec.709 ([`GOPRO_MAX2_TECHNICAL`]) in the place
    /// of primaries, which GoPro does not publish for GP-Log.
    pub const GOPRO_MAX2_GP_LOG: SceneCoding =
        SceneCoding { curve: SceneCurve::Log(LogCurve::GOPRO_GP_LOG), primaries: REC709_PRIMARIES, coded: Some(GOPRO_MAX2_TECHNICAL) };

    /// A GoPro recording by what its settings block says (`MINF` the
    /// camera, `PTCL` the colour profile): GP-Log of a MAX2 is the one
    /// case with a rendering of its maker's to go by. The Technical LUT is
    /// that camera's, and another camera's GP-Log need not be the same.
    pub fn gopro(camera: &str, profile: &str) -> Option<SceneCoding> {
        (camera == "MAX2" && profile == "LOG").then_some(SceneCoding::GOPRO_MAX2_GP_LOG)
    }

    /// [`Self::gopro`] of a GoPro recording's file: its settings block is
    /// read once for a path in a run of the app (two megabytes of the
    /// file's tail), and the answer kept.
    pub fn gopro_file(path: &std::path::Path) -> Option<SceneCoding> {
        static READ: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<std::path::PathBuf, Option<SceneCoding>>>> =
            std::sync::OnceLock::new();
        let read = READ.get_or_init(Default::default);
        if let Some(known) = read.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).get(path) {
            return *known;
        }
        let setting = |key: &[u8; 4]| vr180_core::geoc::lookup_text_setting(path, key).ok().flatten();
        let coding = match (setting(b"MINF"), setting(b"PTCL")) {
            (Some(camera), Some(profile)) => Self::gopro(&camera, &profile),
            _ => None,
        };
        read.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).insert(path.to_path_buf(), coding);
        coding
    }

    /// What the Blackmagic RAW SDK decodes under a gamma and a gamut of
    /// its lists, in colour science generation `gen`: `None` for a gamma
    /// that is no published curve of scene light (the video gammas, the
    /// editable one) and for a gamut whose primaries are not taken here.
    /// The Film gamma and the "Blackmagic Design" gamut are another curve
    /// and other primaries in each generation: only generation 5's are
    /// published as one curve and one set for every camera.
    pub fn blackmagic(gen: u16, gamma: &str, gamut: &str) -> Option<SceneCoding> {
        let curve = match gamma {
            "Blackmagic Design Film" if gen == 5 => LogCurve::BLACKMAGIC_FILM_GEN5,
            "DaVinci Intermediate" => LogCurve::DAVINCI_INTERMEDIATE,
            _ => return None,
        };
        let primaries = match gamut {
            "Blackmagic Design" if gen == 5 => BLACKMAGIC_WIDE_GAMUT_GEN5,
            "DaVinci Wide Gamut" => DAVINCI_WIDE_GAMUT,
            "Rec.709" => REC709_PRIMARIES,
            "Rec.2020" => REC2020_PRIMARIES,
            "DCI-P3 D65" => P3_PRIMARIES,
            _ => return None,
        };
        Some(SceneCoding { curve: SceneCurve::Log(curve), primaries, coded: None })
    }

    /// The stage that renders such a clip in `picture`'s primaries.
    pub fn display(self, picture: Primaries) -> LogDisplay {
        LogDisplay { curve: self.curve, camera: self.primaries, picture, coded: self.coded }
    }
}

/// Samples of a neutral curve: codes 0 to 1, equally spaced. A multiple of
/// the lattices a LUT comes in (17, 33, 65 points), so their nodes are
/// samples.
pub const NEUTRAL_SAMPLES: usize = 1025;

/// The curve the middle channel's place is kept on: the display light of a
/// code, as the HDR output takes an SDR picture's codes for light.
pub const DISPLAY_GAMMA: f64 = crate::hdr_out::SDR_GAMMA;

/// The stage of a colour stack, in the LUT's place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogDisplay {
    /// The curve the clip's codes are in.
    pub curve: SceneCurve,
    /// The primaries of the scene light those codes hold (D65 white).
    pub camera: [Xy; 3],
    /// The primaries the picture is rendered in.
    pub picture: Primaries,
    /// The maker's matrix on Rec.709 codes the light goes through first
    /// ([`SceneCoding::coded`]).
    pub coded: Option<M3>,
}

impl LogDisplay {
    /// An Insta360 I-Log clip ([`SceneCoding::INSTA360_ILOG`]).
    pub fn ilog(picture: Primaries) -> Self {
        SceneCoding::INSTA360_ILOG.display(picture)
    }

    /// Scene light in the camera's primaries → in the picture's.
    pub fn matrix(&self) -> M3 {
        convert_primaries(self.camera, self.picture.xy())
    }

    /// One pixel: the clip's codes in, the picture's codes out (both 0 to
    /// 1). `neutral`: the rendering's neutral curve ([`neutral_table`]).
    pub fn apply(&self, neutral: &[f32], codes: [f64; 3]) -> [f64; 3] {
        let scene = codes.map(|c| self.curve.decode(c.clamp(0.0, 1.0)));
        let scene = match &self.coded {
            Some(m) => maker_light(m, scene),
            None => scene,
        };
        // Each channel of the picture as the code the curve gives its
        // light. A curve's straight toe runs on below black (a clip's
        // noise lies to both sides of it), down to code 0; a channel the
        // picture's primaries cannot hold ends there. (Hybrid Log-Gamma
        // has no code under black: such a channel is code 0, black.)
        let code = apply(&self.matrix(), scene).map(|x| self.curve.encode(x).clamp(0.0, 1.0));
        let hi = code[0].max(code[1]).max(code[2]);
        let lo = code[0].min(code[1]).min(code[2]);
        let (shown_hi, shown_lo) = (sample(neutral, hi), sample(neutral, lo));
        let (light_hi, light_lo) = (shown_hi.powf(DISPLAY_GAMMA), shown_lo.powf(DISPLAY_GAMMA));
        let (x_hi, x_lo) = (self.curve.decode(hi), self.curve.decode(lo));
        let span = x_hi - x_lo;
        code.map(|c| {
            let place = if span > 1e-9 { (self.curve.decode(c) - x_lo) / span } else { 1.0 };
            (light_lo + place * (light_hi - light_lo)).max(0.0).powf(1.0 / DISPLAY_GAMMA)
        })
    }

    /// `log_display.wgsl`'s parameters, as the floats of its uniform block:
    /// the matrix's three rows, the curve's toe (slope, offset, the scene
    /// value and the code where it ends), its logarithm (scale, offset,
    /// bias) with the display gamma, the table's last index, then the
    /// neutral curve, a sample to every four floats. Hybrid Log-Gamma's
    /// own shader (the same block) has its constants written in it and
    /// reads the display gamma only.
    pub(crate) fn uniform_data(&self, neutral: &[f32]) -> Vec<f32> {
        assert_eq!(neutral.len(), NEUTRAL_SAMPLES);
        let m = self.matrix();
        let mut data = Vec::with_capacity(UNIFORM_BYTES as usize / 4);
        for row in m {
            data.extend_from_slice(&[row[0] as f32, row[1] as f32, row[2] as f32, 0.0]);
        }
        let c = match self.curve {
            SceneCurve::Log(curve) => curve,
            // (Not read; a straight line, so nothing in the block is out of the ordinary.)
            SceneCurve::Hlg => LogCurve { lin_slope: 1.0, lin_offset: 0.0, lin_cut: 0.0, code_cut: 0.0, log_scale: 1.0, log_offset: 0.0, log_bias: 1.0 },
        };
        data.extend_from_slice(&[c.lin_slope as f32, c.lin_offset as f32, c.lin_cut as f32, c.code_cut as f32]);
        data.extend_from_slice(&[c.log_scale as f32, c.log_offset as f32, c.log_bias as f32, DISPLAY_GAMMA as f32]);
        data.extend_from_slice(&[(NEUTRAL_SAMPLES - 1) as f32, 0.0, 0.0, 0.0]);
        for v in neutral {
            data.extend_from_slice(&[*v, 0.0, 0.0, 0.0]);
        }
        debug_assert_eq!(data.len() * 4, UNIFORM_BYTES as usize);
        data
    }
}

/// Bytes of `log_display.wgsl`'s uniform block: six vectors and the table.
pub(crate) const UNIFORM_BYTES: u64 = (6 + NEUTRAL_SAMPLES as u64) * 16;

/// A neutral curve at a code: straight between its samples.
pub fn sample(neutral: &[f32], code: f64) -> f64 {
    let last = neutral.len() - 1;
    let pos = code.clamp(0.0, 1.0) * last as f64;
    let i = (pos.floor() as usize).min(last - 1);
    let t = pos - i as f64;
    neutral[i] as f64 + (neutral[i + 1] as f64 - neutral[i] as f64) * t
}

/// The neutral curve of a LUT at an intensity: what it shows for a grey of
/// each code, [`NEUTRAL_SAMPLES`] codes from 0 to 1. Without a LUT: the
/// codes themselves.
pub fn neutral_table(lut: Option<(&vr180_core::color::Cube3DLut, f32)>) -> Vec<f32> {
    (0..NEUTRAL_SAMPLES)
        .map(|i| {
            let code = i as f32 / (NEUTRAL_SAMPLES - 1) as f32;
            match lut {
                Some((lut, intensity)) => crate::tone_gpu::lut_grey(lut, intensity, code),
                None => code,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_color::{invert, mul, rgb_to_xyz};

    const ILOG: LogCurve = LogCurve::INSTA360_ILOG;

    fn lut(asset: &str) -> vr180_core::color::Cube3DLut {
        let path = format!("{}/../vr180-gui/assets/{asset}", env!("CARGO_MANIFEST_DIR"));
        vr180_core::color::Cube3DLut::from_str(&std::fs::read_to_string(path).expect("a built-in LUT")).expect("a cube")
    }

    fn x6_lut() -> vr180_core::color::Cube3DLut {
        lut("insta360_x6_ilog_to_rec709.cube")
    }

    /// The LUT the app renders a QooCam HLG clip with.
    fn hlg_lut() -> vr180_core::color::Cube3DLut {
        lut("kandao_hlg_bt2020_to_rec709.cube")
    }

    /// The paper's own table: no light is code 0.0906, an 18 % grey 0.422,
    /// 22 times white is code 1; and its primaries are BT.2020's.
    #[test]
    fn the_curve_and_primaries_are_the_papers() {
        for (light, code) in [(0.0, 0.0905593), (0.18, 0.422003), (22.0, 1.0)] {
            assert!((ILOG.encode(light) - code).abs() < 2e-6, "{light}: {}", ILOG.encode(light));
            assert!((ILOG.decode(code) - light).abs() < 2e-4 * light.max(0.01), "{code}: {}", ILOG.decode(code));
        }
        let stage = LogDisplay::ilog(Primaries::P3);
        assert_eq!(stage.camera, [Xy { x: 0.708, y: 0.292 }, Xy { x: 0.170, y: 0.797 }, Xy { x: 0.131, y: 0.046 }]);
        let m = stage.matrix();
        for row in m {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12, "a grey stays a grey: {row:?}");
        }
    }

    /// The other clips the stage renders, as their makers state them:
    /// Blackmagic's two sets of primaries are the published ones (they give
    /// the published matrices to XYZ), a grey stays a grey from every one
    /// of them, and the Blackmagic RAW SDK's names for a decode are taken
    /// for what is published under them and for nothing else.
    #[test]
    fn the_other_codings_are_their_makers() {
        use crate::raw_color::rgb_to_xyz;
        let near = |m: M3, want: M3, tol: f64| m.iter().flatten().zip(want.iter().flatten()).all(|(a, b)| (a - b).abs() < tol);
        // Blackmagic Wide Gamut with the white its paper gives: the paper's matrix.
        let bmd = rgb_to_xyz(BLACKMAGIC_WIDE_GAMUT_GEN5, Xy { x: 0.3127170, y: 0.3290312 });
        assert!(near(bmd, [[0.606530, 0.220408, 0.123479], [0.267989, 0.832731, -0.100720], [-0.029442, -0.086611, 1.204861]], 2e-6), "{bmd:?}");
        // ...and with the D65 of the other sets, as it is taken here: the same to three decimals.
        assert!(near(rgb_to_xyz(BLACKMAGIC_WIDE_GAMUT_GEN5, Xy::D65), bmd, 5e-4));
        let dwg = rgb_to_xyz(DAVINCI_WIDE_GAMUT, Xy::D65);
        assert!(near(dwg, [[0.70062239, 0.14877482, 0.10105872], [0.27411851, 0.87363190, -0.14775041], [-0.09896291, -0.13789533, 1.32591599]], 2e-6), "{dwg:?}");
        for coding in [SceneCoding::INSTA360_ILOG, SceneCoding::HLG_BT2020, SceneCoding::BLACKMAGIC_FILM_GEN5, SceneCoding::DAVINCI_INTERMEDIATE] {
            for picture in [Primaries::Rec709, Primaries::P3] {
                let stage = coding.display(picture);
                assert_eq!((stage.curve, stage.camera, stage.picture), (coding.curve, coding.primaries, picture));
                for row in stage.matrix() {
                    assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12, "a grey stays a grey: {row:?}");
                }
            }
        }
        assert_eq!(LogDisplay::ilog(Primaries::P3), SceneCoding::INSTA360_ILOG.display(Primaries::P3));
        assert_eq!(SceneCoding::HLG_BT2020.primaries, SceneCoding::INSTA360_ILOG.primaries);

        // A Blackmagic RAW decode: generation 5's Film in its own gamut is the published pair...
        let film = "Blackmagic Design Film";
        assert_eq!(SceneCoding::blackmagic(5, film, "Blackmagic Design"), Some(SceneCoding::BLACKMAGIC_FILM_GEN5));
        // ...in a gamut of standard primaries it is the same curve over those...
        let in_p3 = SceneCoding::blackmagic(5, film, "DCI-P3 D65").expect("Film in P3");
        assert_eq!((in_p3.curve, in_p3.primaries), (SceneCoding::BLACKMAGIC_FILM_GEN5.curve, P3_PRIMARIES));
        assert_eq!(SceneCoding::blackmagic(5, film, "Rec.2020").map(|c| c.primaries), Some(REC2020_PRIMARIES));
        assert_eq!(SceneCoding::blackmagic(5, film, "Rec.709").map(|c| c.primaries), Some(REC709_PRIMARIES));
        // ...and another generation's Film, or its "Blackmagic Design" gamut, is not this one.
        assert_eq!(SceneCoding::blackmagic(4, film, "Blackmagic Design"), None);
        assert_eq!(SceneCoding::blackmagic(4, film, "Rec.709"), None);
        assert_eq!(SceneCoding::blackmagic(4, "DaVinci Intermediate", "Blackmagic Design"), None);
        // DaVinci Intermediate is one curve in every generation.
        for gen in [4, 5, 6] {
            assert_eq!(SceneCoding::blackmagic(gen, "DaVinci Intermediate", "DaVinci Wide Gamut"), Some(SceneCoding::DAVINCI_INTERMEDIATE), "generation {gen}");
        }
        // A gamma that is a rendering for a display, and a gamut not taken here: no such description.
        for gamma in ["Blackmagic Design Video", "Blackmagic Design Extended Video", "Blackmagic Design Custom", "Rec.709", "Linear", "Rec.2100 Hybrid Log Gamma"] {
            assert_eq!(SceneCoding::blackmagic(5, gamma, "Blackmagic Design"), None, "{gamma}");
        }
        assert_eq!(SceneCoding::blackmagic(5, film, "ACES AP0"), None);
    }

    /// A Hybrid Log-Gamma clip goes the way an I-Log clip does: a grey is
    /// what its LUT shows, a colour's largest and smallest channel go
    /// through the neutral curve with the middle one in its place, and a
    /// colour Rec.709 cannot hold keeps in P3 the channel Rec.709 loses.
    #[test]
    fn an_hlg_clip_goes_the_same_way() {
        let hlg = SceneCurve::Hlg;
        let lut = hlg_lut();
        let neutral = neutral_table(Some((&lut, 1.0)));
        let stage = SceneCoding::HLG_BT2020.display(Primaries::P3);
        for i in 0..=1000 {
            let code = i as f64 / 1000.0;
            let want = crate::tone_gpu::lut_grey(&lut, 1.0, code as f32) as f64;
            let got = stage.apply(&neutral, [code; 3]);
            assert!(got.iter().all(|v| (v - want).abs() < 5e-5), "code {code}: {got:?} for {want}");
        }
        let m = stage.matrix();
        for codes in [[0.50, 0.45, 0.40], [0.35, 0.55, 0.62], [0.70, 0.30, 0.20], [0.2, 0.2, 0.9], [0.02, 0.6, 0.01]] {
            let light = apply(&m, codes.map(|c| hlg.decode(c)));
            let code = light.map(|x| hlg.encode(x).clamp(0.0, 1.0));
            let out = stage.apply(&neutral, codes);
            let (hi, lo) = ((0..3).max_by(|a, b| code[*a].total_cmp(&code[*b])).unwrap(), (0..3).min_by(|a, b| code[*a].total_cmp(&code[*b])).unwrap());
            assert!((out[hi] - sample(&neutral, code[hi])).abs() < 1e-9 && (out[lo] - sample(&neutral, code[lo])).abs() < 1e-9, "{codes:?}: {out:?}");
            let mid = 3 - hi - lo;
            let place = (hlg.decode(code[mid]) - hlg.decode(code[lo])) / (hlg.decode(code[hi]) - hlg.decode(code[lo]));
            let want = (out[lo].powf(DISPLAY_GAMMA) + place * (out[hi].powf(DISPLAY_GAMMA) - out[lo].powf(DISPLAY_GAMMA))).powf(1.0 / DISPLAY_GAMMA);
            assert!((out[mid] - want).abs() < 1e-9, "{codes:?}: middle {} for {want}", out[mid]);
        }
        // A red next to P3's own, at a tenth of the peak, as BT.2020 light in HLG codes (P3's red itself
        // is a hair outside BT.2020, and HLG has no code for light under zero): P3 holds it as it is, and
        // Rec.709 has no light to give its green, which ends at black.
        let none = neutral_table(None);
        let p3_to_2020 = mul(&invert(&rgb_to_xyz(REC2020_PRIMARIES, Xy::D65)).unwrap(), &rgb_to_xyz(Primaries::P3.xy(), Xy::D65));
        let light = [0.1, 0.002, 0.002];
        let in_2020 = apply(&p3_to_2020, light);
        assert!(in_2020.iter().all(|x| *x > 0.0), "{in_2020:?}");
        let red = in_2020.map(|x| hlg.encode(x));
        let in_p3 = stage.apply(&none, red);
        for c in 0..3 {
            assert!((in_p3[c] - hlg.encode(light[c])).abs() < 1e-6, "{in_p3:?}");
        }
        let in_709 = SceneCoding::HLG_BT2020.display(Primaries::Rec709).apply(&none, red);
        assert!(in_709[1] == 0.0 && in_709[0] > in_p3[0], "{in_709:?}");
    }

    /// The LUT the app renders a GoPro GP-Log clip with.
    fn gopro_lut() -> vr180_core::color::Cube3DLut {
        lut("gopro_gplog_recommended.cube")
    }

    /// GP-Log of a MAX2 goes by GoPro's own rendering of it: the light,
    /// through [`maker_light`], back on the Rec.709 curve is what GoPro's
    /// "GP-Log to Rec.709 Technical" LUT holds at its nodes (eight of
    /// them here, as the file gives them: five decimals). A grey is what
    /// the clip's LUT shows, as for every other clip; a colour inside
    /// Rec.709 is the same light in both pictures; and one that GoPro's
    /// rendering puts outside Rec.709 keeps in P3 the channel Rec.709
    /// loses.
    #[test]
    fn gp_log_goes_by_gopros_own_rendering() {
        let gp = LogCurve::GOPRO_GP_LOG;
        let coding = SceneCoding::GOPRO_MAX2_GP_LOG;
        assert_eq!((coding.curve, coding.primaries, coding.coded), (SceneCurve::Log(gp), REC709_PRIMARIES, Some(GOPRO_MAX2_TECHNICAL)));
        for row in GOPRO_MAX2_TECHNICAL {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12, "a grey stays a grey: {row:?}");
        }
        // Nodes of the LUT's 33-point lattice (red, green, blue index) and what the file holds there.
        let nodes: [([u32; 3], [f64; 3]); 8] = [
            ([32, 0, 0], [1.69336, -0.18945, 0.04688]),
            ([0, 32, 0], [-0.60742, 1.52148, -0.67773]),
            ([0, 0, 32], [-0.08594, -0.33203, 1.63086]),
            ([16, 16, 16], [0.18025, 0.18025, 0.18025]),
            ([8, 16, 24], [-0.08262, 0.11446, 0.62808]),
            ([24, 8, 4], [0.75222, -0.03153, 0.01547]),
            ([32, 32, 32], [1.0, 1.0, 1.0]),
            ([4, 4, 4], [0.01257, 0.01257, 0.01257]),
        ];
        for (node, held) in nodes {
            let scene = node.map(|i| gp.decode(i as f64 / 32.0));
            let made = maker_light(&GOPRO_MAX2_TECHNICAL, scene).map(rec709_code);
            for c in 0..3 {
                assert!((made[c] - held[c]).abs() < 6e-6, "node {node:?}: {made:?} for {held:?}");
            }
        }
        // The curve and its inverse, mirrored under zero.
        for v in [-1.6, -0.5, -0.05, 0.0, 0.01, 0.081, 0.3, 1.0, 1.69] {
            assert!((rec709_code(rec709_light(v)) - v).abs() < 3e-4, "{v}");
            assert_eq!(rec709_light(-v), -rec709_light(v));
        }
        assert!((rec709_code(0.18) - 0.409).abs() < 1e-3 && rec709_code(1.0) == 1.0);

        // The file's settings: a MAX2 in GP-Log, and nothing else.
        assert_eq!(SceneCoding::gopro("MAX2", "LOG"), Some(coding));
        for (camera, profile) in [("MAX2", "FLAT"), ("MAX2", "GOPRO"), ("HERO13 Black", "LOG"), ("", "")] {
            assert_eq!(SceneCoding::gopro(camera, profile), None, "{camera} / {profile}");
        }

        // A grey: what the clip's LUT shows.
        let lut = gopro_lut();
        let neutral = neutral_table(Some((&lut, 1.0)));
        let (narrow, wide) = (coding.display(Primaries::Rec709), coding.display(Primaries::P3));
        for i in 0..=1000 {
            let code = i as f64 / 1000.0;
            let want = crate::tone_gpu::lut_grey(&lut, 1.0, code as f32) as f64;
            for stage in [narrow, wide] {
                let got = stage.apply(&neutral, [code; 3]);
                assert!(got.iter().all(|v| (v - want).abs() < 5e-5), "code {code}: {got:?} for {want}");
            }
        }
        // Without a LUT the picture is the codes of the light GoPro's rendering gives, in the picture's
        // primaries (its largest and its smallest channel, that is: the middle one keeps its place between
        // them). A colour inside Rec.709: in a Rec.709 picture that light's own codes, red the largest
        // and blue the smallest here...
        let none = neutral_table(None);
        let inside = [0.62, 0.55, 0.50];
        let light = maker_light(&GOPRO_MAX2_TECHNICAL, inside.map(|c| gp.decode(c)));
        assert!(light.iter().all(|x| *x > 0.0 && *x < 1.0) && light[0] > light[1] && light[1] > light[2], "{light:?}");
        let in_709 = narrow.apply(&none, inside);
        for c in [0, 2] {
            assert!((in_709[c] - gp.encode(light[c])).abs() < 1e-9, "{in_709:?}");
        }
        assert!(in_709[1] < in_709[0] && in_709[1] > in_709[2]);
        // ...and in a P3 picture the same light, seen from P3's primaries.
        let in_p3 = wide.apply(&none, inside);
        let p3_light = apply(&wide.matrix(), light);
        for c in [0, 2] {
            assert!((in_p3[c] - gp.encode(p3_light[c])).abs() < 1e-9, "{in_p3:?}");
        }
        // A saturated green (the LUT's own green node): Rec.709 has no light to give its red and
        // blue, which end at black; P3 holds a red.
        let green = [0.0, 1.0, 0.0];
        let (in_709, in_p3) = (narrow.apply(&none, green), wide.apply(&none, green));
        assert!(in_709[0] == 0.0 && in_709[2] == 0.0 && in_709[1] == 1.0, "{in_709:?}");
        assert!(in_p3[0] > 0.3 && in_p3[1] == 1.0, "{in_p3:?}");
    }

    /// A grey comes out as the LUT renders it, whatever the picture's
    /// primaries: the neutral curve is the LUT's own.
    #[test]
    fn a_grey_is_what_the_lut_shows() {
        let lut = x6_lut();
        let neutral = neutral_table(Some((&lut, 1.0)));
        assert_eq!(neutral.len(), NEUTRAL_SAMPLES);
        for picture in [Primaries::Rec709, Primaries::P3] {
            let stage = LogDisplay::ilog(picture);
            for i in 0..=1000 {
                let code = i as f64 / 1000.0;
                let want = crate::tone_gpu::lut_grey(&lut, 1.0, code as f32) as f64;
                let got = stage.apply(&neutral, [code; 3]);
                for c in 0..3 {
                    // (Between two of the table's samples the LUT's own line along the grey axis is a gentle
                    // curve: within a twentieth of a 10-bit code of the straight one.)
                    assert!((got[c] - want).abs() < 5e-5, "code {code}: {got:?} for {want}");
                }
            }
        }
        // Half the LUT: half way between the code and what the LUT shows.
        let half = neutral_table(Some((&lut, 0.5)));
        let full = crate::tone_gpu::lut_grey(&lut, 1.0, 0.5);
        assert!((half[512] - (0.5 + full) / 2.0).abs() < 1e-6);
        // No LUT: the codes.
        let none = neutral_table(None);
        let out = LogDisplay::ilog(Primaries::P3).apply(&none, [0.4; 3]);
        assert!(out.iter().all(|v| (v - 0.4).abs() < 1e-9), "{out:?}");
    }

    /// A colour: its largest and smallest channel are what the neutral
    /// curve shows for them, the middle one lies between, and the order of
    /// the three is the order the light has in the picture's primaries.
    #[test]
    fn a_colour_goes_through_the_curve_by_its_largest_and_smallest_channel() {
        let lut = x6_lut();
        let neutral = neutral_table(Some((&lut, 1.0)));
        let stage = LogDisplay::ilog(Primaries::P3);
        let m = stage.matrix();
        for codes in [[0.50, 0.45, 0.40], [0.35, 0.55, 0.62], [0.70, 0.30, 0.20], [0.48, 0.52, 0.64], [0.2, 0.2, 0.9]] {
            let light = apply(&m, codes.map(|c| ILOG.decode(c)));
            let code = light.map(|x| ILOG.encode(x).clamp(0.0, 1.0));
            let out = stage.apply(&neutral, codes);
            let (hi, lo) = ((0..3).max_by(|a, b| code[*a].total_cmp(&code[*b])).unwrap(), (0..3).min_by(|a, b| code[*a].total_cmp(&code[*b])).unwrap());
            assert!((out[hi] - sample(&neutral, code[hi])).abs() < 1e-9 && (out[lo] - sample(&neutral, code[lo])).abs() < 1e-9, "{codes:?}: {out:?}");
            for c in 0..3 {
                assert!(out[c] <= out[hi] + 1e-12 && out[c] >= out[lo] - 1e-12 && out[c] <= 1.0, "{codes:?}: {out:?}");
            }
            // The middle channel: where its light lies between the two, on the display's light.
            let mid = 3 - hi - lo;
            let place = (ILOG.decode(code[mid]) - ILOG.decode(code[lo])) / (ILOG.decode(code[hi]) - ILOG.decode(code[lo]));
            let want = (out[lo].powf(DISPLAY_GAMMA) + place * (out[hi].powf(DISPLAY_GAMMA) - out[lo].powf(DISPLAY_GAMMA))).powf(1.0 / DISPLAY_GAMMA);
            assert!((out[mid] - want).abs() < 1e-9, "{codes:?}: middle {} for {want}", out[mid]);
        }
    }

    /// The same scene colour rendered in the two sets of primaries is the
    /// same light where Rec.709 holds it (within what the curve's use of the
    /// largest and smallest channel differs by between them), and a colour
    /// Rec.709 cannot hold keeps in P3 a channel that Rec.709 loses.
    #[test]
    fn p3_keeps_what_rec709_cuts_off() {
        let neutral = neutral_table(None);
        let (narrow, wide) = (LogDisplay::ilog(Primaries::Rec709), LogDisplay::ilog(Primaries::P3));
        // The red of P3 at mid level, as BT.2020 scene light, in I-Log codes.
        let p3_to_2020 = mul(&invert(&rgb_to_xyz(REC2020_PRIMARIES, Xy::D65)).unwrap(), &rgb_to_xyz(Primaries::P3.xy(), Xy::D65));
        let red = apply(&p3_to_2020, [0.18, 0.0, 0.0]).map(|x| ILOG.encode(x));
        let in_p3 = wide.apply(&neutral, red);
        let black = ILOG.encode(0.0);
        assert!((in_p3[0] - ILOG.encode(0.18)).abs() < 1e-6 && (in_p3[1] - black).abs() < 1e-6 && (in_p3[2] - black).abs() < 1e-6, "{in_p3:?}");
        // In Rec.709 its green is under no light at all: cut off.
        let in_709 = narrow.apply(&neutral, red);
        assert!(in_709[1] < black - 0.01 && in_709[0] > in_p3[0], "{in_709:?}");
    }

    fn texture16(dev: &crate::gpu::Device, w: u32, h: u32, px: &[u16]) -> wgpu::Texture {
        let t = dev.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("log_display_test_src"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        dev.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(px),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        t
    }

    /// The stage on the GPU is the arithmetic above, for each curve it is
    /// built with (the toe and logarithm of I-Log, of Blackmagic's Film and
    /// of DaVinci Intermediate; Hybrid Log-Gamma, which is another shader;
    /// GP-Log through its maker's matrix, a third),
    /// with a LUT's neutral curve and without one, in both sets of
    /// primaries: greys of every 16-bit code and colours through the whole
    /// cube, within 8 parts in 65535. With the stage in a plan the LUT
    /// itself is not run.
    #[test]
    fn the_stage_on_the_gpu_is_this_arithmetic() {
        let dev = crate::gpu::Device::new().expect("device");
        if !dev.device.features().contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) {
            eprintln!("skip: adapter lacks TEXTURE_FORMAT_16BIT_NORM");
            return;
        }
        let (w, h) = (256u32, 257u32);
        let mut px = Vec::with_capacity((w * h * 4) as usize);
        for i in 0..w {
            let v = (i * 257) as u16;
            px.extend_from_slice(&[v, v, v, 40000]);
        }
        for i in 0..w * (h - 1) {
            px.extend_from_slice(&[i as u16, (65535 - i) as u16, (i.wrapping_mul(40503) & 0xffff) as u16, 40000]);
        }
        let src = texture16(&dev, w, h, &px);
        let (ilog_lut, hlg_lut, gopro_lut) = (x6_lut(), hlg_lut(), gopro_lut());
        let (ilog, hlg, film, di) = (SceneCoding::INSTA360_ILOG, SceneCoding::HLG_BT2020, SceneCoding::BLACKMAGIC_FILM_GEN5, SceneCoding::DAVINCI_INTERMEDIATE);
        let gp = SceneCoding::GOPRO_MAX2_GP_LOG;
        // (A Blackmagic clip's LUT is its own file's: any LUT's neutral curve does for the arithmetic.)
        const TOLERANCE: f64 = 8.0;
        let mut failed = false;
        for (name, coding, lut, picture) in [
            ("I-Log", ilog, Some(&ilog_lut), Primaries::P3), ("I-Log", ilog, Some(&ilog_lut), Primaries::Rec709), ("I-Log", ilog, None, Primaries::P3),
            ("HLG", hlg, Some(&hlg_lut), Primaries::P3), ("HLG", hlg, Some(&hlg_lut), Primaries::Rec709), ("HLG", hlg, None, Primaries::P3),
            ("Film", film, Some(&ilog_lut), Primaries::P3), ("Film", film, None, Primaries::Rec709),
            ("Intermediate", di, Some(&hlg_lut), Primaries::P3), ("Intermediate", di, None, Primaries::P3),
            ("GP-Log", gp, Some(&gopro_lut), Primaries::P3), ("GP-Log", gp, Some(&gopro_lut), Primaries::Rec709), ("GP-Log", gp, None, Primaries::P3),
        ] {
            let with_lut = lut.is_some();
            let stage = coding.display(picture);
            let plan = crate::gpu::ColorStackPlan {
                lut: lut.map(|l| (l.clone(), 1.0)),
                log_display: Some(stage),
                ..Default::default()
            };
            assert!(plan.any_active());
            let neutral = neutral_table(plan.lut.as_ref().map(|(l, k)| (l, *k)));
            let out = dev.apply_color_stack_per_eye_16(&src, w, h, &plan).expect("stack").expect("the stage ran");
            let got: Vec<u16> = dev.read_texture_rgba64(&out, w, h).expect("readback").chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            let mut worst = 0.0f64;
            for (g, c) in got.chunks_exact(4).zip(px.chunks_exact(4)) {
                let want = stage.apply(&neutral, [c[0] as f64 / 65535.0, c[1] as f64 / 65535.0, c[2] as f64 / 65535.0]);
                for ch in 0..3 {
                    let (got, want) = (g[ch] as f64, want[ch] * 65535.0);
                    // (At code 0 the stage's last power is infinitely steep: where a channel of the
                    // widest curve, hundreds of times white beside it, comes to rest a hair to either
                    // side of the least light the curve has a code for, single precision gives 0 and
                    // double a fraction of a 10-bit code. Two such blacks are one.)
                    if got.max(want) >= 64.0 {
                        worst = worst.max((got - want).abs());
                    }
                }
                assert_eq!(g[3], 40000, "alpha passes through");
            }
            eprintln!("{name}, LUT {with_lut}, {picture:?}: worst {worst:.2} / 65535");
            failed |= worst > TOLERANCE;
        }
        assert!(!failed, "a case above is more than {TOLERANCE} / 65535 from the arithmetic");
    }

    /// The 8-bit stack (the preview's) takes the same stage through each
    /// curve's 8-bit pipeline: against the arithmetic on the 8-bit codes,
    /// within one code of 255.
    #[test]
    fn the_stage_at_8_bits_is_this_arithmetic_too() {
        let dev = crate::gpu::Device::new().expect("device");
        let (w, h) = (256u32, 32u32);
        let mut px = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let (r, g, b) = if y == 0 { (x, x, x) } else { (x, 255 - x, (x * 7 + y * 37) & 255) };
                px.extend_from_slice(&[r as u8, g as u8, b as u8, 255]);
            }
        }
        let src = dev.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("log_display_test_src8"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        dev.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &src, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &px,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        let (ilog_lut, hlg_lut, gopro_lut) = (x6_lut(), hlg_lut(), gopro_lut());
        for (name, coding, lut) in [
            ("I-Log", SceneCoding::INSTA360_ILOG, Some(&ilog_lut)),
            ("HLG", SceneCoding::HLG_BT2020, Some(&hlg_lut)),
            ("Film", SceneCoding::BLACKMAGIC_FILM_GEN5, None),
            ("GP-Log", SceneCoding::GOPRO_MAX2_GP_LOG, Some(&gopro_lut)),
        ] {
            let stage = coding.display(Primaries::P3);
            let plan = crate::gpu::ColorStackPlan { lut: lut.map(|l| (l.clone(), 1.0)), log_display: Some(stage), ..Default::default() };
            let neutral = neutral_table(plan.lut.as_ref().map(|(l, k)| (l, *k)));
            // The recorded 8-bit stack, through the one entry whose result can be read back: it stores B, G, R.
            let frame = dev.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("log_display_test_frame8"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            dev.apply_color_stack_to_eye_bgra(&src, &frame, w, h, &plan).expect("stack");
            let got = dev.read_texture_rgb8(&frame, w, h).expect("readback");
            assert_eq!(got.len(), (w * h * 3) as usize, "{name}: one triple a pixel");
            let mut worst = 0.0f64;
            for (g, c) in got.chunks_exact(3).zip(px.chunks_exact(4)) {
                let want = stage.apply(&neutral, [c[0] as f64 / 255.0, c[1] as f64 / 255.0, c[2] as f64 / 255.0]);
                for ch in 0..3 {
                    worst = worst.max((g[2 - ch] as f64 - want[ch] * 255.0).abs());
                }
            }
            eprintln!("{name} at 8 bits: worst {worst:.2} / 255");
            assert!(worst <= 1.0, "{name}: {worst} / 255 from the arithmetic");
        }
    }
}
