//! A log clip rendered for a display from what its camera publishes: the
//! log curve and the primaries of the light the codes hold.
//!
//! A log clip is usually rendered by a 3D LUT, and the LUT a camera maker
//! ships ends in Rec.709: whatever the scene held beyond those primaries is
//! cut off inside it. A clip rendered as HDR is written in P3, so its
//! picture is made this way instead, in the place the LUT has in the stack:
//!
//! 1. The codes become the scene's light, each channel through the camera's
//!    curve ([`vr180_core::LogCurve`]: for Insta360's I-Log the curve and
//!    the BT.2020 primaries of the maker's own description of it).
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

use crate::raw_color::{apply, convert_primaries, Primaries, Xy, M3, REC2020_PRIMARIES};
use vr180_core::LogCurve;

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
    pub curve: LogCurve,
    /// The primaries of the scene light those codes hold (D65 white).
    pub camera: [Xy; 3],
    /// The primaries the picture is rendered in.
    pub picture: Primaries,
}

impl LogDisplay {
    /// An Insta360 I-Log clip: the curve and the BT.2020 primaries of
    /// Insta360's "I-Log White Paper" (June 2026).
    pub fn ilog(picture: Primaries) -> Self {
        Self { curve: LogCurve::INSTA360_ILOG, camera: REC2020_PRIMARIES, picture }
    }

    /// Scene light in the camera's primaries → in the picture's.
    pub fn matrix(&self) -> M3 {
        convert_primaries(self.camera, self.picture.xy())
    }

    /// One pixel: the clip's codes in, the picture's codes out (both 0 to
    /// 1). `neutral`: the rendering's neutral curve ([`neutral_table`]).
    pub fn apply(&self, neutral: &[f32], codes: [f64; 3]) -> [f64; 3] {
        let scene = codes.map(|c| self.curve.decode(c.clamp(0.0, 1.0)));
        // Each channel of the picture as the code the curve gives its
        // light. The curve's straight toe runs on below black (a clip's
        // noise lies to both sides of it), down to code 0; a channel the
        // picture's primaries cannot hold ends there.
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
    /// neutral curve, a sample to every four floats.
    pub(crate) fn uniform_data(&self, neutral: &[f32]) -> Vec<f32> {
        assert_eq!(neutral.len(), NEUTRAL_SAMPLES);
        let m = self.matrix();
        let c = &self.curve;
        let mut data = Vec::with_capacity(UNIFORM_BYTES as usize / 4);
        for row in m {
            data.extend_from_slice(&[row[0] as f32, row[1] as f32, row[2] as f32, 0.0]);
        }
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

    fn x6_lut() -> vr180_core::color::Cube3DLut {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../vr180-gui/assets/insta360_x6_ilog_to_rec709.cube");
        vr180_core::color::Cube3DLut::from_str(&std::fs::read_to_string(path).expect("the X6 LUT")).expect("a cube")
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

    /// The stage on the GPU is the arithmetic above, with the maker's LUT's
    /// neutral curve and without one, in both sets of primaries: greys of
    /// every 16-bit code and colours through the whole cube, within 8 parts
    /// in 65535. With the stage in a plan the LUT itself is not run.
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
        let lut = x6_lut();
        for (with_lut, picture) in [(true, Primaries::P3), (true, Primaries::Rec709), (false, Primaries::P3)] {
            let stage = LogDisplay::ilog(picture);
            let plan = crate::gpu::ColorStackPlan {
                lut: with_lut.then(|| (lut.clone(), 1.0)),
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
                    worst = worst.max((g[ch] as f64 - want[ch] * 65535.0).abs());
                }
                assert_eq!(g[3], 40000, "alpha passes through");
            }
            eprintln!("LUT {with_lut}, {picture:?}: worst {worst:.2} / 65535");
            assert!(worst <= 8.0, "LUT {with_lut}, {picture:?}: {worst} / 65535 from the arithmetic");
        }
    }
}
