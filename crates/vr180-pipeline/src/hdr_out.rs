//! HDR output for Apple Vision Pro: the last stage of the colour stack of a
//! clip that is rendered as HDR.
//!
//! Everything ahead of this stage renders the picture for a display of
//! ordinary range: code values from 0 to 1 in Rec.709 primaries, the picture
//! an SDR file holds. This stage takes that picture and gives its highlights
//! the room the headset has above an SDR file's white.
//!
//! What the headset does, measured on one with test charts (December 2026):
//!
//! - An Apple Immersive Video file's PQ signal is shown in absolute nits up
//!   to **108** and cut off there: a level above it is as bright as 108. That
//!   holds for a file whose two eyes are an MV-HEVC stream and for one whose
//!   frame is side by side.
//! - An SDR file's white is shown at about **64** nits, on a curve close to
//!   a gamma of **2.2** (half the signal comes out at about 13.5 nits).
//! - So there are three quarters of a stop above an SDR file's white, and
//!   only an Apple Immersive Video file reaches them: a VR180 or Lens Space
//!   movie with a PQ signal is rolled off by the system itself, which shows
//!   108 nits of signal no brighter than SDR white, whatever static HDR
//!   metadata the file states. An HDR export is therefore written as an
//!   Apple Immersive Video file.
//!
//! The stage, for one pixel:
//!
//! 1. The codes become light as the headset would show the SDR file:
//!    `x = v ^ 2.2`, 1 = SDR white. The picture is in Rec.709 primaries,
//!    or in P3 where the clip's source holds colours beyond Rec.709 and
//!    its rendering keeps them ([`HdrOut::source`]: a raw clip's
//!    development, a log clip rendered by its camera's own primaries).
//! 2. Light above the knee is spread upward: with `m` the largest of the
//!    three channels, `E(m) = m + (P − 1) · ((m − k) / (1 − k))²` above
//!    `k`, and `m` itself below it. `P` = peak / white (1.69 at 64 nits): SDR
//!    white becomes the display's peak, and nothing under the knee moves,
//!    so the picture's shadows and mid-tones are exactly the SDR export's.
//!    All three channels take the gain `E(m) / m`: the colour of a highlight
//!    is kept, and no channel passes the peak.
//! 3. Times the white level: absolute nits, in the picture's primaries.
//! 4. [`HdrTarget::Pq`], what the file holds: to P3-D65 primaries (nothing
//!    to do for a picture that is in them), then the
//!    PQ curve (SMPTE ST 2084). The Y'CbCr that follows is BT.709's, as in
//!    Apple's own immersive files (`colr`: primaries 12, transfer 16, matrix
//!    1). [`HdrTarget::Proof`], what the preview shows: the nits over the
//!    peak, in the coding of the window the preview is drawn in. That
//!    window is shown as sRGB (macOS takes an 8-bit Metal layer as that and
//!    matches it to the screen), or as Display P3 where the app has tagged
//!    it so for the proof ([`HdrOut::window`]): the light goes to the
//!    window's primaries (a colour beyond them is cut off there, which is
//!    why a P3 picture is proofed in a P3 window), and the code is the
//!    sRGB one of that share
//!    of light: the peak sits at the screen's white, and every level takes
//!    the share of the screen's light it has of the peak in the headset,
//!    the shadows included. (A bare 2.2 power in its place, which the first
//!    build had, comes out of such a window too light in the shadows: by a
//!    third of a stop at 2 nits and nearly a stop at 0.4.)
//!
//! The white level is the one control: 64 keeps the mid-tones where the SDR
//! export has them; lower trades overall brightness for room above white
//! (48 nits: 1.17 stops); at 108 there is no room and the picture is the SDR
//! picture, shown as bright as the headset goes.

/// Nits at which the headset cuts an Apple Immersive Video file's signal.
pub const PEAK_NITS: f64 = 108.0;
/// Nits at which the headset shows an SDR file's white.
pub const SDR_WHITE_NITS: f64 = 64.0;
/// The curve the headset shows an SDR file on.
pub const SDR_GAMMA: f64 = 2.2;
/// The light, as a part of white, under which the picture is left as the
/// SDR export shows it.
pub const KNEE: f64 = 0.5;
/// The white levels offered: from 1.4 stops of room down to none.
pub const WHITE_NITS_RANGE: std::ops::RangeInclusive<f32> = 40.0..=108.0;

/// What the stage writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HdrTarget {
    /// The HDR picture as a file holds it: P3-D65 primaries, PQ codes.
    Pq,
    /// The HDR picture as an ordinary screen can show it: the display's
    /// peak at the screen's white, in the primaries of the window the
    /// preview is drawn in ([`HdrOut::window`]), sRGB codes.
    Proof,
}

/// The HDR output stage of a colour stack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrOut {
    /// Nits at which the SDR picture's white would be shown without the
    /// stage: what is under the knee is shown as that. Held to
    /// [`WHITE_NITS_RANGE`] by [`HdrOut::white`].
    pub white_nits: f32,
    pub target: HdrTarget,
    /// The primaries of the picture the stage is given.
    pub source: Primaries,
    /// The primaries of the window a proof is coded for: Rec.709 for one
    /// that is shown as sRGB, P3 for one tagged Display P3. A file's
    /// picture ([`HdrTarget::Pq`]) does not depend on it.
    pub window: Primaries,
}

/// SMPTE ST 2084: nits to signal, 0 to 1.
pub fn pq_encode(nits: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 4096.0 * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 4096.0 * 32.0;
    const C3: f64 = 2392.0 / 4096.0 * 32.0;
    let y = (nits.max(0.0) / 10000.0).powf(M1);
    ((C1 + C2 * y) / (1.0 + C3 * y)).powf(M2)
}

/// SMPTE ST 2084: signal to nits.
pub fn pq_decode(signal: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 4096.0 * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 4096.0 * 32.0;
    const C3: f64 = 2392.0 / 4096.0 * 32.0;
    let p = signal.clamp(0.0, 1.0).powf(1.0 / M2);
    10000.0 * ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)
}

/// IEC 61966-2-1 (sRGB): light, 1 = the screen's white, to the code.
pub fn srgb_encode(light: f64) -> f64 {
    let l = light.clamp(0.0, 1.0);
    if l <= 0.0031308 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
}

/// IEC 61966-2-1 (sRGB): the code to light, 1 = the screen's white.
pub fn srgb_decode(code: f64) -> f64 {
    let v = code.clamp(0.0, 1.0);
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

use crate::raw_color::Primaries;

type Matrix = [[f64; 3]; 3];

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn inverse(m: &Matrix) -> Matrix {
    let c = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (p, q) = ((j + 1) % 3, (j + 2) % 3);
        m[a][p] * m[b][q] - m[a][q] * m[b][p]
    };
    let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
}

/// Linear RGB of the given primaries and white (CIE xy) to CIE XYZ.
fn rgb_to_xyz(primaries: [[f64; 2]; 3], white: [f64; 2]) -> Matrix {
    let xyz = |[x, y]: [f64; 2]| [x / y, 1.0, (1.0 - x - y) / y];
    let p: Vec<[f64; 3]> = primaries.iter().map(|&c| xyz(c)).collect();
    let columns: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| p[j][i]));
    let w = xyz(white);
    let inv = inverse(&columns);
    let scale: [f64; 3] = std::array::from_fn(|i| (0..3).map(|k| inv[i][k] * w[k]).sum());
    std::array::from_fn(|i| std::array::from_fn(|j| columns[i][j] * scale[j]))
}

const D65: [f64; 2] = [0.3127, 0.3290];
const REC709: [[f64; 2]; 3] = [[0.640, 0.330], [0.300, 0.600], [0.150, 0.060]];
const P3: [[f64; 2]; 3] = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]];

/// Light in Rec.709 primaries to light in P3-D65 primaries (the white is
/// D65 in both: a grey stays the same three numbers).
pub fn rec709_to_p3() -> [[f64; 3]; 3] {
    multiply(&inverse(&rgb_to_xyz(P3, D65)), &rgb_to_xyz(REC709, D65))
}

impl HdrOut {
    /// The stage for a picture in Rec.709 primaries, its proof for a window
    /// that is shown as sRGB.
    pub const fn of(white_nits: f32, target: HdrTarget) -> Self {
        Self { white_nits, target, source: Primaries::Rec709, window: Primaries::Rec709 }
    }

    /// The primaries of what the stage writes.
    pub fn written_in(&self) -> Primaries {
        match self.target {
            HdrTarget::Pq => Primaries::P3,
            HdrTarget::Proof => self.window,
        }
    }

    /// The picture's light → the light of what the stage writes. (Between
    /// Rec.709 and P3 the stage's own matrix, which is the published one;
    /// from a set of primaries to itself the identity, exactly.)
    pub fn to_written(&self) -> [[f64; 3]; 3] {
        match (self.source, self.written_in()) {
            (Primaries::Rec709, Primaries::P3) => rec709_to_p3(),
            (from, to) => from.matrix_to(to),
        }
    }

    /// The white level the stage works with.
    pub fn white(&self) -> f64 {
        (self.white_nits.clamp(*WHITE_NITS_RANGE.start(), *WHITE_NITS_RANGE.end())) as f64
    }

    /// What the display has above white: its peak over the white level.
    pub fn headroom(&self) -> f64 {
        PEAK_NITS / self.white()
    }

    /// Light spread upward: `m`, 1 = white, becomes up to the headroom.
    pub fn expand(&self, m: f64) -> f64 {
        let t = (m - KNEE).max(0.0) / (1.0 - KNEE);
        m + (self.headroom() - 1.0) * t * t
    }

    /// One pixel's SDR codes as nits on the display, in the picture's
    /// primaries.
    pub fn nits(&self, rgb: [f64; 3]) -> [f64; 3] {
        let x = rgb.map(|v| v.clamp(0.0, 1.0).powf(SDR_GAMMA));
        let m = x[0].max(x[1]).max(x[2]);
        let gain = if m > 0.0 { self.expand(m) / m } else { 0.0 };
        x.map(|c| c * gain * self.white())
    }

    /// One pixel: SDR codes in, the codes the stage writes out (both 0 to 1).
    pub fn apply(&self, rgb: [f64; 3]) -> [f64; 3] {
        let nits = self.nits(rgb);
        let m = self.to_written();
        let written: [f64; 3] = std::array::from_fn(|i| (0..3).map(|k| m[i][k] * nits[k]).sum::<f64>());
        match self.target {
            HdrTarget::Pq => written.map(pq_encode),
            HdrTarget::Proof => written.map(|n| srgb_encode(n / PEAK_NITS)),
        }
    }

    pub(crate) fn uniforms(&self) -> HdrOutUniforms {
        let m = self.to_written();
        let row = |i: usize| [m[i][0] as f32, m[i][1] as f32, m[i][2] as f32, 0.0];
        HdrOutUniforms {
            to_out_r: row(0),
            to_out_g: row(1),
            to_out_b: row(2),
            white: self.white() as f32,
            peak: PEAK_NITS as f32,
            knee: KNEE as f32,
            gamma: SDR_GAMMA as f32,
            proof: if self.target == HdrTarget::Proof { 1.0 } else { 0.0 },
            _pad: [0.0; 3],
        }
    }
}

/// `hdr_out.wgsl`'s parameters.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct HdrOutUniforms {
    to_out_r: [f32; 4],
    to_out_g: [f32; 4],
    to_out_b: [f32; 4],
    white: f32,
    peak: f32,
    knee: f32,
    gamma: f32,
    proof: f32,
    _pad: [f32; 3],
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT_64: HdrOut = HdrOut::of(64.0, HdrTarget::Pq);

    #[test]
    fn the_pq_curve_is_the_standards() {
        // Signal levels of the standard's own table, and the two the headset's numbers sit at.
        for (nits, signal) in [(0.0, 0.0), (100.0, 0.5081), (1000.0, 0.7518), (10000.0, 1.0), (108.0, 0.5162), (64.0, 0.4641)] {
            assert!((pq_encode(nits) - signal).abs() < 5e-4, "{nits} nits: {}", pq_encode(nits));
        }
        for nits in [0.01, 1.0, 13.5, 64.0, 108.0, 4000.0] {
            assert!((pq_decode(pq_encode(nits)) / nits - 1.0).abs() < 1e-9, "{nits}");
        }
        // As 10-bit video-range codes: the peak is code 516.
        assert_eq!((64.0 + 876.0 * pq_encode(108.0)).round() as u32, 516);
    }

    #[test]
    fn the_matrix_to_p3_keeps_grey_and_matches_the_published_one() {
        let m = rec709_to_p3();
        let published = [[0.822462, 0.177538, 0.0], [0.033194, 0.966806, 0.0], [0.017083, 0.072397, 0.910520]];
        for i in 0..3 {
            assert!((m[i].iter().sum::<f64>() - 1.0).abs() < 1e-12, "row {i} sums to {}", m[i].iter().sum::<f64>());
            for j in 0..3 {
                assert!((m[i][j] - published[i][j]).abs() < 2e-6, "[{i}][{j}] = {}", m[i][j]);
            }
        }
    }

    /// Under the knee the picture is the SDR export's as the headset shows
    /// it: white-level nits times the code on the 2.2 curve, whatever the
    /// colour. (The knee is half of white in light: code 0.73.)
    #[test]
    fn shadows_and_mid_tones_are_the_sdr_exports() {
        for white in [48.0f32, 64.0, 80.0] {
            let stage = HdrOut::of(white, HdrTarget::Pq);
            for rgb in [[0.0, 0.0, 0.0], [0.18, 0.18, 0.18], [0.5, 0.5, 0.5], [0.72, 0.3, 0.1], [0.2, 0.7, 0.45]] {
                let nits = stage.nits(rgb);
                for c in 0..3 {
                    let sdr = white as f64 * rgb[c].powf(2.2);
                    assert!((nits[c] - sdr).abs() < 1e-9, "white {white}, {rgb:?}: {} for {sdr}", nits[c]);
                }
            }
        }
        // Half the signal at the measured white: the 13.5 to 14 nits read off the headset.
        assert!((AT_64.nits([0.5; 3])[0] - 13.9).abs() < 0.1);
    }

    /// White becomes the display's peak and nothing passes it; the curve
    /// rises all the way, with no step at the knee.
    #[test]
    fn white_reaches_the_peak_and_the_curve_only_rises() {
        for white in [40.0f32, 64.0, 100.0, 108.0] {
            let stage = HdrOut::of(white, HdrTarget::Pq);
            assert!((stage.nits([1.0; 3])[0] - PEAK_NITS).abs() < 1e-9);
            let mut last = -1.0;
            for i in 0..=4096 {
                let v = i as f64 / 4096.0;
                let n = stage.nits([v; 3])[0];
                assert!(n > last || i == 0 && n == 0.0, "white {white}: {n} after {last} at code {v}");
                assert!(n <= PEAK_NITS + 1e-9);
                last = n;
            }
            // Just above the knee the slope is the slope below it.
            let k = KNEE;
            let (below, above) = ((stage.expand(k) - stage.expand(k - 1e-6)) / 1e-6, (stage.expand(k + 1e-6) - stage.expand(k)) / 1e-6);
            assert!((below - above).abs() < 1e-4, "white {white}: slopes {below} and {above}");
        }
        // A saturated highlight keeps its colour: the channels' ratios as they were.
        let lit = AT_64.nits([1.0, 0.8, 0.4]);
        assert!((lit[0] - PEAK_NITS).abs() < 1e-9);
        assert!((lit[1] / lit[0] - 0.8f64.powf(2.2)).abs() < 1e-12 && (lit[2] / lit[0] - 0.4f64.powf(2.2)).abs() < 1e-12);
    }

    /// With the white level at the peak there is no room: nothing is spread,
    /// and the picture is the SDR picture's light with its white at the peak.
    #[test]
    fn at_the_peak_the_picture_is_the_sdr_picture() {
        let stage = HdrOut::of(108.0, HdrTarget::Proof);
        for rgb in [[0.0, 0.0, 0.0], [0.3, 0.6, 0.9], [1.0, 1.0, 1.0], [0.95, 0.2, 0.7]] {
            let (nits, out) = (stage.nits(rgb), stage.apply(rgb));
            for c in 0..3 {
                assert!((nits[c] - 108.0 * rgb[c].powf(2.2)).abs() < 1e-9, "{rgb:?} is {nits:?} nits");
                assert!((srgb_decode(out[c]) - rgb[c].powf(2.2)).abs() < 1e-12, "{rgb:?} came out {out:?}");
            }
        }
    }

    #[test]
    fn the_srgb_coding_is_the_standards() {
        for (light, code) in [(0.0, 0.0), (0.0031308, 0.04045), (0.001, 0.01292), (0.18, 0.46135), (0.5, 0.73536), (1.0, 1.0)] {
            assert!((srgb_encode(light) - code).abs() < 2e-5, "{light}: {}", srgb_encode(light));
        }
        for i in 0..=1000 {
            let light = i as f64 / 1000.0;
            assert!((srgb_decode(srgb_encode(light)) - light).abs() < 1e-12, "{light}");
        }
    }

    /// The proof is coded for a window that is shown as sRGB: what such a
    /// window gives off for a pixel, as a share of its white, is the pixel's
    /// nits over the peak, for the shadows as for the highlights and for a
    /// colour as for a grey. White is the screen's white.
    #[test]
    fn the_proof_shows_every_level_at_its_share_of_the_peak() {
        for white in [48.0f32, 64.0, 90.0] {
            let stage = HdrOut::of(white, HdrTarget::Proof);
            for rgb in [[0.02, 0.02, 0.02], [0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.4, 0.4, 0.4], [0.7, 0.7, 0.7], [0.9, 0.9, 0.9],
                        [0.05, 0.3, 0.12], [1.0, 0.8, 0.4]] {
                let (nits, out) = (stage.nits(rgb), stage.apply(rgb));
                for c in 0..3 {
                    assert!((srgb_decode(out[c]) - nits[c] / PEAK_NITS).abs() < 1e-12, "white {white}, {rgb:?}");
                }
            }
            assert!((stage.apply([1.0; 3])[0] - 1.0).abs() < 1e-12);
            assert_eq!(stage.apply([0.0; 3]), [0.0; 3]);
        }
        // What a bare 2.2 power in its place would show in such a window, at the measured white:
        // the level of 0.4 nits (SDR code 0.1) nearly a stop too light, half signal as it should be.
        let stage = HdrOut::of(64.0, HdrTarget::Proof);
        let too_light = |v: f64| {
            let share = stage.nits([v; 3])[0] / PEAK_NITS;
            (srgb_decode(share.powf(1.0 / 2.2)) / share).log2()
        };
        assert!((too_light(0.1) - 0.91).abs() < 0.02 && (too_light(0.2) - 0.32).abs() < 0.02 && too_light(0.5).abs() < 0.01);
    }

    /// What the file holds for a grey: the same code in the three channels
    /// (the two sets of primaries share their white), the PQ code of its nits.
    #[test]
    fn a_grey_is_written_as_the_pq_code_of_its_nits() {
        for v in [0.0, 0.25, 0.5, 0.9, 1.0] {
            let out = AT_64.apply([v; 3]);
            let want = pq_encode(AT_64.nits([v; 3])[0]);
            for c in 0..3 {
                assert!((out[c] - want).abs() < 1e-9, "code {v}: {out:?} for {want}");
            }
        }
        assert!((AT_64.apply([1.0; 3])[0] - pq_encode(108.0)).abs() < 1e-9);
    }

    fn texture16(dev: &crate::gpu::Device, w: u32, h: u32, px: &[u16]) -> wgpu::Texture {
        let t = dev.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr_test_src"),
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

    fn read16(dev: &crate::gpu::Device, t: &wgpu::Texture, w: u32, h: u32) -> Vec<u16> {
        dev.read_texture_rgba64(t, w, h).expect("readback").chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
    }

    /// Every 16-bit code once per channel, the three channels out of step
    /// (greys along the first row), and an alpha that is not full.
    fn all_codes() -> (u32, u32, Vec<u16>) {
        let (w, h) = (256u32, 257u32);
        let mut px = Vec::with_capacity((w * h * 4) as usize);
        for i in 0..w {
            let v = (i * 257) as u16;
            px.extend_from_slice(&[v, v, v, 40000]);
        }
        for i in 0..w * (h - 1) {
            px.extend_from_slice(&[i as u16, (65535 - i) as u16, (i.wrapping_mul(40503) & 0xffff) as u16, 40000]);
        }
        (w, h, px)
    }

    /// The stage on the GPU is the arithmetic above, for every code and both
    /// things it writes: within 6 parts in 65535 (a tenth of a 10-bit step).
    #[test]
    fn the_stage_on_the_gpu_is_this_arithmetic() {
        let dev = crate::gpu::Device::new().expect("device");
        if !dev.device.features().contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) {
            eprintln!("skip: adapter lacks TEXTURE_FORMAT_16BIT_NORM");
            return;
        }
        let (w, h, px) = all_codes();
        let src = texture16(&dev, w, h, &px);
        for (white, target) in [(64.0f32, HdrTarget::Pq), (64.0, HdrTarget::Proof), (48.0, HdrTarget::Pq), (108.0, HdrTarget::Proof)] {
            let stage = HdrOut::of(white, target);
            let plan = crate::gpu::ColorStackPlan { hdr: Some(stage), ..Default::default() };
            assert!(plan.any_active() && plan.writes_hdr() == (target == HdrTarget::Pq));
            let out = dev.apply_color_stack_per_eye_16(&src, w, h, &plan).expect("stack").expect("the stage ran");
            let got = read16(&dev, &out, w, h);
            let mut worst = 0.0f64;
            for (g, c) in got.chunks_exact(4).zip(px.chunks_exact(4)) {
                let want = stage.apply([c[0] as f64 / 65535.0, c[1] as f64 / 65535.0, c[2] as f64 / 65535.0]);
                for ch in 0..3 {
                    worst = worst.max((g[ch] as f64 - want[ch] * 65535.0).abs());
                }
                assert_eq!(g[3], 40000, "alpha passes through");
            }
            eprintln!("white {white}, {target:?}: worst {worst:.2} / 65535");
            assert!(worst <= 6.0, "white {white}, {target:?}: {worst} / 65535 from the arithmetic");
        }
    }

    /// The stage is the last of the grade: a plan with a CDL and the stage
    /// gives what the stage makes of the CDL's own result.
    #[test]
    fn the_stage_follows_the_grade() {
        let dev = crate::gpu::Device::new().expect("device");
        if !dev.device.features().contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) {
            eprintln!("skip: adapter lacks TEXTURE_FORMAT_16BIT_NORM");
            return;
        }
        let (w, h, px) = all_codes();
        let src = texture16(&dev, w, h, &px);
        let cdl = crate::gpu::CdlParams { lift: 0.02, gamma: 1.1, gain: 1.2, shadow: 0.1, highlight: -0.2 };
        let graded = crate::gpu::ColorStackPlan { cdl, ..Default::default() };
        let sdr = read16(&dev, &dev.apply_color_stack_per_eye_16(&src, w, h, &graded).expect("stack").expect("a stage ran"), w, h);
        let stage = HdrOut::of(64.0, HdrTarget::Pq);
        let both = crate::gpu::ColorStackPlan { hdr: Some(stage), ..graded.clone() };
        let got = read16(&dev, &dev.apply_color_stack_per_eye_16(&src, w, h, &both).expect("stack").expect("a stage ran"), w, h);
        let mut worst = 0.0f64;
        for (g, c) in got.chunks_exact(4).zip(sdr.chunks_exact(4)) {
            let want = stage.apply([c[0] as f64 / 65535.0, c[1] as f64 / 65535.0, c[2] as f64 / 65535.0]);
            for ch in 0..3 {
                worst = worst.max((g[ch] as f64 - want[ch] * 65535.0).abs());
            }
        }
        assert!(worst <= 6.0, "{worst} / 65535 from the stage on the graded picture");
        // Without the stage in it, a plan writes no HDR picture.
        assert!(!graded.writes_hdr() && !crate::gpu::ColorStackPlan::default().any_active());
    }

    #[test]
    fn a_white_level_outside_the_offered_ones_is_held_to_them() {
        assert_eq!(HdrOut::of(5.0, HdrTarget::Pq).white(), 40.0);
        assert_eq!(HdrOut::of(500.0, HdrTarget::Pq).white(), 108.0);
        assert!((AT_64.headroom() - 1.6875).abs() < 1e-12);
    }
}
