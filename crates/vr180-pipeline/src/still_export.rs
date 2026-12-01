//! Still-photo export: one Insta360 X6 `.dng` → a VR180 side-by-side still.
//!
//! The still is one 15520×7760 Bayer frame holding both fisheye circles
//! (left half = calibration entry 1 = LEFT eye post-mod, right half = entry 2
//! = RIGHT eye). Each half is developed on the CPU
//! ([`raw_develop::develop_linear`]: gain map, demosaic, camera-linear
//! RGBA64), projected through the same UCM fisheye kernels the video path
//! uses (16-bit, [`Device::project_eye`]), read
//! back, and composed side by side on the CPU (a native 15520-wide SBS
//! texture would exceed wgpu's default 8192 limit).
//!
//! Two kinds of output:
//! - **Developed** (PNG 16-bit / JPEG): [`raw_develop::develop_display`]
//!   runs before projection (white balance, matrix, exposure, tone, OETF).
//! - **Linear DNG**: the camera-native linear data is projected as is and
//!   written by [`dng_write`] with the source's colour tags, so a raw
//!   developer renders the VR180 still with the camera's own profile and
//!   full raw latitude. The gain map is baked in before reprojection and
//!   therefore dropped from the output; the headroom it adds is carried by
//!   `BaselineExposure + log2(l_max)` with the data scaled by `1/l_max`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::dng_write::{self, DngCompression, LinearDngImage, LinearDngMeta, LookTable};
use crate::fisheye_export::FisheyeExportProjection;
use crate::gpu::{ColorStackPlan, Device, EquirectRotation, FisheyeCalib};
use crate::insv_imu;
use crate::lens_model::{EyeLensOverride, LensOutput, LensRequest};
use crate::panomap::{mat3_mul_row_major, ViewAdjust};
use crate::raw_develop::{self, DevelopParams, DngColorLike, GainMapLike, Half, LinearEye, RawParams, WhiteBalance};
use crate::source_kind::SourceKind;
use crate::{Error, Result};
use vr180_fisheye::dng::{self as x6dng, X6Still};
use vr180_fisheye::insta360::InsvWindowCrop;

/// Output container for a still export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StillFormat {
    /// 16-bit RGB PNG, display-referred (Rec.709 / sRGB).
    Png16,
    /// 8-bit JPEG, display-referred. `quality` 1..=100.
    Jpeg { quality: u8 },
    /// Linear DNG (camera-native linear RGB, raw developer renders it).
    LinearDng { compression: DngCompression },
}

impl StillFormat {
    pub fn extension(self) -> &'static str {
        match self {
            StillFormat::Png16 => "png",
            StillFormat::Jpeg { .. } => "jpg",
            StillFormat::LinearDng { .. } => "dng",
        }
    }
    pub fn is_linear_dng(self) -> bool { matches!(self, StillFormat::LinearDng { .. }) }
}

/// Everything a still export needs.
#[derive(Debug, Clone)]
pub struct StillExportConfig {
    pub source_path: PathBuf,
    /// The still's kind as it was opened (an Insta360 or a QooCam DNG):
    /// the camera whose preset an Override's missing coefficients come from.
    pub source_kind: SourceKind,
    pub output_path: PathBuf,
    pub format: StillFormat,
    /// Output size per eye (half-equirect, square). The SBS file is
    /// `2·eye_w × eye_h`.
    pub eye_w: u32,
    pub eye_h: u32,
    /// Pano / stereo view adjust (same semantics as the video export).
    pub view_adjust: ViewAdjust,
    /// Swap the two halves (user toggle). The halves are already in L|R
    /// order, so this is a plain swap — unlike the dual-stream video path.
    pub swap_eyes: bool,
    /// Developed-output parameters (ignored for the linear DNG).
    pub develop: DevelopParams,
    /// The app's colour stack (CDL / LUT / temperature-tint-saturation /
    /// sharpen …). Baked into PNG / JPEG after projection, exactly as the
    /// video export does; for the linear DNG it is NOT baked (see the
    /// metadata path).
    pub color_stack: ColorStackPlan,
    /// Output projection — half-equirect VR180, the normalized
    /// `FISHEYE_OUT_FULL_FOV_DEG` fisheye, or a reframed viewport.
    /// `eye_w × eye_h` is the per-eye frame of that projection (square for
    /// the fisheye, the viewport for a reframe).
    pub projection: FisheyeExportProjection,
    /// The camera preset by name (empty or "Auto": the still's own camera)
    /// and each OUTPUT eye's manual lens Override (`[left, right]`), as a
    /// video export carries them. With the still's lens records they are
    /// what the lens resolver is asked ([`Self::lens_request`]): the
    /// resolver the preview asks, so the export's lens is the preview's.
    pub lens_preset: String,
    pub lens_override: [EyeLensOverride; 2],
}

impl StillExportConfig {
    /// What decides the two output eyes' lens models besides the still's
    /// own lens records ([`still_lens_carrier`]). A still's fisheye output
    /// is the disc (it has no lens frame), and its frame is no crop of the
    /// image circle, so there is no mask to pass.
    pub fn lens_request(&self) -> LensRequest<'_> {
        LensRequest {
            kind: self.source_kind,
            preset: &self.lens_preset,
            swap_eyes: self.swap_eyes,
            left: self.lens_override[0],
            right: self.lens_override[1],
            crop_mask: crate::gpu::CropMask::default(),
            sbs_dewarp_fisheye: false,
            output: match self.projection {
                FisheyeExportProjection::HalfEquirect => LensOutput::HalfEquirect,
                FisheyeExportProjection::Fisheye => LensOutput::Fisheye,
                FisheyeExportProjection::Reframe { hfov_deg, defish } => LensOutput::Reframe {
                    hfov_deg, defish,
                    aspect: self.eye_w as f32 / self.eye_h.max(1) as f32,
                },
            },
        }
    }
}

/// Progress callback: `(stage, fraction 0..1)`.
pub type StillProgress<'a> = &'a (dyn Fn(&str, f32) + Sync);

/// The still's two factory lens records as the lens resolver takes them
/// ([`crate::lens_model::resolve_lens_pair`]), for halves of `w × h`: the
/// size being projected (an export's whole halves, a preview's binned ones).
/// Lens B is the left half and lens A the right: the resolver's convention,
/// where the left eye reads lens B and the user's swap exchanges the two,
/// as it exchanges the halves. Lens records only, no orientations: nothing
/// can take it for a stream to stabilize.
///
/// An Insta360 still: the lens strings describe a 15488×7744 frame, and the
/// still is two 7760² halves with the 7744 window placed at offset 0
/// (trailer field 27: `src 7744² → dst 7760², offset 0`; the default here
/// when the trailer omits it). `stream_lens_calib` applies the same
/// `(src − dst)/2 + offset` rule that was verified against Insta360 Studio
/// for video, and its stream scale takes the model to `w × h` (1 for the
/// whole half, ½ for a 2×2-binned preview). A QooCam still: the DNG is the
/// lens record's canvas, one half per lens, and the Kannala-Brandt record
/// of each is scaled to `w × h`.
pub fn still_lens_carrier(still: &X6Still, w: u32, h: u32) -> Result<vr180_fisheye::DjiOsvImu> {
    let (left, right) = if let Some(k) = &still.kandao {
        // `lens_pair` is (lens 1, lens 0); left = lens 0, right = lens 1.
        let (a, b) = crate::kandao_imu::lens_pair(&k.lenses, w, h);
        (b, a)
    } else {
        if still.lenses.len() < 2 {
            return Err(Error::Ffmpeg("DNG: fewer than two lens calibrations".into()));
        }
        let crop = still.crop.unwrap_or(InsvWindowCrop {
            src_w: still.calib_frame.1, src_h: still.calib_frame.1,
            dst_w: still.width / 2, dst_h: still.height, offset_x: 0, offset_y: 0,
        });
        let geom = vr180_fisheye::InsvStreamGeometry::scaled_window(&crop, w, h);
        let lens = |i: usize| insv_imu::stream_lens_calib(&still.lenses[i], &geom, w, h);
        (lens(0), lens(1))
    };
    Ok(vr180_fisheye::DjiOsvImu { lens_a: right, lens_b: left, ..Default::default() })
}

/// Per-eye output rotations for a still: no stabilization (identity),
/// only the pano / stereo view adjust, exactly as the preview's
/// `render_still_from_pair` composes them.
pub fn still_eye_rotations(view_adjust: &ViewAdjust) -> (EquirectRotation, EquirectRotation) {
    if view_adjust.is_identity() {
        return (EquirectRotation::IDENTITY, EquirectRotation::IDENTITY);
    }
    let (vl, vr) = view_adjust.per_eye_matrices();
    (
        EquirectRotation(mat3_mul_row_major(&EquirectRotation::IDENTITY.0, &vl)),
        EquirectRotation(mat3_mul_row_major(&EquirectRotation::IDENTITY.0, &vr)),
    )
}

/// One projected eye as an `Rgba16Unorm` texture, `eye_w × eye_h`: the
/// equirect kernel for VR180 and the reframed viewport (the calib carries
/// the viewport), the fisheye kernel for the normalized fisheye output.
#[allow(clippy::too_many_arguments)]
fn project_eye(
    device: &Device,
    rgba64: &[u16],
    src_w: u32, src_h: u32,
    eye_w: u32, eye_h: u32,
    rot: EquirectRotation,
    calib: FisheyeCalib,
    projection: FisheyeExportProjection,
) -> Result<wgpu::Texture> {
    device.project_eye(&crate::gpu::EyeProjection::new(
        crate::gpu::EyePicture::Bytes16 { bytes: bytemuck::cast_slice(rgba64), bit_depth: 16, w: src_w, h: src_h },
        eye_w, eye_h, rot, calib,
    ).wide().fisheye_out(projection == FisheyeExportProjection::Fisheye))
}

/// Compose two RGBA64LE eyes side by side into interleaved RGB16 (no alpha).
fn compose_rgb16(left: &[u8], right: &[u8], eye_w: u32, eye_h: u32) -> Vec<u16> {
    let (w, h) = (eye_w as usize, eye_h as usize);
    let mut out = vec![0u16; w * 2 * h * 3];
    let l: &[u16] = bytemuck::cast_slice(left);
    let r: &[u16] = bytemuck::cast_slice(right);
    for y in 0..h {
        let row = &mut out[y * w * 2 * 3..(y + 1) * w * 2 * 3];
        for (dst, src) in [(0usize, l), (w, r)] {
            let srow = &src[y * w * 4..(y + 1) * w * 4];
            for x in 0..w {
                let o = (dst + x) * 3;
                row[o] = srow[x * 4];
                row[o + 1] = srow[x * 4 + 1];
                row[o + 2] = srow[x * 4 + 2];
            }
        }
    }
    out
}

// ── The grade as DNG metadata ─────────────────────────────────────────────
//
// The app's colour stack acts on display-encoded (sRGB OETF, ACES-tone-
// mapped) values. A linear DNG cannot carry those stages as pixels without
// baking, but three of them map onto profile metadata that raw developers
// honour (Adobe Camera Raw / Lightroom, Apple ImageIO; validated 2026-10-09
// with exiftool, sips and Adobe DNG Converter):
//
// - white balance (temperature / tint)  → `AsShotNeutral` (universal)
// - the CDL tone (lift / gamma / gain / shadow / highlight) → `ProfileToneCurve`
//   = the app's ACES tone composed with the CDL, as a linear→linear curve
//   (Adobe + Apple; it REPLACES the developer's default curve, so it is
//   written only when the CDL is not identity)
// - saturation → `ProfileLookTable` (Adobe / DNG-SDK developers; Apple ignores)
// - the raw exposure offset → `BaselineExposure`
//
// Per-eye "Matching Eyes" trims cannot be metadata in one DNG (one profile
// for both eyes), so they are baked into the camera-linear data as exact
// per-channel gains. Not carried: the 3D LUT, sharpen, mid-detail, eye
// scale, automatic eye matching (reported in the log).

/// The app's grade translated for the linear DNG.
#[derive(Debug, Clone)]
pub struct GradeMeta {
    pub as_shot_neutral: [f32; 3],
    pub exposure_delta_ev: f32,
    pub tone_curve: Option<Vec<[f32; 2]>>,
    pub look_table: Option<LookTable>,
    /// Anything that changed vs the camera's own profile.
    pub graded: bool,
    /// Stages that cannot travel as metadata (and were not applied).
    pub dropped: Vec<&'static str>,
}

/// CPU twin of `cdl_16.wgsl` (one channel; the stack applies it per
/// channel with scalar knobs).
pub fn cdl_apply(x: f32, cdl: &crate::gpu::CdlParams) -> f32 {
    let hermite = |t: f32| { let t = t.clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) };
    let mut x = x + cdl.lift * (1.0 - x);
    x *= cdl.gain;
    x += cdl.shadow * hermite(1.0 - 2.0 * x) * 0.6;
    x += cdl.highlight * hermite(2.0 * x - 1.0) * 0.6;
    x = x.clamp(0.0, 1.0);
    x.powf(1.0 / cdl.gamma.max(1e-4))
}

fn srgb_eotf(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn inv3(m: &[[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let a = m;
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-12 { return None; }
    let d = 1.0 / det;
    Some([
        [(a[1][1] * a[2][2] - a[1][2] * a[2][1]) * d, (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * d, (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * d],
        [(a[1][2] * a[2][0] - a[1][0] * a[2][2]) * d, (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * d, (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * d],
        [(a[1][0] * a[2][1] - a[1][1] * a[2][0]) * d, (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * d, (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * d],
    ])
}

fn mul3v(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
     m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
     m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]]
}

/// The colour grade's temperature and tint (the two eyes' trims) as
/// linear-sRGB white multipliers: the shader scales the ENCODED channels by
/// `k = (1+0.3T, 1−0.3t, 1−0.3T)`, which is `k^2.2` on linear values to
/// first order.
fn wb_linear_gains(temperature: f32, tint: f32) -> [f32; 3] {
    let k = [1.0 + 0.30 * temperature, 1.0 - 0.30 * tint, 1.0 - 0.30 * temperature];
    [k[0].max(1e-3).powf(2.2), k[1].max(1e-3).powf(2.2), k[2].max(1e-3).powf(2.2)]
}

/// Translate the app's grade into DNG metadata (see the module notes above).
pub fn grade_metadata(plan: &ColorStackPlan, develop: &DevelopParams, color: &DngColorLike) -> GradeMeta {
    let n = color.as_shot_neutral;
    let mut out = GradeMeta {
        as_shot_neutral: n, exposure_delta_ev: develop.exposure_ev, tone_curve: None, look_table: None,
        graded: develop.exposure_ev != 0.0, dropped: Vec::new(),
    };
    // White balance → AsShotNeutral. `M` = camera_to_srgb_matrix maps the
    // UNBALANCED as-shot neutral n to white (M·n = 1). A developer renders a
    // camera pixel p as B·(p ⊘ n') with B = M·diag(n) (B·1 = 1). For the
    // scene neutral p = n to come out as the stack's white `m`:
    // n ⊘ n' = B⁻¹·m = (M⁻¹·m) ⊘ n  ⇒  n' = n ⊘ ((M⁻¹·m) ⊘ n).
    // The stack's white: what the white balance of its tone stage makes of
    // a grey, in light (`tone_linear::balance_matrix`).
    let balance = plan.tone.as_ref()
        .filter(|stage| stage.settings.temperature != 0.0 || stage.settings.tint != 0.0)
        .map(|stage| crate::tone_linear::balance_matrix(stage.light, stage.settings.temperature, stage.settings.tint));
    if let Some(balance) = balance {
        let m = balance.map(|row| row[0] + row[1] + row[2]);
        let cam_to_srgb = raw_develop::camera_to_srgb_matrix(color, WhiteBalance::AsShot);
        if let Some(inv) = inv3(&cam_to_srgb) {
            let u = mul3v(&inv, m);
            let v = [u[0] / n[0].max(1e-6), u[1] / n[1].max(1e-6), u[2] / n[2].max(1e-6)];
            let mut np = [n[0] / v[0].max(1e-6), n[1] / v[1].max(1e-6), n[2] / v[2].max(1e-6)];
            let g = np[1].max(1e-6);
            np = [np[0] / g, 1.0, np[2] / g];
            out.as_shot_neutral = np;
            out.graded = true;
        }
    }
    // Tone → ProfileToneCurve: the app's ACES tone composed with the CDL,
    // sampled as linear→linear. Only when the CDL is not identity, so an
    // ungraded DNG keeps the developer's own default tone.
    if !plan.cdl.is_identity() {
        const N: usize = 129;
        let mut pts: Vec<[f32; 2]> = (0..N).map(|i| {
            let x = i as f32 / (N - 1) as f32;
            let y = srgb_eotf(cdl_apply(raw_develop::srgb_oetf(raw_develop::tone_aces(x)), &plan.cdl));
            [x, y]
        }).collect();
        // Spec pins: first (0,0), last (1,1); keep it monotone.
        pts[0] = [0.0, 0.0];
        pts[N - 1] = [1.0, 1.0];
        for i in 1..N { if pts[i][1] < pts[i - 1][1] { pts[i][1] = pts[i - 1][1]; } }
        out.tone_curve = Some(pts);
        out.graded = true;
    }
    // Saturation → ProfileLookTable (sat scale, hue 0, val 1).
    let sat = plan.color_grade.saturation * develop.saturation;
    if (sat - 1.0).abs() > 1e-4 {
        let s = sat.max(0.0);
        out.look_table = Some(LookTable { dims: [1, 2, 1], data: vec![0.0, s, 1.0, 0.0, s, 1.0], encoding: 0 });
        out.graded = true;
    }
    if plan.lut.is_some() { out.dropped.push("3D LUT"); }
    if !plan.sharpen.is_identity() { out.dropped.push("sharpen"); }
    if !plan.mid_detail.is_identity() { out.dropped.push("mid-detail"); }
    if (plan.eye_scale - 1.0).abs() > 1e-6 { out.dropped.push("eye scale"); }
    if plan.auto_eye_match.is_some() { out.dropped.push("automatic eye matching"); }
    if plan.log_exposure.is_some() { out.dropped.push("log exposure"); }
    // Of the tone stage a DNG carries the white balance alone.
    if plan.tone.as_ref().is_some_and(|stage| {
        let rest = crate::tone_linear::ToneSettings { temperature: 0.0, tint: 0.0, ..stage.settings };
        !rest.is_identity() || stage.pre_stops != 0.0
    }) {
        out.dropped.push("tone controls");
    }
    out
}

/// Bake the per-eye "Matching Eyes" trims (CT / tint / exposure, applied
/// `+` to the left eye and `−` to the right) into camera-linear RGBA64, as
/// the camera-space matrix `M⁻¹·diag(m)·M` of the stack's linear gains.
pub fn bake_eye_trims(rgba: &mut [u16], plan: &ColorStackPlan, color: &DngColorLike, is_left: bool) -> bool {
    if plan.eye_match_ct == 0.0 && plan.eye_match_tint == 0.0 && plan.eye_match_exposure == 0.0 {
        return false;
    }
    let sgn = if is_left { 1.0 } else { -1.0 };
    let mut m = wb_linear_gains(sgn * plan.eye_match_ct, sgn * plan.eye_match_tint);
    let e = 2.0_f32.powf(sgn * plan.eye_match_exposure).powf(2.2);
    for c in m.iter_mut() { *c *= e; }
    let cam_to_srgb = raw_develop::camera_to_srgb_matrix(color, WhiteBalance::AsShot);
    let Some(inv) = inv3(&cam_to_srgb) else { return false; };
    // A = inv · diag(m) · M
    let mut a = [[0.0_f32; 3]; 3];
    for i in 0..3 { for j in 0..3 {
        a[i][j] = (0..3).map(|k| inv[i][k] * m[k] * cam_to_srgb[k][j]).sum();
    } }
    for px in rgba.chunks_exact_mut(4) {
        let v = [px[0] as f32, px[1] as f32, px[2] as f32];
        let o = mul3v(&a, v);
        px[0] = o[0].round().clamp(0.0, 65535.0) as u16;
        px[1] = o[1].round().clamp(0.0, 65535.0) as u16;
        px[2] = o[2].round().clamp(0.0, 65535.0) as u16;
    }
    true
}

fn linear_dng_meta(still: &X6Still, l_max: f32, grade: Option<&GradeMeta>) -> LinearDngMeta {
    let c = &still.color;
    let e = &still.exif;
    LinearDngMeta {
        make: if e.make.is_empty() { "Arashi Vision".into() } else { e.make.clone() },
        model: if e.model.is_empty() { "Insta360 X6".into() } else { e.model.clone() },
        unique_camera_model: if e.unique_camera_model.is_empty() { "Insta360 X6".into() } else { e.unique_camera_model.clone() },
        software: format!("VR180 Silver Bullet {}", env!("CARGO_PKG_VERSION")),
        color_matrix1: c.color_matrix1,
        calibration_illuminant1: c.calibration_illuminant1,
        as_shot_neutral: grade.map(|g| g.as_shot_neutral).unwrap_or(c.as_shot_neutral),
        // The gain map is baked into the data at 1/l_max scale: tell the
        // developer the scene is l_max brighter than the codes say — plus
        // the app's raw exposure offset, as metadata.
        baseline_exposure: c.baseline_exposure + l_max.max(1.0).log2() + grade.map(|g| g.exposure_delta_ev).unwrap_or(0.0),
        baseline_noise: c.baseline_noise,
        baseline_sharpness: c.baseline_sharpness,
        profile_hue_sat_map_dims: c.profile_hue_sat_map_dims,
        profile_hue_sat_map_data1: c.profile_hue_sat_map_data1.clone(),
        profile_hue_sat_map_encoding: c.profile_hue_sat_map_encoding,
        profile_name: Some(if grade.map_or(false, |g| g.graded) { "VR180 Silver Bullet - graded".into() } else { "VR180 Silver Bullet linear".into() }),
        profile_embed_policy: Some(0),
        profile_tone_curve: grade.and_then(|g| g.tone_curve.clone()),
        profile_look_table: grade.and_then(|g| g.look_table.clone()),
        exposure_s: e.exposure_s,
        f_number: e.f_number,
        iso: e.iso,
        focal_mm: e.focal_mm,
        focal_35mm: e.focal_35mm,
        datetime_original: e.datetime_original.clone(),
        user_comment: e.user_comment.clone(),
        exposure_program: e.exposure_program,
        metering_mode: e.metering_mode,
        white_balance: e.white_balance,
        exposure_compensation: e.exposure_compensation,
        shutter_speed_value: e.shutter_speed_value,
        image_description: Some("VR180 side-by-side (left | right), half-equirect per eye".into()),
        xmp: None,
    }
}

/// Export one still. Blocking; call from a worker thread.
pub fn export_still(device: Arc<Device>, cfg: &StillExportConfig, progress: StillProgress) -> Result<()> {
    progress("Reading DNG", 0.0);
    let still = x6dng::read(&cfg.source_path).map_err(|e| Error::Ffmpeg(format!("DNG read: {e}")))?;
    let kandao_lenses = still.kandao.as_ref().map_or(0, |k| k.lenses.len());
    if still.lenses.len() < 2 && kandao_lenses < 2 {
        return Err(Error::Ffmpeg("DNG: no factory lens calibration found".into()));
    }
    let half_w = still.width / 2;
    let half_h = still.height;
    let params = RawParams::from(&still);
    let gain_maps: Vec<GainMapLike> = raw_develop::gain_maps_from(&still.gain_maps);
    let color_like = DngColorLike::from(&still.color);
    let (rot_l, rot_r) = still_eye_rotations(&cfg.view_adjust);
    let linear = cfg.format.is_linear_dng();
    let grade = if linear {
        let g = grade_metadata(&cfg.color_stack, &cfg.develop, &color_like);
        if g.graded || !g.dropped.is_empty() {
            tracing::info!(
                "still export (DNG): grade as metadata — neutral {:?}, exposure {:+.2} EV, tone curve {}, saturation table {}; not carried: {}",
                g.as_shot_neutral, g.exposure_delta_ev, g.tone_curve.is_some(), g.look_table.is_some(),
                if g.dropped.is_empty() { "nothing".to_string() } else { g.dropped.join(", ") },
            );
        }
        Some(g)
    } else { None };

    // Each output eye's lens: the still's own records, the preset or the
    // user's Override, shaped for the output, from the resolver every
    // preview and export asks.
    let carrier = still_lens_carrier(&still, half_w, half_h)?;
    let (calib_l, calib_r) = crate::lens_model::resolve_lens_pair(&cfg.lens_request(), half_w, half_h, Some(&carrier));
    // Eye order: left half → left eye unless swapped.
    let order = if cfg.swap_eyes { [Half::Right, Half::Left] } else { [Half::Left, Half::Right] };
    let mut eye_tex: Vec<wgpu::Texture> = Vec::with_capacity(2);
    let mut l_max = 1.0_f32;
    for (i, half) in order.iter().enumerate() {
        let label = if i == 0 { "left" } else { "right" };
        progress(&format!("Developing {label} eye"), 0.1 + 0.3 * i as f32);
        let eye: LinearEye = raw_develop::develop_linear(&still.bayer, &params, &gain_maps, *half, false);
        l_max = l_max.max(eye.l_max);
        let rgba: Vec<u16> = if linear {
            let mut v = eye.rgba.clone();
            // Per-eye trims cannot be metadata in one DNG: bake them exactly.
            if bake_eye_trims(&mut v, &cfg.color_stack, &color_like, i == 0) {
                tracing::info!("still export (DNG): per-eye trims baked into the {label} eye");
            }
            v
        } else {
            raw_develop::develop_display(&eye, &color_like, &cfg.develop)
        };
        drop(eye);
        progress(&format!("Projecting {label} eye"), 0.25 + 0.3 * i as f32);
        let (calib, rot) = if i == 0 { (calib_l, rot_l) } else { (calib_r, rot_r) };
        eye_tex.push(project_eye(&device, &rgba, half_w, half_h, cfg.eye_w, cfg.eye_h, rot, calib, cfg.projection)?);
    }
    // The colour stack: baked into the developed outputs (same 16-bit GPU
    // stages as the video export, per eye, after projection). The linear
    // DNG keeps camera-native data — its grade travels as metadata.
    if !linear && cfg.color_stack.any_active() {
        progress("Colour stack", 0.8);
        let (l, r) = device.apply_color_stack_pair_16(&eye_tex[0], &eye_tex[1], cfg.eye_w, cfg.eye_h, &cfg.color_stack, None)?;
        if let Some(t) = l { eye_tex[0] = t; }
        if let Some(t) = r { eye_tex[1] = t; }
    }
    progress("Reading back", 0.85);
    let left = device.read_texture_rgba64(&eye_tex[0], cfg.eye_w, cfg.eye_h)?;
    let right = device.read_texture_rgba64(&eye_tex[1], cfg.eye_w, cfg.eye_h)?;
    drop(eye_tex);
    progress("Writing", 0.9);
    let rgb16 = compose_rgb16(&left, &right, cfg.eye_w, cfg.eye_h);
    drop(left); drop(right);
    let (w, h) = (cfg.eye_w * 2, cfg.eye_h);
    write_output(&cfg.output_path, cfg.format, w, h, &rgb16, &still, l_max, grade.as_ref())?;
    progress("Done", 1.0);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_output(path: &Path, format: StillFormat, w: u32, h: u32, rgb16: &[u16], still: &X6Still, l_max: f32, grade: Option<&GradeMeta>) -> Result<()> {
    match format {
        StillFormat::Png16 => {
            // The image crate takes 16-bit samples in NATIVE byte order (it
            // swaps for the PNG stream itself); big-endian bytes here came out
            // byte-swapped on little-endian machines.
            let bytes: &[u8] = bytemuck::cast_slice(rgb16);
            image::save_buffer(path, bytes, w, h, image::ExtendedColorType::Rgb16)
                .map_err(|e| Error::Ffmpeg(format!("PNG write: {e}")))?;
        }
        StillFormat::Jpeg { quality } => {
            let rgb8: Vec<u8> = rgb16.iter().map(|v| (v >> 8) as u8).collect();
            let file = std::fs::File::create(path)?;
            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::BufWriter::new(file), quality.clamp(1, 100));
            use image::ImageEncoder;
            enc.write_image(&rgb8, w, h, image::ExtendedColorType::Rgb8)
                .map_err(|e| Error::Ffmpeg(format!("JPEG write: {e}")))?;
        }
        StillFormat::LinearDng { compression } => {
            let meta = linear_dng_meta(still, l_max, grade);
            let img = LinearDngImage { width: w, height: h, rgb16, white_level: 65535 };
            dng_write::write_linear_dng(path, &img, &meta, compression, None)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{CdlParams, ColorGradeParams};

    fn x6_color() -> DngColorLike {
        DngColorLike {
            color_matrix1: [0.71875, -0.1484375, -0.09375, -0.609375, 1.453125, 0.109375, -0.15625, 0.296875, 0.4765625],
            as_shot_neutral: [0.4599609375, 1.0, 0.537109375],
            baseline_exposure: 2.6,
        }
    }

    /// A still of two lens halves with made-up lens records and nothing else.
    fn made_up_still(kandao: bool) -> X6Still {
        use vr180_fisheye::insta360::InsvLensCalib;
        use vr180_fisheye::kandao::{KandaoLens, KandaoStillMeta};
        let lens = |cx: f32, cy: f32, fx: f32, second: bool| InsvLensCalib {
            xi: 2.455430, fx, fy: fx - 1.5, cx, cy, yaw_deg: 0.0, pitch_deg: 0.0, roll_deg: 89.5,
            extra: [0.0, 0.0, if second { -0.033 } else { 0.0 }],
            radial: [1.2, 0.4, -0.15, 0.03],
            tail: [0.001, 1e-4, -2e-4, 3e-5, -1e-5, 2e-4, -1e-4, 5e-5, -3e-5],
            sensor_w: 15488, sensor_h: 7744, tag: 193,
        };
        let qoocam = |index: u8, cx: f32, cy: f32, focal: f32| KandaoLens {
            index, canvas_w: 13888, canvas_h: 6944, focal, cx, cy, k: [-0.0113, 0.0019, -0.0036, 0.0002],
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], translation: [0.0; 3],
        };
        let (width, height) = if kandao { (13888, 6944) } else { (15520, 7760) };
        X6Still {
            width, height, bayer: Vec::new(), cfa: [1, 2, 0, 1],
            color: x6dng::DngColor {
                color_matrix1: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], calibration_illuminant1: 21,
                as_shot_neutral: [1.0; 3], baseline_exposure: 0.0, white_level: 16383, black_level: [0.0; 4],
                profile_hue_sat_map_dims: None, profile_hue_sat_map_data1: None, profile_hue_sat_map_encoding: None,
                baseline_noise: None, baseline_sharpness: None,
            },
            exif: Default::default(), gain_maps: Vec::new(),
            lenses: if kandao { Vec::new() } else { vec![lens(3870.5, 3880.25, 7540.0, false), lens(7744.0 + 3890.25, 3861.75, 7552.0, true)] },
            calib_frame: if kandao { (0, 0) } else { (15488, 7744) },
            crop: None, rolling_shutter_ms: None, capture_time_us: None, orientation: None, imu: Vec::new(),
            serial: None, firmware: None, dimension: None, record_ids: Vec::new(),
            kandao: kandao.then(|| KandaoStillMeta {
                lenses: vec![qoocam(0, 3460.5, 3480.25, 2142.0), qoocam(1, 6944.0 + 3490.75, 3465.5, 2139.5)],
                ..Default::default()
            }),
        }
    }

    /// A still export of that still with nothing set.
    fn export_of(kandao: bool) -> StillExportConfig {
        let off = EyeLensOverride { on: false, fov_deg: 195.0, cx_norm: 0.5, cy_norm: 0.5, k: [0.0; 4], k5: 0.0, p: [0.0; 2] };
        StillExportConfig {
            source_path: PathBuf::new(),
            source_kind: if kandao { SourceKind::KandaoDng } else { SourceKind::Insta360Dng },
            output_path: PathBuf::new(), format: StillFormat::Png16, eye_w: 4096, eye_h: 4096,
            view_adjust: ViewAdjust::IDENTITY, swap_eyes: false, develop: DevelopParams::default(),
            color_stack: ColorStackPlan::default(), projection: FisheyeExportProjection::HalfEquirect,
            lens_preset: String::new(), lens_override: [off, off],
        }
    }

    /// The two output eyes' lens models of an export of the made-up still.
    fn lenses_of(cfg: &StillExportConfig) -> (FisheyeCalib, FisheyeCalib) {
        let still = made_up_still(cfg.source_kind == SourceKind::KandaoDng);
        let (w, h) = (still.width / 2, still.height);
        crate::lens_model::resolve_lens_pair(&cfg.lens_request(), w, h, Some(&still_lens_carrier(&still, w, h).unwrap()))
    }

    /// The numbers the export's own lens code gave for these stills before it
    /// asked the resolver: each half's factory model in its 7760² (6944²)
    /// frame, the Override's lens, and what each output puts on them.
    #[test]
    fn a_stills_lens_is_the_resolvers_and_the_same_as_before() {
        let lens = |c: &FisheyeCalib| (c.fx, c.fy, c.cx, c.cy, c.xi, c.k, c.k5, [c.p1, c.p2]);
        let frame = |c: &FisheyeCalib| (c.src_w, c.src_h, c.r_max, c.theta_max, c.theta_trans);
        let view = |c: &FisheyeCalib| (c.output_hfov_rad, c.proj_mode, c.defish_k, c.edge_x, c.edge_y);
        // An Insta360 still: each half's factory model, the window's 8 px in the principal point.
        let cfg = export_of(false);
        let (l, r) = lenses_of(&cfg);
        assert_eq!(lens(&l), (7540.0, 7538.5, 3878.5, 3888.25, 2.45543, [1.2, 0.4, -0.15, 0.03], 0.001, [0.0, 0.0]));
        assert_eq!(lens(&r), (7552.0, 7550.5, 3898.25, 3869.75, 2.45543, [1.2, 0.4, -0.15, 0.03], 0.001, [0.0, 0.0]));
        assert_eq!((l.tangential, l.prism), ([0.0001, -0.0002, 3e-5, -1e-5], [0.0002, 5e-5, -0.0001, -3e-5]));
        assert_eq!(frame(&l), (7760.0, 7760.0, 3888.25, 1.6614316, 1.7614316));
        assert_eq!(frame(&r), (7760.0, 7760.0, 3898.25, 1.6635768, 1.7635769));
        assert_eq!((view(&l), view(&r)), ((1.5707964, 0.0, 1.0, 0.0, 0.0), (1.5707964, 0.0, 1.0, 0.0, 0.0)));
        // No frame of a still is a crop of the image circle: nothing is masked.
        assert_eq!((l.frame_mask, r.frame_mask), (0.0, 0.0));
        // The swap exchanges the halves, and each lens goes with its half.
        let (sl, sr) = lenses_of(&StillExportConfig { swap_eyes: true, ..cfg.clone() });
        assert_eq!((lens(&sl), lens(&sr)), (lens(&r), lens(&l)));
        // The outputs: the disc's half field of view, a reframed viewport's shape from the frame asked for.
        let (dl, dr) = lenses_of(&StillExportConfig { projection: FisheyeExportProjection::Fisheye, ..cfg.clone() });
        assert_eq!((view(&dl), view(&dr)), ((1.701696, 0.0, 1.0, 0.0, 0.0), (1.701696, 0.0, 1.0, 0.0, 0.0)));
        assert_eq!((lens(&dl), lens(&dr)), (lens(&l), lens(&r)));
        let reframed = StillExportConfig { projection: FisheyeExportProjection::Reframe { hfov_deg: 100.0, defish: 0.25 }, eye_w: 1920, eye_h: 1080, ..cfg.clone() };
        let (fl, fr) = lenses_of(&reframed);
        assert_eq!((view(&fl), view(&fr)), ((1.5707964, 1.0, 1.3333334, 1.0231026, 0.57549524), (1.5707964, 1.0, 1.3333334, 1.0231026, 0.57549524)));
        assert_eq!((lens(&fl), lens(&fr)), (lens(&l), lens(&r)));
        // An Override is that OUTPUT eye's lens, whichever half it shows; the other eye keeps its factory model.
        let manual = EyeLensOverride { on: true, fov_deg: 187.25, cx_norm: 0.4873, cy_norm: 0.5122, k: [0.0312, -0.0127, 0.0041, -0.0009], k5: 0.00021, p: [0.0006, -0.0004] };
        let overridden = (2374.4473, 2374.4473, 3781.448, 3974.6719, 0.0, [0.0312, -0.0127, 0.0041, -0.0009], 0.00021, [0.0006, -0.0004]);
        for swap in [false, true] {
            let (ol, or) = lenses_of(&StillExportConfig { lens_override: [manual, cfg.lens_override[1]], swap_eyes: swap, ..cfg.clone() });
            assert_eq!(lens(&ol), overridden, "swap {swap}");
            assert_eq!(frame(&ol), (7760.0, 7760.0, 3978.552, 1.6755698, 1.7755698));
            assert_eq!(lens(&or), if swap { lens(&l) } else { lens(&r) }, "swap {swap}");
        }
        // Coefficients left at zero are the camera preset's: the still's own camera, or the one named.
        let preset_k = |name: &str| vr180_fisheye::presets::find(name).unwrap().calib.k.map(|k| k as f32);
        let blank = EyeLensOverride { k: [0.0; 4], ..manual };
        let (zl, _) = lenses_of(&StillExportConfig { lens_override: [blank, cfg.lens_override[1]], ..cfg.clone() });
        assert_eq!(zl.k, preset_k("Insta360 X6"));
        let (nl, _) = lenses_of(&StillExportConfig { lens_override: [blank, cfg.lens_override[1]], lens_preset: "DJI Osmo 360".into(), ..cfg.clone() });
        assert_eq!(nl.k, preset_k("DJI Osmo 360"));
        assert_ne!(preset_k("Insta360 X6"), preset_k("DJI Osmo 360"));

        // A QooCam still: each half's Kannala-Brandt record.
        let cfg = export_of(true);
        let (l, r) = lenses_of(&cfg);
        assert_eq!(lens(&l), (2142.0, 2142.0, 3460.5, 3480.25, 0.0, [-0.0113, 0.0019, -0.0036, 0.0002], 0.0, [0.0, 0.0]));
        assert_eq!(lens(&r), (2139.5, 2139.5, 3490.75, 3465.5, 0.0, [-0.0113, 0.0019, -0.0036, 0.0002], 0.0, [0.0, 0.0]));
        assert_eq!(frame(&l), (6944.0, 6944.0, 3483.5, 1.6262839, 1.7262839));
        assert_eq!(frame(&r), (6944.0, 6944.0, 3490.75, 1.6315728, 1.7315729));
        let (ol, or) = lenses_of(&StillExportConfig { lens_override: [manual, cfg.lens_override[1]], ..cfg.clone() });
        assert_eq!(lens(&ol), (2124.763, 2124.763, 3383.8113, 3556.7168, 0.0, [0.0312, -0.0127, 0.0041, -0.0009], 0.00021, [0.0006, -0.0004]));
        assert_eq!(lens(&or), lens(&r));
        let (zl, _) = lenses_of(&StillExportConfig { lens_override: [blank, cfg.lens_override[1]], ..cfg.clone() });
        assert_eq!(zl.k, preset_k(crate::kandao_imu::KANDAO_PRESET_NAME));
    }

    /// The carrier at another size is the same lens scaled: what a preview
    /// of binned halves is drawn through.
    #[test]
    fn a_stills_lens_records_scale_with_the_frame_they_are_asked_for() {
        let still = made_up_still(false);
        let whole = still_lens_carrier(&still, 7760, 7760).unwrap();
        let binned = still_lens_carrier(&still, 3880, 3880).unwrap();
        // Lens B is the left half, lens A the right.
        assert_eq!((whole.lens_b.cx, whole.lens_b.cy, whole.lens_a.cx, whole.lens_a.cy), (Some(3878.5), Some(3888.25), Some(3898.25), Some(3869.75)));
        assert_eq!((binned.lens_b.cx, binned.lens_b.cy, binned.lens_a.cx, binned.lens_a.cy), (Some(1939.25), Some(1944.125), Some(1949.125), Some(1934.875)));
        let (w, b) = (whole.lens_b.omni.unwrap(), binned.lens_b.omni.unwrap());
        assert_eq!((w.fx, w.fy, b.fx, b.fy, b.xi, b.radial), (7540.0, 7538.5, 3770.0, 3769.25, w.xi, w.radial));
        assert_eq!((whole.lens_b.width, binned.lens_b.width, binned.lens_a.height), (Some(7760.0), Some(3880.0), Some(3880.0)));
        assert!(!whole.lens_a.frame_crop && !whole.lens_b.frame_crop && whole.frame_quats.is_empty());
        // The trailer's own window, when the file has one, in place of the default.
        let mut shifted = made_up_still(false);
        shifted.crop = Some(InsvWindowCrop { src_w: 7744, src_h: 7744, dst_w: 7760, dst_h: 7760, offset_x: 6, offset_y: -4 });
        let moved = still_lens_carrier(&shifted, 7760, 7760).unwrap();
        assert_eq!((moved.lens_b.cx, moved.lens_b.cy), (Some(3872.5), Some(3892.25)));
        // One lens record is not a pair.
        let mut one = made_up_still(false);
        one.lenses.truncate(1);
        assert!(still_lens_carrier(&one, 7760, 7760).is_err());
        // A QooCam still: lens 0 is the left half.
        let qoocam = made_up_still(true);
        let (whole, binned) = (still_lens_carrier(&qoocam, 6944, 6944).unwrap(), still_lens_carrier(&qoocam, 3472, 3472).unwrap());
        assert_eq!((whole.lens_b.fx, whole.lens_b.cx, whole.lens_a.fx, whole.lens_a.cx), (Some(2142.0), Some(3460.5), Some(2139.5), Some(3490.75)));
        assert_eq!((binned.lens_b.fx, binned.lens_b.cx, binned.lens_b.cy), (Some(1071.0), Some(1730.25), Some(1740.125)));
        assert!(whole.lens_b.omni.is_none());
    }

    #[test]
    fn ungraded_stack_leaves_the_camera_profile_alone() {
        let g = grade_metadata(&ColorStackPlan::default(), &DevelopParams::default(), &x6_color());
        assert!(!g.graded);
        assert_eq!(g.as_shot_neutral, x6_color().as_shot_neutral);
        assert!(g.tone_curve.is_none() && g.look_table.is_none() && g.dropped.is_empty());
    }

    #[test]
    fn warmer_temperature_lowers_the_red_neutral() {
        // +temperature = warmer render: the developer divides by the neutral,
        // so the red neutral must drop relative to green (and blue rise).
        use crate::tone_linear::{LinearTone, ToneLight, ToneSettings};
        let balanced = |temperature: f32, tint: f32| {
            let mut plan = ColorStackPlan::default();
            plan.tone = Some(LinearTone {
                settings: ToneSettings { temperature, tint, ..Default::default() },
                light: ToneLight::Shown, pre_stops: 0.0, measure: crate::raw_tone::Measure::Wait,
            });
            grade_metadata(&plan, &DevelopParams::default(), &x6_color())
        };
        let g = balanced(45.0, 0.0);
        let n = x6_color().as_shot_neutral;
        assert!(g.graded);
        assert_eq!(g.as_shot_neutral[1], 1.0);
        assert!(g.as_shot_neutral[0] / g.as_shot_neutral[1] < n[0] / n[1], "{:?}", g.as_shot_neutral);
        assert!(g.as_shot_neutral[2] / g.as_shot_neutral[1] > n[2] / n[1], "{:?}", g.as_shot_neutral);
        // Toward magenta: the developer has less green to divide by, so the
        // red and the blue neutral both fall against green.
        let m = balanced(0.0, 40.0);
        assert!(m.as_shot_neutral[0] < n[0] / n[1] && m.as_shot_neutral[2] < n[2] / n[1], "{:?}", m.as_shot_neutral);
        // Neither moved: the camera's neutral, and no grade (a stage that
        // only tones carries nothing into a DNG).
        let none = balanced(0.0, 0.0);
        assert!(!none.graded);
        assert_eq!(none.as_shot_neutral, n);
        // The colour grade's own temperature is the two eyes' trim, baked
        // into the pixels: not the frame's white.
        let mut trim = ColorStackPlan::default();
        trim.color_grade = ColorGradeParams { temperature: 0.5, tint: 0.0, saturation: 1.0 };
        assert_eq!(grade_metadata(&trim, &DevelopParams::default(), &x6_color()).as_shot_neutral, n);
    }

    #[test]
    fn cdl_becomes_a_pinned_monotone_tone_curve() {
        let mut plan = ColorStackPlan::default();
        plan.cdl = CdlParams { lift: 0.05, gamma: 1.2, gain: 1.1, shadow: 0.1, highlight: -0.1 };
        let g = grade_metadata(&plan, &DevelopParams::default(), &x6_color());
        let tc = g.tone_curve.expect("tone curve");
        assert_eq!(tc[0], [0.0, 0.0]);
        assert_eq!(*tc.last().unwrap(), [1.0, 1.0]);
        assert!(tc.windows(2).all(|w| w[1][0] > w[0][0] && w[1][1] >= w[0][1]));
        // Mid-grey: brighter than linear (ACES + gain + gamma 1.2 lift it).
        let mid = tc[64];
        assert!((mid[0] - 0.5).abs() < 1e-6 && mid[1] > 0.5, "{mid:?}");
    }

    #[test]
    fn saturation_becomes_a_look_table_and_lut_is_reported_dropped() {
        let mut plan = ColorStackPlan::default();
        plan.color_grade = ColorGradeParams { temperature: 0.0, tint: 0.0, saturation: 1.4 };
        plan.lut = Some((vr180_core::color::Cube3DLut {
            size: 2, data: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            title: None, domain_min: [0.0; 3], domain_max: [1.0; 3],
        }, 1.0));
        let g = grade_metadata(&plan, &DevelopParams::default(), &x6_color());
        let lt = g.look_table.expect("look table");
        assert_eq!(lt.dims, [1, 2, 1]);
        assert_eq!(lt.data, vec![0.0, 1.4, 1.0, 0.0, 1.4, 1.0]);
        assert!(g.dropped.contains(&"3D LUT"));
    }

    #[test]
    fn eye_trims_bake_oppositely_and_zero_is_a_no_op() {
        let color = x6_color();
        let mut plan = ColorStackPlan::default();
        let px: Vec<u16> = vec![20000, 30000, 25000, 0, 1000, 2000, 1500, 65535];
        let mut a = px.clone();
        assert!(!bake_eye_trims(&mut a, &plan, &color, true));
        assert_eq!(a, px);
        plan.eye_match_exposure = 0.2;
        let mut l = px.clone(); let mut r = px.clone();
        assert!(bake_eye_trims(&mut l, &plan, &color, true));
        assert!(bake_eye_trims(&mut r, &plan, &color, false));
        assert!(l[1] > px[1] && r[1] < px[1], "left {} right {} src {}", l[1], r[1], px[1]);
        assert_eq!(l[3], 0); assert_eq!(l[7], 65535); // alpha untouched
    }
}
