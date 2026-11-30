//! Fisheye source → SBS half-equirect file export.
//!
//! Mirrors the preview path in `vr180-gui::decoder::run_fisheye` but
//! writes to disk via [`crate::encode::H265Encoder`] instead of
//! shipping textures to egui. Same source dispatch (SBS / dual-stream
//! OSV / BRAW), same KB projection, same per-eye calibration, same
//! stabilization options.
//!
//! Audio mux, LUT/color stack, ProRes / MV-HEVC are intentionally not
//! in this MVP — they're queued for follow-up phases. The output is
//! a single H.265 `.mp4` / `.mov` file with no audio.

use crate::encode::{EncoderBackend, ExportEncoder, H265Encoder};
use crate::fisheye_decode::{
    BrawFisheyeIter, DualStreamFisheyeIter, FisheyePair, FisheyePairIter,
    SbsFisheyeIter, SegmentedFisheyeIter,
};
use crate::gpu::{ColorStackPlan, Device, EquirectRotation, FisheyeCalib, EyeMatchFrame};
use crate::render::EyeJob;
use crate::source_kind::SourceKind;
use crate::{Error, Result};

/// Export target projection — half-equirect (VR180) or raw fisheye SBS
/// pass-through. The fisheye option skips the equirect projection and
/// just composes the source left/right fisheye eyes into one SBS frame,
/// useful for VFX / re-grade pipelines that want unwarped source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FisheyeExportProjection {
    /// Standard VR180 — un-warp each fisheye eye through the KB calib
    /// to a half-equirect, then compose SBS.
    HalfEquirect,
    /// Normalized circular fisheye — reproject each eye into a canonical
    /// EQUIDISTANT fisheye of `FISHEYE_OUT_FULL_FOV_DEG` full FOV, with
    /// stabilization + per-eye view adjust applied and the source lens's
    /// own distortion removed. Output is a square per-eye disk → SBS is
    /// (2·side × side).
    Fisheye,
    /// Reframed view — a pinhole-style viewport of each eye (`hfov_deg`
    /// horizontal FOV, aspect = `eye_w / eye_h`, aimed by the view adjust's
    /// global angles) blended towards a fisheye look by `defish`
    /// (0 = rectilinear … 1 = fisheye). The SBS is the exact viewport,
    /// `2·eye_w × eye_h`. Not VR180: never tagged with projection metadata.
    Reframe { hfov_deg: f32, defish: f32 },
}

impl FisheyeExportProjection {
    /// `(hfov_deg, defish)` of a reframed view; `None` otherwise.
    pub fn reframe(&self) -> Option<(f32, f32)> {
        match *self {
            Self::Reframe { hfov_deg, defish } => Some((hfov_deg, defish)),
            _ => None,
        }
    }

    pub fn is_reframe(&self) -> bool {
        matches!(self, Self::Reframe { .. })
    }
}

impl Default for FisheyeExportProjection {
    fn default() -> Self { Self::HalfEquirect }
}

/// Full FOV (degrees) of the normalized equidistant fisheye output. The
/// inscribed circle of the square output frame maps to this angle, so the
/// disk edge sits at `FISHEYE_OUT_FULL_FOV_DEG / 2` from the optical axis.
pub const FISHEYE_OUT_FULL_FOV_DEG: f32 = 195.0;

/// What the [`FisheyeExportProjection::Fisheye`] projection writes: its
/// equidistant disc, or a LENS FRAME — each eye as the image of a lens with
/// the source lens's own radial law, the frame the recording's (all of the
/// lens's field, at the recorded density), and that lens stated in the file
/// (Apple Projected Media Profile, parametric immersive). Every source with
/// a lens has one: the fisheye sources of [`export_fisheye`] (not a generic
/// side-by-side file that is already a half-equirect) and the cube map of
/// [`export_eac`]. See [`crate::lens_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum LensFrameOut {
    /// The equidistant disc.
    #[default]
    Off,
    /// A lens frame: the export derives the lens from the source's lens
    /// record before the first frame. What a caller asks for.
    FromSource,
    /// The lens, derived. Set by the export itself.
    Resolved(crate::lens_frame::LensFrame),
}

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[allow(unused_imports)]
use crate::fisheye_decode::FisheyePair as _; // satisfy `use` linter when paths fall through

/// Export audio-track selection for `.360` (which carries both a
/// stereo AAC and a 4-channel ambisonic track). Mirrors the GUI's
/// `AudioFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioTrack {
    /// Stereo AAC passthrough (default, universal).
    Stereo,
    /// 4-channel ambisonic passthrough + SA3D spatial-audio metadata.
    Ambisonic,
    /// Re-encode the ambisonic to Apple Positional Audio Codec (Vision
    /// Pro head-tracked spatial). macOS-only; needs the apac_encode helper.
    Apac,
}

/// Apple spatial video for a reframed export: the two eye views go into one
/// MV-HEVC stream with the spatial metadata (eye views, camera baseline,
/// horizontal field of view, disparity adjustment, rectilinear projection),
/// which a Vision Pro presents as a spatial video rather than a flat 3D one.
/// The field of view is the reframed viewport's own. macOS only (the
/// encoder is VideoToolbox's); the frame must be rectilinear — a reframed
/// view with `defish` at 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialVideo {
    /// Distance between the two lenses, millimetres.
    pub baseline_mm: f32,
    /// Horizontal disparity adjustment as a fraction of the frame width
    /// (0.02 = 2 %). Positive moves the whole scene away from the viewer,
    /// so that what the lenses saw at infinity sits behind the window.
    pub disparity: f32,
}

/// Complete export configuration. The fields mirror the GUI's
/// `Settings` plus the encoding knobs that have no equivalent in the
/// preview side.
#[derive(Debug, Clone)]
pub struct FisheyeExportConfig {
    pub source_path: PathBuf,
    /// Ordered GoPro segment chain (GS01…, GS02…). For a lone clip this
    /// is `[source_path]`. EAC export decodes + gyro-aggregates them as
    /// one continuous clip; other sources ignore it.
    pub segments: Vec<PathBuf>,
    pub output_path: PathBuf,
    pub source_kind: SourceKind,
    /// Optional pre-loaded IMU handed in by the caller (the GUI's preview cache),
    /// so a clip you already previewed isn't re-read from disk on export. `None`
    /// → resolve it here (calib-only when not stabilizing).
    pub preloaded_imu: Option<std::sync::Arc<vr180_fisheye::DjiOsvImu>>,
    /// Which audio track to write (`.360` stereo / ambisonic / APAC).
    pub audio_track: AudioTrack,
    /// One eye's output dimensions (the SBS file is `2*eye_w × eye_h`).
    pub eye_w: u32,
    pub eye_h: u32,
    pub fps: f32,
    /// Average bitrate in kbps. Passed straight to the H.265 encoder.
    pub bitrate_kbps: u32,
    pub encoder: EncoderBackend,
    /// 8 = HEVC Main / 8-bit YUV. 10 = HEVC Main10 / 10-bit YUV
    /// (P010LE on VT, YUV420P10LE on libx265). Defaults to 10 for
    /// fisheye export so gradient regions (sky, shadows) keep
    /// gradation.
    pub bit_depth: u8,
    /// ProRes profile (0..=5: Proxy / LT / Standard / HQ / 4444 / 4444 XQ).
    /// Ignored unless `encoder` is a ProRes backend.
    pub prores_profile: i32,
    /// Inject APMP (Apple Projected Media Profile) metadata for
    /// Vision Pro VR180 playback. Default true for fisheye SBS. A fisheye
    /// disc is no VR180 frame: with this on its file states the disc's own
    /// lens instead (`resolve_disc_lens`). A lens frame states its lens
    /// whatever this says.
    pub inject_apmp: bool,
    /// Inject Spatial Media V2 metadata (st3d + sv3d) for YouTube
    /// VR180 playback. Default true for fisheye SBS. Half-equirect exports
    /// only: the format has no fisheye form, so a disc gets nothing.
    pub inject_youtube_vr180: bool,
    /// Stabilization on/off. Calibration / preset come from below.
    pub stabilize: bool,
    /// OSV stabilization soft-cap on correction angle. `0.0` = no
    /// cap (legacy camera-lock, bit-identical to the pre-slider
    /// build). Mirrors `Settings.dji_max_corr_deg`.
    pub dji_max_corr_deg: f32,
    /// OSV stabilization smoothing window in ms. `0.0` = sharp
    /// per-frame camera-lock (legacy default). Mirrors
    /// `Settings.dji_smooth_ms`.
    pub dji_smooth_ms: f32,
    /// Soft-stab velocity→smoothing response curve (0.2–3.0, 1 = linear).
    /// Mirrors `Settings.dji_responsiveness`.
    pub dji_responsiveness: f32,
    /// Temporal noise-reduction strength (0.0 = off, 1.0 = max), applied to
    /// the source fisheye frames before projection via the in-process
    /// VideoToolbox temporal filter ([`crate::vt_denoise`]). macOS-only;
    /// ignored (treated as off) on other platforms. Non-zero forces the
    /// portable CPU decode path (the zero-copy GPU path keeps frames on the
    /// GPU, out of reach of the CPU-side filter). Mirrors
    /// `Settings.denoise_strength`.
    pub denoise_strength: f32,
    /// Per-eye view adjustment (global pano-map + stereo offset).
    /// `ViewAdjust::IDENTITY` (all zeros) = no-op, composed AFTER
    /// stabilization in the projection step.
    pub view_adjust: crate::panomap::ViewAdjust,

    /// Color stack — CDL + 3D LUT + temp/tint/saturation. Identity by
    /// default = no-op fast path. Applied AFTER projection, BEFORE
    /// SBS compose. On the 10-bit paths the stack runs in 16-bit so
    /// the encoder still sees full 10-bit precision.
    pub color_stack: ColorStackPlan,

    /// Output projection. `HalfEquirect` = standard VR180 (default).
    /// `Fisheye` = raw fisheye pass-through SBS, no equirect projection.
    pub projection: FisheyeExportProjection,
    /// `Fisheye` projection only (the GUI's Lens Space view): write a lens
    /// frame instead of the equidistant disc ([`LensFrameOut`]). The VR180
    /// metadata flags are then ignored: the file gets the lens's own.
    pub lens_frame: LensFrameOut,
    /// `Some` → write an Apple spatial video (MV-HEVC `.mov`) instead of a
    /// side-by-side frame. Needs a rectilinear reframed `projection` and
    /// macOS; `encoder` / `bit_depth` are then fixed by the export
    /// (VideoToolbox, 10-bit) whatever they say here.
    pub spatial: Option<SpatialVideo>,

    // ── Per-eye calibration overrides (mirror Settings) ───────────
    pub fisheye_preset: String,
    pub fisheye_override_left: bool,
    pub fisheye_override_right: bool,
    pub fisheye_fov_deg_left: f32,
    pub fisheye_fov_deg_right: f32,
    pub fisheye_k_left: [f32; 4],
    pub fisheye_k_right: [f32; 4],
    /// Per-eye manual k5 override (OSV 5th radial coeff); 0 = none.
    pub fisheye_k5_left: f32,
    pub fisheye_k5_right: f32,
    /// Per-eye manual Brown-Conrady tangential override `[p1, p2]` (OSV
    /// field 20); `[0,0]` = none. Mirrors Auto so override keeps the rim.
    pub fisheye_p_left: [f32; 2],
    pub fisheye_p_right: [f32; 2],
    /// Normalized [0,1] principal point per eye (used when override on).
    pub fisheye_cx_norm_left: f32,
    pub fisheye_cy_norm_left: f32,
    pub fisheye_cx_norm_right: f32,
    pub fisheye_cy_norm_right: f32,
    pub fisheye_swap_eyes: bool,
    /// Insta360 X6: the user's answer for a clip whose view the file does
    /// not state — a 3712² clip without its window record can be the wide
    /// 7.4K or the 7.4K Crop. `Auto` everywhere else.
    pub insv_view: vr180_fisheye::X6ViewChoice,
    /// Crop-mask controls for a source whose frame is a crop of the image
    /// circle (the X6 Crop modes): the black window's size, corner
    /// roundness and feather. Ignored by every other source.
    pub crop_mask: crate::gpu::CropMask,
    /// Blackmagic RAW: the SDK's colour processing overrides (colour science,
    /// gamma/gamut, white balance, exposure/ISO, tone curve); as shot by
    /// default. Mirrors `Settings.braw_color`; other sources ignore it.
    pub braw_color: vr180_braw::BrawColorParams,
    /// Generic side-by-side `.mp4` / `.mov` sources only. `true`: each half
    /// is a raw fisheye image — dewarp it with the lens fields above.
    /// `false` (default): the file is an already-dewarped VR180 half-equirect
    /// SBS and is sampled directly, no lens model (so a finished VR180
    /// export reframes to Flat 3D without a second dewarp distorting it).
    /// Ignored for `.360` / `.osv` / `.insv`, whose lens models come from
    /// the file.
    pub sbs_dewarp_fisheye: bool,

    // ── Trim ──────────────────────────────────────────────────────
    pub trim_in_s: Option<f64>,
    pub trim_out_s: Option<f64>,

    /// A raw take's frames as a raw converter enhanced them: the folder the
    /// take's camera-original DNGs were written into, whose files now hold
    /// the converter's enhanced picture (Camera Raw's Super Resolution).
    /// Frames found there replace the capture's, at their own size; `None`
    /// uses the capture. Other sources ignore it.
    pub raw_enhanced_dir: Option<PathBuf>,
    /// The per-eye size of the output when the export does read enhanced
    /// frames; `eye_w × eye_h` is its size when it reads the capture.
    /// Settled before the first frame ([`Self::settle_raw_enhanced`]). For
    /// a lens frame, a size beyond the take's own frame is the size the
    /// frame is written at ([`lens_frame_request`]).
    pub raw_enhanced_eye: Option<(u32, u32)>,
}

impl FisheyeExportConfig {
    /// A raw take's enhanced frames for the stretch this export covers
    /// ([`Self::raw_enhanced_dir`] and the trim).
    pub(crate) fn raw_enhanced(&self) -> Option<crate::x6_raw::EnhancedSource> {
        self.raw_enhanced_dir.as_ref().map(|dir| crate::x6_raw::EnhancedSource {
            dir: dir.clone(), t_in: self.trim_in_s, t_out: self.trim_out_s,
        })
    }

    /// Decide, before anything is sized, whether this export reads a raw
    /// take's enhanced frames for the stretch `t_in..t_out`: where the
    /// folder has some, the output takes [`Self::raw_enhanced_eye`]; where
    /// it has none (or the source is no raw take), the folder is dropped and
    /// the export is the plain one at `eye_w × eye_h`. Returns whether
    /// enhanced frames are in use.
    pub fn settle_raw_enhanced(&mut self, t_in: Option<f64>, t_out: Option<f64>) -> bool {
        let larger = self.raw_enhanced_eye.take();
        let Some(dir) = self.raw_enhanced_dir.clone().filter(|_| self.source_kind.is_raw_video()) else {
            self.raw_enhanced_dir = None;
            return false;
        };
        let source = crate::x6_raw::EnhancedSource { dir, t_in, t_out };
        if crate::x6_raw::enhanced_side(&self.source_path, &source).is_none() {
            if let Some((w, h)) = larger.filter(|l| *l != (self.eye_w, self.eye_h)) {
                tracing::info!("raw take: no enhanced frame for this stretch in {}: written at {} × {} per eye, not {w} × {h}",
                    source.dir.display(), self.eye_w, self.eye_h);
            }
            self.raw_enhanced_dir = None;
            return false;
        }
        if let Some((w, h)) = larger {
            self.eye_w = w;
            self.eye_h = h;
        }
        true
    }

    /// Whether an export of this configuration would read its take's
    /// enhanced frames: what [`Self::settle_raw_enhanced`] decides for the
    /// configuration's own trim, asked without changing anything. It lists
    /// the folder (thousands of files, often on a share): not for a thread
    /// that draws.
    pub fn reads_enhanced_frames(&self) -> bool {
        self.source_kind.is_raw_video()
            && self.raw_enhanced().is_some_and(|source| crate::x6_raw::enhanced_side(&self.source_path, &source).is_some())
    }

    /// This export reading the capture only, at the size picked without
    /// enhanced frames, whatever its take's folder holds.
    pub fn without_enhanced_frames(mut self) -> Self {
        self.raw_enhanced_dir = None;
        self.raw_enhanced_eye = None;
        self
    }
}

impl FisheyeExportConfig {
    /// What decides this export's two lens models (see [`crate::lens_model`]).
    /// A reframed view's shape is the eye frame's.
    /// How this export's frames are posed ([`crate::render::Motion`]). The
    /// correction cap is stored as 0 for "none".
    pub fn motion(&self) -> crate::render::Motion {
        crate::render::Motion {
            stabilize: self.stabilize,
            max_corr_deg: if self.dji_max_corr_deg > 0.0 { self.dji_max_corr_deg } else { f32::INFINITY },
            smooth_ms: self.dji_smooth_ms,
            responsiveness: self.dji_responsiveness,
            view_adjust: self.view_adjust,
            swap_eyes: self.fisheye_swap_eyes,
        }
    }

    pub fn lens_request(&self) -> crate::lens_model::LensRequest<'_> {
        use crate::lens_model::{EyeLensOverride, LensOutput, LensRequest};
        LensRequest {
            kind: self.source_kind,
            preset: &self.fisheye_preset,
            swap_eyes: self.fisheye_swap_eyes,
            left: EyeLensOverride {
                on: self.fisheye_override_left,
                fov_deg: self.fisheye_fov_deg_left,
                cx_norm: self.fisheye_cx_norm_left,
                cy_norm: self.fisheye_cy_norm_left,
                k: self.fisheye_k_left,
                k5: self.fisheye_k5_left,
                p: self.fisheye_p_left,
            },
            right: EyeLensOverride {
                on: self.fisheye_override_right,
                fov_deg: self.fisheye_fov_deg_right,
                cx_norm: self.fisheye_cx_norm_right,
                cy_norm: self.fisheye_cy_norm_right,
                k: self.fisheye_k_right,
                k5: self.fisheye_k5_right,
                p: self.fisheye_p_right,
            },
            crop_mask: self.crop_mask,
            sbs_dewarp_fisheye: self.sbs_dewarp_fisheye,
            output: match self.projection {
                FisheyeExportProjection::HalfEquirect => LensOutput::HalfEquirect,
                // A lens frame: the fisheye output writes the lens's image
                // over the whole frame instead of the disc.
                FisheyeExportProjection::Fisheye => match self.lens_frame {
                    LensFrameOut::Resolved(frame) => LensOutput::LensFrame(frame),
                    _ => LensOutput::Fisheye,
                },
                FisheyeExportProjection::Reframe { hfov_deg, defish } => LensOutput::Reframe {
                    hfov_deg, defish,
                    aspect: self.eye_w as f32 / self.eye_h.max(1) as f32,
                },
            },
        }
    }
}

/// Progress update emitted via the caller's callback after each
/// rendered frame.
#[derive(Debug, Clone, Copy)]
pub struct ExportProgress {
    /// 0-based frame index just written.
    pub frame_idx: u64,
    /// Total frames the encoder expects to write (best estimate from
    /// duration × fps, possibly with trim applied).
    pub total_frames: u64,
    /// Wall-clock encoding rate (frames per second), averaged over the
    /// whole run so far.
    pub fps_avg: f32,
}

/// Short human-readable reason the running export is NOT on the fastest
/// path (portable CPU loop, or a CPU encoder fallback) — for the GUI's
/// export bar, so users don't need the log to know why an export is slow.
/// Cleared at the start of every export; set by whichever route lands.
/// One export runs at a time (the batch queue is serial), so a single
/// process-wide slot is enough.
static EXPORT_PATH_NOTE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

pub fn set_export_path_note(note: Option<String>) {
    if let Some(n) = &note {
        tracing::warn!("export path note: {n}");
    }
    *EXPORT_PATH_NOTE.lock().unwrap() = note;
}

/// Append `part` to the current note (or start one) — used by a later
/// stage (e.g. the ProRes encoder falling back to CPU) so it doesn't
/// erase the reason an earlier stage already recorded.
pub fn append_export_path_note(part: &str) {
    let mut slot = EXPORT_PATH_NOTE.lock().unwrap();
    let combined = match slot.take() {
        Some(prev) => format!("{prev} · {part}"),
        None => part.to_string(),
    };
    tracing::warn!("export path note: {combined}");
    *slot = Some(combined);
}

pub fn export_path_note() -> Option<String> {
    EXPORT_PATH_NOTE.lock().unwrap().clone()
}

/// RAII guard that shows a finalize-phase note ("muxing audio…") in the
/// export bar for the two-pass paths — the bar otherwise sits at 100%
/// while the whole encoded video is re-read and re-written around the
/// audio (minutes at ProRes bitrates). Quiet (no warn — it's a phase,
/// not a problem); restores the previous note on drop.
struct FinalizePhaseNote(Option<String>);
impl FinalizePhaseNote {
    fn new() -> Self {
        let mut slot = EXPORT_PATH_NOTE.lock().unwrap();
        let prev = slot.clone();
        *slot = Some(match &prev {
            Some(p) => format!("{p} · muxing audio…"),
            None => "finalizing — muxing audio onto the video…".into(),
        });
        Self(prev)
    }
}
impl Drop for FinalizePhaseNote {
    fn drop(&mut self) {
        *EXPORT_PATH_NOTE.lock().unwrap() = self.0.take();
    }
}

/// Available bytes on the filesystem holding `dir`, via `df -kP`
/// (POSIX one-line-per-fs output). Best-effort — `None` on any failure.
fn fs_avail_bytes(dir: &std::path::Path) -> Option<u64> {
    let mut cmd = std::process::Command::new("df");
    // The GUI has no console on Windows: without this a `df` found on PATH
    // (Git for Windows) would open a terminal window for the duration of the
    // call.
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = cmd.arg("-kP").arg(dir).output().ok()?;
    if !out.status.success() { return None; }
    let text = String::from_utf8_lossy(&out.stdout);
    // Columns: Filesystem 1024-blocks Used Available Capacity Mounted-on.
    let avail_kb: u64 = text.lines().last()?.split_whitespace().nth(3)?.parse().ok()?;
    Some(avail_kb.saturating_mul(1024))
}

/// Move `src` → `dst`, handling a cross-device boundary (local scratch →
/// network output) by copy-then-remove when a plain rename can't span it.
fn move_file(src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
    std::fs::remove_file(dst).ok(); // clear any stale target
    if std::fs::rename(src, dst).is_ok() { return Ok(()); }
    std::fs::copy(src, dst).map_err(Error::Io)?;
    std::fs::remove_file(src).ok();
    Ok(())
}

/// `final_out` with a `.video.tmp.<ext>` suffix — the next-to-output
/// fallback location for the working video.
fn video_tmp_next_to_output(final_out: &std::path::Path) -> std::path::PathBuf {
    let mut s = final_out.as_os_str().to_owned();
    s.push(".video.tmp");
    if let Some(ext) = final_out.extension() { s.push("."); s.push(ext); }
    std::path::PathBuf::from(s)
}

/// Where the encoder writes the video-only intermediate. Prefer LOCAL
/// scratch (`temp_dir`) so the encode-write AND the finalize re-mux read of
/// the multi-GB video stay OFF a network / slow output volume (e.g. an SMB
/// NAS — that read+write was the "export keeps growing after 100%" tail);
/// the final muxed file still lands at `final_out`. Falls back to
/// next-to-output when local scratch is short on space, or when
/// `VR180_TEMP_NEXT_TO_OUTPUT` is set.
fn video_only_temp_path(final_out: &std::path::Path) -> std::path::PathBuf {
    if std::env::var_os("VR180_TEMP_NEXT_TO_OUTPUT").is_some() {
        return video_tmp_next_to_output(final_out);
    }
    // Generous floor so a large export can't fill a near-full boot disk; the
    // fallback (next-to-output) is always safe.
    const MIN_LOCAL_FREE: u64 = 96 * 1024 * 1024 * 1024; // 96 GiB
    let tmp_dir = std::env::temp_dir();
    if fs_avail_bytes(&tmp_dir).map(|a| a >= MIN_LOCAL_FREE).unwrap_or(false) {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        final_out.hash(&mut h);
        let stem = final_out.file_name().and_then(|s| s.to_str()).unwrap_or("vr180_export");
        let ext = final_out.extension().and_then(|s| s.to_str()).unwrap_or("mp4");
        tracing::info!("export: working video on local scratch {}", tmp_dir.display());
        return tmp_dir.join(format!("{stem}.{:x}.video.tmp.{ext}", h.finish()));
    }
    video_tmp_next_to_output(final_out)
}

/// A spatial video export: check what it needs and pin the encode route.
/// The frame must be a rectilinear reframed view (the metadata says so, and
/// carries its horizontal field of view) with even sides; the route is the
/// VideoToolbox zero-copy 10-bit one, whose composed P010 surface is what
/// the MV-HEVC encoder is fed. No-op for every other export.
fn prepare_spatial(cfg: &mut FisheyeExportConfig) -> Result<()> {
    if cfg.spatial.is_none() { return Ok(()); }
    if !cfg!(target_os = "macos") {
        return Err(Error::Ffmpeg("spatial video (MV-HEVC) export is macOS-only".into()));
    }
    spatial_frame_hfov(cfg.projection, cfg.eye_w, cfg.eye_h)?;
    cfg.encoder = EncoderBackend::VideoToolbox;
    cfg.bit_depth = 10;
    Ok(())
}

/// The horizontal field of view (degrees) a spatial video of this frame
/// declares — the reframed viewport's own — or why the frame cannot be one:
/// it must be the reframed view, rectilinear (`defish` 0), with even sides
/// (4:2:0, and the seam between the eyes must fall between chroma samples).
fn spatial_frame_hfov(projection: FisheyeExportProjection, eye_w: u32, eye_h: u32) -> Result<f32> {
    let hfov_deg = match projection {
        FisheyeExportProjection::Reframe { hfov_deg, defish } if defish.abs() < 1e-4 => hfov_deg,
        FisheyeExportProjection::Reframe { .. } => return Err(Error::Ffmpeg(
            "spatial video needs a rectilinear frame — set the reframed view's Defish to 0".into())),
        _ => return Err(Error::Ffmpeg(
            "spatial video is an export of the reframed (Flat 3D) view".into())),
    };
    if eye_w == 0 || eye_h == 0 || eye_w % 2 != 0 || eye_h % 2 != 0 {
        return Err(Error::Ffmpeg(format!(
            "spatial video needs an even per-eye frame, got {eye_w}×{eye_h}")));
    }
    Ok(hfov_deg)
}

/// The MV-HEVC encoder of a spatial video export writing its video-only
/// movie to `video_out`; `None` for every other export (the caller then
/// opens the ffmpeg encoder as usual).
fn open_spatial_encoder(
    cfg: &FisheyeExportConfig,
    video_out: &std::path::Path,
) -> Result<Option<ExportEncoder>> {
    let Some(spatial) = cfg.spatial else { return Ok(None) };
    #[cfg(target_os = "macos")]
    {
        let hfov_deg = spatial_frame_hfov(cfg.projection, cfg.eye_w, cfg.eye_h)?;
        let enc = crate::mvhevc::MvHevcEncoder::create(video_out, &crate::mvhevc::MvHevcParams {
            eye_w: cfg.eye_w,
            eye_h: cfg.eye_h,
            fps: cfg.fps,
            bitrate_kbps: cfg.bitrate_kbps,
            hfov_deg,
            baseline_mm: spatial.baseline_mm,
            disparity: spatial.disparity,
        })?;
        Ok(Some(ExportEncoder::MvHevc(enc)))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (spatial, video_out);
        Err(Error::Ffmpeg("spatial video (MV-HEVC) export is macOS-only".into()))
    }
}

/// Open the encoder an export asked for. A hardware H.265 encoder that
/// cannot be created (no such GPU in the machine, a frame size it refuses, a
/// driver that does not match, the codec missing from the FFmpeg build)
/// gives way to the next of [`EncoderBackend::h265_ladder`]: the other
/// makers' hardware encoders, then `libx265` on the CPU. The hardware path
/// is the default on Windows because libx265 is the export bottleneck at
/// VR180 resolutions, but it must degrade gracefully rather than fail the
/// export outright. Any other encoder is opened or the export fails.
#[allow(clippy::too_many_arguments)]
fn open_h265_encoder(
    video_tmp: &std::path::Path,
    sbs_w: u32, sbs_h: u32,
    fps: f32,
    bitrate_kbps: u32,
    backend: EncoderBackend,
    bit_depth: u8,
    prores_profile: i32,
) -> Result<H265Encoder> {
    let ladder = backend.h265_ladder();
    for (rung, &encoder) in ladder.iter().enumerate() {
        match H265Encoder::create_with_bit_depth(
            video_tmp, sbs_w, sbs_h, fps, bitrate_kbps, encoder, bit_depth, prores_profile,
        ) {
            Ok(opened) => {
                // Users shouldn't need the log to know why the export is
                // slow, or which encoder wrote the file: say so in the
                // export bar.
                if let Some(note) = stepped_down_note(backend, encoder, sbs_w, sbs_h) {
                    append_export_path_note(&note);
                }
                return Ok(opened);
            }
            Err(e) if rung + 1 < ladder.len() => tracing::warn!(
                "fisheye_export: {} could not be opened ({e}); trying {}",
                encoder.codec_name(), ladder[rung + 1].codec_name()
            ),
            Err(e) => return Err(e),
        }
    }
    unreachable!("an encoder's ladder has the encoder itself on it")
}

/// What the export bar says when the encoder that opened (`used`) is not the
/// one the export asked for; `None` when it is.
fn stepped_down_note(asked: EncoderBackend, used: EncoderBackend, sbs_w: u32, sbs_h: u32) -> Option<String> {
    if used == asked {
        return None;
    }
    Some(match (asked, used) {
        // On a machine that has NVENC the usual cause is the frame size: its
        // HEVC encoder stops at 8192 pixels a side (a 13120 × 6560 Crop-clip
        // canvas, a 12K BRAW at its native size).
        (EncoderBackend::HevcNvenc, EncoderBackend::Libx265) if sbs_w > 8192 || sbs_h > 8192 =>
            "frame larger than the NVIDIA encoder takes (8192 px) — CPU H.265 encode".to_owned(),
        (EncoderBackend::HevcNvenc, EncoderBackend::Libx265) => "NVENC unavailable — CPU H.265 encode".to_owned(),
        (_, EncoderBackend::Libx265) => format!(
            "the {} hardware encoder did not open for this frame — CPU H.265 encode", asked.display_name()),
        _ => format!(
            "the {} hardware encoder did not open for this frame — {} H.265 encode",
            asked.display_name(), used.display_name()),
    })
}

/// The hardware H.265 encoder an export asked for, settled to the one of
/// the machine's own GPU ([`EncoderBackend::hardware_h265`]). An export
/// configuration is made before the machine is known and names NVIDIA's.
fn settle_hardware_encoder(cfg: &mut FisheyeExportConfig, pipeline: &Device) {
    if cfg.encoder == EncoderBackend::HevcNvenc {
        cfg.encoder = EncoderBackend::hardware_h265(pipeline.vendor());
        if cfg.encoder != EncoderBackend::HevcNvenc {
            tracing::info!("export: the hardware H.265 encoder of this GPU is {}", cfg.encoder.codec_name());
        }
    }
}

/// What this machine offers an export's fast arms (Windows). Read once at
/// the head of an export, so that which arm an export takes is one decision
/// ([`fisheye_arms`], [`eac_arms`]) and not a run of tests along the way.
#[cfg(target_os = "windows")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Machine {
    /// wgpu runs on Vulkan: the import of a decoded D3D11 texture needs it.
    vulkan: bool,
    /// The device has the P010 texture format.
    p010: bool,
    /// The GPU is NVIDIA's and its CUDA library can be used: the arms that
    /// hand a frame to NVENC inside the card's memory. A machine without it
    /// (an AMD or an Intel GPU alone) must not reach them: the library's
    /// bindings panic when the library is not there.
    cuda: bool,
    /// `VR180_NO_GPU_RESIDENT`: those arms are switched off.
    no_gpu_resident: bool,
    /// `VR180_EXPORT_FORCE_CPU`: every fast arm is.
    force_cpu: bool,
}

#[cfg(target_os = "windows")]
impl Machine {
    fn of(pipeline: &Device) -> Self {
        let cuda = pipeline.vendor() == crate::gpu::GpuVendor::Nvidia
            && match crate::nvenc_cuda::available() {
                Ok(()) => true,
                Err(why) => {
                    tracing::info!("export: no CUDA on this machine ({why}): frames are read back for the encoder");
                    false
                }
            };
        Self {
            vulkan: crate::interop_windows::is_vulkan_backend(&pipeline.device),
            p010: pipeline.device.features().contains(wgpu::Features::TEXTURE_FORMAT_P010),
            cuda,
            no_gpu_resident: std::env::var_os("VR180_NO_GPU_RESIDENT").is_some(),
            force_cpu: std::env::var_os("VR180_EXPORT_FORCE_CPU").is_some(),
        }
    }
}

/// What of an export decides its arm.
#[cfg(target_os = "windows")]
#[derive(Debug, Clone, Copy, PartialEq)]
struct ArmAsk {
    kind: SourceKind,
    /// Files the recording is made of.
    segments: usize,
    /// One eye alone ([`single_eye_source`]).
    mono: bool,
    encoder: EncoderBackend,
    bit_depth: u8,
    /// The noise filter is on (it takes frames in memory).
    denoise: bool,
}

#[cfg(target_os = "windows")]
impl ArmAsk {
    fn of(cfg: &FisheyeExportConfig, mono: bool) -> Self {
        Self {
            kind: cfg.source_kind,
            segments: cfg.segments.len(),
            mono,
            encoder: cfg.encoder,
            bit_depth: cfg.bit_depth,
            denoise: cfg.denoise_strength > 0.0,
        }
    }
}

/// The arms a fisheye export tries on this machine, fastest first; what
/// none of them takes is the portable loop's.
#[cfg(target_os = "windows")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FisheyeArms {
    /// Decode, projection and NVENC inside the card's memory (CUDA).
    gpu_resident: bool,
    /// The decoded D3D11 frame imported into wgpu, the composed frame read
    /// back for the encoder.
    zero_copy: bool,
    /// Why the portable loop, where neither is tried and that is worth
    /// saying in the export bar (not for a raw take, whose only loop it is,
    /// nor when a switch asked for it).
    portable_note: Option<&'static str>,
}

#[cfg(target_os = "windows")]
fn fisheye_arms(ask: ArmAsk, m: Machine) -> FisheyeArms {
    let gpu = !m.force_cpu && !ask.mono && m.vulkan && m.p010 && !ask.denoise;
    let gpu_resident = gpu
        && !m.no_gpu_resident
        && m.cuda
        && ask.kind.is_dual_stream()
        && ask.encoder == EncoderBackend::HevcNvenc
        && ask.bit_depth == 10;
    // A generic side-by-side (or stacked) file rides the zero-copy arm too:
    // one stream, the halves split on the GPU. Single-segment only (such
    // files do not chain).
    let single = ask.kind.is_single_stream_pair();
    let src_ok = ask.kind.is_dual_stream() || (single && ask.segments <= 1);
    let encoder_ok = ask.encoder.is_hw_h265() || matches!(ask.encoder, EncoderBackend::Libx265 | EncoderBackend::ProResKs);
    let zero_copy = gpu && src_ok && encoder_ok && matches!(ask.bit_depth, 8 | 10);
    let portable_note = if zero_copy || ask.kind.is_raw_video() || m.force_cpu {
        None
    } else if ask.mono {
        Some("a single-eye source has no GPU fast path yet")
    } else if !ask.kind.is_dual_stream() && !single {
        Some("no GPU fast path for this source type")
    } else if single && ask.segments > 1 {
        Some("multi-segment single-stream (SBS / stacked) source has no GPU fast path")
    } else if !m.vulkan {
        Some("DX12 backend (Vulkan unavailable)")
    } else if !m.p010 {
        Some("GPU lacks P010 support")
    } else if ask.denoise {
        Some("noise reduction is CPU-only")
    } else {
        Some("encoder/bit-depth not GPU-path capable")
    };
    FisheyeArms { gpu_resident, zero_copy, portable_note }
}

/// The arm a `.360` export tries on this machine ahead of the portable loop.
#[cfg(target_os = "windows")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EacArms {
    /// Decode, assembly and projection on the GPU.
    gpu: bool,
    /// The composed frame goes to NVENC inside the card's memory (CUDA);
    /// otherwise it is read back for the encoder.
    cuda_tail: bool,
    /// Why the portable loop, where the GPU arm is not tried and no switch
    /// asked for that.
    portable_note: Option<&'static str>,
}

#[cfg(target_os = "windows")]
fn eac_arms(ask: ArmAsk, m: Machine) -> EacArms {
    // NVENC takes the arm's 10-bit frame alone (as it did when the CUDA
    // handoff was its only tail); the other hardware encoders, the software
    // one and ProRes are fed by a readback at either depth.
    let encoder_ok = match ask.encoder {
        EncoderBackend::HevcNvenc => ask.bit_depth == 10,
        EncoderBackend::HevcAmf | EncoderBackend::HevcQsv | EncoderBackend::Libx265 => matches!(ask.bit_depth, 8 | 10),
        EncoderBackend::ProResKs => true,
        _ => false,
    };
    let switched_off = m.no_gpu_resident || m.force_cpu;
    let gpu = !switched_off && encoder_ok && m.vulkan && m.p010 && !ask.denoise;
    let portable_note = if gpu || switched_off {
        None
    } else if !m.vulkan {
        Some("DX12 backend (Vulkan unavailable)")
    } else if !m.p010 {
        Some("GPU lacks P010 support")
    } else if !encoder_ok {
        Some("encoder/bit-depth not GPU-path capable")
    } else {
        Some("noise reduction is CPU-only")
    };
    EacArms { gpu, cuda_tail: gpu && ask.encoder == EncoderBackend::HevcNvenc && m.cuda, portable_note }
}

/// Inject VR180 metadata atoms into `final_out` in place.
/// At most ONE of `inject_youtube` / `inject_apmp` can be enabled —
/// the two metadata flavours overwrite the same set of atoms and a
/// player would otherwise see conflicting signals. If both are
/// requested we prefer APMP (Vision Pro is the higher-fidelity
/// target) and log a warning.
fn finalize_metadata(
    final_out: &std::path::Path,
    inject_youtube: bool,
    inject_apmp: bool,
) -> Result<()> {
    finalize_metadata_for(final_out, inject_youtube, inject_apmp, false)
}

/// [`finalize_metadata`] for a frame that is two eyes side by side, or ONE
/// eye (`single_eye`: the same 180° projection, declared monoscopic).
fn finalize_metadata_for(
    final_out: &std::path::Path,
    inject_youtube: bool,
    inject_apmp: bool,
    single_eye: bool,
) -> Result<()> {
    use crate::spherical_inject::{
        inject_apmp_vr180, inject_apmp_vr180_mono, inject_youtube_vr180, inject_youtube_vr180_mono,
    };
    let youtube = if single_eye { inject_youtube_vr180_mono } else { inject_youtube_vr180 };
    let apmp = if single_eye { inject_apmp_vr180_mono } else { inject_apmp_vr180 };
    match (inject_youtube, inject_apmp) {
        (false, false) => Ok(()),
        (true, false)  => youtube(final_out),
        (false, true)  => apmp(final_out),
        (true,  true)  => {
            tracing::warn!(
                "fisheye_export: both YouTube and APMP metadata requested — \
                 they conflict in the same atoms; injecting APMP only"
            );
            apmp(final_out)
        }
    }
}

/// The source holds one eye: the export writes that eye as the whole frame
/// (`eye_w × eye_h`) instead of two side by side.
fn single_eye_source(cfg: &FisheyeExportConfig) -> bool {
    crate::source_kind::is_single_eye(cfg.source_kind, &cfg.source_path)
}

/// A frame's two eyes into the hardware encoder as a 10-bit surface (macOS):
/// composed into a new one of the encoder's layout (P210, true 4:2:2, for
/// ProRes; P010 for HEVC Main10) and handed over `copies` times. `mono`:
/// the left eye alone is the frame. Returns once the surface is written.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn encode_wide_surface(
    pipeline: &Device,
    encoder: &mut ExportEncoder,
    left: &wgpu::Texture,
    right: &wgpu::Texture,
    eye_w: u32, eye_h: u32,
    sbs_w: u32, sbs_h: u32,
    mono: bool,
    p210: bool,
    copies: u64,
) -> Result<()> {
    let surface = if p210 {
        crate::interop_macos::create_p210_encode_buffer(&pipeline.device, sbs_w, sbs_h)?
    } else {
        crate::interop_macos::create_p010_encode_buffer(&pipeline.device, sbs_w, sbs_h)?
    };
    match (mono, p210) {
        (true, true) => pipeline.compose_eye_to_p210(left, &surface, eye_w, eye_h)?,
        (true, false) => pipeline.compose_eye_to_p010(left, &surface, eye_w, eye_h)?,
        (false, true) => pipeline.compose_sbs_to_p210(left, right, &surface, eye_w, eye_h)?,
        (false, false) => pipeline.compose_sbs_to_p010(left, right, &surface, eye_w, eye_h)?,
    }
    for _ in 0..copies {
        encoder.encode_pixel_buffer_p010(&surface)?;
    }
    Ok(())
}

/// A frame's two eyes into the hardware encoder as an 8-bit BGRA surface
/// (macOS), `copies` times. The colour stack of `plan` runs fused with the
/// store (an identity plan when the eyes are graded already), with the
/// automatic eye-exposure match when `eye_match` carries its state. `mono`:
/// the left eye alone is the frame, and nothing is matched.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn encode_bgra_surface(
    pipeline: &Device,
    encoder: &mut ExportEncoder,
    left: &wgpu::Texture,
    right: &wgpu::Texture,
    eye_w: u32, eye_h: u32,
    sbs_w: u32, sbs_h: u32,
    mono: bool,
    plan: &ColorStackPlan,
    eye_match: Option<(&crate::gpu::EyeMatchState, EyeMatchFrame)>,
    copies: u64,
) -> Result<()> {
    let surface = crate::interop_macos::create_bgra_encode_buffer(&pipeline.device, sbs_w, sbs_h)?;
    if mono {
        pipeline.apply_color_stack_to_eye_bgra(left, &surface.wgpu_tex, eye_w, eye_h, plan)?;
    } else {
        pipeline.apply_color_stack_to_sbs_bgra_matched(
            left, right, &surface.wgpu_tex, eye_w, eye_h, plan, eye_match)?;
    }
    for _ in 0..copies {
        encoder.encode_pixel_buffer(&surface)?;
    }
    Ok(())
}

/// After the encoder closes the temp video file, mux the source's
/// audio track onto it. When the source has no audio we just rename
/// the temp into place. Caller already passed `final_out` to the GUI;
/// we don't move the file anywhere else.
/// Audio source for an EAC export: a temp ffconcat playlist spanning
/// the segment chain (multi-segment) or the lone source file. The
/// returned temp (when `Some`) must be deleted after the mux.
fn eac_audio_source(cfg: &FisheyeExportConfig) -> (PathBuf, Option<PathBuf>) {
    if let Some(take) = crate::x6_pair::plan_for(&cfg.source_path) {
        return (take.audio_source().0.to_path_buf(), None);
    }
    // A raw take's sound is a file of its own inside the folder.
    if cfg.source_kind == SourceKind::X6Raw {
        if let Some((file, _)) = crate::x6_raw::audio_source(&cfg.source_path) {
            return (file, None);
        }
    }
    let tag = cfg.output_path.file_stem().and_then(|s| s.to_str())
        .unwrap_or("eac").to_string();
    match crate::audio::build_segment_playlist(&cfg.segments, &tag) {
        Some(pl) => (pl.clone(), Some(pl)),
        None => (cfg.source_path.clone(), None),
    }
}

/// The clip was shot with the camera upside down and its picture is turned
/// upright: its sound is turned with it (`audio::FOA_HALF_TURN`: left and
/// right change places, and up and down). The microphones are the X6's
/// own, fixed to its body.
fn sound_turned(cfg: &FisheyeExportConfig) -> bool {
    cfg.view_adjust.upside_down && cfg.source_kind.is_x6_video()
}

fn source_audio_start_s(cfg: &FisheyeExportConfig) -> f64 {
    if cfg.source_kind == SourceKind::X6Raw {
        return crate::x6_raw::audio_source(&cfg.source_path).map_or(0.0, |(_, start)| start);
    }
    crate::x6_pair::plan_for(&cfg.source_path).map_or(0.0, |take| take.audio_source().1)
}

/// Finalize the audio of a source with a 4-channel ambisonic track (GoPro
/// `.360`, Insta360 X6 in 360° Audio mode) per `cfg.audio_track`. The video
/// temp is consumed (renamed or muxed away) regardless of branch.
/// - **Stereo**: passthrough-mux the source's stereo AAC (universal).
/// - **Ambisonic**: passthrough-mux the 4-channel ambisonic track + an
///   SA3D atom so VR players head-track it.
/// - **Apac** (macOS): extract the 4-ch ambisonic to WAV and let the
///   `apac_encode` helper re-encode it to Apple Positional Audio onto
///   the video (Vision Pro head-tracked spatial). Stereo fallback if the
///   helper / ambisonic track is missing.
/// Multi-segment: the audio source is the ffconcat playlist, so the
/// `(offset, dur)` window cuts from the unified chain timeline.
fn finalize_eac_audio(
    cfg: &FisheyeExportConfig,
    video_tmp: &std::path::Path,
    offset_s: f64,
    dur_s: f64,
) -> Result<()> {
    let _phase = FinalizePhaseNote::new();
    let (audio_src, audio_tmp) = eac_audio_source(cfg);
    let drop_tmp = |t: &Option<PathBuf>| { if let Some(p) = t { std::fs::remove_file(p).ok(); } };
    let out = &cfg.output_path;
    let src_offset_s = offset_s + source_audio_start_s(cfg);

    let stereo = |audio_tmp: &Option<PathBuf>| -> Result<()> {
        // (The X6's 360° Audio is decoded to a stereo temp here.)
        let (s_src, s_tmp, s_off) = stereo_audio_source(cfg, offset_s, dur_s);
        let r = finalize_with_audio(&s_src, video_tmp, out, s_off, dur_s);
        if let Some(t) = s_tmp { std::fs::remove_file(t).ok(); }
        r?;
        drop_tmp(audio_tmp);
        Ok(())
    };

    match cfg.audio_track {
        AudioTrack::Stereo => stereo(&audio_tmp)?,

        AudioTrack::Ambisonic => match crate::audio::probe_spatial_4ch(&audio_src) {
            Ok(Some(info)) => {
                // A camera mounted upside down: the field is turned with the picture, which a copy of the track
                // cannot do. The window is encoded again, turned, and that is what is put beside the video.
                let turned = sound_turned(cfg).then(|| video_only_temp_path(out).with_extension("foa_turned.m4a"));
                let n = match &turned {
                    Some(tmp) => {
                        let made = crate::audio::foa_half_turn_to_aac(&audio_src, tmp, src_offset_s, Some(dur_s), 256_000)
                            .and_then(|_| crate::audio::mux_video_with_audio_stream(tmp, video_tmp, out, 0.0, Some(dur_s), None));
                        std::fs::remove_file(tmp).ok();
                        made?
                    }
                    None => crate::audio::mux_video_with_audio_stream(
                        &audio_src, video_tmp, out, src_offset_s, Some(dur_s),
                        Some(info.stream_index))?,
                };
                drop_tmp(&audio_tmp);
                if n > 0 {
                    std::fs::remove_file(video_tmp).ok();
                    // Tag the 4-ch track as 1st-order AmbiX so VR players
                    // head-track it (YouTube/Quest). Non-fatal on failure.
                    if let Err(e) = crate::spherical_inject::inject_sa3d_ambix(out, info.channels) {
                        tracing::warn!("SA3D inject failed (audio still present): {e}");
                    }
                } else {
                    move_file(video_tmp, out)?;
                }
            }
            _ => {
                tracing::warn!("ambisonic requested but no 4-ch track found — stereo fallback");
                stereo(&audio_tmp)?;
            }
        },

        AudioTrack::Apac => {
            #[cfg(target_os = "macos")]
            {
                let wav = video_tmp.with_extension("ambi.wav");
                // (Turned with the picture where the camera was mounted upside down.)
                let extracted = if sound_turned(cfg) {
                    crate::audio::foa_half_turn_to_wav(&audio_src, &wav, src_offset_s, Some(dur_s)).map(|_| ())
                } else {
                    crate::audio::extract_ambisonic_to_wav_window(&audio_src, &wav, src_offset_s, Some(dur_s)).map(|_| ())
                };
                match extracted {
                    Ok(_) => {
                        let r = crate::helpers::spawn_apac_encode(
                            &wav, Some(video_tmp), out, 256_000);
                        std::fs::remove_file(&wav).ok();
                        match r {
                            Ok(()) => { std::fs::remove_file(video_tmp).ok(); drop_tmp(&audio_tmp); }
                            Err(e) => {
                                tracing::warn!("apac_encode failed ({e}) — stereo fallback");
                                stereo(&audio_tmp)?;
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!("APAC: ambisonic extract failed ({e}) — stereo fallback");
                        stereo(&audio_tmp)?;
                    }
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                tracing::warn!("APAC is macOS-only — stereo fallback");
                stereo(&audio_tmp)?;
            }
        }
    }
    Ok(())
}

/// Kandao QooCam: the raw capsules never reach the output — Stereo and the
/// spatial formats are all encoded from them (`audio::QuadEncoder`):
/// Stereo = the decoded stereo temp; Ambisonic = a first-order AmbiX AAC
/// temp muxed and tagged SA3D; APAC = the same AmbiX as a WAV through the
/// macOS helper. Any failure falls back to stereo.
fn finalize_kandao_audio(
    cfg: &FisheyeExportConfig,
    video_tmp: &std::path::Path,
    offset_s: f64,
    dur_s: f64,
) -> Result<()> {
    let _phase = FinalizePhaseNote::new();
    let out = &cfg.output_path;
    let (src, src_tmp) = eac_audio_source(cfg);
    let drop_tmp = |t: &Option<PathBuf>| { if let Some(p) = t { std::fs::remove_file(p).ok(); } };
    let stereo = || -> Result<()> {
        let (s_src, s_tmp, s_off) = stereo_audio_source(cfg, offset_s, dur_s);
        let r = finalize_with_audio(&s_src, video_tmp, out, s_off, dur_s);
        if let Some(t) = s_tmp { std::fs::remove_file(t).ok(); }
        r
    };
    let result = match cfg.audio_track {
        AudioTrack::Stereo => stereo(),
        AudioTrack::Ambisonic => {
            let foa = video_only_temp_path(out).with_extension("quad_foa.m4a");
            match crate::audio::quad_to_foa_aac(&src, &foa, offset_s, Some(dur_s), 256_000) {
                Ok(_) => {
                    let r = crate::audio::mux_video_with_audio_stream(&foa, video_tmp, out, 0.0, Some(dur_s), None);
                    std::fs::remove_file(&foa).ok();
                    match r {
                        Ok(n) if n > 0 => {
                            std::fs::remove_file(video_tmp).ok();
                            if let Err(e) = crate::spherical_inject::inject_sa3d_ambix(out, 4) {
                                tracing::warn!("SA3D inject failed (audio still present): {e}");
                            }
                            Ok(())
                        }
                        Ok(_) => move_file(video_tmp, out),
                        Err(e) => { tracing::warn!("QooCam ambisonic mux failed ({e}) — stereo fallback"); stereo() }
                    }
                }
                Err(e) => { tracing::warn!("QooCam ambisonic encode failed ({e}) — stereo fallback"); stereo() }
            }
        }
        AudioTrack::Apac => {
            #[cfg(target_os = "macos")]
            {
                let wav = video_tmp.with_extension("quad_ambi.wav");
                match crate::audio::quad_to_foa_wav(&src, &wav, offset_s, Some(dur_s)) {
                    Ok(_) => {
                        let r = crate::helpers::spawn_apac_encode(&wav, Some(video_tmp), out, 256_000);
                        std::fs::remove_file(&wav).ok();
                        match r {
                            Ok(()) => { std::fs::remove_file(video_tmp).ok(); Ok(()) }
                            Err(e) => { tracing::warn!("apac_encode failed ({e}) — stereo fallback"); stereo() }
                        }
                    }
                    Err(e) => { tracing::warn!("APAC: QooCam ambisonic encode failed ({e}) — stereo fallback"); stereo() }
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                tracing::warn!("APAC is macOS-only — stereo fallback");
                stereo()
            }
        }
    };
    drop_tmp(&src_tmp);
    result
}

fn finalize_with_audio(
    audio_src: &std::path::Path,
    video_tmp: &std::path::Path,
    final_out: &std::path::Path,
    // Trim window: where the exported video starts in SOURCE time, and how
    // long it is (frames_written / fps). The mux cuts + rebases the source
    // audio to match — see `mux_video_with_passthrough_audio`.
    audio_offset_s: f64,
    video_dur_s: f64,
) -> Result<()> {
    let _phase = FinalizePhaseNote::new();
    match crate::audio::mux_video_with_passthrough_audio(
        audio_src, video_tmp, final_out,
        audio_offset_s, Some(video_dur_s),
    ) {
        Ok(0) => {
            // Source had no audio — promote the temp video to the final
            // location (cross-device move if the temp is on local scratch).
            move_file(video_tmp, final_out)?;
            tracing::info!(
                "fisheye_export: no audio in source, moved video-only output to {}",
                final_out.display()
            );
        }
        Ok(audio_packets) => {
            // Mux succeeded with audio — clean up the temp video.
            std::fs::remove_file(video_tmp).ok();
            tracing::info!(
                "fisheye_export: muxed {} audio packets from source onto final output",
                audio_packets
            );
        }
        Err(e) => {
            // Mux failed — salvage the video-only temp next to the output
            // (the temp may be on local scratch) so the user keeps a file.
            let salvage = video_tmp_next_to_output(final_out);
            if salvage != video_tmp { let _ = move_file(video_tmp, &salvage); }
            tracing::warn!(
                "fisheye_export: audio mux failed: {e} — video-only file left at {}",
                salvage.display()
            );
            return Err(e);
        }
    }
    Ok(())
}

/// Encode a fisheye source to a single SBS half-equirect H.265 file.
///
/// Synchronous — runs to completion or until `cancel.load(SeqCst)`
/// flips to true. Caller is expected to drive it from a worker thread
/// and drain `progress_cb` updates from a channel.
///
/// On cancel: closes the encoder cleanly (the muxer flushes its
/// header) so the partial output file is still playable up to the
/// last written frame.
/// Whether this export can mux audio in ONE pass (inline with the encode,
/// straight to the final file — no `.video.tmp` + re-mux). True for plain
/// stereo passthrough; the `.360` ambisonic + APAC formats need post-encode
/// steps (SA3D atom / APAC re-encode) so they keep the temp+finalize path.
fn one_pass_audio_eligible(cfg: &FisheyeExportConfig) -> bool {
    // A spatial video's movie is written by the MV-HEVC helper, video-only:
    // its audio is always muxed on afterwards.
    if cfg.spatial.is_some() { return false; }
    match cfg.source_kind {
        // Sources with a 4-channel spatial track: SA3D / APAC need the
        // post-encode steps; their Stereo export muxes inline (the X6's
        // from a decoded stereo temp, the QooCam's from its capsules —
        // `stereo_audio_source`).
        SourceKind::GoProEac | SourceKind::Insta360Insv | SourceKind::KandaoQoocam | SourceKind::X6Raw =>
            matches!(cfg.audio_track, AudioTrack::Stereo),
        // Not an ffmpeg container: the helper extracts the PCM to a WAV
        // and the finalize step encodes the window to AAC and muxes it.
        SourceKind::BlackmagicRaw => false,
        _ => true,
    }
}

/// Blackmagic RAW: `braw_helper --audio` → WAV (24-bit PCM, the whole
/// clip) → the export window as stereo AAC → mux.
fn finalize_braw_audio(
    cfg: &FisheyeExportConfig,
    video_tmp: &std::path::Path,
    offset_s: f64,
    dur_s: f64,
) -> Result<()> {
    let src = cfg.segments.first().unwrap_or(&cfg.source_path);
    let wav = video_only_temp_path(&cfg.output_path).with_extension("braw_audio.wav");
    let out = &cfg.output_path;
    let r = match vr180_braw::extract_audio_to_wav(src, &wav) {
        Ok(h) => {
            tracing::info!("braw audio: {} ch {} Hz {}-bit, {} samples", h.channels, h.sample_rate, h.bit_depth, h.sample_count);
            let aac = video_only_temp_path(out).with_extension("braw_audio.m4a");
            let r = match crate::audio::stereo_to_aac(&wav, &aac, offset_s, Some(dur_s), 192_000) {
                Ok(_) => finalize_with_audio(&aac, video_tmp, out, 0.0, dur_s),
                Err(e) => {
                    tracing::warn!("braw audio: AAC encode failed ({e}) — muxing the WAV window");
                    finalize_with_audio(&wav, video_tmp, out, offset_s, dur_s)
                }
            };
            std::fs::remove_file(&aac).ok();
            r
        }
        Err(e) => {
            tracing::warn!("braw audio: extraction failed ({e}) — video only");
            move_file(video_tmp, out)
        }
    };
    std::fs::remove_file(&wav).ok();
    r
}

/// The audio source for a STEREO export of the window `[t_in, t_in + dur_s)`:
/// the source file (or the chain playlist) — except an Insta360 X6 clip
/// recorded in "360° Audio" mode, whose 4-channel AmbiX track is first
/// decoded to a front-facing stereo AAC temp (`audio::foa_to_stereo_aac`):
/// copied as is, a layout downmix of that track cancels two anti-phase
/// channels and lands ~9 dB left-heavy. Only the export window is rendered,
/// starting exactly at `t_in` (sample-accurate).
/// Returns `(source, temp to delete when done, offset)` — the offset the mux
/// must apply to THAT source: `t_in` for a source file / playlist, `0` for
/// the rendered temp.
fn stereo_audio_source(cfg: &FisheyeExportConfig, t_in: f64, dur_s: f64) -> (PathBuf, Option<PathBuf>, f64) {
    let (src, tmp) = eac_audio_source(cfg);
    let t_in = t_in + source_audio_start_s(cfg);
    if cfg.source_kind == SourceKind::KandaoQoocam {
        // Four raw microphone channels (`audio::QuadEncoder::stereo`)
        // → a stereo AAC temp for the export window, like the X6 below.
        if let Ok(Some(_)) = crate::audio::probe_foa_aac(&src) {
            let out = video_only_temp_path(&cfg.output_path).with_extension("quad_stereo.m4a");
            match crate::audio::quad_to_stereo_aac(&src, &out, t_in, Some(dur_s), 192_000) {
                Ok(_) => {
                    if let Some(t) = tmp { std::fs::remove_file(t).ok(); }
                    return (out.clone(), Some(out), 0.0);
                }
                Err(e) => tracing::warn!(
                    "QooCam 4-channel audio → stereo decode failed ({e}); muxing the track as is"),
            }
        }
    }
    // A raw take that recorded plain stereo holds it as PCM: encode the
    // export window (an MP4 does not carry the WAV as is).
    if cfg.source_kind == SourceKind::X6Raw
        && src.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        let out = video_only_temp_path(&cfg.output_path).with_extension("take_stereo.m4a");
        match crate::audio::stereo_to_aac_as(&src, &out, t_in, Some(dur_s), 192_000, sound_turned(cfg)) {
            Ok(_) => return (out.clone(), Some(out), 0.0),
            Err(e) => tracing::warn!("raw take: stereo WAV to AAC failed ({e}); muxing the file as is"),
        }
    }
    if cfg.source_kind.is_x6_video() {
        if let Ok(Some(_)) = crate::audio::probe_foa_aac(&src) {
            let out = video_only_temp_path(&cfg.output_path).with_extension("foa_stereo.m4a");
            // (Of the field turned with the picture where the camera was mounted upside down.)
            match crate::audio::foa_to_stereo_aac_as(&src, &out, t_in, Some(dur_s), 192_000, sound_turned(cfg)) {
                Ok(_) => {
                    if let Some(t) = tmp { std::fs::remove_file(t).ok(); }
                    return (out.clone(), Some(out), 0.0);
                }
                Err(e) => tracing::warn!(
                    "X6 360° Audio → stereo decode failed ({e}); muxing the 4-channel track as is"),
            }
        } else if sound_turned(cfg) {
            // A plain stereo track of a camera mounted upside down: its two sides change places, which a copy of
            // the track cannot do.
            let out = video_only_temp_path(&cfg.output_path).with_extension("turned_stereo.m4a");
            match crate::audio::stereo_to_aac_as(&src, &out, t_in, Some(dur_s), 192_000, true) {
                Ok(_) => {
                    if let Some(t) = tmp { std::fs::remove_file(t).ok(); }
                    return (out.clone(), Some(out), 0.0);
                }
                Err(e) => tracing::warn!("upside-down mount: the stereo track could not be turned ({e}); muxing it as recorded"),
            }
        }
    }
    (src, tmp, t_in)
}

/// Two-pass audio finalize for the fisheye (non-EAC) exports: the X6 takes
/// the spatial-aware path (its 360° Audio track serves Stereo / Ambisonic /
/// APAC like the `.360`'s); everything else passthrough-muxes its stereo.
fn finalize_fisheye_audio(
    cfg: &FisheyeExportConfig,
    video_tmp: &std::path::Path,
    offset_s: f64,
    dur_s: f64,
) -> Result<()> {
    if cfg.source_kind.is_x6_video() {
        return finalize_eac_audio(cfg, video_tmp, offset_s, dur_s);
    }
    if cfg.source_kind == SourceKind::KandaoQoocam {
        return finalize_kandao_audio(cfg, video_tmp, offset_s, dur_s);
    }
    if cfg.source_kind == SourceKind::BlackmagicRaw {
        return finalize_braw_audio(cfg, video_tmp, offset_s, dur_s);
    }
    // Multi-segment: the audio source is an ffconcat playlist so a merged
    // recording keeps its FULL audio (source_path alone = segment 0 only).
    let (audio_src, audio_tmp) = eac_audio_source(cfg);
    let r = finalize_with_audio(&audio_src, video_tmp, &cfg.output_path, offset_s, dur_s);
    if let Some(p) = &audio_tmp { std::fs::remove_file(p).ok(); }
    r
}

/// Build a per-segment opener for the portable fisheye export decode loop
/// — native resolution (no cap), bit-depth matched to the output codec.
/// Shared by the single-file path and the multi-segment
/// [`SegmentedFisheyeIter`] so a merged recording decodes identically.
pub(crate) fn fisheye_export_opener(
    kind: SourceKind,
    swap_eyes: bool,
    bit_depth: u8,
    braw_color: vr180_braw::BrawColorParams,
    // The device a raw (Bayer) source demosaics on; without one it does so
    // on the CPU. Other sources ignore it.
    gpu: Option<Arc<Device>>,
    // A raw take's enhanced frames (`FisheyeExportConfig::raw_enhanced`).
    raw_enhanced: Option<crate::x6_raw::EnhancedSource>,
) -> Box<dyn FnMut(&std::path::Path) -> Result<Box<dyn FisheyePairIter>>> {
    let bd = if bit_depth >= 10 { 16u8 } else { 8u8 };
    Box::new(move |p: &std::path::Path| -> Result<Box<dyn FisheyePairIter>> {
        Ok(match kind {
            SourceKind::DjiOsv | SourceKind::Insta360Insv => Box::new(DualStreamFisheyeIter::new_with_options(
                p, crate::decode::HwDecode::Auto, 0, kind.dual_stream_iter_swap(swap_eyes), 0, bd)?),
            // Bit depth must follow the output codec like the dual-stream
            // arm above: the 10-bit arms project from RGBA64LE pairs, and an
            // 8-bit pair there overran `write_texture` (SBS 10-bit exports
            // failed with a wgpu validation error).
            SourceKind::SbsFisheye | SourceKind::KandaoQoocam => Box::new(
                SbsFisheyeIter::new_with_layout(p, crate::decode::HwDecode::Auto, 0, bd, kind.eye_layout())?),
            // Full size, the output codec's depth, the log the clip was shot
            // in (the colour stack's LUT does the display transform).
            SourceKind::BlackmagicRaw => {
                let info = vr180_braw::BrawInfo::probe(p)
                    .map_err(|e| Error::Ffmpeg(format!("braw probe: {e}")))?;
                // `VR180_BRAW_DECODE_SCALE=half|quarter|eighth`: the headless
                // probes' knob (a 12K decode is the probe's bottleneck); an
                // export always decodes at full size.
                let scale = match std::env::var("VR180_BRAW_DECODE_SCALE").ok().as_deref() {
                    Some("half") => vr180_braw::DecodeScale::Half,
                    Some("quarter") => vr180_braw::DecodeScale::Quarter,
                    Some("eighth") => vr180_braw::DecodeScale::Eighth,
                    _ => vr180_braw::DecodeScale::Full,
                };
                // Like the dual-stream kinds: the iterator swaps the halves
                // and the resolvers swap lens_a/lens_b with the same flag.
                let layout = crate::braw_imu::braw_layout(p, &info);
                Box::new(BrawFisheyeIter::new_with_options(
                    p, &info, bd, scale, vr180_braw::DecodeLook::Film, swap_eyes, layout.mono, 1, 0, &braw_color)?)
            }
            // Full size, every frame, camera-linear 16-bit eyes (on the GPU
            // when there is a device).
            SourceKind::X6Raw => {
                let take = crate::x6_raw::X6RawIter::new(
                    p, kind.dual_stream_iter_swap(swap_eyes), false, 1, gpu.clone())?.with_enhanced_frames(raw_enhanced.as_ref());
                // An export takes every frame in order: on Windows the take
                // is read and unpacked ahead of it on a thread of its own
                // (`X6RawIter::with_read_ahead`; `VR180_RAW_READ_AHEAD=0`
                // reads in line, for comparison). The frames are the same.
                let ahead = cfg!(target_os = "windows") && std::env::var("VR180_RAW_READ_AHEAD").as_deref() != Ok("0");
                Box::new(if ahead { take.with_read_ahead() } else { take })
            }
            other => return Err(Error::Ffmpeg(format!(
                "export_fisheye non-fisheye source: {other:?}"))),
        })
    })
}

/// Resolve the DJI OSV IMU for an export, cheapest path first:
///   1. reuse a `preloaded_imu` handed in by the GUI (its preview cache), so a
///      clip already previewed doesn't re-read the (minutes-long) djmd;
///   2. if NOT stabilizing, read only the lens-calib head (fast) — the heavy
///      per-frame quats aren't needed, just the dewarp calibration;
///   3. otherwise read the full IMU (single file, or parse_multi over segments
///      so quats index by absolute frame across a merged recording).
/// Returns `None` for non-OSV or on failure (caller falls back to preset calib).
/// Frame count of one chain segment, from the VIDEO track's own duration
/// (frame-exact; the movie/ffmpeg duration can overhang by the audio
/// track's extra fraction of a frame, which mis-sizes stab tables and
/// shifts quat indices past seams). Falls back to ffmpeg's probe.
fn chain_segment_frames(path: &std::path::Path, fps: f32) -> usize {
    crate::decode::probe_video_duration_via_moov(path).ok()
        .or_else(|| crate::decode::probe_video(path).ok().map(|p| p.duration_sec))
        .map(|d| (d * fps as f64).round() as usize)
        .unwrap_or(0)
}

/// The clip's frame timeline — every video frame's presentation time from
/// the container's sample table (chapter chains rebased like the iterators).
/// It gives each decoded frame its row in the per-frame tables and says how
/// many output slots a frame holds across a hole left by dropped frames.
/// `None` for sources without an MP4 sample table (BRAW, stills); the
/// constant-rate arithmetic then stands, as it did before.
pub(crate) fn export_timeline(cfg: &FisheyeExportConfig) -> Option<crate::frame_timeline::FrameTimeline> {
    let tl = crate::frame_timeline::FrameTimeline::for_clip(cfg.source_kind, &cfg.source_path, &cfg.segments)?;
    if tl.dropped_frames() > 0 {
        tracing::info!(
            "fisheye_export: frame timeline — {}; each frame before a hole is written again to fill it",
            tl.summary()
        );
    } else {
        tracing::info!("fisheye_export: frame timeline — {}", tl.summary());
    }
    Some(tl)
}

// Sizes the per-frame stabilization table (the name the arms know it by).
use crate::frame_timeline::frames_or as timeline_frames_or;

pub(crate) fn resolve_export_imu(cfg: &FisheyeExportConfig) -> Option<vr180_fisheye::DjiOsvImu> {
    if cfg.source_kind == SourceKind::Insta360Insv {
        return resolve_export_insv_imu(cfg);
    }
    if cfg.source_kind == SourceKind::KandaoQoocam {
        return resolve_export_kandao_imu(cfg);
    }
    if cfg.source_kind == SourceKind::BlackmagicRaw {
        return resolve_export_braw_imu(cfg);
    }
    if cfg.source_kind == SourceKind::X6Raw {
        return resolve_export_raw_take_imu(cfg);
    }
    if cfg.source_kind != SourceKind::DjiOsv { return None; }
    if let Some(arc) = &cfg.preloaded_imu {
        // Reuse only if it covers what this export needs: full quats when
        // stabilizing, and for a merged chain, quats spanning ALL segments
        // (the GUI's IMU cache is keyed by path only, so a lone-segment
        // parse could otherwise be reused for a chain export → identity
        // stab past the first seam). 90% tolerance absorbs probe rounding.
        let covers_chain = cfg.segments.len() <= 1 || {
            let total: f64 = cfg.segments.iter()
                .map(|s| crate::decode::probe_video(s)
                    .map(|p| p.duration_sec).unwrap_or(0.0))
                .sum();
            (arc.frame_quats.len() as f64) >= total * cfg.fps as f64 * 0.9
        };
        if !cfg.stabilize || (!arc.frame_quats.is_empty() && covers_chain) {
            return Some((**arc).clone());
        }
        tracing::info!(
            "resolve_export_imu: preloaded IMU doesn't cover the chain \
             ({} quats) — re-reading segments", arc.frame_quats.len());
    }
    if !cfg.stabilize {
        let calib_src = cfg.segments.first().unwrap_or(&cfg.source_path);
        return crate::decode::extract_dji_calib_blob(calib_src).ok()
            .and_then(|b| vr180_fisheye::DjiOsvImu::parse(&b).ok());
    }
    let parsed: Result<vr180_fisheye::DjiOsvImu> = if cfg.segments.len() > 1 {
        let mut blobs = Vec::with_capacity(cfg.segments.len());
        for p in &cfg.segments {
            match crate::decode::extract_dji_meta_stream(p) {
                Ok(b) => blobs.push(b),
                Err(e) => { tracing::warn!("dji meta: {e}"); return None; }
            }
        }
        vr180_fisheye::DjiOsvImu::parse_multi(&blobs)
            .map_err(|e| Error::Ffmpeg(format!("dji parse_multi: {e}")))
    } else {
        crate::decode::extract_dji_meta_stream(&cfg.source_path)
            .and_then(|blob| vr180_fisheye::DjiOsvImu::parse(&blob)
                .map_err(|e| Error::Ffmpeg(format!("dji parse: {e}"))))
    };
    match parsed {
        Ok(imu) => Some(imu),
        Err(e) => { tracing::warn!("dji meta: {e}"); None }
    }
}

/// Insta360: the trailer is small and sits at the file end, so there is no
/// progressive / calib-only split to manage — reuse the GUI's cached IMU when
/// it has what we need, else read the trailer and fuse the raw gyro here.
fn resolve_export_insv_imu(cfg: &FisheyeExportConfig) -> Option<vr180_fisheye::DjiOsvImu> {
    if let Some(arc) = &cfg.preloaded_imu {
        // …built for the SAME view choice: a 3712² clip without its window
        // record is calibrated (and timed) by it, so a copy cached under
        // another choice would export the other mode's geometry.
        if arc.insv_view == cfg.insv_view && (!cfg.stabilize || !arc.frame_quats.is_empty()) {
            return Some((**arc).clone());
        }
    }
    let path = cfg.segments.first().unwrap_or(&cfg.source_path);
    let probe = crate::decode::probe_video(path).ok();
    let (w, h) = probe.as_ref().map(|p| (p.width, p.height)).unwrap_or((3840, 3840));
    let meta = match crate::x6_pair::read_meta(path) {
        Ok(m) => m,
        Err(e) => {
            // No trailer: the generic X6 profile, placed by the recording
            // mode the frame size (and the view choice) names — as the
            // preview does. No gyro, so no stabilization.
            tracing::warn!("insv trailer: {e} — generic X6 lens profile, no stabilization");
            return Some(crate::insv_imu::insv_calib_only(&vr180_fisheye::Insta360Meta::default(), w, h, cfg.insv_view));
        }
    };
    // Frames in the track (its sample table), not duration × fps: a clip
    // with dropped frames has fewer rows than slots.
    let n_frames = crate::frame_timeline::FrameTimeline::nominal_rate(path).ok()
        .map(|r| r.frames).filter(|n| *n > 0)
        .or_else(|| probe.as_ref().map(|p| (p.duration_sec * p.fps as f64).round() as usize))
        .unwrap_or(0);
    Some(if cfg.stabilize {
        crate::insv_imu::build_insv_imu(&meta, cfg.fps, n_frames, w, h, cfg.insv_view)
    } else {
        crate::insv_imu::insv_calib_only(&meta, w, h, cfg.insv_view)
    })
}

/// Raw take: the GUI's cached copy when it has the poses a stabilized
/// export needs, else the take's own files (a calibration string and a
/// gyro CSV — quick to read).
fn resolve_export_raw_take_imu(cfg: &FisheyeExportConfig) -> Option<vr180_fisheye::DjiOsvImu> {
    if let Some(arc) = &cfg.preloaded_imu {
        if !cfg.stabilize || !arc.frame_quats.is_empty() {
            return Some((**arc).clone());
        }
    }
    match crate::x6_raw::open(&cfg.source_path) {
        Ok(index) => Some(crate::x6_raw::build_imu(&index, index.take.width, index.take.height)),
        Err(e) => {
            tracing::warn!("raw take: {e} — no lens calibration from the take");
            None
        }
    }
}

/// Kandao QooCam: the boxes after `moov` are small — reuse the GUI's cached
/// IMU when it has what we need, else read them and fuse the gyro here.
fn resolve_export_kandao_imu(cfg: &FisheyeExportConfig) -> Option<vr180_fisheye::DjiOsvImu> {
    if let Some(arc) = &cfg.preloaded_imu {
        if !cfg.stabilize || !arc.frame_quats.is_empty() {
            return Some((**arc).clone());
        }
    }
    let path = cfg.segments.first().unwrap_or(&cfg.source_path);
    let meta = match vr180_fisheye::kandao::read_kandao_meta(path, cfg.stabilize) {
        Ok(m) => m,
        Err(e) => { tracing::warn!("kandao boxes: {e}"); return None; }
    };
    let probe = crate::decode::probe_video(path).ok();
    let (w, h) = probe.as_ref()
        .map(|p| crate::source_kind::EyeLayout::TopBottom.eye_dims(p.width, p.height))
        .unwrap_or((3840, 3840));
    let n_frames = crate::frame_timeline::FrameTimeline::nominal_rate(path).ok()
        .map(|r| r.frames).filter(|n| *n > 0)
        .or_else(|| probe.as_ref().map(|p| (p.duration_sec * p.fps as f64).round() as usize))
        .unwrap_or(0);
    Some(if cfg.stabilize {
        crate::kandao_imu::build_kandao_imu(&meta, cfg.fps, n_frames, w, h)
    } else {
        crate::kandao_imu::kandao_calib_only(&meta, w, h)
    })
}

/// Blackmagic RAW: reuse the GUI's cached IMU when it has what we need,
/// else read the gyro, the sampled shutter and the metadata through the
/// helper and fuse here. The lens seed is the same everywhere — the image
/// circles of the first frame (`braw_layout`, memoised per clip) + the
/// preset — so a headless export, the GUI preview and auto-align dewarp
/// alike; a calib-only preloaded IMU keeps its lens over a rebuild.
fn resolve_export_braw_imu(cfg: &FisheyeExportConfig) -> Option<vr180_fisheye::DjiOsvImu> {
    if let Some(arc) = &cfg.preloaded_imu {
        // The live view's carrier is built on the probe's clip-level shutter
        // (no per-frame table): good enough to watch, not to export with.
        if !cfg.stabilize || (!arc.frame_quats.is_empty() && !arc.shutter_timing_approx) {
            return Some((**arc).clone());
        }
        if cfg.stabilize && arc.shutter_timing_approx {
            tracing::info!("braw export: the preview's IMU carries the clip-mean shutter — reading the per-frame shutter table");
        }
    }
    let path = cfg.segments.first().unwrap_or(&cfg.source_path);
    let info = match vr180_braw::BrawInfo::probe(path) {
        Ok(i) => i,
        Err(e) => { tracing::warn!("braw info: {e}"); return None; }
    };
    let layout = crate::braw_imu::braw_layout(path, &info);
    let (w, h) = layout.eye_dims(&info);
    let mut imu = if cfg.stabilize {
        match vr180_braw::BrawGyroData::extract(path) {
            Ok(gyro) => {
                let shutters = vr180_braw::BrawShutters::extract(path, crate::braw_imu::shutter_sample_step(info.frame_rate))
                    .unwrap_or_else(|e| { tracing::warn!("braw shutters: {e}"); Default::default() });
                crate::braw_imu::build_braw_imu(&info, &gyro, &shutters, cfg.fps, info.frame_count as usize, w, h, layout.circles)
            }
            Err(e) => { tracing::warn!("braw gyro: {e} — calib only"); crate::braw_imu::braw_calib_only(&info, w, h, layout.circles) }
        }
    } else {
        crate::braw_imu::braw_calib_only(&info, w, h, layout.circles)
    };
    if let Some(arc) = &cfg.preloaded_imu {
        // The GUI's carrier knows the lens the user has been looking at.
        imu.lens_a = arc.lens_a.clone();
        imu.lens_b = arc.lens_b.clone();
    }
    Some(imu)
}

/// The statistics of the clip an export of `cfg` renders by
/// ([`crate::clip_stats`]): the configuration's own where it brings them
/// (the app's, which its preview reads too), else the clip is sampled here,
/// before its first frame. Every frame of the export is then developed and
/// toned alike. A plan with no stage that goes by the picture's statistics
/// needs none.
///
/// `VR180_TONE_PER_FRAME=1` leaves every frame to its own statistics, as a
/// still has them: for comparing the two, never for a clip that is kept.
pub(crate) fn provide_clip_stats(pipeline: &Device, cfg: &mut FisheyeExportConfig, cancel: &AtomicBool) -> Result<()> {
    if std::env::var("VR180_TONE_PER_FRAME").as_deref() == Ok("1") {
        cfg.color_stack.clip_stats = None;
        return Ok(());
    }
    if cfg.color_stack.clip_stats.is_none() && cfg.color_stack.wants_clip_stats() && !cfg.source_kind.is_still() {
        cfg.color_stack.clip_stats = Some(crate::clip_stats::for_clip(pipeline, cfg, cancel)?);
    }
    Ok(())
}

pub fn export_fisheye(
    pipeline: Arc<Device>,
    mut cfg: FisheyeExportConfig,
    progress_cb: impl FnMut(ExportProgress),
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    set_export_path_note(None); // fresh export — no slow-path note yet
    settle_hardware_encoder(&mut cfg, &pipeline);
    // A raw take's enhanced frames: used, and the output sized for them,
    // only where this stretch has some. A larger size that was asked for
    // and is not written is said in the export bar.
    let larger = cfg.raw_enhanced_eye;
    if !cfg.settle_raw_enhanced(cfg.trim_in_s, cfg.trim_out_s) {
        if let Some((w, h)) = larger.filter(|l| *l != (cfg.eye_w, cfg.eye_h)) {
            append_export_path_note(&if cfg.lens_frame == LensFrameOut::Off {
                format!("no enhanced frames for this stretch: written at {} × {} per eye, not {w} × {h}", cfg.eye_w, cfg.eye_h)
            } else {
                // (A lens frame's size is fixed further down: a stabilized
                // one at the take's own size carries its margin.)
                format!("no enhanced frames for this stretch: written at the size picked without them, not {w} × {h} per eye")
            });
        }
    }
    // A reframed view is not VR180 — never tag it as one.
    if cfg.projection.is_reframe() {
        cfg.inject_apmp = false;
        cfg.inject_youtube_vr180 = false;
    }
    if single_eye_source(&cfg) {
        if cfg.spatial.is_some() {
            return Err(Error::Ffmpeg("spatial video needs two eye views — this source holds one".into()));
        }
        // Nothing that sets the eyes against each other applies to one eye.
        cfg.view_adjust = cfg.view_adjust.single_eye();
        cfg.color_stack = cfg.color_stack.single_eye();
    }
    prepare_spatial(&mut cfg)?;
    provide_clip_stats(&pipeline, &mut cfg, &cancel)?;
    // A lens frame: fix its lens before the first frame, and state it in the
    // file once the file is whole (after the audio, which rewrites it). The
    // disc states its own lens the same way.
    let lens_frame = match resolve_lens_frame(&mut cfg)? {
        Some(lens) => Some(lens),
        None => {
            let stereo = !single_eye_source(&cfg);
            resolve_disc_lens(&mut cfg, FISHEYE_OUT_FULL_FOV_DEG as f64 * 0.5, stereo)
        }
    };
    let out = cfg.output_path.clone();
    export_fisheye_inner(pipeline, cfg, progress_cb, cancel)?;
    state_lens_frame(&out, lens_frame)
}

/// State in `out` the projection metadata an export of `cfg` states in its
/// own file: the VR180 flags (stereo or one eye), a lens frame's or a
/// disc's lens, or nothing for a reframed view. For a file put together
/// from several exports of one shape ([`crate::join`]), whose packet copy
/// does not carry what each part's own file said.
pub fn state_export_metadata(mut cfg: FisheyeExportConfig, out: &std::path::Path) -> Result<()> {
    if cfg.projection.is_reframe() {
        cfg.inject_apmp = false;
        cfg.inject_youtube_vr180 = false;
    }
    let (single_eye, lens_frame) = if cfg.source_kind.is_eac() {
        // The decisions of [`export_eac`].
        let lens = match resolve_eac_lens_frame(&mut cfg)? {
            Some(lens) => Some(lens),
            None => resolve_disc_lens(&mut cfg, EAC_LENS_FRAME_HALF_FOV_DEG, true),
        };
        (false, lens)
    } else {
        // Those of [`export_fisheye`], in its order.
        let _ = cfg.settle_raw_enhanced(cfg.trim_in_s, cfg.trim_out_s);
        let single_eye = single_eye_source(&cfg);
        let lens = match resolve_lens_frame(&mut cfg)? {
            Some(lens) => Some(lens),
            None => resolve_disc_lens(&mut cfg, FISHEYE_OUT_FULL_FOV_DEG as f64 * 0.5, !single_eye),
        };
        (single_eye, lens)
    };
    finalize_metadata_for(out, cfg.inject_youtube_vr180, cfg.inject_apmp, single_eye)?;
    state_lens_frame(out, lens_frame)
}

/// The metadata of a fisheye-disc export ([`FisheyeExportProjection::Fisheye`]
/// without a lens frame). A disc is no half-equirect, so the VR180 flags
/// never tag it as one. Where the Apple one was asked for, the file states
/// the disc's own lens instead — a fisheye that spreads `half_fov_deg` evenly
/// over half the frame's side, in the lens family the profile holds
/// ([`crate::lens_frame::LensFrame::equidistant`]) — out to the disc's edge,
/// and an Apple Vision Pro shows every pixel of the disc at its own angle.
/// Returns that lens and whether the frame holds two views (`stereo`); `None`
/// for every other export, which this leaves as it is.
fn resolve_disc_lens(cfg: &mut FisheyeExportConfig, half_fov_deg: f64, stereo: bool) -> Option<(crate::lens_frame::LensFrame, bool)> {
    if cfg.projection != FisheyeExportProjection::Fisheye || cfg.lens_frame != LensFrameOut::Off {
        return None;
    }
    let apple = cfg.inject_apmp;
    cfg.inject_apmp = false;
    cfg.inject_youtube_vr180 = false;
    if !apple {
        return None;
    }
    let Some(frame) = disc_lens(cfg.eye_w, cfg.eye_h, half_fov_deg) else {
        tracing::warn!("fisheye_export: no lens can be stated for a disc of {}x{} — the file gets no projection metadata", cfg.eye_w, cfg.eye_h);
        return None;
    };
    tracing::info!(
        "fisheye_export: equidistant disc of {half_fov_deg}° to its edge over {}x{} — its lens goes in the file for Apple Vision Pro",
        cfg.eye_w, cfg.eye_h,
    );
    Some((frame, stereo))
}

/// The lens a fisheye disc of `half_fov_deg` in a frame of `eye_w × eye_h`
/// states ([`resolve_disc_lens`]): the disc's own equidistant law in the
/// profile's lens family, stated as far as the disc's edge.
fn disc_lens(eye_w: u32, eye_h: u32, half_fov_deg: f64) -> Option<crate::lens_frame::LensFrame> {
    let frame = crate::lens_frame::LensFrame::equidistant(eye_w, eye_h, half_fov_deg)?;
    Some(crate::lens_frame::LensFrame { picture_deg: half_fov_deg as f32, ..frame })
}

/// State the lens of a finished lens-frame export in its file (`lens`: the
/// frame and whether it holds two views; `None` for every other export).
fn state_lens_frame(out: &std::path::Path, lens: Option<(crate::lens_frame::LensFrame, bool)>) -> Result<()> {
    let Some((frame, stereo)) = lens else { return Ok(()) };
    if out.is_file() {
        let lens = frame.apmp();
        crate::spherical_inject::inject_apmp_lens(out, &lens, stereo)?;
        tracing::info!(
            "fisheye_export: lens frame stated in the file — {}x{} per view, focal {:.2} px, xi {:.5}, k1 {:.5}, k2 {:.5}, to {:.0}°, {}",
            lens.width, lens.height, lens.focal, lens.xi, lens.k1, lens.k2, lens.limit_deg,
            if stereo { "two views side by side" } else { "one view" },
        );
    }
    Ok(())
}

/// One eye's frame in the source, pixels — what the export's decoders report
/// as their `eye_dims` — without opening one.
fn source_eye_dims(cfg: &FisheyeExportConfig) -> Result<(u32, u32)> {
    let path = cfg.segments.first().unwrap_or(&cfg.source_path);
    if cfg.source_kind == SourceKind::BlackmagicRaw {
        let info = vr180_braw::BrawInfo::probe(path).map_err(|e| Error::Ffmpeg(format!("braw info: {e}")))?;
        return Ok(crate::braw_imu::braw_layout(path, &info).eye_dims(&info));
    }
    let probe = crate::decode::probe_video(path)?;
    Ok(if cfg.source_kind.is_single_stream_pair() {
        cfg.source_kind.eye_layout().eye_dims(probe.width, probe.height)
    } else {
        (probe.width, probe.height)
    })
}

/// How far a rotation (row-major) turns the forward axis, degrees: by that
/// much, at most, it moves a ray's angle off the axis.
fn axis_tilt_deg(m: &[f32; 9]) -> f32 {
    m[8].clamp(-1.0, 1.0).acos().to_degrees()
}

/// What a lens frame's picture may be turned by with the stabilizer off, on
/// top of the view adjust, degrees: the lenses' mounts and the rounding of
/// the sources' own reach.
const LENS_FRAME_PICTURE_SLACK_DEG: f32 = 2.0;

/// The frame of a lens-frame export, sized for the export. A stabilized
/// frame carries a margin for the picture the stabilizer shifts
/// (`lens_frame::STABILIZER_MARGIN`), the same for every clip; a frame of a
/// size that was asked for (`reduced_to`: a reduced copy, a frame held to an
/// encoder's limit, a size of a raw take's enhanced frames, see
/// [`lens_frame_request`]) keeps its size and holds the wider field at a
/// smaller scale. With
/// the stabilizer off the picture stays where the source's is: the frame's
/// lens is then stated only as far as `reach_deg`, the last angle the source
/// has a picture at, and what the view adjust turns it by.
///
/// An error for a lens whose image does not hold the frame
/// ([`LensFrame::reaches_its_corner`](crate::lens_frame::LensFrame::reaches_its_corner)).
fn size_lens_frame(
    frame: crate::lens_frame::LensFrame,
    stabilized: bool,
    view_adjust: &crate::panomap::ViewAdjust,
    reduced_to: Option<(u32, u32)>,
    reach_deg: f32,
) -> Result<crate::lens_frame::LensFrame> {
    let sized = if !stabilized {
        let (v_l, v_r) = view_adjust.per_eye_matrices();
        let turned = axis_tilt_deg(&v_l).max(axis_tilt_deg(&v_r));
        crate::lens_frame::LensFrame { picture_deg: reach_deg + turned + LENS_FRAME_PICTURE_SLACK_DEG, ..frame }
    } else {
        let m = frame.margin_px();
        let grown = frame.with_stabilizer_margin();
        let held = match reduced_to {
            Some((w, h)) => grown.fitted(w, h),
            None => grown,
        };
        tracing::info!(
            "fisheye_export: stabilized lens frame — {} px added at each border of {}x{}: {}x{} per view{}",
            m, frame.width, frame.height, held.width, held.height,
            if reduced_to.is_some() { " (a frame of a size asked for: it keeps that size, the picture is scaled)" } else { "" },
        );
        held
    };
    if !sized.reaches_its_corner() {
        return Err(Error::Ffmpeg("this source's lens cannot be written as a lens frame of this size — export it as VR180".into()));
    }
    Ok(sized)
}

/// What a lens-frame export that asks for `asked` pixels per eye makes of a
/// source whose eye is `src`: the size the frame is built at, and the size
/// the stabilized frame is held to ([`size_lens_frame`]'s `reduced_to`).
///
/// - The recording's own size: the frame as recorded (plus the stabilizer's
///   margin).
/// - A smaller size: a reduced copy, which keeps that size when stabilized.
/// - A LARGER size is never an enlargement. It says how large the stabilized
///   frame may be: the recorded frame with its margin where that fits, else
///   scaled into the size asked for. (An encoder with a frame limit: NVENC
///   takes 8192 pixels a side, and a 3840² eye with its margin is 4224².)
///   Without stabilization it is the recorded frame.
/// - A larger size asked of a source whose pictures are larger than its frame
///   (`enhanced`: a raw take read from the frames a raw converter enhanced)
///   is the size of the frame: those pictures hold what a frame of the
///   recording's own size cannot, so the frame is drawn at the size asked
///   for, and keeps it when stabilized, as a reduced copy does.
fn lens_frame_request(asked: (u32, u32), src: (u32, u32), stabilized: bool, enhanced: bool) -> ((u32, u32), Option<(u32, u32)>) {
    if asked.0.min(asked.1) > src.0.min(src.1) {
        if enhanced {
            return (asked, Some(asked));
        }
        let (gw, gh) = crate::lens_frame::stabilized_dims(src.0, src.1);
        (src, (stabilized && (gw > asked.0 || gh > asked.1)).then_some(asked))
    } else {
        (asked, (asked.0.min(asked.1) < src.0.min(src.1)).then_some(asked))
    }
}

/// The per-eye size of the frame a lens-frame export writes, from what
/// [`lens_frame_request`] makes of the size asked for: the frame it is built
/// at, with the stabilizer's margin when stabilized, or the size a
/// stabilized frame is held to. ([`size_lens_frame`] sizes the lens itself
/// by the same rule.)
fn lens_frame_written(asked: (u32, u32), src: (u32, u32), stabilized: bool, enhanced: bool) -> (u32, u32) {
    let (base, held) = lens_frame_request(asked, src, stabilized, enhanced);
    match (stabilized, held) {
        (false, _) => base,
        (true, Some(size)) => size,
        (true, None) => crate::lens_frame::stabilized_dims(base.0, base.1),
    }
}

/// The per-eye size of the frame an export of `cfg` writes, known without
/// opening its source: what [`export_fisheye`] and [`export_eac`] settle
/// before their first frame. `cfg.eye_w × eye_h` is what was asked for; a
/// raw take read from its enhanced frames (`enhanced`: what
/// [`FisheyeExportConfig::settle_raw_enhanced`] finds, which the caller
/// has looked up or decided) takes the size picked for those, and a lens
/// frame is then sized against the recording's own eye (`src_eye`, pixels:
/// one eye of the source's frame, the side of a `.360` clip's cross).
///
/// For a caller that has to know the frames of several exports before any
/// of them runs: the parts of a joined file ([`crate::join::planned_part`]).
pub fn written_eye_dims(cfg: &FisheyeExportConfig, src_eye: (u32, u32), enhanced: bool) -> (u32, u32) {
    let enhanced = enhanced && cfg.source_kind.is_raw_video() && cfg.raw_enhanced_dir.is_some();
    let asked = cfg.raw_enhanced_eye.filter(|_| enhanced).unwrap_or((cfg.eye_w, cfg.eye_h));
    match cfg.lens_frame {
        LensFrameOut::Off => asked,
        LensFrameOut::FromSource => lens_frame_written(asked, src_eye, cfg.stabilize, enhanced),
        LensFrameOut::Resolved(frame) => (frame.width, frame.height),
    }
}

/// A lens-frame export ([`LensFrameOut::FromSource`]): derive the frame's
/// lens from the source's lens record and put it in `cfg` for the projection
/// ([`resolve_calib_pair`]). Returns the lens and whether the frame holds two
/// views; `None` for every other export.
///
/// The VR180 metadata flags are cleared: a lens frame is not a half-equirect,
/// and the file gets its own metadata from [`export_fisheye`].
pub(crate) fn resolve_lens_frame(cfg: &mut FisheyeExportConfig) -> Result<Option<(crate::lens_frame::LensFrame, bool)>> {
    if cfg.lens_frame == LensFrameOut::Off {
        return Ok(None);
    }
    if cfg.projection != FisheyeExportProjection::Fisheye || cfg.spatial.is_some() {
        return Err(Error::Ffmpeg("a lens frame is written by the fisheye projection, as a side-by-side or single-view frame".into()));
    }
    // The source's lenses alone: no gyro is read for this.
    let mut lenses_only = cfg.clone();
    lenses_only.stabilize = false;
    lenses_only.lens_frame = LensFrameOut::Off;
    let (src_w, src_h) = source_eye_dims(cfg)?;
    let imu = resolve_export_imu(&lenses_only);
    let (left, right) = resolve_calib_pair(&lenses_only, src_w, src_h, imu.as_ref());
    let mono = single_eye_source(cfg);
    let sources: Vec<&FisheyeCalib> = if mono { vec![&left] } else { vec![&left, &right] };
    // A raw take read from its enhanced frames ([`FisheyeExportConfig::settle_raw_enhanced`]
    // keeps the folder only where the stretch has some): its pictures are
    // larger than the frame `source_eye_dims` names.
    let enhanced = cfg.source_kind.is_raw_video() && cfg.raw_enhanced_dir.is_some();
    let ((base_w, base_h), reduced) = lens_frame_request((cfg.eye_w, cfg.eye_h), (src_w, src_h), cfg.stabilize, enhanced);
    let frame = crate::lens_frame::LensFrame::from_sources(&sources, base_w, base_h).ok_or_else(|| Error::Ffmpeg(
        "no lens frame can be made for this source (a file that is already VR180 has no lens) — export it as VR180".into()))?;
    for (eye, c) in ["left", "right"].iter().zip(&sources) {
        tracing::info!(
            "fisheye_export: lens frame from the {eye} source lens — focal {:.2} / {:.2} px, xi {:.5}, k [{:.6}, {:.6}, {:.6}, {:.6}, {:.6}] over {}x{}",
            c.fx, c.fy, c.xi, c.k[0], c.k[1], c.k[2], c.k[3], c.k5, c.src_w, c.src_h,
        );
    }
    // The last angle a source has a picture at: where its frame ends.
    let reach = sources.iter().map(|c| c.with_frame_edge().theta_max.to_degrees()).fold(0.0_f32, f32::max);
    let frame = size_lens_frame(frame, cfg.stabilize, &cfg.view_adjust, reduced, reach)?;
    cfg.eye_w = frame.width;
    cfg.eye_h = frame.height;
    cfg.lens_frame = LensFrameOut::Resolved(frame);
    cfg.inject_apmp = false;
    cfg.inject_youtube_vr180 = false;
    Ok(Some((frame, !mono)))
}

fn export_fisheye_inner(
    pipeline: Arc<Device>,
    cfg: FisheyeExportConfig,
    mut progress_cb: impl FnMut(ExportProgress),
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    let mono = single_eye_source(&cfg);
    tracing::info!(
        "fisheye_export: {} → {} ({}x{}{} @ {:.2} fps, {} kbps, {}-bit)",
        cfg.source_path.display(), cfg.output_path.display(),
        if mono { cfg.eye_w } else { cfg.eye_w * 2 }, cfg.eye_h,
        if mono { ", one eye" } else { "" }, cfg.fps, cfg.bitrate_kbps, cfg.bit_depth,
    );

    // ── Fast path: zero-copy OSV → P010 → VT (macOS, 10-bit) ──────
    // On macOS with VT encode + 10-bit + OSV source, we can stay on
    // the GPU end-to-end: VT-decoded P010 IOSurfaces are wrapped as
    // wgpu textures, fed straight into a YCbCr→RGB-baked projection
    // shader, then composed into the P010 encode IOSurface for VT.
    // No swscale, no `av_hwframe_transfer_data`, no CPU→GPU upload.
    #[cfg(target_os = "macos")]
    {
        // VT-HEVC and VT-ProRes both consume our CVPixelBuffers through the
        // same AV_PIX_FMT_VIDEOTOOLBOX hw-frames mechanism — ProRes encode
        // is Apple's hardware ProRes engine, fed the P010 IOSurface
        // directly (its supported sw-format list includes p010le).
        let on_macos_vt = matches!(
            cfg.encoder,
            EncoderBackend::VideoToolbox | EncoderBackend::ProResVideoToolbox
        );
        // Zero-copy P010 decode → projection supports both half-equirect
        // and the stabilized-fisheye output. BOTH 8-bit and 10-bit H.265
        // output take this path: the OSV source is always 10-bit HEVC, so
        // VT decodes P010 regardless of the chosen output depth, and only
        // the final encode differs (P010 Main10 vs BGRA Main / ProRes).
        // This means 8-bit no longer pays the CPU-roundtrip decode the
        // general path uses (download → swscale → re-upload per frame),
        // which made 8-bit export slower than 10-bit.
        // Handles a merged recording too: the zero-copy iterator chains its
        // segments internally (new_segmented), so denoise + stab stay on the
        // fast GPU path across seams instead of dropping to the portable loop.
        // Generic SBS rides this path too (single VT stream, whole-frame
        // IOSurface sampled per eye in place). NB `cfg.bit_depth` above is the
        // OUTPUT depth and says NOTHING about the source — the SOURCE refusals
        // (codec, 4:2:0, 8/10-bit) live in `VtSharedSbsIter::new`, which
        // takes 8-bit NV12 and 10-bit P010 alike. Denoise is excluded because
        // `DenoisingZeroCopyIter::new` takes a `ZeroCopyDualStreamFisheyeIter`
        // by value; multi-segment because `new_segmented` is dual-stream-only
        // and a merged SBS would silently export just segment 0.
        let sbs_zero_copy_ok = cfg.source_kind.is_single_stream_pair()
            && cfg.segments.len() <= 1
            && cfg.denoise_strength <= 0.0;
        let can_zero_copy_decode = (cfg.source_kind.is_dual_stream() || sbs_zero_copy_ok)
            && on_macos_vt
            && (cfg.bit_depth == 10 || cfg.bit_depth == 8);
        // NB: denoise (cfg.denoise_strength > 0) STAYS on this fast path for
        // DUAL-STREAM sources — the zero-copy export denoises the P010
        // IOSurfaces on the GPU via DenoisingZeroCopyIter, with no CPU bounce
        // (≈3× faster than dropping to the portable readback path).
        if can_zero_copy_decode {
            // For SBS the open can legitimately fail (8-bit / ProRes / no VT),
            // so probe it HERE and fall through to the portable loop on Err —
            // never `?`, which would abort an otherwise-valid export.
            let sbs_iter = if sbs_zero_copy_ok {
                match crate::fisheye_decode::VtSharedSbsIter::new_with_layout(
                    &cfg.source_path, cfg.source_kind.eye_layout()) {
                    Ok(it) => Some(it),
                    Err(e) => {
                        tracing::info!(
                            "fisheye_export: macOS zero-copy SBS unavailable ({e}) \
                             — portable path");
                        None
                    }
                }
            } else { None };
            if !sbs_zero_copy_ok || sbs_iter.is_some() {
                return export_fisheye_osv_zerocopy_p010(
                    pipeline, cfg, &mut progress_cb, cancel, sbs_iter,
                );
            }
        }
    }

    // ── Fast path: GPU-resident OSV → CUDA → NVENC (Windows, default) ────
    // The full zero-copy-encode path — keeps the frame in VRAM and feeds NVENC
    // via CUDA, no CPU readback. ~1.5× the readback path at 8K (reaches the
    // NVENC hardware ceiling, ~36 fps). Default for NVENC + 10-bit + HalfEquirect
    // + Vulkan + P010; set VR180_NO_GPU_RESIDENT to force the readback path.
    // ANY failure (setup or mid-stream) falls through to the readback path, so
    // enabling it by default is strictly safe.
    #[cfg(target_os = "windows")]
    let machine = Machine::of(&pipeline);
    #[cfg(target_os = "windows")]
    let arms = fisheye_arms(ArmAsk::of(&cfg, mono), machine);
    #[cfg(target_os = "windows")]
    tracing::info!(
        "fisheye_export dispatch probe: src={:?} enc={:?} bd={} proj={:?} {machine:?} {arms:?}",
        cfg.source_kind, cfg.encoder, cfg.bit_depth, cfg.projection,
    );

    #[cfg(target_os = "windows")]
    {
        if arms.gpu_resident {
            let swap = cfg.source_kind.dual_stream_iter_swap(cfg.fisheye_swap_eyes);
            let ctx = crate::interop_windows::VulkanImportCtx::from_wgpu(
                &pipeline.adapter, &pipeline.device,
            );
            // Merged (auto-merge) recordings ride the same arm via the
            // segment-chaining iterator — they used to be gated off onto
            // the portable loop (~2 fps vs ~35 fps, the "hardware accel is
            // slow" report).
            let iter = crate::fisheye_decode::SegmentedD3d11SharedDualStreamIter::new(
                &cfg.segments, swap, u32::MAX, u32::MAX,
                ctx.as_ref().and_then(crate::interop_windows::vulkan_device_luid),
            );
            match (ctx, iter) {
                (Some(ctx), Ok(iter)) => {
                    tracing::info!("fisheye_export: GPU-RESIDENT NVENC(CUDA) path ENGAGED");
                    match export_fisheye_osv_gpu_resident(
                        Arc::clone(&pipeline), cfg.clone(), ctx, iter, &mut progress_cb, Arc::clone(&cancel),
                    ) {
                        Ok(()) => return Ok(()),
                        Err(e) => tracing::warn!(
                            "fisheye_export: GPU-resident path failed ({e}) — \
                             falling back to the readback path"
                        ),
                    }
                }
                (c, i) => tracing::warn!(
                    "fisheye_export: GPU-resident unavailable (vulkan_ctx={}, iter_ok={}) — \
                     falling through to readback path", c.is_some(), i.is_ok()
                ),
            }
        }
    }

    // ── Fast path: zero-copy OSV → d3d11va → Vulkan → libx265 (Windows) ──
    // GPU-resident decode: NVDEC (d3d11va) decodes the dual HEVC P010
    // streams, a D3D11 compute shader converts each eye P010→RGBA16 at
    // native res (no downscale), and the texture is imported into wgpu via
    // VK_KHR_external_memory_win32 — exactly the preview's zero-copy front
    // end. From there it's the same RS-aware KB projection + 16-bit color
    // stack + SBS compose, then RGB48 readback → libx265 (the portable
    // path's encoder tail). What we save vs the portable path: the per-frame
    // swscale P010LE→RGBA64LE + CPU upload of the 3840² dual stream.
    //
    // Scope: OSV + (libx265 | nvenc | prores_ks) + either projection +
    // Vulkan + P010. ProRes rides this arm too: `wants_p010()` is false for
    // it, so the encode thread takes the RGBA64 feed (readback → swscale →
    // prores_ks / prores_ks_vulkan) — pipelined across the decode / GPU /
    // encode threads instead of the serial portable loop (~4x at 8K, more
    // with the Vulkan GPU encoder). Anything else (non-OSV, DX12, no P010)
    // — or the `VR180_EXPORT_FORCE_CPU` escape hatch — falls through to the
    // portable readback path below, untouched. Covers Fisheye too (parity
    // with the macOS p010 path) so libx265 / 8-bit / GPU-resident-fallback
    // fisheye exports keep RS + the zero-copy decode instead of dropping to
    // the portable path.
    #[cfg(target_os = "windows")]
    {
        // Generic SBS (plain .mp4/.mov) rides this arm too since 2.5.x: a
        // single-stream d3d11va iterator shares the WHOLE converted frame
        // and the arm splits the halves with two GPU copies — same
        // projection/color/encode tails. Single-segment only (generic
        // files don't chain). Which exports take the arm: `fisheye_arms`.
        if arms.zero_copy {
            let ctx = crate::interop_windows::VulkanImportCtx::from_wgpu(
                &pipeline.adapter, &pipeline.device,
            );
            // The d3d11va decoder must land on the SAME adapter wgpu chose.
            let luid = ctx.as_ref()
                .and_then(crate::interop_windows::vulkan_device_luid);
            let iter = if cfg.source_kind.is_single_stream_pair() {
                crate::fisheye_decode::D3d11SharedSbsIter::new_with_layout(
                    &cfg.source_path, u32::MAX, u32::MAX, luid, cfg.source_kind.eye_layout())
                    .map(crate::fisheye_decode::ZcFisheyeSource::Sbs)
            } else {
                // OSV swap-by-default ⊕ user override (matches preview + CPU
                // path). u32::MAX work dims → the iter clamps to native, so
                // the D3D11 P010→RGBA16 convert is 1:1 (full-res export, no
                // quality loss). Merged recordings chain through the
                // segmented iterator.
                let swap = cfg.source_kind.dual_stream_iter_swap(cfg.fisheye_swap_eyes);
                crate::fisheye_decode::SegmentedD3d11SharedDualStreamIter::new(
                    &cfg.segments, swap, u32::MAX, u32::MAX, luid,
                ).map(crate::fisheye_decode::ZcFisheyeSource::Dual)
            };
            match (ctx, iter) {
                (Some(ctx), Ok(iter)) => {
                    tracing::info!(
                        "fisheye_export: ZERO-COPY d3d11va→Vulkan export path ENGAGED \
                         (native-res P010, no CPU download/swscale)"
                    );
                    return export_fisheye_osv_zerocopy_d3d11(
                        pipeline, cfg, ctx, iter, &mut progress_cb, cancel,
                    );
                }
                (c, i) => {
                    tracing::warn!(
                        "fisheye_export: zero-copy unavailable (vulkan_ctx={}, \
                         d3d11va_iter_ok={}) — falling back to CPU readback path",
                        c.is_some(), i.is_ok()
                    );
                    set_export_path_note(Some(
                        // Say WHY: on a small card the usual cause is the
                        // VRAM pre-flight declining, not a broken driver.
                        crate::interop_windows::hw_decode_decline_reason()
                            .map(|r| format!("CPU export path — {r}"))
                            .unwrap_or_else(|| "CPU export path — GPU decode init failed".into())));
                }
            }
        } else if let Some(reason) = arms.portable_note {
            // Landed on the portable serial loop — say WHY (the user-visible
            // symptom is just "export is slow with the GPU idle"). Not for a
            // raw take: it has no video decoder to keep on the GPU, and this
            // loop is its path on every platform (frames unpacked on the CPU,
            // demosaiced, projected and graded on the GPU), not a fallback.
            set_export_path_note(Some(format!("CPU export path — {reason}")));
        }
    }

    // ── Open the right iterator ───────────────────────────────────
    // Export always passes max_decode_side=0 (no cap) so we get the
    // source's native fisheye resolution. The preview path is the
    // only consumer that caps to MAX_DECODE_SIDE for real-time fps.
    // The noise filter takes frames in memory. A raw take normally keeps its
    // eyes on the GPU (the demosaic's output): with the filter on it is opened
    // without the device and hands them over in memory instead.
    #[cfg(target_os = "macos")]
    let denoising = cfg.denoise_strength > 0.0 && crate::vt_denoise::is_supported();
    #[cfg(not(target_os = "macos"))]
    let denoising = false;
    let source_gpu = (!(denoising && cfg.source_kind.is_raw_video())).then(|| pipeline.clone());
    #[allow(unused_mut)]
    let mut decoder: Box<dyn FisheyePairIter> = if cfg.segments.len() > 1 {
        // Merged recording: chain the segments into one continuous timeline
        // (the IMU is aggregated the same way below, so stab indexes by
        // absolute frame across the whole export).
        // VIDEO-track duration: these boundaries feed the pts rebase and
        // the stab quat index — the movie duration's audio overhang lags
        // stab by a frame past each seam.
        let durations: Vec<f64> = cfg.segments.iter()
            .map(|p| crate::decode::probe_video_duration_via_moov(p).ok()
                .or_else(|| crate::decode::probe_video(p).ok().map(|pr| pr.duration_sec))
                .unwrap_or(0.0))
            .collect();
        tracing::info!(
            "fisheye_export: {} segments, {:.1}s total — SegmentedFisheyeIter",
            cfg.segments.len(), durations.iter().sum::<f64>());
        Box::new(SegmentedFisheyeIter::new(
            &cfg.segments, &durations,
            fisheye_export_opener(cfg.source_kind, cfg.fisheye_swap_eyes, cfg.bit_depth, cfg.braw_color.clone(), source_gpu.clone(), cfg.raw_enhanced()))?)
    } else {
        let mut open = fisheye_export_opener(cfg.source_kind, cfg.fisheye_swap_eyes, cfg.bit_depth, cfg.braw_color.clone(), source_gpu.clone(), cfg.raw_enhanced());
        open(&cfg.source_path)?
    };
    // A raw take read from its enhanced frames: each frame is a picture to
    // decode and the eyes are larger, which the export bar says.
    if cfg.source_kind.is_raw_video() && cfg.raw_enhanced_dir.is_some() {
        let (w, h) = decoder.eye_dims();
        // Larger than the take's own frame (3840² for a path that names none).
        let own = crate::x6_raw::describe(&cfg.source_path).map_or(vr180_fisheye::x6b::EYE_SIDE as u32, |take| take.width);
        if w > own {
            append_export_path_note(&format!("frames from the enhanced DNGs, {w} × {h} per eye"));
        }
    }

    // ── Temporal noise reduction (macOS VideoToolbox) ────────────
    // Source-domain denoise, before projection — matches the Python app.
    // Wraps the iterator so each eye's frames stream through the in-process
    // VTTemporalNoiseFilter. The zero-copy decode paths above are already
    // gated off when `denoise_strength > 0`, so we always have CPU frames
    // here. Frame count/order are preserved, so stab + audio stay aligned.
    #[cfg(target_os = "macos")]
    if cfg.denoise_strength > 0.0 {
        if crate::vt_denoise::is_supported() {
            match crate::fisheye_decode::DenoisingFisheyeIter::new(decoder, cfg.denoise_strength) {
                Ok(d) => {
                    tracing::info!(
                        "fisheye_export: temporal NR ENGAGED (strength={:.2})",
                        cfg.denoise_strength
                    );
                    // A raw take's eyes are camera-linear: they pass the
                    // filter white-balanced and on a logarithmic curve, and
                    // go back on the GPU after it, where a raw take's frames
                    // are developed from (a view other than the half-equirect
                    // takes its reference frame from the pair's textures: a
                    // pair left in memory was developed without one, and its
                    // tone and colour came out unlike the preview's).
                    decoder = if cfg.source_kind.is_raw_video() {
                        Box::new(crate::fisheye_decode::CameraEyeUploader::new(
                            Box::new(d.with_linear_source(crate::x6_raw::BAYER.neutral)), pipeline.clone()))
                    } else {
                        Box::new(d)
                    };
                }
                Err(e) => {
                    return Err(Error::Ffmpeg(format!("denoise init failed: {e}")));
                }
            }
        } else {
            tracing::warn!(
                "fisheye_export: denoise requested but VTTemporalNoiseFilter \
                 unsupported on this machine — exporting without NR"
            );
            // `decoder` was moved into the match arm only on the Ok path; on
            // this branch it's untouched and still bound.
        }
    }

    // The clip's length in output frames (duration × nominal fps, holes
    // included). A chain adds up its segments, each rounded on its own.
    let clip_slots = if cfg.segments.len() > 1 {
        cfg.segments.iter()
            .map(|p| chain_segment_frames(p, cfg.fps))
            .sum::<usize>().max(1)
    } else {
        crate::decode::probe_video(&cfg.source_path)
            .map(|p| (p.duration_sec * p.fps as f64).round() as usize)
            .unwrap_or(0).max(1)
    };
    run_fisheye_frames(
        &pipeline, &cfg, "fisheye_export", decoder, clip_slots,
        |video_tmp, sbs_w, sbs_h, readout_s| open_portable_sink(&cfg, video_tmp, sbs_w, sbs_h, readout_s),
        &mut progress_cb, &cancel,
    )
}

// ── One frame loop for the fisheye exports ─────────────────────────────
//
// The arms differ in where a frame comes from (pictures in memory from the
// portable decoders; decoded surfaces already on the GPU) and in where it
// goes (a surface of the hardware encoder; a readback). What happens to a
// frame between the two is the same, and is `run_fisheye_frames`.

/// Where a fisheye export's frames go once both eyes are projected.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameSink {
    /// An 8-bit BGRA surface of the hardware encoder (macOS).
    BgraSurface,
    /// A 10-bit surface of the hardware encoder (macOS): P210 (true 4:2:2)
    /// for ProRes, P010 for HEVC Main10 and for the MV-HEVC encoder.
    WideSurface { p210: bool },
    /// Read back from the GPU and handed to the encoder as packed RGB, at
    /// the export's bit depth.
    Readback,
}

/// One decoded frame of a fisheye source, however its eyes are held.
trait EyeFrame {
    fn pts_s(&self) -> f64;

    /// Both eyes projected at 8 bits a channel, for a frame held as 8-bit
    /// pictures. `None` for a frame that is not: its eyes come from
    /// [`Self::project_16`] whatever the output's depth.
    fn project_8(&self, pipeline: &Device, job: &EyeJob) -> Option<Result<(wgpu::Texture, wgpu::Texture)>>;

    /// Both eyes projected at 16 bits a channel.
    fn project_16(&self, pipeline: &Device, job: &EyeJob) -> Result<(wgpu::Texture, wgpu::Texture)>;

    /// The colour plan this frame's 16-bit eyes are graded with: `plan`, or,
    /// for a frame of a raw source written in a view other than the
    /// half-equirect, `plan` with the frame's reference
    /// ([`plan_with_raw_reference`]).
    fn develop_plan<'a>(
        &self, _pipeline: &Device, plan: &'a ColorStackPlan, _job: &EyeJob,
    ) -> Result<std::borrow::Cow<'a, ColorStackPlan>> {
        Ok(std::borrow::Cow::Borrowed(plan))
    }
}

/// Where the frames of a fisheye export come from.
trait FrameFeed {
    type Frame: EyeFrame;

    /// One eye's size in the source.
    fn feed_dims(&self) -> (u32, u32);
    fn feed_seek(&mut self, t_s: f64) -> Result<()>;
    fn pull(&mut self, pipeline: &Device) -> Result<Option<Self::Frame>>;
}

/// The portable decoders: both eyes as pictures in memory.
impl FrameFeed for Box<dyn FisheyePairIter> {
    type Frame = FisheyePair;

    fn feed_dims(&self) -> (u32, u32) { self.eye_dims() }
    fn feed_seek(&mut self, t_s: f64) -> Result<()> { self.seek(t_s) }
    fn pull(&mut self, _pipeline: &Device) -> Result<Option<FisheyePair>> { self.next_pair() }
}

impl EyeFrame for FisheyePair {
    fn pts_s(&self) -> f64 { self.pts_s }

    /// Upload slots 10 / 11: an export's own, apart from the preview's 0 / 1
    /// and a still's 20 / 21. A pair of one eye says so itself.
    fn project_8(&self, pipeline: &Device, job: &EyeJob) -> Option<Result<(wgpu::Texture, wgpu::Texture)>> {
        Some(EyeJob { mono: self.single_eye(), ..*job }.project_bytes_8(pipeline, &self.left, &self.right, (10, 11)))
    }

    fn project_16(&self, pipeline: &Device, job: &EyeJob) -> Result<(wgpu::Texture, wgpu::Texture)> {
        project_pair_16(pipeline, self, job)
    }

    fn develop_plan<'a>(
        &self, pipeline: &Device, plan: &'a ColorStackPlan, job: &EyeJob,
    ) -> Result<std::borrow::Cow<'a, ColorStackPlan>> {
        plan_with_raw_reference(pipeline, plan, self, job)
    }
}

/// The macOS zero-copy decoders: decoded surfaces, wrapped as textures.
#[cfg(target_os = "macos")]
impl FrameFeed for crate::fisheye_decode::ZcDecoder {
    type Frame = crate::fisheye_decode::ZcMacFrame;

    fn feed_dims(&self) -> (u32, u32) { self.eye_dims() }
    fn feed_seek(&mut self, t_s: f64) -> Result<()> { self.seek(t_s) }
    fn pull(&mut self, pipeline: &Device) -> Result<Option<Self::Frame>> { self.next_frame(&pipeline.device) }
}

#[cfg(target_os = "macos")]
impl EyeFrame for crate::fisheye_decode::ZcMacFrame {
    fn pts_s(&self) -> f64 { crate::fisheye_decode::ZcMacFrame::pts_s(self) }

    fn project_8(&self, _pipeline: &Device, _job: &EyeJob) -> Option<Result<(wgpu::Texture, wgpu::Texture)>> {
        None
    }

    /// Each eye straight from the planes of its decoded surface
    /// ([`EyeJob::project_planes`]). Per-row rolling-shutter correction
    /// works on the source ray, so it is the same for both output
    /// projections.
    fn project_16(&self, pipeline: &Device, job: &EyeJob) -> Result<(wgpu::Texture, wgpu::Texture)> {
        use crate::fisheye_decode::ZcMacFrame;
        match self {
            // Dual-stream: each eye has its own surface. (A single-eye
            // source: the one eye is the frame, as the job says.)
            ZcMacFrame::Pair(pair) => job.project_planes(
                pipeline,
                (&pair.left_y.texture, &pair.left_uv.texture),
                (&pair.right_y.texture, &pair.right_uv.texture),
            ),
            // Generic SBS: the kernels sample each eye IN PLACE from the
            // whole-frame planes, one eye per dispatch. `src_x0` / `src_y0`
            // select the eye's sub-rectangle and every tap is clamped to it
            // (see fisheye_project.wgsl), so nothing bleeds across the
            // seam. No resolve, no split: at 8K that was a 268 MB
            // whole-frame RGBA16 plus two 134 MB halves per frame. NO eye
            // swap: the halves are already in L|R frame order, matching the
            // CPU `SbsFisheyeIter` and the Windows SBS arm.
            ZcMacFrame::Sbs(f) => {
                let (cal_l, cal_r) = {
                    let (mut l, mut r) = (job.calib_left, job.calib_right);
                    let (lx, ly) = f.eye_origin(0);
                    let (rx, ry) = f.eye_origin(1);
                    l.src_x0 = lx as f32; l.src_y0 = ly as f32;
                    r.src_x0 = rx as f32; r.src_y0 = ry as f32;
                    l.yuv_range = f.yuv_range;
                    r.yuv_range = f.yuv_range;
                    l.yuv_mat = f.yuv_mat;
                    r.yuv_mat = f.yuv_mat;
                    (l, r)
                };
                let planes = (&f.frame_y.texture, &f.frame_uv.texture);
                // Both halves of the frame, always: such a source has two eyes.
                EyeJob { calib_left: cal_l, calib_right: cal_r, mono: false, ..*job }.project_planes(pipeline, planes, planes)
            }
        }
    }
}

/// The portable loop's encoder and where its frames go. On macOS with
/// VideoToolbox the encoder takes surfaces the GPU writes (8-bit BGRA for
/// HEVC Main, P010 for Main10 and for the MV-HEVC encoder of a spatial
/// export, P210 for ProRes); everything else is a readback.
///
/// A frame size VideoToolbox refuses (Apple's hardware ProRes engine stops
/// at 8192×4096, and a 12K BRAW's native SBS frame is 12288×6144, while
/// its HEVC encoder takes 16384×8192) drops to the readback with the
/// software encoder of the same codec (`prores_ks` / `libx265`).
///
/// `readout_s`: the sensor readout the per-row correction runs with, when
/// it is on (for the log).
fn open_portable_sink(
    cfg: &FisheyeExportConfig,
    video_tmp: &std::path::Path,
    sbs_w: u32,
    sbs_h: u32,
    readout_s: Option<f32>,
) -> Result<(ExportEncoder, FrameSink)> {
    let on_macos_vt = cfg!(target_os = "macos")
        && matches!(cfg.encoder,
            EncoderBackend::VideoToolbox | EncoderBackend::ProResVideoToolbox);
    // Mutable for the fallbacks; the arms that reassign are macOS-only.
    #[allow(unused_mut)]
    let mut is_prores_vt = cfg.encoder == EncoderBackend::ProResVideoToolbox;
    #[allow(unused_mut)]
    let mut use_zero_copy_bgra = on_macos_vt && cfg.bit_depth == 8 && !is_prores_vt;
    #[allow(unused_mut)]
    let mut use_zero_copy_p010 = on_macos_vt && (cfg.bit_depth == 10 || is_prores_vt);
    #[allow(unused_mut)]
    let mut encoder_backend = cfg.encoder;
    // A spatial video export: the MV-HEVC encoder takes the composed P010
    // surfaces instead (`prepare_spatial` pinned VideoToolbox + 10-bit, so
    // the frames go the P010 surface way).
    let spatial_encoder = open_spatial_encoder(cfg, video_tmp)?;
    let encoder: ExportEncoder = if let Some(enc) = spatial_encoder { enc } else {
    let ffmpeg_encoder: H265Encoder = if use_zero_copy_bgra {
        // macOS/VideoToolbox-only zero-copy BGRA path. `use_zero_copy_bgra`
        // is always `false` on non-macOS targets, so this arm is dead there
        // — gate the VT-only ctor and supply `unreachable!()` where the
        // value is needed (mirrors the `#[cfg]` blocks in the frame loop).
        #[cfg(target_os = "macos")]
        {
            match H265Encoder::create_zero_copy_vt(video_tmp, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps) {
                Ok(enc) => enc,
                Err(e) => {
                    tracing::warn!("fisheye_export: VideoToolbox HEVC refused {sbs_w}×{sbs_h} ({e}) — libx265 on the readback path");
                    use_zero_copy_bgra = false;
                    encoder_backend = EncoderBackend::Libx265;
                    open_h265_encoder(video_tmp, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps,
                        EncoderBackend::Libx265, cfg.bit_depth, cfg.prores_profile)?
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        { unreachable!("zero-copy BGRA encode is macOS/VideoToolbox-only") }
    } else if use_zero_copy_p010 {
        // macOS/VideoToolbox-only zero-copy P010 path (HEVC Main10 or
        // ProRes-VT). Same gating. A frame VideoToolbox will not take
        // (ProRes above 8192×4096: `-12903`, no session) goes to the
        // software encoder of the same codec on the readback path.
        #[cfg(target_os = "macos")]
        {
            let attempt = if is_prores_vt {
                H265Encoder::create_zero_copy_vt_prores(video_tmp, sbs_w, sbs_h, cfg.fps, cfg.prores_profile)
            } else {
                H265Encoder::create_zero_copy_vt_p010(video_tmp, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps)
            };
            match attempt {
                Ok(enc) => enc,
                Err(e) => {
                    let fallback = if is_prores_vt { EncoderBackend::ProResKs } else { EncoderBackend::Libx265 };
                    tracing::warn!("fisheye_export: VideoToolbox {} refused {sbs_w}×{sbs_h} ({e}) — {:?} on the readback path (slower)",
                        if is_prores_vt { "ProRes" } else { "HEVC" }, fallback);
                    use_zero_copy_p010 = false;
                    is_prores_vt = false;
                    encoder_backend = fallback;
                    open_h265_encoder(video_tmp, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps,
                        fallback, cfg.bit_depth, cfg.prores_profile)?
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        { unreachable!("zero-copy P010 encode is macOS/VideoToolbox-only") }
    } else {
        open_h265_encoder(
            video_tmp, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps,
            cfg.encoder, cfg.bit_depth, cfg.prores_profile,
        )?
    };
    ExportEncoder::Ffmpeg(ffmpeg_encoder)
    };
    // APMP / YouTube metadata is injected as a post-process atom write on
    // the final muxed file (see `finalize_with_audio` → `finalize_metadata`);
    // the ffmpeg side-data path is not used because it can't set the
    // equirect bounds correctly for VR180, and conflicts between the two
    // metadata flavours have to be resolved by stripping anyway. The
    // codecpar header stays unmodified here.
    if cfg.spatial.is_some() {
        tracing::info!("fisheye_export: P010 IOSurface → MV-HEVC (spatial video)");
    } else if use_zero_copy_p010 {
        tracing::info!("fisheye_export: zero-copy P010 IOSurface → VT (Main10)");
    } else if use_zero_copy_bgra {
        tracing::info!("fisheye_export: zero-copy BGRA IOSurface → VT (Main)");
    } else {
        tracing::info!(
            "fisheye_export: readback + swscale path (bit_depth={}, backend={:?})",
            cfg.bit_depth, encoder_backend
        );
    }
    if cfg.color_stack.any_active() {
        tracing::info!("fisheye_export: color stack active (CDL/LUT/grade)");
    }
    // Per-row rolling-shutter correction on the portable path too: it is
    // what libx265-on-macOS and ProRes-on-both-platforms ride.
    if let Some(readout_s) = readout_s {
        tracing::info!("fisheye_export: per-row RS on (readout {:.1} ms)", readout_s * 1000.0);
    }
    let sink = if use_zero_copy_bgra {
        FrameSink::BgraSurface
    } else if use_zero_copy_p010 {
        FrameSink::WideSurface { p210: is_prores_vt }
    } else {
        FrameSink::Readback
    };
    Ok((encoder, sink))
}

/// The macOS zero-copy arm's encoder: VideoToolbox, fed surfaces. ProRes →
/// P210 straight into Apple's ProRes engine (always 10-bit: the GUI pins
/// it); HEVC 10-bit → P010 (Main10); HEVC 8-bit → BGRA (Main); a spatial
/// video export → the same P010 surfaces into the MV-HEVC encoder
/// (`prepare_spatial` pinned 10-bit HEVC).
#[cfg(target_os = "macos")]
fn open_zero_copy_sink(
    cfg: &FisheyeExportConfig,
    enc_out: &std::path::Path,
    sbs_w: u32,
    sbs_h: u32,
    readout_s: Option<f32>,
) -> Result<(ExportEncoder, FrameSink)> {
    let is_prores = cfg.encoder == EncoderBackend::ProResVideoToolbox;
    let ten_bit = cfg.bit_depth == 10 || is_prores;
    let encoder: ExportEncoder = if let Some(enc) = open_spatial_encoder(cfg, enc_out)? {
        enc
    } else if is_prores {
        H265Encoder::create_zero_copy_vt_prores(
            enc_out, sbs_w, sbs_h, cfg.fps, cfg.prores_profile,
        )?.into()
    } else if ten_bit {
        H265Encoder::create_zero_copy_vt_p010(
            enc_out, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps,
        )?.into()
    } else {
        H265Encoder::create_zero_copy_vt(
            enc_out, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps,
        )?.into()
    };
    tracing::info!(
        "fisheye_export (zero-copy): P010 IOSurface decode → {} encode, \
         no CPU bounce on the decode side; per-row RS = {}",
        if cfg.spatial.is_some() { "P010 IOSurface → MV-HEVC (spatial video)" }
        else if is_prores { "P210 IOSurface (4:2:2) → ProRes-VT (HW)" }
        else if cfg.bit_depth == 10 { "P010 IOSurface (Main10)" }
        else { "BGRA IOSurface (Main, 8-bit)" },
        match readout_s {
            Some(readout_s) => format!("on (readout {:.1}ms)", readout_s * 1000.0),
            None => "off".to_string(),
        }
    );
    Ok((encoder, if ten_bit { FrameSink::WideSurface { p210: is_prores } } else { FrameSink::BgraSurface }))
}

/// The per-row rolling-shutter correction of an export: on whenever a source
/// with a per-frame IMU is stabilized (per-frame stabilization alone cannot
/// reach the shear inside a frame), with the readout the source states, or
/// the one its frame rate implies (wrong readout → wrong phase → loose
/// stabilization in fast motion). `src_h`: the rows of one eye as the
/// projection samples it.
fn export_row_readout(
    cfg: &FisheyeExportConfig,
    imu: Option<&vr180_fisheye::DjiOsvImu>,
    src_h: u32,
) -> Option<crate::render::RowReadout> {
    cfg.motion().row_readout(cfg.source_kind, imu, src_h, cfg.fps)
}

/// Both eyes of a frame whose pictures are 16-bit textures on the GPU (the
/// Windows zero-copy decoders' eyes, imported), projected at 16 bits into
/// the outputs kept for slots 30 / 31: an export's own, apart from a
/// preview's 0 / 1.
#[cfg(target_os = "windows")]
fn project_texture_eyes_16(
    pipeline: &Device,
    left: &wgpu::Texture,
    right: &wgpu::Texture,
    job: &EyeJob,
) -> Result<(wgpu::Texture, wgpu::Texture)> {
    job.project_textures(pipeline, left, right, crate::render::EyeDepth::Wide, (30, 31))
}

/// The frame loop of a fisheye export, from the opened decoder to the
/// finished file: calibration, stabilization, trim, the encoder, then for
/// every frame its pose, both eyes projected, graded, composed and encoded,
/// and at the end the audio and the VR180 metadata.
///
/// `tag` prefixes the log lines. `clip_slots`: the clip's length in output
/// frames (duration × nominal rate, holes included), which the two arms
/// work out differently for a chain of segments. `open_sink(video file,
/// frame width, frame height, readout when the per-row correction is on)`
/// opens the encoder once the frame count is known.
#[allow(clippy::too_many_arguments)]
fn run_fisheye_frames<F: FrameFeed>(
    pipeline: &Device,
    cfg: &FisheyeExportConfig,
    tag: &'static str,
    mut feed: F,
    clip_slots: usize,
    open_sink: impl FnOnce(&std::path::Path, u32, u32, Option<f32>) -> Result<(ExportEncoder, FrameSink)>,
    progress_cb: &mut dyn FnMut(ExportProgress),
    cancel: &AtomicBool,
) -> Result<()> {
    let mono = single_eye_source(cfg);
    let (src_w, src_h) = feed.feed_dims();

    // ── Per-eye calibration and (when stabilizing) the IMU ───────
    let dji_osv_imu: Option<vr180_fisheye::DjiOsvImu> = resolve_export_imu(cfg);
    let source_calib = resolve_source_calib_pair(cfg, src_w, src_h, dji_osv_imu.as_ref());
    let (calib_left, calib_right) = view_calib_pair(cfg, source_calib);

    // ── Stab rotations (one per source frame) ────────────────────
    // `clip_slots` counts the OUTPUT frames; `total_clip_frames` the
    // frames in the track (the per-frame table rows). Equal unless frames
    // were dropped. A chain indexes by absolute frame across its segments.
    let timeline = export_timeline(cfg);
    let total_clip_frames = timeline_frames_or(timeline.as_ref(), clip_slots);
    let motion = cfg.motion();
    let stab_rotations: Option<Vec<EquirectRotation>> = motion
        .stabilization(cfg.source_kind, dji_osv_imu.as_ref(), total_clip_frames, cfg.fps)
        .and_then(|stab| stab.ok())
        .map(|stab| { let mut v = stab.per_frame; crate::dji_imu::apply_lock_ref_diag(&mut v, cfg.dji_smooth_ms); v });
    tracing::info!(
        "{tag}: stab = {}",
        if stab_rotations.is_some() { "engaged" } else { "off" }
    );

    // ── Initial trim seek (clamp negative / past-EOF) ────────────
    let t_in = cfg.trim_in_s.unwrap_or(0.0).max(0.0);
    if t_in > 0.001 {
        feed.feed_seek(t_in)?;
    }
    let t_out = cfg.trim_out_s
        .map(|t| t.max(t_in + 1e-3))
        .unwrap_or(f64::INFINITY);
    let total_frames_to_write = if t_out.is_finite() {
        ((t_out - t_in) * cfg.fps as f64).round() as u64
    } else {
        (clip_slots as f64 - t_in * cfg.fps as f64).round().max(0.0) as u64
    };
    tracing::info!(
        "{tag}: writing ~{} frames (trim {:?}..{:?})",
        total_frames_to_write, cfg.trim_in_s, cfg.trim_out_s
    );

    // ── Per-row rolling-shutter correction ───────────────────────
    let row_readout = export_row_readout(cfg, dji_osv_imu.as_ref(), src_h);

    // ── Open the encoder ─────────────────────────────────────────
    // The frame: two eyes side by side, or the one eye of a single-eye source.
    let sbs_w = if mono { cfg.eye_w } else { cfg.eye_w * 2 };
    let sbs_h = cfg.eye_h;
    // One-pass: encode STRAIGHT to the final file and mux the source's
    // audio inline (no temp + re-mux). Otherwise write a local-scratch
    // video temp and mux audio onto it afterwards (ambisonic / APAC).
    // `video_tmp` is the final file in the one-pass case.
    let one_pass = one_pass_audio_eligible(cfg);
    let video_tmp = if one_pass { cfg.output_path.clone() }
                    else { video_only_temp_path(&cfg.output_path) };
    let (mut encoder, sink) = open_sink(&video_tmp, sbs_w, sbs_h, row_readout.map(|r| r.readout_s))?;

    // Inline audio passthrough — must attach before the first frame.
    let one_pass_audio_tmp = if one_pass {
        let dur = total_frames_to_write as f64 / cfg.fps as f64;
        let (asrc, atmp, aoff) = stereo_audio_source(cfg, t_in, dur);
        if let Err(e) = encoder.attach_audio_passthrough(&asrc, aoff, dur) {
            tracing::warn!("one-pass audio attach failed: {e} — video-only output");
        }
        atmp
    } else { None };

    // ── Frame loop ───────────────────────────────────────────────
    let dt = 1.0 / cfg.fps as f64;
    let t_start = std::time::Instant::now();
    let mut frame_idx: u64 = 0;
    // Output frames written (source frames + the copies that fill holes).
    let mut written: u64 = 0;
    let identity_plan = ColorStackPlan::default();
    let color_plan = &cfg.color_stack;
    // Automatic eye-exposure matching: one GPU-resident state per export
    // stream (histograms + smoothed offsets), consumed by the pair stack APIs.
    let eye_match_state = pipeline.create_eye_match_state();
    let eye_match = || Some((&eye_match_state, EyeMatchFrame::default()));
    // The 8-bit readback grades on the CPU after the offset was applied
    // on the GPU, so "anything left to grade?" must not count that stage.
    let color_any_cpu = {
        let mut p = color_plan.clone();
        p.auto_eye_match = None;
        p.any_active()
    };

    // What the 10-bit readback arm hands the encoder. An encoder that takes
    // P010 (hevc_nvenc) or planar 4:2:2 (ProRes) gets the planes the GPU
    // composed, as the Windows zero-copy readback arm does: half to a third
    // of the bytes to read back and no RGB → Y'CbCr pass on the CPU (at
    // 8192 × 4096 the RGB48 frame is 201 MB, and its readback and conversion
    // were three quarters of a frame's time on this loop). Windows only: the
    // Mac's encoders take their frames as surfaces, and its software
    // fallbacks keep the route they were verified on. A single-eye frame
    // has no such compose and stays on RGB48.
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum PlaneFeed { Rgb48, P010, P210 }
    let plane_feed = if !cfg!(target_os = "windows") || mono || cfg.bit_depth != 10 || !matches!(sink, FrameSink::Readback) {
        PlaneFeed::Rgb48
    } else if encoder.wants_p010() {
        PlaneFeed::P010
    } else if encoder.wants_yuv422p10() {
        PlaneFeed::P210
    } else {
        PlaneFeed::Rgb48
    };
    // With planes the encoder runs on a thread of its own (the copy into its
    // frame, the encode and the mux overlap the next frame's GPU work);
    // every other feed calls it in line, as before. `VR180_ENCODE_INLINE=1`
    // keeps it in line with planes too, for comparison: the file is the same.
    let encoder_threaded = plane_feed != PlaneFeed::Rgb48 && std::env::var("VR180_ENCODE_INLINE").as_deref() != Ok("1");
    if plane_feed != PlaneFeed::Rgb48 {
        tracing::info!("{tag}: encode input = {} planes composed on the GPU (no swscale), encoder {}",
            if plane_feed == PlaneFeed::P010 { "P010" } else { "P210" },
            if encoder_threaded { "on its own thread" } else { "in line" });
    }
    let mut encoder = if encoder_threaded {
        crate::encode::EncodeStage::on_thread(encoder)?
    } else {
        crate::encode::EncodeStage::inline(encoder)
    };
    // Where a frame's time goes on this loop (logged every 30 frames): the
    // source's decode, the GPU work up to the composed frame, its readback,
    // and the encoder.
    let (mut t_decode, mut t_gpu, mut t_read, mut t_encode) = (
        std::time::Duration::ZERO, std::time::Duration::ZERO,
        std::time::Duration::ZERO, std::time::Duration::ZERO,
    );
    loop {
        let d0 = std::time::Instant::now();
        let Some(frame) = feed.pull(pipeline)? else { break };
        t_decode += d0.elapsed();
        // Cancellation check before doing any GPU work.
        if cancel.load(Ordering::SeqCst) {
            tracing::info!("{tag}: cancelled at frame {}", frame_idx);
            break;
        }

        // Stop at trim_out (use the frame's PTS rather than a counter
        // so seek-aware sources land on the right frame).
        let pts_s = frame.pts_s();
        if pts_s.is_finite() && pts_s >= t_out {
            tracing::info!("{tag}: hit trim_out @ {:.3}s", pts_s);
            break;
        }
        // Drop pre-trim frames: the decoders' seek lands on the keyframe
        // AT/BEFORE trim_in (no decode-forward), so the first frames can be
        // up to a GOP early — without this the export gains pre-roll the
        // user trimmed away and drifts out of sync with the trimmed audio.
        if pts_s.is_finite() && pts_s < t_in - 0.5 * dt {
            continue;
        }

        // The frame's row in the per-frame tables — from the sample table
        // (exact across dropped frames), else round(pts / dt) as the
        // preview does — and the output slots it has to fill.
        let stab_idx = crate::frame_timeline::stab_row(timeline.as_ref(), pts_s, dt, frame_idx as usize);
        let fill = crate::frame_timeline::export_fill_plan(
            timeline.as_ref(), stab_idx, pts_s, t_in, written, total_frames_to_write);
        let rot = stab_rotations
            .as_ref()
            .and_then(|v| v.get(stab_idx).copied())
            .unwrap_or(EquirectRotation::IDENTITY);

        // Each eye's rotation (stab, then the view adjustment) and, when
        // stabilizing a source with an IMU, its per-row matrices (<200 KB
        // at 3840 rows, built on the CPU).
        let pose = motion.pose(rot, dji_osv_imu.as_ref(), stab_idx, row_readout);
        let job = EyeJob {
            src_w, src_h, eye_w: cfg.eye_w, eye_h: cfg.eye_h, pose: &pose,
            calib_left, calib_right, source_calib, projection: cfg.projection, mono,
        };

        match sink {
            FrameSink::BgraSurface => {
                // The hardware encoder's 8-bit surface (macOS). A frame held
                // as 8-bit pictures is projected at 8 bits and graded fused
                // with the store into the surface. One that is not is
                // projected and graded at 16 bits, and the store only
                // narrows it (an identity plan: no second grade).
                #[cfg(target_os = "macos")]
                {
                    match frame.project_8(pipeline, &job) {
                        Some(eyes) => {
                            let (left, right) = eyes?;
                            encode_bgra_surface(
                                pipeline, &mut encoder, &left, &right, cfg.eye_w, cfg.eye_h, sbs_w, sbs_h,
                                mono, color_plan, eye_match(), fill.copies(),
                            )?;
                        }
                        None => {
                            let (left, right) = frame.project_16(pipeline, &job)?;
                            let (left, right) = crate::render::grade_eyes(
                                pipeline, &left, &right, cfg.eye_w, cfg.eye_h, color_plan, eye_match(), mono,
                            )?;
                            encode_bgra_surface(
                                pipeline, &mut encoder, &left, &right, cfg.eye_w, cfg.eye_h, sbs_w, sbs_h,
                                mono, &identity_plan, None, fill.copies(),
                            )?;
                        }
                    }
                }
                #[cfg(not(target_os = "macos"))]
                { let _ = (&identity_plan, &job); unreachable!(); }
            }
            FrameSink::WideSurface { p210 } => {
                // The hardware encoder's 10-bit surface (macOS): projected
                // and graded at 16 bits, both planes written by the GPU.
                #[cfg(target_os = "macos")]
                {
                    let (left, right) = frame.project_16(pipeline, &job)?;
                    let frame_plan = frame.develop_plan(pipeline, color_plan, &job)?;
                    let (left, right) = crate::render::grade_eyes(
                        pipeline, &left, &right, cfg.eye_w, cfg.eye_h, &frame_plan, eye_match(), mono,
                    )?;
                    encode_wide_surface(
                        pipeline, &mut encoder, &left, &right, cfg.eye_w, cfg.eye_h, sbs_w, sbs_h,
                        mono, p210, fill.copies(),
                    )?;
                }
                #[cfg(not(target_os = "macos"))]
                { let _ = (&identity_plan, &job, p210); unreachable!(); }
            }
            FrameSink::Readback if cfg.bit_depth == 10 => {
                // 10-bit readback: 16-bit projection and grade on the GPU,
                // then the encoder's own planes where it takes them (see
                // `PlaneFeed`), else RGB48: libx265 Main10 and software
                // ProRes on both platforms.
                let g0 = std::time::Instant::now();
                let (left, right) = frame.project_16(pipeline, &job)?;
                let frame_plan = frame.develop_plan(pipeline, color_plan, &job)?;
                let (left, right) = crate::render::grade_eyes(
                    pipeline, &left, &right, cfg.eye_w, cfg.eye_h, &frame_plan, eye_match(), mono,
                )?;
                match plane_feed {
                    PlaneFeed::P010 | PlaneFeed::P210 => {
                        // Video range, as the encoder tags the stream. 4:2:0 for
                        // HEVC, 4:2:2 (full vertical chroma) for ProRes.
                        let p210 = plane_feed == PlaneFeed::P210;
                        let (y_tex, uv_tex) = if p210 {
                            pipeline.compose_sbs_to_p210_textures(&left, &right, cfg.eye_w, cfg.eye_h, false)?
                        } else {
                            pipeline.compose_sbs_to_p010_textures(&left, &right, cfg.eye_w, cfg.eye_h, false)?
                        };
                        t_gpu += g0.elapsed();
                        let r0 = std::time::Instant::now();
                        // The first readback waits for the frame's GPU work;
                        // the second is the copy alone.
                        let y = pipeline.read_texture_planar(&y_tex, sbs_w, sbs_h, 2)?;
                        let uv = pipeline.read_texture_planar(&uv_tex, sbs_w / 2, if p210 { sbs_h } else { sbs_h / 2 }, 4)?;
                        t_read += r0.elapsed();
                        let e0 = std::time::Instant::now();
                        let planes = if p210 { crate::encode::PlaneFrame::P210 { y, uv } } else { crate::encode::PlaneFrame::P010 { y, uv } };
                        encoder.encode_planes(planes, fill.copies())?;
                        t_encode += e0.elapsed();
                    }
                    PlaneFeed::Rgb48 => {
                        // One eye is the frame itself; two are composed side by side.
                        let sbs_tex_16 = if mono { left } else {
                            pipeline.compose_sbs_textures_16(&left, &right, cfg.eye_w, cfg.eye_h)?
                        };
                        t_gpu += g0.elapsed();
                        let r0 = std::time::Instant::now();
                        let sbs_rgb48 = pipeline.read_texture_rgb48(&sbs_tex_16, sbs_w, sbs_h)?;
                        t_read += r0.elapsed();
                        let e0 = std::time::Instant::now();
                        for _ in 0..fill.copies() { encoder.encode_frame_rgb48(&sbs_rgb48)?; }
                        t_encode += e0.elapsed();
                    }
                }
            }
            FrameSink::Readback => {
                // 8-bit readback. The automatic eye-exposure offset runs on
                // the GPU (8-bit), the rest of the grade on the CPU on the
                // SBS readback (this path is CPU-bound already).
                let (left_tex, right_tex) = frame.project_8(pipeline, &job)
                    .ok_or_else(|| Error::Ffmpeg("8-bit readback of a frame that is not held as 8-bit pictures".into()))??;
                let sbs_tex = if mono { left_tex } else {
                    let (left_tex, right_tex) = pipeline
                        .match_eyes_8(&left_tex, &right_tex, cfg.eye_w, cfg.eye_h, color_plan, eye_match())?
                        .unwrap_or((left_tex, right_tex));
                    pipeline.compose_sbs_textures(&left_tex, &right_tex, cfg.eye_w, cfg.eye_h)?
                };
                let sbs_rgb8 = pipeline.read_texture_rgb8(&sbs_tex, sbs_w, sbs_h)?;
                let mut graded = if color_any_cpu {
                    apply_color_stack_rgb8_sbs(
                        pipeline, color_plan, sbs_rgb8, sbs_w, sbs_h, cfg.eye_w)?
                } else {
                    sbs_rgb8
                };
                // "BeyondVR Hack" — last, on the graded SBS (padding stays black).
                if color_plan.eye_scale != 1.0 {
                    graded = pipeline.apply_eye_scale_sbs_rgb8(
                        &graded, sbs_w, sbs_h, cfg.eye_w, color_plan.eye_scale)?;
                }
                for _ in 0..fill.copies() { encoder.encode_frame(&graded)?; }
            }
        }

        // The frame is released here, after its encode: a decoded surface
        // must outlive every GPU read of its planes, and those have
        // COMPLETED by now, not merely been submitted (the projections
        // submit inside their own calls, and the compose that follows polls
        // the device to idle before returning).
        drop(frame);

        frame_idx += 1;
        written += fill.copies();
        // Only the 10-bit readback arm times its stages: the encoder's
        // surfaces (macOS) and the 8-bit readback would log three zeros.
        if frame_idx % 30 == 0 && !(t_gpu + t_read + t_encode).is_zero() {
            let n = frame_idx as u32;
            // `readback` holds the wait for the frame's GPU work; with the
            // encoder on its own thread `encode` is the wait for its queue.
            tracing::info!(
                "export perf: f={} avg/frame: decode={:?} gpu={:?} readback={:?} encode={:?}",
                frame_idx, t_decode / n, t_gpu / n, t_read / n, t_encode / n,
            );
        }
        let elapsed = t_start.elapsed().as_secs_f32().max(1e-3);
        let fps_avg = frame_idx as f32 / elapsed;
        progress_cb(ExportProgress {
            frame_idx: written,
            total_frames: total_frames_to_write,
            fps_avg,
        });
    }

    encoder.finish()?;
    if one_pass {
        // Audio already muxed inline — drop the playlist temp, if any.
        if let Some(tmp) = one_pass_audio_tmp { std::fs::remove_file(tmp).ok(); }
    } else {
        // Multi-segment uses an ffconcat playlist so the merged recording's
        // audio is one continuous track the trim window cuts from; a lone
        // file muxes its own. (`eac_audio_source` is segment-generic.)
        finalize_fisheye_audio(cfg, &video_tmp, t_in, frame_idx as f64 * dt)?;
    }
    finalize_metadata_for(
        &cfg.output_path,
        cfg.inject_youtube_vr180,
        cfg.inject_apmp,
        mono,
    )?;
    tracing::info!(
        "{tag}: done, {} frames in {:.2?}",
        frame_idx, t_start.elapsed()
    );
    Ok(())
}


/// Per-eye stab/RS rotation pair for one frame, as the GUI's
/// `build_per_eye_frames` produces it: `((left_rot, left_rs), (right_rot, right_rs))`.
pub type EacPerEyeFrame = (
    (EquirectRotation, crate::gpu::EquirectRsParams),
    (EquirectRotation, crate::gpu::EquirectRsParams),
);

/// An export's per-eye `.360` lens re-dewarp:
/// [`crate::lens_model::resolve_eac_lens_pair`] for this configuration, the
/// resolver the preview asks too. The file's lens record (its GEOC atom)
/// is read only when an eye's Override is on.
pub(crate) fn resolve_eac_lens_pair(cfg: &FisheyeExportConfig) -> (crate::gpu::EacLensAdjust, crate::gpu::EacLensAdjust) {
    let req = cfg.lens_request();
    let geoc = if req.left.on || req.right.on {
        let src = cfg.segments.first().unwrap_or(&cfg.source_path);
        match vr180_core::geoc::parse_geoc(src) {
            Ok(Some(g)) => Some(g),
            _ => {
                tracing::warn!(
                    "export_eac: lens Override on but no GEOC in {} — Override ignored",
                    src.display());
                None
            }
        }
    } else {
        None
    };
    let (l, r) = crate::lens_model::resolve_eac_lens_pair(&req, geoc.as_ref());
    if l.enabled || r.enabled {
        tracing::info!("export_eac: lens Override engaged (L={}, R={})", l.enabled, r.enabled);
    }
    (l, r)
}

/// GoPro `.360` (EAC) export: both eyes, from the two tile streams, into one
/// file, in any of the output views.
///
/// EAC is a different projection from the fisheye sources
/// ([`export_fisheye`]): each lens's cross is assembled from the two
/// streams, then projected per eye with the stabilization the caller
/// computed, the view adjustment and the colour stack, and the eyes are
/// composed side by side. The frame loop is [`run_eac_frames`]; the encoder
/// backends, the audio, the VR180 metadata, trim and progress are shared
/// with the fisheye exports.
///
/// `per_eye[absolute_frame_idx]` carries each eye's stabilization rotation
/// and rolling-shutter parameters. The GUI owns that (the GPMF parse and
/// the settings), so it arrives precomputed; empty or short means none.
///
/// GoPro Max footage is 8-bit. The portable route runs an 8-bit chain and
/// grades on the readback (a 10-bit codec gets the 8-bit pixels widened,
/// nothing lost against the source); the macOS zero-copy route keeps a
/// 16-bit chain for 10-bit output.
///
/// A reframed view is not VR180 and is never tagged as one, as in
/// [`export_fisheye`].
pub fn export_eac(
    pipeline: std::sync::Arc<Device>,
    cfg: FisheyeExportConfig,
    per_eye: Vec<EacPerEyeFrame>,
    progress_cb: impl FnMut(ExportProgress),
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<()> {
    let mut cfg = cfg;
    set_export_path_note(None); // fresh export — no slow-path note yet
    settle_hardware_encoder(&mut cfg, &pipeline);
    // A reframed view is not VR180 — never tag it as one.
    if cfg.projection.is_reframe() {
        cfg.inject_apmp = false;
        cfg.inject_youtube_vr180 = false;
    }
    prepare_spatial(&mut cfg)?;
    provide_clip_stats(&pipeline, &mut cfg, &cancel)?;
    // A lens frame: as in `export_fisheye`, its lens is fixed before the
    // first frame and stated in the file once the file is whole; the disc
    // states its own.
    let lens_frame = match resolve_eac_lens_frame(&mut cfg)? {
        Some(lens) => Some(lens),
        None => resolve_disc_lens(&mut cfg, EAC_LENS_FRAME_HALF_FOV_DEG, true),
    };
    let out = cfg.output_path.clone();
    export_eac_inner(pipeline, cfg, per_eye, progress_cb, cancel)?;
    state_lens_frame(&out, lens_frame)
}

/// Half the field of view of the fisheye a `.360` lens frame is the image
/// of, degrees: the fisheye-output kernel's own disc (`FISHEYE_HALF_FOV` in
/// `eac_to_fisheye.wgsl`), which spreads this angle evenly over half the
/// frame's side — the cube map's pixel density, 1920 pixels to 90°, when the
/// frame is as large as the lens's cross.
pub const EAC_LENS_FRAME_HALF_FOV_DEG: f64 = 92.5;

/// A lens-frame export of a `.360` file ([`LensFrameOut::FromSource`]): the
/// counterpart of [`resolve_lens_frame`] for a source that is a cube map,
/// not a lens image. Its lens is an equidistant fisheye of
/// [`EAC_LENS_FRAME_HALF_FOV_DEG`] over the frame's shorter side
/// ([`crate::lens_frame::LensFrame::equidistant`]); [`resolve_eac_lens_pair`]
/// hands it to the fisheye-output kernel. Returns the lens and that the frame
/// holds two views; `None` for every other export.
fn resolve_eac_lens_frame(cfg: &mut FisheyeExportConfig) -> Result<Option<(crate::lens_frame::LensFrame, bool)>> {
    if cfg.lens_frame == LensFrameOut::Off {
        return Ok(None);
    }
    if cfg.projection != FisheyeExportProjection::Fisheye || cfg.spatial.is_some() {
        return Err(Error::Ffmpeg("a lens frame is written by the fisheye projection, as a side-by-side frame".into()));
    }
    let path = cfg.segments.first().unwrap_or(&cfg.source_path);
    let dims = crate::decode::probe_video(path).map(|p| vr180_core::eac::Dims::new(p.width, p.height))?;
    // The cross's side stands for the recording's size here.
    let cross = dims.cross_w();
    let ((base_w, base_h), reduced) = lens_frame_request((cfg.eye_w, cfg.eye_h), (cross, cross), cfg.stabilize, false);
    let frame = crate::lens_frame::LensFrame::equidistant(base_w, base_h, EAC_LENS_FRAME_HALF_FOV_DEG)
        .ok_or_else(|| Error::Ffmpeg("no lens frame of this size".into()))?;
    // The cross holds the front face and, of each side face, the strip of
    // `tile_w` pixels next to it: that far off the axis there is a picture.
    let reach = 45.0 + 90.0 * dims.tile_w() as f32 / vr180_core::eac::CENTER_W as f32;
    let frame = size_lens_frame(frame, cfg.stabilize, &cfg.view_adjust, reduced, reach)?;
    cfg.eye_w = frame.width;
    cfg.eye_h = frame.height;
    cfg.lens_frame = LensFrameOut::Resolved(frame);
    cfg.inject_apmp = false;
    cfg.inject_youtube_vr180 = false;
    Ok(Some((frame, true)))
}

fn export_eac_inner(
    pipeline: std::sync::Arc<Device>,
    cfg: FisheyeExportConfig,
    per_eye: Vec<EacPerEyeFrame>,
    mut progress_cb: impl FnMut(ExportProgress),
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<()> {
    tracing::info!(
        "export_eac: {} → {} ({}x{} @ {:.2} fps, {} kbps, {}-bit, {} stab frames)",
        cfg.source_path.display(), cfg.output_path.display(),
        cfg.eye_w * 2, cfg.eye_h, cfg.fps, cfg.bitrate_kbps, cfg.bit_depth,
        per_eye.len(),
    );

    // Per-eye ".360 Lens calibration" Override → shader re-dewarp params
    // (disabled sentinels when Override is off). Resolved once, used by
    // whichever export route engages below.
    let (lens_l, lens_r) = resolve_eac_lens_pair(&cfg);

    // ── Fast path: zero-copy EAC → VT (macOS) ─────────────────────
    // Same architecture as the OSV zero-copy export: VT-decoded P010
    // IOSurfaces wrapped as wgpu textures → GPU cross assembly → GPU
    // EAC→equirect projection (stab + RS + view) → compose straight
    // into the encode IOSurface (BGRA for 8-bit Main, P010 for
    // 10-bit Main10 / ProRes-VT) → VT. No swscale, no CPU assembly,
    // no readback. libx265 / prores_ks fall through to the portable
    // CPU path below (same split as OSV).
    #[cfg(target_os = "macos")]
    {
        let on_vt = matches!(
            cfg.encoder,
            EncoderBackend::VideoToolbox | EncoderBackend::ProResVideoToolbox
        );
        if on_vt {
            return export_eac_zerocopy_vt(
                pipeline, cfg, per_eye, (lens_l, lens_r), &mut progress_cb, cancel,
            );
        }
    }

    // ── Fast path: GPU-resident EAC decode/project (Windows, default) ────
    // The GoPro `.360` analog of the OSV GPU-resident path: NVDEC decodes
    // both EAC HEVC streams, D3D11 converts each P010→RGBA16, wgpu assembles
    // the two lens crosses + projects + colors + composes — no CPU readback
    // of source frames, no swscale, no CPU `assemble_lens_*`. Encode tail by
    // backend (same split as the OSV arms): NVENC gets the composed P010 over
    // CUDA (fully GPU-resident); ProRes gets a GPU 4:2:2 (P210) compose read
    // back and fed to `prores_ks_vulkan` (CPU `prores_ks` fallback); libx265
    // rides the RGBA64 readback feed. Gate: 10-bit for NVENC (its P010
    // frame), any supported depth otherwise + either projection + Vulkan +
    // P010 + no denoise; ANY failure falls through to the portable path.
    #[cfg(target_os = "windows")]
    {
        let arms = eac_arms(ArmAsk::of(&cfg, false), Machine::of(&pipeline));
        if arms.gpu {
            let ctx = crate::interop_windows::VulkanImportCtx::from_wgpu(
                &pipeline.adapter, &pipeline.device,
            );
            // Segmented iterator chains a merged recording's GS01…/GS02…/… on
            // the fast path (globalized pts → stab index stays continuous).
            let iter = crate::fisheye_decode::SegmentedD3d11SharedStreamPairIter::new(
                &cfg.segments, ctx.as_ref().and_then(crate::interop_windows::vulkan_device_luid),
            );
            match (ctx, iter) {
                (Some(ctx), Ok(iter)) => {
                    if arms.cuda_tail {
                        tracing::info!("export_eac: GPU-RESIDENT NVENC(CUDA) path ENGAGED");
                    } else {
                        tracing::info!(
                            "export_eac: GPU-RESIDENT decode/project path ENGAGED \
                             ({:?} encode tail via readback feed)", cfg.encoder);
                    }
                    match export_eac_gpu_resident(
                        Arc::clone(&pipeline), cfg.clone(), per_eye.clone(),
                        (lens_l, lens_r),
                        ctx, iter, arms.cuda_tail, &mut progress_cb, Arc::clone(&cancel),
                    ) {
                        Ok(()) => return Ok(()),
                        Err(e) => {
                            tracing::warn!(
                                "export_eac: GPU-resident path failed ({e}) — \
                                 falling back to the portable path");
                            set_export_path_note(Some(
                                "CPU export path — GPU path failed mid-init".into()));
                        }
                    }
                }
                (c, i) => {
                    tracing::warn!(
                        "export_eac: GPU-resident unavailable (vulkan_ctx={}, iter_ok={}) — \
                         falling through to portable path", c.is_some(), i.is_ok());
                    set_export_path_note(Some(
                        // Say WHY: on a small card the usual cause is the
                        // VRAM pre-flight declining, not a broken driver.
                        crate::interop_windows::hw_decode_decline_reason()
                            .map(|r| format!("CPU export path — {r}"))
                            .unwrap_or_else(|| "CPU export path — GPU decode init failed".into())));
                }
            }
        } else if let Some(reason) = arms.portable_note {
            // Say WHY the fast arm was skipped (the user-visible symptom is
            // just "export is slow with the GPU idle").
            set_export_path_note(Some(format!("CPU export path — {reason}")));
        }
    }

    // The portable route: both streams decoded to memory, the 8-bit
    // chain, a readback into whichever encoder was asked for.
    let decoder = crate::decode::SegmentedStreamPairIter::new(
        &cfg.segments, crate::decode::HwDecode::Auto, 0)?;
    run_eac_frames(
        &pipeline, &cfg, "export_eac", decoder, &per_eye, (lens_l, lens_r),
        |video_tmp, sbs_w, sbs_h, _span| {
            let encoder = open_h265_encoder(
                video_tmp, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps,
                cfg.encoder, cfg.bit_depth, cfg.prores_profile,
            )?;
            Ok((encoder.into(), FrameSink::Readback))
        },
        &mut progress_cb, &cancel,
    )
}

// ── One frame loop for the GoPro `.360` exports ────────────────────────
//
// The same split as the fisheye exports above: the arms differ in how a
// frame arrives (both streams decoded to memory; decoded surfaces on the
// GPU) and in where it goes ([`FrameSink`]). A `.360` frame has its own
// projection (two lens crosses assembled from the tile streams, then cross
// → eye) and its stabilization arrives precomputed, per eye and per frame,
// from the caller, so it has its own loop rather than a branch in the
// fisheye one.

/// What projecting one `.360` frame's eyes takes besides the frame itself.
struct EacJob<'a> {
    dims: vr180_core::eac::Dims,
    /// One eye's size in the output.
    eye_w: u32,
    eye_h: u32,
    fisheye_out: bool,
    /// Each eye's rotation (stabilization, then the view adjustment) and
    /// rolling-shutter parameters. Left eye = lens B, right eye = lens A.
    left: (EquirectRotation, crate::gpu::EquirectRsParams),
    right: (EquirectRotation, crate::gpu::EquirectRsParams),
    lens_left: &'a crate::gpu::EacLensAdjust,
    lens_right: &'a crate::gpu::EacLensAdjust,
}

/// One decoded `.360` frame, however its two streams are held.
trait EacFrame {
    /// What frames of this kind reuse from one frame to the next.
    type Scratch: Default;

    /// Both eyes projected at 8 bits a channel.
    fn project_8(&self, pipeline: &Device, job: &EacJob, scratch: &mut Self::Scratch)
        -> Result<(wgpu::Texture, wgpu::Texture)>;

    /// Both eyes projected at 16 bits a channel, from a frame that holds
    /// more than 8; `None` from one that does not.
    #[allow(dead_code)]
    fn project_16(&self, pipeline: &Device, job: &EacJob) -> Option<Result<(wgpu::Texture, wgpu::Texture)>>;
}

/// Where the frames of a `.360` export come from.
trait EacFeed {
    type Frame: EacFrame;

    fn feed_dims(&self) -> vr180_core::eac::Dims;
    fn feed_seek(&mut self, t_s: f64) -> Result<()>;
    fn pull(&mut self, pipeline: &Device) -> Result<Option<Self::Frame>>;
}

/// The two lens crosses of a frame decoded to memory (packed RGB8), kept
/// from frame to frame.
#[derive(Default)]
struct EacCrosses {
    a: Vec<u8>,
    b: Vec<u8>,
}

/// The portable decoder: both streams as RGB8 pictures in memory.
impl EacFeed for crate::decode::SegmentedStreamPairIter {
    type Frame = crate::decode::StreamPair;

    fn feed_dims(&self) -> vr180_core::eac::Dims { self.dims() }
    fn feed_seek(&mut self, t_s: f64) -> Result<()> { self.seek(t_s) }
    fn pull(&mut self, _pipeline: &Device) -> Result<Option<Self::Frame>> { self.next_pair() }
}

impl EacFrame for crate::decode::StreamPair {
    type Scratch = EacCrosses;

    /// The crosses are assembled on the CPU and uploaded once each. GoPro
    /// Max footage is 8-bit, so this is all a frame in memory offers.
    fn project_8(&self, pipeline: &Device, job: &EacJob, crosses: &mut EacCrosses)
        -> Result<(wgpu::Texture, wgpu::Texture)>
    {
        use vr180_core::eac::{assemble_lens_a, assemble_lens_b};
        let cross_w = job.dims.cross_w();
        let len = cross_w as usize * cross_w as usize * 3;
        crosses.a.resize(len, 0);
        crosses.b.resize(len, 0);
        assemble_lens_a(&self.s0, &self.s4, job.dims, &mut crosses.a);
        assemble_lens_b(&self.s0, &self.s4, job.dims, &mut crosses.b);
        let ((rl, sl), (rr, sr)) = (job.left, job.right);
        if job.fisheye_out {
            Ok((pipeline.project_cross_to_fisheye_texture(
                    &crosses.b, cross_w, job.eye_w, job.eye_h, rl, sl, job.lens_left)?,
                pipeline.project_cross_to_fisheye_texture(
                    &crosses.a, cross_w, job.eye_w, job.eye_h, rr, sr, job.lens_right)?))
        } else {
            Ok((pipeline.project_cross_to_equirect_texture(
                    &crosses.b, cross_w, job.eye_w, job.eye_h, rl, sl, job.lens_left)?,
                pipeline.project_cross_to_equirect_texture(
                    &crosses.a, cross_w, job.eye_w, job.eye_h, rr, sr, job.lens_right)?))
        }
    }

    fn project_16(&self, _pipeline: &Device, _job: &EacJob) -> Option<Result<(wgpu::Texture, wgpu::Texture)>> {
        None
    }
}

/// The macOS zero-copy decoders: both streams as decoded surfaces.
#[cfg(target_os = "macos")]
impl EacFeed for crate::decode::ZcEacDecoder {
    type Frame = crate::decode::ZeroCopyStreamPair;

    fn feed_dims(&self) -> vr180_core::eac::Dims { self.dims() }
    fn feed_seek(&mut self, t_s: f64) -> Result<()> { self.seek(t_s) }
    fn pull(&mut self, pipeline: &Device) -> Result<Option<Self::Frame>> { self.next_pair(&pipeline.device) }
}

/// The crosses are assembled on the GPU straight from the surfaces' planes,
/// at 8 bits or (so the 10 bits of a 10-bit stream survive into the cross
/// and the eye) at 16.
#[cfg(target_os = "macos")]
impl EacFrame for crate::decode::ZeroCopyStreamPair {
    type Scratch = ();

    fn project_8(&self, pipeline: &Device, job: &EacJob, _scratch: &mut ())
        -> Result<(wgpu::Texture, wgpu::Texture)>
    {
        use crate::gpu::Lens;
        let cross = |lens: Lens| pipeline.nv12_to_eac_cross(
            &self.s0_y.texture, &self.s0_uv.texture,
            &self.s4_y.texture, &self.s4_uv.texture, lens, job.dims);
        let (cross_a, cross_b) = (cross(Lens::A)?, cross(Lens::B)?);
        let ((rl, sl), (rr, sr)) = (job.left, job.right);
        if job.fisheye_out {
            Ok((pipeline.project_cross_texture_to_fisheye_texture(&cross_b, job.eye_w, job.eye_h, rl, sl, job.lens_left)?,
                pipeline.project_cross_texture_to_fisheye_texture(&cross_a, job.eye_w, job.eye_h, rr, sr, job.lens_right)?))
        } else {
            Ok((pipeline.project_cross_texture_to_equirect_texture(&cross_b, job.eye_w, job.eye_h, rl, sl, job.lens_left)?,
                pipeline.project_cross_texture_to_equirect_texture(&cross_a, job.eye_w, job.eye_h, rr, sr, job.lens_right)?))
        }
    }

    fn project_16(&self, pipeline: &Device, job: &EacJob) -> Option<Result<(wgpu::Texture, wgpu::Texture)>> {
        use crate::gpu::Lens;
        let both = || -> Result<(wgpu::Texture, wgpu::Texture)> {
            let cross = |lens: Lens| pipeline.nv12_to_eac_cross_16(
                &self.s0_y.texture, &self.s0_uv.texture,
                &self.s4_y.texture, &self.s4_uv.texture, lens, job.dims);
            let (cross_a, cross_b) = (cross(Lens::A)?, cross(Lens::B)?);
            let ((rl, sl), (rr, sr)) = (job.left, job.right);
            if job.fisheye_out {
                Ok((pipeline.project_cross_texture_to_fisheye_texture_16(&cross_b, job.eye_w, job.eye_h, rl, sl, job.lens_left)?,
                    pipeline.project_cross_texture_to_fisheye_texture_16(&cross_a, job.eye_w, job.eye_h, rr, sr, job.lens_right)?))
            } else {
                Ok((pipeline.project_cross_texture_to_equirect_texture_16(&cross_b, job.eye_w, job.eye_h, rl, sl, job.lens_left)?,
                    pipeline.project_cross_texture_to_equirect_texture_16(&cross_a, job.eye_w, job.eye_h, rr, sr, job.lens_right)?))
            }
        };
        Some(both())
    }
}

/// The part of a `.360` export an encoder opener may want to mention.
#[allow(dead_code)]
struct EacSpan {
    trim_in_frame: u32,
    trim_out_frame: Option<u32>,
    /// The audio is muxed while encoding, straight into the final file.
    one_pass: bool,
}

/// The frame loop of a `.360` export, from the opened decoder to the
/// finished file. `per_eye[absolute frame]` carries each eye's stabilization
/// rotation and rolling-shutter parameters, computed by the caller (it owns
/// the GPMF parse and the settings); empty or short means none. Trim is by
/// frame number: the decoders seek precisely, so the first frame delivered
/// after a seek is the trim-in frame itself.
#[allow(clippy::too_many_arguments)]
fn run_eac_frames<F: EacFeed>(
    pipeline: &Device,
    cfg: &FisheyeExportConfig,
    tag: &'static str,
    mut feed: F,
    per_eye: &[EacPerEyeFrame],
    (lens_l, lens_r): (crate::gpu::EacLensAdjust, crate::gpu::EacLensAdjust),
    open_sink: impl FnOnce(&std::path::Path, u32, u32, &EacSpan) -> Result<(ExportEncoder, FrameSink)>,
    progress_cb: &mut dyn FnMut(ExportProgress),
    cancel: &AtomicBool,
) -> Result<()> {
    let dims = feed.feed_dims();
    if !dims.is_valid() {
        return Err(Error::Ffmpeg(format!(
            "{tag}: invalid EAC layout (stream w={})", dims.stream_w)));
    }

    let sbs_w = cfg.eye_w * 2;
    let sbs_h = cfg.eye_h;
    let dt = 1.0 / cfg.fps as f64;
    let trim_in_frame = cfg.trim_in_s.map(|t| (t.max(0.0) * cfg.fps as f64).round() as u32).unwrap_or(0);
    let trim_out_frame = cfg.trim_out_s.map(|t| (t * cfg.fps as f64).round() as u32);
    // One-pass: encode STRAIGHT to the final file and mux the source's
    // stereo audio inline — no `.video.tmp` + full re-mux copy (which at
    // ProRes bitrates dwarfed the encode itself). Ambisonic / APAC keep
    // the temp+finalize path (they need post-encode steps).
    let one_pass = one_pass_audio_eligible(cfg);
    let video_tmp = if one_pass { cfg.output_path.clone() }
                    else { video_only_temp_path(&cfg.output_path) };
    let (mut encoder, sink) = open_sink(
        &video_tmp, sbs_w, sbs_h, &EacSpan { trim_in_frame, trim_out_frame, one_pass })?;

    // Trim via PRECISE seek: the decoder's seek decodes-and-discards the
    // keyframe run-in internally, so the first delivered frame is exactly
    // `trim_in_frame` (a late trim does not decode the whole preceding
    // clip — a 300 s trim-in used to cost ~8 min of decode).
    if trim_in_frame > 0 {
        feed.feed_seek(trim_in_frame as f64 * dt)?;
    }

    // Inline audio passthrough (must be attached before the first frame).
    // The audio window is clipped to the video's expected length: per_eye
    // covers the whole chain when stabilizing; otherwise (empty per_eye)
    // probe the chain — per_eye.len() would clip the audio to nothing.
    let one_pass_audio_tmp = if one_pass {
        let total_video_frames = if per_eye.is_empty() {
            if cfg.segments.len() > 1 {
                cfg.segments.iter().map(|s| chain_segment_frames(s, cfg.fps)).sum::<usize>()
            } else {
                crate::decode::probe_video(&cfg.source_path)
                    .map(|p| (p.duration_sec * p.fps as f64).round() as usize)
                    .unwrap_or(0)
            }
        } else { per_eye.len() };
        let dur = trim_out_frame
            .map(|o| (o.saturating_sub(trim_in_frame)) as f64 * dt)
            .unwrap_or((total_video_frames.saturating_sub(trim_in_frame as usize)) as f64 * dt);
        let (asrc, atmp, aoff) = stereo_audio_source(cfg, trim_in_frame as f64 * dt, dur);
        if let Err(e) = encoder.attach_audio_passthrough(
            &asrc, aoff, dur,
        ) {
            tracing::warn!("one-pass audio attach failed: {e} — video-only output");
        }
        atmp
    } else { None };

    let color_plan = &cfg.color_stack;
    let color_any = color_plan.any_active();
    let view = cfg.view_adjust;
    let view_active = !view.is_identity();
    let (v_l, v_r) = view.per_eye_matrices();
    let fisheye_out = matches!(cfg.projection, FisheyeExportProjection::Fisheye);
    let mut scratch = <F::Frame as EacFrame>::Scratch::default();

    let t_start = std::time::Instant::now();
    let mut frame_idx: u32 = trim_in_frame; // absolute source frame index (post-seek)
    let mut written: u64 = 0;
    let total_est = trim_out_frame
        .map(|o| (o.saturating_sub(trim_in_frame)) as u64)
        .unwrap_or(per_eye.len() as u64);

    while let Some(frame) = feed.pull(pipeline)? {
        if cancel.load(Ordering::SeqCst) {
            tracing::info!("{tag}: cancelled at frame {}", frame_idx);
            break;
        }
        if let Some(out_f) = trim_out_frame {
            if frame_idx >= out_f { break; }
        }

        // Per-eye stab/RS for this absolute frame (identity past the end).
        let ((mut rl, sl), (mut rr, sr)) = per_eye.get(frame_idx as usize).copied()
            .unwrap_or((
                (EquirectRotation::IDENTITY, crate::gpu::EquirectRsParams::DISABLED),
                (EquirectRotation::IDENTITY, crate::gpu::EquirectRsParams::DISABLED),
            ));
        // The view adjustment (pano ± stereo) goes on AFTER the
        // stabilization — the same convention as the fisheye path.
        if view_active {
            rl = EquirectRotation(crate::panomap::mat3_mul_row_major(&rl.0, &v_l));
            rr = EquirectRotation(crate::panomap::mat3_mul_row_major(&rr.0, &v_r));
        }
        // The projection target follows cfg.projection: half-equirect
        // (VR180) or equidistant fisheye (parity with the fisheye sources).
        let job = EacJob {
            dims, eye_w: cfg.eye_w, eye_h: cfg.eye_h, fisheye_out,
            left: (rl, sl), right: (rr, sr), lens_left: &lens_l, lens_right: &lens_r,
        };

        match sink {
            FrameSink::BgraSurface => {
                // The 8-bit chain, the colour stack fused into the store
                // that writes the encoder's BGRA surface.
                #[cfg(target_os = "macos")]
                {
                    let (left, right) = frame.project_8(pipeline, &job, &mut scratch)?;
                    encode_bgra_surface(
                        pipeline, &mut encoder, &left, &right, cfg.eye_w, cfg.eye_h, sbs_w, sbs_h,
                        false, color_plan, None, 1,
                    )?;
                }
                #[cfg(not(target_os = "macos"))]
                { let _ = &job; unreachable!(); }
            }
            FrameSink::WideSurface { p210 } => {
                // The 16-bit chain end to end (a 10-bit stream's 10 bits
                // survive into the cross and the eye), each eye graded (a
                // no-op for an identity plan), then composed into the
                // encoder's surface: P210 (true 4:2:2) for ProRes, P010 for
                // HEVC Main10.
                #[cfg(target_os = "macos")]
                {
                    let (left, right) = frame.project_16(pipeline, &job)
                        .ok_or_else(|| Error::Ffmpeg("a 10-bit surface from a frame held at 8 bits".into()))??;
                    // As a pair: what the stack reads off the frame (the
                    // tone controls' levels) is then one thing for both eyes.
                    let (left_g, right_g) = pipeline.apply_color_stack_pair_16(
                        &left, &right, cfg.eye_w, cfg.eye_h, color_plan, None)?;
                    let l_final = left_g.as_ref().unwrap_or(&left);
                    let r_final = right_g.as_ref().unwrap_or(&right);
                    encode_wide_surface(
                        pipeline, &mut encoder, l_final, r_final, cfg.eye_w, cfg.eye_h, sbs_w, sbs_h,
                        false, p210, 1,
                    )?;
                }
                #[cfg(not(target_os = "macos"))]
                { let _ = (&job, p210); unreachable!(); }
            }
            FrameSink::Readback => {
                // The 8-bit chain, read back; the colour stack runs on the
                // SBS readback. The encoder still honours `cfg.bit_depth`
                // (a 10-bit codec gets the 8-bit pixels widened: nothing is
                // lost against the 8-bit source).
                let (left, right) = frame.project_8(pipeline, &job, &mut scratch)?;
                let sbs = pipeline.compose_sbs_textures(&left, &right, cfg.eye_w, cfg.eye_h)?;
                let rgb = pipeline.read_texture_rgb8(&sbs, sbs_w, sbs_h)?;
                let mut graded = if color_any {
                    apply_color_stack_rgb8_sbs(
                        pipeline, color_plan, rgb, sbs_w, sbs_h, cfg.eye_w)?
                } else { rgb };
                // "BeyondVR Hack" — last, on the graded SBS (padding stays black).
                if color_plan.eye_scale != 1.0 {
                    graded = pipeline.apply_eye_scale_sbs_rgb8(
                        &graded, sbs_w, sbs_h, cfg.eye_w, color_plan.eye_scale)?;
                }
                encoder.encode_frame(&graded)?;
            }
        }

        // Released after its encode: every GPU read of a decoded surface
        // has completed by now.
        drop(frame);
        frame_idx += 1;
        written += 1;
        let elapsed = t_start.elapsed().as_secs_f32().max(1e-3);
        progress_cb(ExportProgress {
            frame_idx: written,
            total_frames: total_est,
            fps_avg: written as f32 / elapsed,
        });
    }

    encoder.finish()?;
    // Audio: trim window in source time = (trim_in, written·dt). Passthrough
    // mux copies the source's first audio track (GoPro `.360` carries AAC);
    // multi-segment uses an ffconcat playlist so the chain's audio is one
    // continuous timeline the global (trim_in, dur) window cuts from.
    if one_pass {
        // Audio already muxed inline — drop the playlist temp, if any.
        if let Some(t) = one_pass_audio_tmp { std::fs::remove_file(t).ok(); }
    } else {
        finalize_eac_audio(
            cfg, &video_tmp,
            trim_in_frame as f64 * dt, written as f64 * dt,
        )?;
    }
    finalize_metadata(
        &cfg.output_path, cfg.inject_youtube_vr180, cfg.inject_apmp,
    )?;
    tracing::info!("{tag}: done, {} frames in {:.2?}", written, t_start.elapsed());
    Ok(())
}


/// Zero-copy EAC → VT export (macOS). The hardware-accelerated arm of
/// [`export_eac`] — mirrors `export_fisheye_osv_zerocopy_p010`:
///
/// 1. `ZeroCopyStreamPairIter` — VT decodes both HEVC streams to P010
///    IOSurfaces, wrapped as wgpu textures (no `av_hwframe_transfer`).
/// 2. `nv12_to_eac_cross` ×2 — GPU cross assembly (replaces the CPU
///    `assemble_lens_*` + RGB repack of the portable path).
/// 3. `project_cross_texture_to_equirect_texture` ×2 — stab + RS +
///    view-adjust, same shader the preview uses.
/// 4. Compose + color directly into the encode IOSurface:
///    8-bit H.265 → BGRA (color stack fused into the compose);
///    10-bit H.265 / ProRes-VT → per-eye color then P010 planes.
/// 5. `encode_pixel_buffer[_p010]` → VideoToolbox.
///
/// Trim uses the iterator's PRECISE seek (keyframe run-in handled
/// internally), so a late trim-in costs ≤ 1 GOP of decode instead of
/// the whole preceding clip.
///
/// Bit depth: 10-bit / ProRes output runs the TRUE 16-bit chain
/// (`nv12_to_eac_cross_16` → `project_..._16` → P010) so the source's
/// 10 bits survive end to end; 8-bit output uses the 8-bit chain into
/// the BGRA compose.
#[cfg(target_os = "macos")]
fn export_eac_zerocopy_vt(
    pipeline: std::sync::Arc<Device>,
    cfg: FisheyeExportConfig,
    per_eye: Vec<EacPerEyeFrame>,
    (lens_l, lens_r): (crate::gpu::EacLensAdjust, crate::gpu::EacLensAdjust),
    progress_cb: &mut dyn FnMut(ExportProgress),
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<()> {
    let raw = crate::decode::SegmentedZeroCopyPairIter::new(&cfg.segments, 0)?;
    // Temporal NR, if requested, denoises the s0/s4 P010 streams on the GPU
    // before EAC cross assembly (matches the Python app's source-stream
    // denoise) — no CPU readback.
    let decoder = if cfg.denoise_strength > 0.0 && crate::vt_denoise::is_supported() {
        tracing::info!(
            "export_eac (zc): temporal NR ENGAGED on GPU (strength={:.2})",
            cfg.denoise_strength
        );
        crate::decode::ZcEacDecoder::Denoising(
            crate::decode::DenoisingZeroCopyEacIter::new(raw, cfg.denoise_strength)?,
        )
    } else {
        crate::decode::ZcEacDecoder::Raw(raw)
    };
    run_eac_frames(
        &pipeline, &cfg, "export_eac (zc)", decoder, &per_eye, (lens_l, lens_r),
        |video_tmp, sbs_w, sbs_h, span| {
            let is_prores_vt = matches!(cfg.encoder, EncoderBackend::ProResVideoToolbox);
            let ten_bit = cfg.bit_depth == 10 || is_prores_vt;
            // A spatial video export feeds the same P010 surfaces to the MV-HEVC
            // encoder (`prepare_spatial` pinned 10-bit HEVC, so `ten_bit` holds).
            let encoder: ExportEncoder = if let Some(enc) = open_spatial_encoder(&cfg, video_tmp)? {
                enc
            } else if is_prores_vt {
                H265Encoder::create_zero_copy_vt_prores(
                    video_tmp, sbs_w, sbs_h, cfg.fps, cfg.prores_profile)?.into()
            } else if ten_bit {
                H265Encoder::create_zero_copy_vt_p010(
                    video_tmp, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps)?.into()
            } else {
                H265Encoder::create_zero_copy_vt(
                    video_tmp, sbs_w, sbs_h, cfg.fps, cfg.bitrate_kbps)?.into()
            };
            tracing::info!(
                "export_eac (zc): VT zero-copy ENGAGED — {} ({}x{}, trim {}..{}, audio {})",
                if cfg.spatial.is_some() { "MV-HEVC Main10 P010 (spatial video)" }
                else if is_prores_vt { "ProRes-VT P210 (4:2:2)" } else if ten_bit { "HEVC Main10 P010" } else { "HEVC Main BGRA" },
                sbs_w, sbs_h, span.trim_in_frame,
                span.trim_out_frame.map(|f| f.to_string()).unwrap_or_else(|| "end".into()),
                if span.one_pass { "one-pass inline" } else { "two-pass finalize" },
            );
            Ok((encoder, if ten_bit { FrameSink::WideSurface { p210: is_prores_vt } } else { FrameSink::BgraSurface }))
        },
        progress_cb, &cancel,
    )
}

/// Windows GPU-resident EAC export — the GoPro `.360` analog of
/// [`export_fisheye_osv_gpu_resident`], with the EAC per-frame core of the
/// macOS [`export_eac_zerocopy_vt`]. NVDEC decodes both EAC HEVC streams;
/// D3D11 converts each P010→RGBA16; wgpu assembles the two lens crosses
/// (`rgba16_to_eac_cross`), projects each eye (equirect or normalized
/// fisheye, with the GUI-computed stab/RS + view-adjust), runs the color
/// stack, and composes a video-range P010 SBS fed to NVENC over CUDA — no
/// CPU readback, no swscale, no CPU `assemble_lens_*`.
///
/// `per_eye[absolute_frame_idx]` carries the precomputed per-frame
/// `(rotation, RS)` (built by the GUI, same as the portable path). The
/// absolute frame index is derived from each pair's pts, so the keyframe
/// run-in after a trim seek stays aligned. Any failure returns `Err` so
/// `export_eac` falls back to the portable path.
///
/// 10-bit only (the gate requires `bit_depth == 10`): the source's 10 bits
/// survive end to end (P010 → Rgba16 cross → Rgba16 project → P010 encode),
/// matching the macOS VT 10-bit arm. 8-bit output / libx265 / multi-segment
/// take the portable path.
#[cfg(target_os = "windows")]
fn export_eac_gpu_resident(
    pipeline: Arc<Device>,
    cfg: FisheyeExportConfig,
    per_eye: Vec<EacPerEyeFrame>,
    (lens_l, lens_r): (crate::gpu::EacLensAdjust, crate::gpu::EacLensAdjust),
    ctx: crate::interop_windows::VulkanImportCtx,
    iter: crate::fisheye_decode::SegmentedD3d11SharedStreamPairIter,
    nvenc_tail: bool,
    progress_cb: &mut impl FnMut(ExportProgress),
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    use crate::nvenc_cuda::{CudaNvencEncoder, SharedP010Frame};
    use crate::gpu::Lens;
    use crate::fisheye_decode::SharedEacPair;

    // NVENC on a machine with CUDA keeps the fully GPU-resident handoff
    // (`nvenc_tail`, from `eac_arms`); every other encoder takes the
    // readback encode tail (same split as the OSV arms) — the
    // decode/assemble/project/color front end is identical either way.
    // The CUDA bindings panic where their library is not: asked again here,
    // so that no caller can reach them without it.
    if nvenc_tail {
        crate::nvenc_cuda::available().map_err(|why| Error::Ffmpeg(format!("CUDA: {why}")))?;
    }

    // Bind the device-0 primary CUDA context to THIS thread; ffmpeg's CUDA
    // hwdevice + our external-memory imports both share it. NVENC tail only —
    // the readback tail never touches CUDA.
    let _cuda = if nvenc_tail {
        Some(cudarc::driver::CudaDevice::new(0)
            .map_err(|e| Error::Ffmpeg(format!("cuda primary ctx: {e:?}")))?)
    } else { None };

    let dims = iter.dims();
    let (nw, nh) = iter.native_dims();
    let sbs_w = cfg.eye_w * 2;
    let sbs_h = cfg.eye_h;
    let fisheye_out = matches!(cfg.projection, FisheyeExportProjection::Fisheye);
    tracing::info!(
        "export_eac (GPU-resident): EAC native {}x{} (cross_w={}) → {}x{} SBS → {}, proj={:?}",
        nw, nh, dims.cross_w(), sbs_w, sbs_h,
        if nvenc_tail { "NVENC(CUDA)".to_string() } else { format!("{:?} (readback feed)", cfg.encoder) },
        cfg.projection
    );

    let dt = 1.0 / cfg.fps as f64;
    let t_in = cfg.trim_in_s.unwrap_or(0.0).max(0.0);
    let t_out = cfg.trim_out_s.map(|t| t.max(t_in + 1e-3)).unwrap_or(f64::INFINITY);
    let trim_in_frame = (t_in * cfg.fps as f64).round() as u32;
    let total_frames_to_write = if t_out.is_finite() {
        ((t_out - t_in) * cfg.fps as f64).round() as u64
    } else {
        (per_eye.len() as f64 - t_in * cfg.fps as f64).round().max(0.0) as u64
    };

    let mut iter = iter;
    if t_in > 0.001 { iter.seek(t_in)?; }

    // One-pass: encode straight to the final file with the stereo audio
    // muxed inline — no `.video.tmp` + full re-mux copy, which at ProRes
    // bitrates took longer than the encode. Both tails carry it (NVENC via
    // `CudaNvencEncoder`'s InlineAudio, ProRes/libx265 via the shared
    // `attach_audio_passthrough`); ambisonic/APAC keep temp+finalize.
    let one_pass = one_pass_audio_eligible(&cfg);
    let video_tmp = if one_pass { cfg.output_path.clone() }
                    else { video_only_temp_path(&cfg.output_path) };
    let one_pass_audio = if one_pass {
        Some(stereo_audio_source(&cfg, t_in, total_frames_to_write as f64 / cfg.fps as f64))
    } else { None };
    // (source, offset, clip) for whichever encode thread engages — the
    // source is the ffconcat chain playlist for a merged recording, so
    // multi-segment audio is one continuous timeline the window cuts from.
    let enc_audio = one_pass_audio.as_ref().map(|(asrc, _, aoff)| {
        (asrc.clone(), *aoff, total_frames_to_write as f64 / cfg.fps as f64)
    });

    // ── Encode tail, by backend (mirrors the OSV arms) ────────────────
    // NVENC: ring of CUDA-shared P010 frames — main composes frame N+k
    // while the encode thread feeds NVENC frame N.
    // ProRes / libx265: the encode thread owns an `H265Encoder` and reports
    // its native input over a format handshake; the main thread composes
    // P010 / P210 / RGBA64 on the GPU and reads the planes back. ProRes
    // itself encodes on FFmpeg's Vulkan device when `prores_ks_vulkan` is
    // available (CPU `prores_ks` fallback inside the encoder open).
    struct EncMsg { y_ptr: u64, y_pitch: usize, uv_ptr: u64, uv_pitch: usize }
    enum EncFrame {
        P010 { y: Vec<u8>, uv: Vec<u8> },
        Yuv422 { y: Vec<u8>, uv: Vec<u8> },
        Rgba64(Vec<u8>),
    }
    #[derive(Clone, Copy, PartialEq)]
    enum ZcFeed { P010, Yuv422P10, Rgba64 }
    enum Tail {
        Nvenc {
            ring: Vec<SharedP010Frame>,
            enc_tx: std::sync::mpsc::SyncSender<EncMsg>,
            handle: std::thread::JoinHandle<Result<u64>>,
        },
        Readback {
            feed: ZcFeed,
            frame_tx: std::sync::mpsc::SyncSender<EncFrame>,
            handle: std::thread::JoinHandle<Result<u64>>,
        },
    }
    const RING: usize = 4;
    let tail = if nvenc_tail {
        let ring: Vec<SharedP010Frame> = (0..RING)
            .map(|_| SharedP010Frame::new(&ctx, &pipeline.device, sbs_w, sbs_h))
            .collect::<Result<Vec<_>>>()?;
        tracing::info!("export_eac (GPU-resident): {RING}-slot shared P010 ring ready");
        let (enc_tx, enc_rx) = std::sync::mpsc::sync_channel::<EncMsg>(RING - 2);
        let (efps, ebr, etmp) = (cfg.fps, cfg.bitrate_kbps, video_tmp.clone());
        let nv_audio = enc_audio.clone();
        let handle = std::thread::spawn(move || -> Result<u64> {
            let _cuda = cudarc::driver::CudaDevice::new(0)
                .map_err(|e| Error::Ffmpeg(format!("encode-thread cuda ctx: {e:?}")))?;
            let mut encoder = CudaNvencEncoder::new(&etmp, sbs_w, sbs_h, efps, ebr, nv_audio)?;
            let mut n: u64 = 0;
            while let Ok(m) = enc_rx.recv() {
                unsafe { encoder.encode_cuda_planes(m.y_ptr, m.y_pitch, m.uv_ptr, m.uv_pitch)?; }
                n += 1;
            }
            encoder.finish()?;
            Ok(n)
        });
        tracing::info!("export_eac (GPU-resident): NVENC(CUDA) encode thread up");
        Tail::Nvenc { ring, enc_tx, handle }
    } else {
        // ProRes: warm the process-wide FFmpeg Vulkan device NOW, before the
        // decode/GPU threads load the driver — a cold device create
        // mid-export measured 21–63 s (vs ~0.2 s quiescent). No-op after the
        // first export.
        if cfg.encoder == EncoderBackend::ProResKs
            && std::env::var_os("VR180_NO_PRORES_VULKAN").is_none()
        {
            let t0 = std::time::Instant::now();
            let ok = crate::encode::warm_prores_vulkan();
            tracing::info!(
                "export_eac (GPU-resident): prores_ks_vulkan warm = {ok} ({:?})",
                t0.elapsed());
        }
        let (frame_tx, frame_rx) = std::sync::mpsc::sync_channel::<EncFrame>(2);
        let (fmt_tx, fmt_rx) = std::sync::mpsc::sync_channel::<ZcFeed>(1);
        let enc_video_tmp = video_tmp.clone();
        let (enc_backend, enc_fps, enc_bitrate, enc_bd, enc_prores) =
            (cfg.encoder, cfg.fps, cfg.bitrate_kbps, cfg.bit_depth, cfg.prores_profile);
        let rb_audio = enc_audio.clone();
        let handle = std::thread::spawn(move || -> Result<u64> {
            let mut encoder = open_h265_encoder(
                &enc_video_tmp, sbs_w, sbs_h, enc_fps, enc_bitrate,
                enc_backend, enc_bd, enc_prores,
            )?;
            if let Some((asrc, off, dur)) = rb_audio {
                if let Err(e) = encoder.attach_audio_passthrough(&asrc, off, dur) {
                    tracing::warn!("one-pass audio attach failed: {e} — video-only output");
                }
            }
            // Report the encoder's native input so the main thread produces
            // the matching layout. On create-failure we never send → main's
            // recv errs and the pipeline winds down; the error surfaces at
            // the join.
            let _ = fmt_tx.send(if encoder.wants_p010() {
                ZcFeed::P010
            } else if encoder.wants_yuv422p10() {
                ZcFeed::Yuv422P10
            } else {
                ZcFeed::Rgba64
            });
            let mut n: u64 = 0;
            while let Ok(f) = frame_rx.recv() {
                match f {
                    EncFrame::P010   { y, uv } => encoder.encode_frame_p010(&y, &uv)?,
                    EncFrame::Yuv422 { y, uv } => encoder.encode_frame_yuv422p10_msb(&y, &uv)?,
                    EncFrame::Rgba64(b)        => encoder.encode_frame_rgba64(&b)?,
                }
                n += 1;
            }
            encoder.finish()?;
            Ok(n)
        });
        // Block until the encoder is open and reports its input format.
        let feed = fmt_rx.recv().unwrap_or(ZcFeed::Rgba64);
        tracing::info!(
            "export_eac (GPU-resident): encode input = {}",
            match feed {
                ZcFeed::P010 => "P010 (GPU compose, no swscale)",
                ZcFeed::Yuv422P10 => "P210→yuv422p10 (GPU 4:2:2 compose → ProRes, no swscale)",
                ZcFeed::Rgba64 => "RGBA64 (swscale)",
            }
        );
        Tail::Readback { feed, frame_tx, handle }
    };

    let color_plan = cfg.color_stack.clone();
    let view = cfg.view_adjust;
    let view_active = !view.is_identity();
    let (v_l, v_r) = view.per_eye_matrices();

    // Decode sub-thread (D3D11/NVDEC only — never touches CUDA/wgpu), so the
    // ~10 ms dual-stream decode overlaps the GPU compose + NVENC on this thread.
    let (pair_tx, pair_rx) = std::sync::mpsc::sync_channel::<SharedEacPair>(3);
    let cancel_dec = cancel.clone();
    let decode_handle = std::thread::spawn(move || -> Result<()> {
        loop {
            if cancel_dec.load(Ordering::SeqCst) { break; }
            match iter.next_pair() {
                Ok(Some(p)) => { if pair_tx.send(p).is_err() { break; } }
                Ok(None) => break,
                // A decode failure mid-stream must FAIL the export: finalizing
                // here would write a short file and report success (silent
                // data loss in a batch). Cancel / dropped-receiver above are
                // normal early stops and stay Ok.
                Err(e) => {
                    tracing::warn!("gpu-resident EAC decode: {e}");
                    return Err(e);
                }
            }
        }
        Ok(())
    });

    let t_start = std::time::Instant::now();
    let mut written: u64 = 0;

    loop {
        let sp = match pair_rx.recv() { Ok(s) => s, Err(_) => break };
        if cancel.load(Ordering::SeqCst) { break; }
        if sp.pts_s.is_finite() && sp.pts_s >= t_out { break; }
        // Drop the keyframe run-in (pts before trim-in).
        if sp.pts_s.is_finite() && sp.pts_s < t_in - 0.5 * dt { continue; }

        // Absolute source frame index → per-eye stab/RS lookup (identity
        // past the end / when stabilization is off and per_eye is empty).
        let abs_idx = if sp.pts_s.is_finite() && sp.pts_s >= 0.0 {
            (sp.pts_s / dt).round() as usize
        } else { trim_in_frame as usize + written as usize };
        let ((mut rl, sl), (mut rr, sr)) = per_eye.get(abs_idx).copied()
            .unwrap_or((
                (EquirectRotation::IDENTITY, crate::gpu::EquirectRsParams::DISABLED),
                (EquirectRotation::IDENTITY, crate::gpu::EquirectRsParams::DISABLED),
            ));
        // View-adjust (pano ± stereo) AFTER stab — same convention as the
        // portable/macOS EAC path. Left eye = Lens B, right eye = Lens A.
        if view_active {
            rl = EquirectRotation(crate::panomap::mat3_mul_row_major(&rl.0, &v_l));
            rr = EquirectRotation(crate::panomap::mat3_mul_row_major(&rr.0, &v_r));
        }

        // Import both streams (RGBA16, native res) + assemble the two lens
        // crosses on the GPU (16-bit, so the 10 bits survive).
        let s0_tex = unsafe { ctx.import_rgba16(&pipeline.device, &sp.s0) }?;
        let s4_tex = unsafe { ctx.import_rgba16(&pipeline.device, &sp.s4) }?;
        let cross_a = pipeline.rgba16_to_eac_cross(&s0_tex, &s4_tex, Lens::A, dims)?;
        let cross_b = pipeline.rgba16_to_eac_cross(&s0_tex, &s4_tex, Lens::B, dims)?;

        let (left16, right16) = if fisheye_out {
            (pipeline.project_cross_texture_to_fisheye_texture_16(&cross_b, cfg.eye_w, cfg.eye_h, rl, sl, &lens_l)?,
             pipeline.project_cross_texture_to_fisheye_texture_16(&cross_a, cfg.eye_w, cfg.eye_h, rr, sr, &lens_r)?)
        } else {
            (pipeline.project_cross_texture_to_equirect_texture_16(&cross_b, cfg.eye_w, cfg.eye_h, rl, sl, &lens_l)?,
             pipeline.project_cross_texture_to_equirect_texture_16(&cross_a, cfg.eye_w, cfg.eye_h, rr, sr, &lens_r)?)
        };
        // As a pair: what the stack reads off the frame (the tone controls'
        // levels) is then one thing for both eyes.
        let (left_g, right_g) = pipeline.apply_color_stack_pair_16(&left16, &right16, cfg.eye_w, cfg.eye_h, &color_plan, None)?;
        let l_final = left_g.as_ref().unwrap_or(&left16);
        let r_final = right_g.as_ref().unwrap_or(&right16);

        match &tail {
            Tail::Nvenc { ring, enc_tx, .. } => {
                // Compose video-range Rec.709 P010 plane textures
                // (AVCOL_RANGE_MPEG — the distribution standard, consistent
                // with the portable path), then copy into this ring slot's
                // CUDA-shared linear images.
                let sh = &ring[written as usize % RING];
                let (y_opt, uv_opt) = pipeline.compose_sbs_to_p010_textures(l_final, r_final, cfg.eye_w, cfg.eye_h, false)?;
                {
                    let mut enc = pipeline.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("gpu_resident_eac_copy_to_shared"),
                    });
                    let copy = |enc: &mut wgpu::CommandEncoder, src: &wgpu::Texture, dst: &wgpu::Texture, w: u32, h: u32| {
                        enc.copy_texture_to_texture(
                            wgpu::TexelCopyTextureInfo { texture: src, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                            wgpu::TexelCopyTextureInfo { texture: dst, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                        );
                    };
                    copy(&mut enc, &y_opt, sh.y_texture(), sbs_w, sbs_h);
                    copy(&mut enc, &uv_opt, sh.uv_texture(), sbs_w / 2, sbs_h / 2);
                    pipeline.queue.submit(Some(enc.finish()));
                }
                let _ = pipeline.device.poll(wgpu::PollType::wait_indefinitely());

                // Hand the (Copy) CUDA plane pointers to the encode thread.
                let (y_ptr, y_pitch) = sh.y_cuda();
                let (uv_ptr, uv_pitch) = sh.uv_cuda();
                if enc_tx.send(EncMsg { y_ptr, y_pitch, uv_ptr, uv_pitch }).is_err() {
                    break; // encode thread died — surfaced at join
                }
            }
            Tail::Readback { feed, frame_tx, .. } => {
                // GPU compose in the encoder's native layout, read the
                // planes back, hand them to the encode thread (which
                // overlaps its ProRes/x265 work with the next frame's
                // decode + GPU stage). Same feeds as the OSV zc arm.
                let frame = match feed {
                    ZcFeed::P010 => {
                        let (y_tex, uv_tex) = pipeline.compose_sbs_to_p010_textures(
                            l_final, r_final, cfg.eye_w, cfg.eye_h, false,
                        )?;
                        let y = pipeline.read_texture_planar(&y_tex, sbs_w, sbs_h, 2)?;
                        let uv = pipeline.read_texture_planar(&uv_tex, sbs_w / 2, sbs_h / 2, 4)?;
                        EncFrame::P010 { y, uv }
                    }
                    ZcFeed::Yuv422P10 => {
                        // ProRes: GPU does RGB→YUV 4:2:2 (P210 planes, full
                        // vertical chroma, video-range); the encode thread
                        // deinterleaves + LSB-aligns into yuv422p10le. No
                        // CPU RGB→YUV swscale at all.
                        let (y_tex, uv_tex) = pipeline.compose_sbs_to_p210_textures(
                            l_final, r_final, cfg.eye_w, cfg.eye_h, false,
                        )?;
                        let y = pipeline.read_texture_planar(&y_tex, sbs_w, sbs_h, 2)?;
                        let uv = pipeline.read_texture_planar(&uv_tex, sbs_w / 2, sbs_h, 4)?;
                        EncFrame::Yuv422 { y, uv }
                    }
                    ZcFeed::Rgba64 => {
                        let sbs_tex_16 = pipeline.compose_sbs_textures_16(
                            l_final, r_final, cfg.eye_w, cfg.eye_h,
                        )?;
                        EncFrame::Rgba64(
                            pipeline.read_texture_rgba64(&sbs_tex_16, sbs_w, sbs_h)?
                        )
                    }
                };
                if frame_tx.send(frame).is_err() {
                    break; // encoder failed to open — surfaced at join
                }
            }
        }

        drop(sp);
        written += 1;
        progress_cb(ExportProgress {
            frame_idx: written,
            total_frames: total_frames_to_write,
            fps_avg: written as f32 / t_start.elapsed().as_secs_f32().max(1e-3),
        });
    }

    drop(pair_rx);
    let decode_result = decode_handle.join();
    let enc_result = match tail {
        Tail::Nvenc { ring, enc_tx, handle } => {
            drop(enc_tx); // end the encode thread's recv loop → flush + finish
            let r = handle.join();
            drop(ring);   // free shared frames only AFTER the encoder is done reading
            r
        }
        Tail::Readback { frame_tx, handle, .. } => {
            drop(frame_tx); // end the encode thread's recv loop → flush + finish
            handle.join()
        }
    };
    match enc_result {
        Ok(Ok(_)) => {}
        Ok(Err(e)) => return Err(e),
        Err(_) => return Err(Error::Ffmpeg("gpu-resident EAC encode thread panicked".into())),
    }
    // A mid-stream decode failure must NOT finalize: doing so wrote a short
    // file and reported success (silent data loss in a batch run). A user
    // cancel is not a failure — the partial file is kept deliberately.
    match decode_result {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            if cancel.load(Ordering::SeqCst) {
                tracing::info!("export_eac (GPU-resident): cancelled; decode also reported: {e}");
            } else {
                return Err(e);
            }
        }
        Err(_) => return Err(Error::Ffmpeg("export_eac (GPU-resident): decode thread panicked".into())),
    }
    // Audio + metadata. One-pass (readback tail, stereo): audio was muxed
    // inline straight into the final file — just drop the playlist temp.
    // Otherwise (NVENC tail, ambisonic/APAC): same finalize as the portable
    // EAC path (handles the GoPro ambisonic / APAC tracks + ffconcat).
    if one_pass {
        if let Some((_, atmp, _)) = one_pass_audio {
            if let Some(t) = atmp { std::fs::remove_file(t).ok(); }
        }
    } else {
        finalize_eac_audio(&cfg, &video_tmp, trim_in_frame as f64 * dt, written as f64 * dt)?;
    }
    finalize_metadata(
        &cfg.output_path, cfg.inject_youtube_vr180, cfg.inject_apmp,
    )?;
    tracing::info!(
        "export_eac (GPU-resident): done, {} frames in {:.2?} ({:.1} fps)",
        written, t_start.elapsed(), written as f32 / t_start.elapsed().as_secs_f32().max(1e-3)
    );
    Ok(())
}

// ── Fast path: zero-copy OSV → P010 → VT ──────────────────────────
//
// Runs only on macOS with VT encode + 10-bit + OSV source. Pulls VT-
// decoded CVPixelBuffers from `ZeroCopyDualStreamFisheyeIter`, wraps
// their P010 IOSurface planes as wgpu textures (no swscale, no CPU
// upload), projects each eye straight from its planes (`EyePicture::Planes`)
// (YCbCr→RGB happens inline in the shader), composes into the P010
// encode IOSurface, and hands the CVPixelBuffer to VT.
//
// At native OSV resolution (3840 × 3840 × 2 streams × 10-bit) this
// eliminates ~840 MB / frame of CPU bandwidth that the regular path
// pays for the swscale P010LE→RGBA64LE + stride repack + queue.write_texture.
#[cfg(target_os = "macos")]
fn export_fisheye_osv_zerocopy_p010(
    pipeline: Arc<Device>,
    cfg: FisheyeExportConfig,
    progress_cb: &mut dyn FnMut(ExportProgress),
    cancel: Arc<AtomicBool>,
    // Pre-opened generic-SBS iterator, when the caller's gate chose that
    // source and the open succeeded. `None` for every dual-stream export.
    sbs_iter: Option<crate::fisheye_decode::VtSharedSbsIter>,
) -> Result<()> {
    use crate::fisheye_decode::{DenoisingZeroCopyIter, ZcDecoder, ZeroCopyDualStreamFisheyeIter};

    // Per-segment durations (for a merged recording): chain the decoder, rebase
    // pts, and total the frame count. Fast moov probe (no find_stream_info).
    // MUST be the VIDEO-track duration: seam boundaries feed both the pts
    // rebase and the stab quat index. The movie (mvhd) duration is the
    // longest track — audio overhangs video by ~half a frame on OSV, which
    // shifted every post-seam frame onto the NEXT quat (one-frame stab lag
    // past each seam) and skewed trim grids by a frame.
    let seg_durs: Vec<f64> = if cfg.segments.len() > 1 {
        cfg.segments.iter()
            .map(|p| crate::decode::probe_video_duration_via_moov(p).ok()
                .or_else(|| crate::decode::probe_duration_via_moov(p).ok())
                .or_else(|| crate::decode::probe_video(p).ok().map(|pr| pr.duration_sec))
                .unwrap_or(0.0))
            .collect()
    } else { Vec::new() };

    let decoder = if let Some(it) = sbs_iter {
        // Generic SBS: one VT stream, no chaining, no denoise (gated out at
        // the caller). `eye_dims()` is PER-EYE, so `resolve_calib_pair` below
        // and the projections' src_w/src_h are unchanged.
        tracing::info!("fisheye_export (zero-copy): generic SBS, single VT stream");
        ZcDecoder::Sbs(it)
    } else {
        // Open zero-copy decoder. OSV swap convention mirrors
        // DualStreamFisheyeIter: dual-stream default swap ⊕ user toggle (DJI:
        // Lens A == stream 0 == right eye). A merged recording chains its
        // segments into one stream.
        let raw = if cfg.segments.len() > 1 {
            ZeroCopyDualStreamFisheyeIter::new_segmented(
                &cfg.segments, &seg_durs, 0, cfg.source_kind.dual_stream_iter_swap(cfg.fisheye_swap_eyes),
            )?
        } else {
            ZeroCopyDualStreamFisheyeIter::new(&cfg.source_path, 0, cfg.source_kind.dual_stream_iter_swap(cfg.fisheye_swap_eyes))?
        };
        // Temporal NR, if requested, wraps the decoder and denoises the P010
        // IOSurfaces on the GPU (no CPU readback) — the whole reason this path
        // is fast. Falls back to the raw decoder when off / unsupported.
        if cfg.denoise_strength > 0.0 && crate::vt_denoise::is_supported() {
            tracing::info!(
                "fisheye_export (zero-copy): temporal NR ENGAGED on GPU (strength={:.2})",
                cfg.denoise_strength
            );
            ZcDecoder::Denoising(DenoisingZeroCopyIter::new(raw, cfg.denoise_strength)?)
        } else {
            ZcDecoder::Raw(raw)
        }
    };
    // The clip's length in output frames (duration × nominal fps, holes
    // included). A chain rounds the sum of its segments' durations.
    let clip_slots = if cfg.segments.len() > 1 {
        (seg_durs.iter().sum::<f64>() * cfg.fps as f64).round() as usize
    } else {
        crate::decode::probe_video(&cfg.source_path)
            .map(|p| (p.duration_sec * p.fps as f64).round() as usize)
            .unwrap_or(0)
    }.max(1);
    run_fisheye_frames(
        &pipeline, &cfg, "fisheye_export (zero-copy)", decoder, clip_slots,
        |enc_out, sbs_w, sbs_h, readout_s| open_zero_copy_sink(&cfg, enc_out, sbs_w, sbs_h, readout_s),
        progress_cb, &cancel,
    )
}

// ── Fast path: zero-copy OSV → d3d11va → Vulkan → libx265 (Windows) ────
//
// The Windows analogue of `export_fisheye_osv_zerocopy_p010`. Pulls
// GPU-resident RGBA16 eye textures from `D3d11SharedDualStreamIter`
// (NVDEC d3d11va decode + a D3D11 compute P010→RGBA16 convert at native
// res), imports each into wgpu via `VK_KHR_external_memory_win32`, runs
// the same RS-aware KB projection + 16-bit color stack + SBS compose the
// preview uses, then reads back RGB48 and hands it to libx265. The encoder
// tail is identical to the portable path — only the decode → projection
// handoff stays GPU-resident (no swscale, no per-frame CPU upload).
//
// Scope: HalfEquirect + HEVC(libx265). Errors are hard (the caller already
// committed to this path after a successful iter/ctx open); they propagate
// rather than silently restart on the CPU path mid-stream.
#[cfg(target_os = "windows")]
fn export_fisheye_osv_zerocopy_d3d11(
    pipeline: Arc<Device>,
    cfg: FisheyeExportConfig,
    ctx: crate::interop_windows::VulkanImportCtx,
    mut iter: crate::fisheye_decode::ZcFisheyeSource,
    progress_cb: &mut impl FnMut(ExportProgress),
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    let (src_w, src_h) = iter.eye_dims(); // == native (work clamped to native)
    let (nw, nh) = iter.native_dims();
    tracing::info!(
        "fisheye_export (zero-copy): work {}x{} (native {}x{}) → {}x{} SBS",
        src_w, src_h, nw, nh, cfg.eye_w * 2, cfg.eye_h
    );

    // ── Per-eye calib + stab from the OSV protobuf (same as portable) ──
    let dji_osv_imu: Option<vr180_fisheye::DjiOsvImu> = resolve_export_imu(&cfg);
    let source_calib = resolve_source_calib_pair(&cfg, src_w, src_h, dji_osv_imu.as_ref());
    let (calib_left, calib_right) = view_calib_pair(&cfg, source_calib);

    // WHOLE-CHAIN frame count — a merged recording's stab table must cover
    // every segment (probing source_path alone = segment 0 only, which
    // truncated stab to identity past the first seam).
    let timeline = export_timeline(&cfg);
    let clip_slots = if cfg.segments.len() > 1 {
        cfg.segments.iter()
            .map(|s| chain_segment_frames(s, cfg.fps))
            .sum::<usize>()
    } else {
        crate::decode::probe_video(&cfg.source_path)
            .map(|p| (p.duration_sec * p.fps as f64).round() as usize)
            .unwrap_or(0)
    }
    .max(1);
    let total_clip_frames = timeline_frames_or(timeline.as_ref(), clip_slots);
    let stab_rotations: Option<Vec<EquirectRotation>> = if cfg.stabilize {
        dji_osv_imu.as_ref().and_then(|osv| {
            let max_corr = if cfg.dji_max_corr_deg > 0.0 {
                cfg.dji_max_corr_deg
            } else { f32::INFINITY };
            crate::dji_imu::compute_dji_stabilization(
                osv, total_clip_frames, max_corr, cfg.dji_smooth_ms, cfg.fps, cfg.dji_responsiveness,
            ).ok().map(|s| s.per_frame)
        })
    } else { None };
    tracing::info!(
        "fisheye_export (zero-copy): stab = {}",
        if stab_rotations.is_some() { "engaged" } else { "off" }
    );

    // ── Trim ───────────────────────────────────────────────────────
    let t_in = cfg.trim_in_s.unwrap_or(0.0).max(0.0);
    if t_in > 0.001 { iter.seek(t_in)?; }
    let t_out = cfg.trim_out_s
        .map(|t| t.max(t_in + 1e-3))
        .unwrap_or(f64::INFINITY);
    let total_frames_to_write = if t_out.is_finite() {
        ((t_out - t_in) * cfg.fps as f64).round() as u64
    } else {
        (clip_slots as f64 - t_in * cfg.fps as f64).round().max(0.0) as u64
    };

    let sbs_w = cfg.eye_w * 2;
    let sbs_h = cfg.eye_h;
    // One-pass: encode straight to the final file with the stereo audio
    // muxed inline — no `.video.tmp` + full re-mux copy (at ProRes
    // bitrates the copy took longer than the encode).
    let one_pass = one_pass_audio_eligible(&cfg);
    let video_tmp = if one_pass { cfg.output_path.clone() }
                    else { video_only_temp_path(&cfg.output_path) };
    let one_pass_audio = if one_pass {
        Some(stereo_audio_source(&cfg, t_in, total_frames_to_write as f64 / cfg.fps as f64))
    } else { None };

    let dt = 1.0 / cfg.fps as f64;
    let color_plan = cfg.color_stack.clone();
    // Automatic eye-exposure matching (X6): GPU-resident state for this stream.
    let eye_match_state = pipeline.create_eye_match_state();
    let row_readout = export_row_readout(&cfg, dji_osv_imu.as_ref(), src_h);

    // ── 3-stage pipeline ───────────────────────────────────────────
    // The serial path summed decode + GPU + encode per frame; at native
    // res that's encode/readback-bound at ~4 fps. Split it so decode and
    // encode overlap the GPU+readback critical path on the main thread:
    //
    //   [decode thread]  D3D11/NVDEC + P010→RGBA16 convert → SharedFisheyePair
    //        │ sync_channel(3)
    //   [main thread]    import → project(+RS) → color → compose → RGB48 readback
    //        │ sync_channel(2)   (177 MB/frame at 7680×3840 → keep the bound low)
    //   [encode thread]  owns H265Encoder (NVENC, libx265 fallback) → file
    //
    // All three touch DIFFERENT GPU contexts (ffmpeg D3D11 / our dedicated
    // Vulkan device / NVENC's own session), so there's no shared queue to
    // wedge — Lesson #1 stays satisfied. Wall-clock ≈ the slowest stage
    // instead of their sum.
    use crate::fisheye_decode::ZcFisheyeFrame;
    // What the main thread hands the encode thread. P010 = the GPU already
    // did RGB→YUV 4:2:0 (NVENC's native input, no swscale); Yuv422 = GPU
    // RGB→YUV 4:2:2 P210 planes (ProRes — deinterleave + >>6 on the encode
    // thread, no swscale); Rgba64 = swscale fallback (libx265 / 8-bit).
    #[derive(Clone)]
    enum EncFrame {
        P010 { y: Vec<u8>, uv: Vec<u8> },
        Yuv422 { y: Vec<u8>, uv: Vec<u8> },
        Rgba64(Vec<u8>),
    }
    // Which of those the encoder wants — decided by the encode thread once
    // the encoder is open, sent back over the format handshake.
    #[derive(Clone, Copy, PartialEq)]
    enum ZcFeed { P010, Yuv422P10, Rgba64 }
    // ProRes: warm the process-wide FFmpeg Vulkan device NOW, before the
    // decode/GPU threads load the driver — a cold device create mid-export
    // measured 21–63 s (vs ~0.2 s quiescent). No-op after the first export.
    if cfg.encoder == EncoderBackend::ProResKs
        && std::env::var_os("VR180_NO_PRORES_VULKAN").is_none()
    {
        let t0 = std::time::Instant::now();
        let ok = crate::encode::warm_prores_vulkan();
        tracing::info!(
            "fisheye_export (zero-copy): prores_ks_vulkan warm = {ok} ({:?})",
            t0.elapsed());
    }
    let (pair_tx, pair_rx) = std::sync::mpsc::sync_channel::<ZcFisheyeFrame>(3);
    let (frame_tx, frame_rx) = std::sync::mpsc::sync_channel::<EncFrame>(2);
    let (fmt_tx, fmt_rx) = std::sync::mpsc::sync_channel::<ZcFeed>(1);

    // Decode thread — D3D11 only, never touches wgpu. `iter` was already
    // trim-seeked above; just pump frames until EOF, cancel, or the main
    // thread drops the receiver (early stop / error).
    let cancel_dec = cancel.clone();
    let mut iter = iter;
    let decode_handle = std::thread::spawn(move || -> Result<()> {
        loop {
            if cancel_dec.load(Ordering::SeqCst) { break; }
            match iter.next() {
                Ok(Some(p)) => { if pair_tx.send(p).is_err() { break; } }
                Ok(None) => break,
                // See the EAC arm: a mid-stream decode failure must fail the
                // export rather than finalize a truncated file.
                Err(e) => {
                    tracing::warn!("zc export: decode worker: {e}");
                    return Err(e);
                }
            }
        }
        Ok(())
    });

    // Encode thread — owns the encoder so the NVENC→libx265 fallback (and
    // the codec's own threads) live here, off the GPU critical path. The
    // encoder is created HERE so a create failure cleanly drops `rgb_rx`,
    // unblocking the main thread, and surfaces via the join below.
    let enc_video_tmp = video_tmp.clone();
    let (enc_backend, enc_fps, enc_bitrate, enc_bd, enc_prores) =
        (cfg.encoder, cfg.fps, cfg.bitrate_kbps, cfg.bit_depth, cfg.prores_profile);
    // Inline audio: (source, offset, clip) — attached before the first
    // frame on the encode thread (see one_pass above).
    let enc_audio = one_pass_audio.as_ref().map(|(asrc, _, aoff)| {
        (asrc.clone(), *aoff, total_frames_to_write as f64 / cfg.fps as f64)
    });
    let encode_handle = std::thread::spawn(move || -> Result<u64> {
        let mut encoder = open_h265_encoder(
            &enc_video_tmp, sbs_w, sbs_h, enc_fps, enc_bitrate,
            enc_backend, enc_bd, enc_prores,
        )?;
        if let Some((asrc, off, dur)) = enc_audio {
            if let Err(e) = encoder.attach_audio_passthrough(&asrc, off, dur) {
                tracing::warn!("one-pass audio attach failed: {e} — video-only output");
            }
        }
        // Report the encoder's native input so the main thread produces the
        // matching layout. On create-failure we never send → main's recv
        // errs and the pipeline winds down, surfacing the error at the join.
        let _ = fmt_tx.send(if encoder.wants_p010() {
            ZcFeed::P010
        } else if encoder.wants_yuv422p10() {
            ZcFeed::Yuv422P10
        } else {
            ZcFeed::Rgba64
        });
        let mut n: u64 = 0;
        while let Ok(f) = frame_rx.recv() {
            match f {
                EncFrame::P010   { y, uv } => encoder.encode_frame_p010(&y, &uv)?,
                EncFrame::Yuv422 { y, uv } => encoder.encode_frame_yuv422p10_msb(&y, &uv)?,
                EncFrame::Rgba64(b)        => encoder.encode_frame_rgba64(&b)?,
            }
            n += 1;
        }
        encoder.finish()?;
        Ok(n)
    });
    // Block until the encoder is open and reports its input format.
    let feed = fmt_rx.recv().unwrap_or(ZcFeed::Rgba64);
    tracing::info!(
        "fisheye_export (zero-copy): encode input = {}",
        match feed {
            ZcFeed::P010 => "P010 (GPU compose → NVENC, no swscale)",
            ZcFeed::Yuv422P10 => "P210→yuv422p10 (GPU 4:2:2 compose → ProRes, no swscale)",
            ZcFeed::Rgba64 => "RGBA64 (swscale)",
        }
    );

    // Main thread — GPU work. import → project → color → compose → readback.
    let t_start = std::time::Instant::now();
    let mut frame_idx: u64 = 0;
    let mut written: u64 = 0;
    let mut main_err: Option<Error> = None;
    // Per-stage wall-clock accountancy (which pipeline stage is the floor?).
    let (mut t_recv, mut t_gpu, mut t_send) = (
        std::time::Duration::ZERO,
        std::time::Duration::ZERO,
        std::time::Duration::ZERO,
    );
    // Sub-split of the GPU stage: compute (project+compose) vs readback copy
    // — tells us whether a GPU-resident encode (eliminating the readback)
    // would actually help, or whether the projection compute is the floor.
    let (mut t_gpuexec, mut t_readback) = (
        std::time::Duration::ZERO,
        std::time::Duration::ZERO,
    );

    loop {
        let r0 = std::time::Instant::now();
        let sp = match pair_rx.recv() { Ok(s) => s, Err(_) => break };
        t_recv += r0.elapsed();
        if cancel.load(Ordering::SeqCst) {
            tracing::info!("fisheye_export (zero-copy): cancelled at frame {}", frame_idx);
            break;
        }
        let pts_s = sp.pts_s();
        if pts_s.is_finite() && pts_s >= t_out {
            tracing::info!("fisheye_export (zero-copy): hit trim_out @ {:.3}s", pts_s);
            break;
        }
        // Drop pre-trim frames (keyframe-backward seek, no decode-forward).
        if pts_s.is_finite() && pts_s < t_in - 0.5 * dt {
            continue;
        }

        // The frame's row from the sample table (exact across dropped
        // frames) and the output slots it fills.
        let stab_idx = crate::frame_timeline::stab_row(timeline.as_ref(), pts_s, dt, frame_idx as usize);
        let fill = crate::frame_timeline::export_fill_plan(
            timeline.as_ref(), stab_idx, pts_s, t_in, written, total_frames_to_write);
        let rot = stab_rotations
            .as_ref()
            .and_then(|v| v.get(stab_idx).copied())
            .unwrap_or(EquirectRotation::IDENTITY);
        // Each eye's rotation (stab, then the view adjustment) and, when
        // stabilizing, its per-row matrices.
        let pose = crate::render::FramePose::new(
            rot, dji_osv_imu.as_ref(), stab_idx, cfg.fisheye_swap_eyes, &cfg.view_adjust, row_readout,
        );
        let job = EyeJob {
            src_w, src_h, eye_w: cfg.eye_w, eye_h: cfg.eye_h, pose: &pose,
            calib_left, calib_right, source_calib, projection: cfg.projection, mono: false,
        };

        // All GPU work for this frame, errors captured so we can shut the
        // pipeline down cleanly rather than unwinding past the join.
        let g0 = std::time::Instant::now();
        let readback: Result<EncFrame> = (|| {
            // Import (single-plane RGBA16 aliasing the D3D11 convert).
            // Dual-stream sources arrive as two per-eye textures; a generic
            // SBS frame arrives whole and is split with two GPU copies.
            let (l_tex, r_tex) = match &sp {
                ZcFisheyeFrame::Pair(p) => (
                    unsafe { ctx.import_rgba16(&pipeline.device, &p.left) }?,
                    unsafe { ctx.import_rgba16(&pipeline.device, &p.right) }?,
                ),
                ZcFisheyeFrame::Sbs(f) => {
                    let full = unsafe { ctx.import_rgba16(&pipeline.device, &f.tex) }?;
                    pipeline.split_pair_texture_16(&full, f.eye_w, f.eye_h, 33, f.layout)?
                }
            };

            // Both eyes through the projection every arm uses (its per-row
            // build when the pose has rows for both).
            let (left16, right16) = project_texture_eyes_16(&pipeline, &l_tex, &r_tex, &job)?;

            // 16-bit color stack per eye.
            let (left_g, right_g) = pipeline.apply_color_stack_pair_16(
                &left16, &right16, cfg.eye_w, cfg.eye_h, &color_plan,
                Some((&eye_match_state, EyeMatchFrame::default())),
            )?;
            let l_final = left_g.as_ref().unwrap_or(&left16);
            let r_final = right_g.as_ref().unwrap_or(&right16);
            match feed {
                ZcFeed::P010 => {
                    // GPU does RGB→YUV + chroma subsample; read back both P010
                    // planes (≈half the RGBA64 bytes) → NVENC consumes directly,
                    // no CPU swscale (the encode-stage bottleneck).
                    // Video-range here (false): the readback path's encoder
                    // (create_with_bit_depth) tags AVCOL_RANGE_MPEG, so the data
                    // must be video-range to match. (The GPU-resident path now
                    // also uses video-range — both export paths agree.)
                    let (y_tex, uv_tex) = pipeline.compose_sbs_to_p010_textures(
                        l_final, r_final, cfg.eye_w, cfg.eye_h, false,
                    )?;
                    // Time the two readbacks separately (NO extra poll — that
                    // serializes the pipeline). The Y readback's internal poll
                    // drains the GPU, so the UV readback runs GPU-idle = pure copy
                    // cost. That tells us what a GPU-resident encode would save.
                    let ry = std::time::Instant::now();
                    let y = pipeline.read_texture_planar(&y_tex, sbs_w, sbs_h, 2)?;
                    t_gpuexec += ry.elapsed(); // GPU-exec + Y copy
                    let ruv = std::time::Instant::now();
                    let uv = pipeline.read_texture_planar(&uv_tex, sbs_w / 2, sbs_h / 2, 4)?;
                    t_readback += ruv.elapsed(); // pure UV copy (GPU idle)
                    Ok(EncFrame::P010 { y, uv })
                }
                ZcFeed::Yuv422P10 => {
                    // ProRes: GPU does RGB→YUV 4:2:2 (P210 planes, full
                    // vertical chroma, video-range like everything else);
                    // the encode thread deinterleaves + LSB-aligns into
                    // yuv422p10le. vs RGBA64: half the readback bytes and
                    // no RGB→YUV swscale on the CPU at all.
                    let (y_tex, uv_tex) = pipeline.compose_sbs_to_p210_textures(
                        l_final, r_final, cfg.eye_w, cfg.eye_h, false,
                    )?;
                    let ry = std::time::Instant::now();
                    let y = pipeline.read_texture_planar(&y_tex, sbs_w, sbs_h, 2)?;
                    t_gpuexec += ry.elapsed(); // GPU-exec + Y copy
                    let ruv = std::time::Instant::now();
                    let uv = pipeline.read_texture_planar(&uv_tex, sbs_w / 2, sbs_h, 4)?;
                    t_readback += ruv.elapsed(); // pure UV copy (GPU idle)
                    Ok(EncFrame::Yuv422 { y, uv })
                }
                ZcFeed::Rgba64 => {
                    let sbs_tex_16 = pipeline.compose_sbs_textures_16(
                        l_final, r_final, cfg.eye_w, cfg.eye_h,
                    )?;
                    Ok(EncFrame::Rgba64(
                        pipeline.read_texture_rgba64(&sbs_tex_16, sbs_w, sbs_h)?
                    ))
                }
            }
        })();

        // The RGB48 readback drained the GPU (map_async + Maintain::Wait), so
        // this frame's imported eye textures are no longer in flight — drop
        // the D3D11 share now (frees the import + the converted texture).
        drop(sp);
        t_gpu += g0.elapsed();

        let frame = match readback {
            Ok(r) => r,
            Err(e) => { main_err = Some(e); break; }
        };
        // Hand off to the encode thread. A send error means the encoder
        // failed to open (frame_rx dropped) — stop; the join surfaces why.
        let s0 = std::time::Instant::now();
        // Copies fill the hole after a dropped frame (output stays on the
        // audio's clock); the frame itself goes last so no clone is wasted.
        let mut sent_ok = true;
        for _ in 1..fill.copies() {
            if frame_tx.send(frame.clone()).is_err() { sent_ok = false; break; }
        }
        if !sent_ok || frame_tx.send(frame).is_err() { break; }
        t_send += s0.elapsed();

        frame_idx += 1;
        written += fill.copies();
        if frame_idx % 30 == 0 {
            let n = frame_idx as u32;
            tracing::info!(
                "zc export perf: f={} avg/frame: recv_wait={:?} gpu+readback={:?} send_wait={:?} \
                 [readY(gpu+copy)={:?} readUV(pure copy)={:?}]",
                frame_idx, t_recv / n, t_gpu / n, t_send / n, t_gpuexec / n, t_readback / n,
            );
        }
        let elapsed = t_start.elapsed().as_secs_f32().max(1e-3);
        progress_cb(ExportProgress {
            frame_idx: written,
            total_frames: total_frames_to_write,
            fps_avg: frame_idx as f32 / elapsed,
        });
    }

    // Tear down: close the encode feed (encoder.finish runs), stop decode,
    // then join both. Order matters only in that both senders/receivers must
    // drop so the threads can exit their recv loops.
    drop(frame_tx);
    drop(pair_rx);
    let enc_result = encode_handle.join();
    let decode_result = decode_handle.join();

    if let Some(e) = main_err {
        return Err(e);
    }
    match enc_result {
        Ok(Ok(_n)) => {}
        Ok(Err(e)) => return Err(e),
        Err(_) => return Err(Error::Ffmpeg("zc export: encode thread panicked".into())),
    }
    // A mid-stream decode failure must NOT finalize: doing so wrote a short
    // file and reported success (silent data loss in a batch run). A user
    // cancel is not a failure — the partial file is kept deliberately.
    match decode_result {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            if cancel.load(Ordering::SeqCst) {
                tracing::info!("zc export: cancelled; decode also reported: {e}");
            } else {
                return Err(e);
            }
        }
        Err(_) => return Err(Error::Ffmpeg("zc export: decode thread panicked".into())),
    }

    if one_pass {
        // Audio already muxed inline — drop the playlist temp, if any.
        if let Some((_, atmp, _)) = one_pass_audio {
            if let Some(t) = atmp { std::fs::remove_file(t).ok(); }
        }
    } else {
        // Multi-segment: the audio source is an ffconcat playlist so a merged
        // recording keeps its FULL audio (source_path alone = segment 0 only).
        finalize_fisheye_audio(&cfg, &video_tmp, t_in, frame_idx as f64 * dt)?;
    }
    finalize_metadata(
        &cfg.output_path,
        cfg.inject_youtube_vr180,
        cfg.inject_apmp,
    )?;
    tracing::info!(
        "fisheye_export (zero-copy d3d11, pipelined): done, {} frames in {:.2?}",
        frame_idx, t_start.elapsed()
    );
    Ok(())
}

// ── Fast path: GPU-resident OSV → CUDA → NVENC (Windows, opt-in) ───────
//
// The endgame of the export optimization: the composited P010 frame never
// leaves VRAM. Decode (d3d11va) → import → project → color → compose to P010
// plane textures (wgpu/Vulkan) → copy into exportable linear images shared
// with CUDA → intra-VRAM `cuMemcpy2DAsync` (DtoD) into NVENC's CUDA frame →
// `hevc_nvenc`. Eliminates the ~24 ms/frame CPU readback that caps the
// readback path at ~23 fps at 8K. The CUDA↔Vulkan interop shares a linear
// image (`texture_from_raw`): wgpu-hal 29 dropped Vulkan `buffer_from_raw`.
//
// Gated behind `VR180_GPU_RESIDENT`; NVENC + 10-bit + HalfEquirect only.
// Single-threaded CUDA (the primary context is current on this thread);
// decode is inline for v1. Errors propagate (the caller already committed).
#[cfg(target_os = "windows")]
#[allow(clippy::too_many_arguments)]
fn export_fisheye_osv_gpu_resident(
    pipeline: Arc<Device>,
    cfg: FisheyeExportConfig,
    ctx: crate::interop_windows::VulkanImportCtx,
    mut iter: crate::fisheye_decode::SegmentedD3d11SharedDualStreamIter,
    progress_cb: &mut impl FnMut(ExportProgress),
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    use crate::nvenc_cuda::{CudaNvencEncoder, SharedP010Frame};

    // The CUDA bindings panic where their library is not: asked here as
    // well as in `fisheye_arms`, so that no caller can reach them without it.
    crate::nvenc_cuda::available().map_err(|why| Error::Ffmpeg(format!("CUDA: {why}")))?;

    // Bind the device-0 primary CUDA context to THIS thread; ffmpeg's CUDA
    // hwdevice + our external-memory imports both share it.
    let _cuda = cudarc::driver::CudaDevice::new(0)
        .map_err(|e| Error::Ffmpeg(format!("cuda primary ctx: {e:?}")))?;

    let (src_w, src_h) = iter.eye_dims();
    let (nw, nh) = iter.native_dims();
    let sbs_w = cfg.eye_w * 2;
    let sbs_h = cfg.eye_h;
    tracing::info!(
        "fisheye_export (GPU-resident): work {}x{} (native {}x{}) → {}x{} SBS → NVENC(CUDA)",
        src_w, src_h, nw, nh, sbs_w, sbs_h
    );

    let dji_osv_imu: Option<vr180_fisheye::DjiOsvImu> = resolve_export_imu(&cfg);
    let source_calib = resolve_source_calib_pair(&cfg, src_w, src_h, dji_osv_imu.as_ref());
    let (calib_left, calib_right) = view_calib_pair(&cfg, source_calib);

    // WHOLE-CHAIN frame count — a merged recording's stab table must cover
    // every segment (probing source_path alone = segment 0 only, which
    // truncated stab to identity past the first seam).
    let timeline = export_timeline(&cfg);
    let clip_slots = if cfg.segments.len() > 1 {
        cfg.segments.iter()
            .map(|s| chain_segment_frames(s, cfg.fps))
            .sum::<usize>()
    } else {
        crate::decode::probe_video(&cfg.source_path)
            .map(|p| (p.duration_sec * p.fps as f64).round() as usize)
            .unwrap_or(0)
    }
    .max(1);
    let total_clip_frames = timeline_frames_or(timeline.as_ref(), clip_slots);
    let stab_rotations: Option<Vec<EquirectRotation>> = if cfg.stabilize {
        dji_osv_imu.as_ref().and_then(|osv| {
            let max_corr = if cfg.dji_max_corr_deg > 0.0 { cfg.dji_max_corr_deg } else { f32::INFINITY };
            crate::dji_imu::compute_dji_stabilization(
                osv, total_clip_frames, max_corr, cfg.dji_smooth_ms, cfg.fps, cfg.dji_responsiveness,
            ).ok().map(|s| s.per_frame)
        })
    } else { None };

    let t_in = cfg.trim_in_s.unwrap_or(0.0).max(0.0);
    if t_in > 0.001 { iter.seek(t_in)?; }
    let t_out = cfg.trim_out_s.map(|t| t.max(t_in + 1e-3)).unwrap_or(f64::INFINITY);
    let total_frames_to_write = if t_out.is_finite() {
        ((t_out - t_in) * cfg.fps as f64).round() as u64
    } else {
        (clip_slots as f64 - t_in * cfg.fps as f64).round().max(0.0) as u64
    };

    // One-pass: encode straight to the final file with the audio muxed
    // inline by the NVENC muxer (`CudaNvencEncoder`'s InlineAudio) — the
    // source is the ffconcat chain playlist for a merged recording, so
    // multi-segment audio is one continuous timeline the window cuts from.
    let one_pass = one_pass_audio_eligible(&cfg);
    let video_tmp = if one_pass { cfg.output_path.clone() }
                    else { video_only_temp_path(&cfg.output_path) };
    let one_pass_audio = if one_pass {
        Some(stereo_audio_source(&cfg, t_in, total_frames_to_write as f64 / cfg.fps as f64))
    } else { None };
    // Ring of shared P010 frames: the main thread composes frame N+k while the
    // encode thread is still feeding NVENC frame N. RING slots + a bounded
    // channel of depth RING-2 keep main from overwriting an in-flight slot.
    const RING: usize = 4;
    let ring: Vec<SharedP010Frame> = (0..RING)
        .map(|_| SharedP010Frame::new(&ctx, &pipeline.device, sbs_w, sbs_h))
        .collect::<Result<Vec<_>>>()?;
    tracing::info!("fisheye_export (GPU-resident): {RING}-slot shared P010 ring ready");

    // Encode thread owns the NVENC(CUDA) encoder (created here so its ffmpeg
    // CUDA hwdevice + frame pool live on one thread). It receives CUDA plane
    // pointers (Copy values, valid in the shared device-0 primary context) and
    // runs the DtoD + send_frame — overlapping NVENC's ~30 ms/frame at 8K with
    // the main thread's ~4 ms GPU compose. A create failure surfaces at join.
    struct EncMsg { y_ptr: u64, y_pitch: usize, uv_ptr: u64, uv_pitch: usize }
    let (enc_tx, enc_rx) = std::sync::mpsc::sync_channel::<EncMsg>(RING - 2);
    let (efps, ebr, etmp) = (cfg.fps, cfg.bitrate_kbps, video_tmp.clone());
    let nv_audio = one_pass_audio.as_ref().map(|(asrc, _, aoff)| {
        (asrc.clone(), *aoff, total_frames_to_write as f64 / cfg.fps as f64)
    });
    let encode_handle = std::thread::spawn(move || -> Result<u64> {
        let _cuda = cudarc::driver::CudaDevice::new(0)
            .map_err(|e| Error::Ffmpeg(format!("encode-thread cuda ctx: {e:?}")))?;
        let mut encoder = CudaNvencEncoder::new(&etmp, sbs_w, sbs_h, efps, ebr, nv_audio)?;
        let mut n: u64 = 0;
        while let Ok(m) = enc_rx.recv() {
            unsafe { encoder.encode_cuda_planes(m.y_ptr, m.y_pitch, m.uv_ptr, m.uv_pitch)?; }
            n += 1;
        }
        encoder.finish()?;
        Ok(n)
    });
    tracing::info!("fisheye_export (GPU-resident): NVENC(CUDA) encode thread up");

    let dt = 1.0 / cfg.fps as f64;
    let color_plan = cfg.color_stack.clone();
    // Automatic eye-exposure matching (X6): GPU-resident state for this stream.
    let eye_match_state = pipeline.create_eye_match_state();
    let row_readout = export_row_readout(&cfg, dji_osv_imu.as_ref(), src_h);

    // Decode sub-thread (D3D11/NVDEC only — never touches CUDA/wgpu), so the
    // ~10 ms decode overlaps the GPU compose + NVENC encode on this thread.
    use crate::fisheye_decode::SharedFisheyePair;
    let (pair_tx, pair_rx) = std::sync::mpsc::sync_channel::<SharedFisheyePair>(3);
    let cancel_dec = cancel.clone();
    let mut iter = iter;
    let decode_handle = std::thread::spawn(move || -> Result<()> {
        loop {
            if cancel_dec.load(Ordering::SeqCst) { break; }
            match iter.next_pair() {
                Ok(Some(p)) => { if pair_tx.send(p).is_err() { break; } }
                Ok(None) => break,
                // See the EAC arm: a mid-stream decode failure must fail the
                // export rather than finalize a truncated file.
                Err(e) => {
                    tracing::warn!("gpu-resident decode: {e}");
                    return Err(e);
                }
            }
        }
        Ok(())
    });

    let t_start = std::time::Instant::now();
    let mut frame_idx: u64 = 0;
    let mut written: u64 = 0;
    let (mut t_decode, mut t_gpu, mut t_enc) = (
        std::time::Duration::ZERO, std::time::Duration::ZERO, std::time::Duration::ZERO,
    );

    loop {
        let d0 = std::time::Instant::now();
        let sp = match pair_rx.recv() { Ok(s) => s, Err(_) => break };
        t_decode += d0.elapsed();
        if cancel.load(Ordering::SeqCst) { break; }
        if sp.pts_s.is_finite() && sp.pts_s >= t_out { break; }
        // Drop pre-trim frames (keyframe-backward seek, no decode-forward).
        if sp.pts_s.is_finite() && sp.pts_s < t_in - 0.5 * dt { continue; }
        let g0 = std::time::Instant::now();

        let stab_idx = crate::frame_timeline::stab_row(timeline.as_ref(), sp.pts_s, dt, frame_idx as usize);
        let fill = crate::frame_timeline::export_fill_plan(
            timeline.as_ref(), stab_idx, sp.pts_s, t_in, written, total_frames_to_write);
        let rot = stab_rotations.as_ref().and_then(|v| v.get(stab_idx).copied())
            .unwrap_or(EquirectRotation::IDENTITY);
        // Each eye's rotation (stab, then the view adjustment) and, when
        // stabilizing, its per-row matrices.
        let pose = crate::render::FramePose::new(
            rot, dji_osv_imu.as_ref(), stab_idx, cfg.fisheye_swap_eyes, &cfg.view_adjust, row_readout,
        );
        let job = EyeJob {
            src_w, src_h, eye_w: cfg.eye_w, eye_h: cfg.eye_h, pose: &pose,
            calib_left, calib_right, source_calib, projection: cfg.projection, mono: false,
        };

        // Import + project + color (same as the readback path).
        let l_tex = unsafe { ctx.import_rgba16(&pipeline.device, &sp.left) }?;
        let r_tex = unsafe { ctx.import_rgba16(&pipeline.device, &sp.right) }?;
        let (left16, right16) = project_texture_eyes_16(&pipeline, &l_tex, &r_tex, &job)?;
        let (left_g, right_g) = pipeline.apply_color_stack_pair_16(
            &left16, &right16, cfg.eye_w, cfg.eye_h, &color_plan,
            Some((&eye_match_state, EyeMatchFrame::default())),
        )?;
        let l_final = left_g.as_ref().unwrap_or(&left16);
        let r_final = right_g.as_ref().unwrap_or(&right16);

        // Diagnostic: dump the pre-encode graded RGB (the "preview" pixels,
        // before any YCbCr conversion) for one frame, so we can compare it to
        // the decoded output and isolate any color-roundtrip error.
        if std::env::var("VR180_DUMP_PREENCODE").ok().and_then(|s| s.parse::<u64>().ok()) == Some(frame_idx) {
            if let Ok(sbs16) = pipeline.compose_sbs_textures_16(l_final, r_final, cfg.eye_w, cfg.eye_h) {
                if let Ok(rgba) = pipeline.read_texture_rgba64(&sbs16, sbs_w, sbs_h) {
                    let p = cfg.output_path.with_extension("preencode.rgba64");
                    let _ = std::fs::write(&p, &rgba);
                    tracing::info!("VR180_DUMP_PREENCODE: wrote {}x{} RGBA64 → {}", sbs_w, sbs_h, p.display());
                }
            }
        }

        // Compose to P010 plane textures, then copy into this ring slot's
        // CUDA-shared linear images. submit + poll(Wait) orders the GPU
        // produce before the encode thread's CUDA DtoD reads the slot.
        let sh = &ring[frame_idx as usize % RING];
        // Video-range (limited) Rec.709 YCbCr — the distribution standard,
        // consistent with the readback/libx265 paths and the source. Tagged
        // AVCOL_RANGE_MPEG (see CudaNvencEncoder). A compliant decoder expands
        // it back to the grade the gamma-correct preview shows. (The old
        // full-range here was a band-aid for the too-dark preview, since fixed
        // in the egui display path — see app.rs `preview_view_format`.)
        let (y_opt, uv_opt) = pipeline.compose_sbs_to_p010_textures(l_final, r_final, cfg.eye_w, cfg.eye_h, false)?;
        {
            let mut enc = pipeline.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu_resident_copy_to_shared"),
            });
            let copy = |enc: &mut wgpu::CommandEncoder, src: &wgpu::Texture, dst: &wgpu::Texture, w: u32, h: u32| {
                enc.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo { texture: src, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::TexelCopyTextureInfo { texture: dst, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
            };
            copy(&mut enc, &y_opt, sh.y_texture(), sbs_w, sbs_h);
            copy(&mut enc, &uv_opt, sh.uv_texture(), sbs_w / 2, sbs_h / 2);
            pipeline.queue.submit(Some(enc.finish()));
        }
        let _ = pipeline.device.poll(wgpu::PollType::wait_indefinitely());
        t_gpu += g0.elapsed();

        // Hand the (Copy) CUDA plane pointers to the encode thread. The
        // bounded channel paces us to NVENC's rate; the GPU compose above
        // overlapped this slot's predecessor's encode.
        let e0 = std::time::Instant::now();
        let (y_ptr, y_pitch) = sh.y_cuda();
        let (uv_ptr, uv_pitch) = sh.uv_cuda();
        // One message per output slot: copies fill the hole after a dropped
        // frame. The ring slot is chosen per SOURCE frame (`frame_idx`), so
        // the bounded channel's overwrite guard holds with the extra sends.
        let mut sent_ok = true;
        for _ in 0..fill.copies() {
            if enc_tx.send(EncMsg { y_ptr, y_pitch, uv_ptr, uv_pitch }).is_err() {
                sent_ok = false; break;
            }
        }
        if !sent_ok {
            break; // encode thread died — surfaced at join
        }
        t_enc += e0.elapsed();

        drop(sp);
        frame_idx += 1;
        written += fill.copies();
        if frame_idx % 30 == 0 {
            let n = frame_idx as u32;
            tracing::info!(
                "GPU-resident export: {} frames, {:.1} fps | recv_wait={:?} gpu+poll={:?} enc_send_wait={:?}",
                frame_idx, frame_idx as f32 / t_start.elapsed().as_secs_f32().max(1e-3),
                t_decode / n, t_gpu / n, t_enc / n,
            );
        }
        progress_cb(ExportProgress {
            frame_idx: written,
            total_frames: total_frames_to_write,
            fps_avg: frame_idx as f32 / t_start.elapsed().as_secs_f32().max(1e-3),
        });
    }

    drop(pair_rx);
    let decode_result = decode_handle.join();
    drop(enc_tx); // end the encode thread's recv loop → it flushes + finishes
    let enc_result = encode_handle.join();
    drop(ring);   // free shared frames only AFTER the encoder is done reading
    match enc_result {
        Ok(Ok(_)) => {}
        Ok(Err(e)) => return Err(e),
        Err(_) => return Err(Error::Ffmpeg("gpu-resident encode thread panicked".into())),
    }
    // A mid-stream decode failure must NOT finalize: doing so wrote a short
    // file and reported success (silent data loss in a batch run). A user
    // cancel is not a failure — the partial file is kept deliberately.
    match decode_result {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            if cancel.load(Ordering::SeqCst) {
                tracing::info!("fisheye_export (GPU-resident): cancelled; decode also reported: {e}");
            } else {
                return Err(e);
            }
        }
        Err(_) => return Err(Error::Ffmpeg("fisheye_export (GPU-resident): decode thread panicked".into())),
    }
    if one_pass {
        // Audio already muxed inline — drop the playlist temp, if any.
        if let Some((_, atmp, _)) = one_pass_audio {
            if let Some(t) = atmp { std::fs::remove_file(t).ok(); }
        }
    } else {
        // Multi-segment: ffconcat playlist keeps a merged recording's FULL audio.
        finalize_fisheye_audio(&cfg, &video_tmp, t_in, frame_idx as f64 * dt)?;
    }
    finalize_metadata(&cfg.output_path, cfg.inject_youtube_vr180, cfg.inject_apmp)?;
    tracing::info!(
        "fisheye_export (GPU-resident): done, {} frames in {:.2?} ({:.1} fps)",
        frame_idx, t_start.elapsed(), frame_idx as f32 / t_start.elapsed().as_secs_f32().max(1e-3)
    );
    Ok(())
}

// (Old CPU SBS compose removed — replaced by
// Device::compose_sbs_textures + read_texture_rgb8 on the GPU.)

/// An export's per-eye lens models: [`crate::lens_model::resolve_lens_pair`]
/// for this configuration, the same resolver the preview asks.
pub(crate) fn resolve_calib_pair(
    cfg: &FisheyeExportConfig,
    src_w: u32,
    src_h: u32,
    osv: Option<&vr180_fisheye::DjiOsvImu>,
) -> (FisheyeCalib, FisheyeCalib) {
    view_calib_pair(cfg, resolve_source_calib_pair(cfg, src_w, src_h, osv))
}

/// The two eyes' calibrations before the output view is put on them
/// ([`view_calib_pair`]): the source's lenses as the half-equirect is drawn
/// through them.
pub(crate) fn resolve_source_calib_pair(
    cfg: &FisheyeExportConfig,
    src_w: u32,
    src_h: u32,
    osv: Option<&vr180_fisheye::DjiOsvImu>,
) -> (FisheyeCalib, FisheyeCalib) {
    let (calib_l, calib_r) = crate::lens_model::resolve_source_lens_pair(&cfg.lens_request(), src_w, src_h, osv);
    // Same line the GUI prints at load (`decoder (fisheye): initial calib`),
    // so an export's per-eye lens assignment can be checked from the log.
    tracing::info!(
        "fisheye_export: resolved calib L fx={:.1}, cx={:.1}, cy={:.1} | R fx={:.1}, cx={:.1}, cy={:.1} (swap={})",
        calib_l.fx, calib_l.cx, calib_l.cy, calib_r.fx, calib_r.cx, calib_r.cy, cfg.fisheye_swap_eyes
    );
    (calib_l, calib_r)
}

/// The calibrations of [`resolve_source_calib_pair`] for the view the
/// export writes (`cfg.projection`, and its lens frame when it has one).
pub(crate) fn view_calib_pair(cfg: &FisheyeExportConfig, source: (FisheyeCalib, FisheyeCalib)) -> (FisheyeCalib, FisheyeCalib) {
    crate::lens_model::view_lens_pair(&cfg.lens_request(), source)
}

/// The calibrations that write the lens frame `frame`: `l` and `r` as the
/// fisheye output resolves them for its disc, drawing the image of the
/// frame's lens over the whole frame instead. The export and the preview of
/// a lens frame both come through here.
///
/// The crop mask of a lens frame is measured from the frame's own edge, not
/// from the recorded picture's: a stabilized frame is larger than the
/// recording, and the window may be as large as the frame (the picture's own
/// border, which moves, then shows inside it). Only a source whose frame is
/// a crop of the image circle has that mask, as in every other output.
pub fn lens_frame_calib_pair(
    l: FisheyeCalib,
    r: FisheyeCalib,
    frame: &crate::lens_frame::LensFrame,
    crop_mask: crate::gpu::CropMask,
) -> (FisheyeCalib, FisheyeCalib) {
    let cropped = l.frame_mask > 0.5 || r.frame_mask > 0.5;
    let (l, r) = match crop_mask.window(frame.half_angles()).filter(|_| cropped) {
        Some((half, round, feather)) =>
            (l.with_view_mask(half, round, feather), r.with_view_mask(half, round, feather)),
        None => (l, r),
    };
    // A lens frame shows the source frame's border, whole image circle or
    // not: black past it, never the repeated rim.
    (l.with_frame_edge().with_lens_frame(frame), r.with_frame_edge().with_lens_frame(frame))
}

/// The lens frame of a source seen through `sources` (one calibration per
/// eye, as the fisheye output resolves them, at whatever size they were
/// resolved for), at the source's own size: the frame an export of the clip
/// is written in — with the stabilizer's margin when `stabilized`. A preview
/// draws it scaled ([`LensFrame::scaled_to`](crate::lens_frame::LensFrame::scaled_to),
/// or `fitted` to an export's exact size). `None` where an export has no
/// lens frame to write (a source without a lens, a lens that does not hold
/// its frame).
pub fn source_lens_frame(sources: &[&FisheyeCalib], stabilized: bool) -> Option<crate::lens_frame::LensFrame> {
    let first = sources.first()?;
    let frame = crate::lens_frame::LensFrame::from_sources(
        sources, first.src_w.round() as u32, first.src_h.round() as u32)?;
    let frame = if stabilized { frame.with_stabilizer_margin() } else { frame };
    frame.reaches_its_corner().then_some(frame)
}

/// [`source_lens_frame`] for a `.360` clip, whose lens frame is a fisheye of
/// [`EAC_LENS_FRAME_HALF_FOV_DEG`]: in a square of `side` pixels, which a
/// stabilized frame keeps (the wider field at a smaller scale).
pub fn eac_lens_frame(stabilized: bool, side: u32) -> Option<crate::lens_frame::LensFrame> {
    let frame = crate::lens_frame::LensFrame::equidistant(side, side, EAC_LENS_FRAME_HALF_FOV_DEG)?;
    let frame = if stabilized { frame.with_stabilizer_margin().fitted(side, side) } else { frame };
    frame.reaches_its_corner().then_some(frame)
}

// (CPU compose test removed — GPU compose has no per-byte invariants
// to assert in isolation; correctness validated by an end-to-end
// export run.)

/// Projection cache slots of a raw frame's reference eyes in an export.
const RAW_REFERENCE_SLOT: u32 = 40;

/// The colour plan for one frame of a raw clip: `plan` with the frame's
/// reference ([`crate::raw_gpu::RawReference`]) when the view written is
/// not the half-equirect, so that the frame is developed as its
/// half-equirect would be. Any other clip, and the half-equirect itself
/// (its own eyes are the reference), keep `plan` as it is.
///
/// `job`: the frame's projection, which draws the reference
/// ([`EyeJob::raw_reference`]).
pub(crate) fn plan_with_raw_reference<'a>(
    pipeline: &Device,
    plan: &'a ColorStackPlan,
    pair: &FisheyePair,
    job: &EyeJob,
) -> Result<std::borrow::Cow<'a, ColorStackPlan>> {
    let Some(stage) = &plan.raw_develop else {
        return Ok(std::borrow::Cow::Borrowed(plan));
    };
    let eyes = pair.gpu.as_deref().map(|g| (&g.left, &g.right));
    let reference = job.raw_reference(pipeline, eyes, RAW_REFERENCE_SLOT)?;
    // An automatic exposure is read at the frame's own moment.
    let timed = stage.settings.auto_exposure;
    if reference.is_none() && !timed {
        return Ok(std::borrow::Cow::Borrowed(plan));
    }
    let mut plan = plan.clone();
    plan.raw_reference = reference;
    if timed {
        plan.frame_time_s = Some(pair.pts_s);
    }
    Ok(std::borrow::Cow::Owned(plan))
}

/// Both eyes of a pair at 16 bits a channel (`Rgba16Unorm`), for the 10-bit
/// export paths and the raw frame export. Eyes already on the GPU (a raw
/// source demosaiced there) go straight through the kernels into the
/// outputs kept for slots 30 / 31: an export's own, apart from a preview's
/// 0 / 1. Decoded bytes are uploaded as 16-bit textures first (an 8-bit
/// source widened: no precision is gained, but the format matches the
/// 16-bit route), and written into those slots when the frame has per-row
/// matrices. A pair of one eye projects it once and returns it twice.
pub(crate) fn project_pair_16(pipeline: &Device, pair: &FisheyePair, job: &EyeJob) -> Result<(wgpu::Texture, wgpu::Texture)> {
    let job = EyeJob { mono: pair.single_eye(), ..*job };
    match pair.gpu.as_deref() {
        Some(g) => job.project_textures(pipeline, &g.left, &g.right, crate::render::EyeDepth::Wide, (30, 31)),
        None => job.project_bytes_16(pipeline, &pair.left, &pair.right, pair.bit_depth, (30, 31)),
    }
}

/// Apply the color stack from the CDL on to an Rgba8 SBS readback buffer.
/// Walks the existing `apply_cdl` / `apply_lut3d` / `apply_color_grade`
/// helpers on the host (`Vec<u8>` in / out) — slow, only used by the 8-bit
/// non-VT fallback path. The stages ahead of the CDL are
/// [`apply_color_stack_rgb8_sbs`]'s.
fn apply_color_stack_rgb8(
    pipeline: &Device,
    plan: &ColorStackPlan,
    mut rgb: Vec<u8>,
    w: u32, h: u32,
) -> Result<Vec<u8>> {
    // Python order: CDL → LUT → temp/tint → saturation (this fallback has
    // no sharpen / mid-detail stage).
    if !plan.cdl.is_identity() {
        rgb = pipeline.apply_cdl(&rgb, w, h, plan.cdl)?;
    }
    if let Some((ref lut, intensity)) = plan.lut {
        rgb = pipeline.apply_lut3d(&rgb, w, h, lut, intensity)?;
    }
    // White balance (temperature / tint) — POST-LUT, matching Python.
    if plan.color_grade.has_white_balance() {
        rgb = pipeline.apply_color_grade(&rgb, w, h, plan.color_grade.white_balance_only())?;
    }
    // Saturation — last (post-LUT, post-WB).
    if plan.color_grade.has_saturation() {
        rgb = pipeline.apply_color_grade(&rgb, w, h, plan.color_grade.saturation_only())?;
    }
    Ok(rgb)
}

/// `apply_color_stack_rgb8` for a COMPOSED side-by-side buffer, honouring the
/// "Matching Eyes" per-eye trim (CT / tint / exposure).
///
/// The 8-bit fallback grades the SBS in one pass, which silently dropped the
/// per-eye trim that every 10-bit and zero-copy arm applies via
/// [`ColorStackPlan::for_eye`]. Splitting is exact here because every stage in
/// `apply_color_stack_rgb8` (CDL / LUT / WB / saturation) is per-pixel - there
/// is no spatial filter to straddle the halves, so no seam.
///
/// With no trim set this is the old single whole-SBS call verbatim: same
/// buffer, no split, byte-identical output.
fn apply_color_stack_rgb8_sbs(
    pipeline: &Device,
    plan: &ColorStackPlan,
    mut rgb: Vec<u8>,
    sbs_w: u32, sbs_h: u32,
    eye_w: u32,
) -> Result<Vec<u8>> {
    // The stages ahead of the CDL are the same for both eyes, so they run
    // on the frame before any split. The exposure change on log footage
    // comes first, as in the GPU stacks: per channel and on bytes here, so
    // a table does it.
    if let Some(exposure) = plan.log_exposure {
        let table = exposure.table8();
        for v in rgb.iter_mut() {
            *v = table[*v as usize];
        }
    }
    // Then the tone controls in linear light: a GPU stage, each eye with
    // its own base, both with the frame's one set of constants.
    if plan.active_tone().is_some() {
        rgb = pipeline.apply_linear_tone_rgb8(&rgb, sbs_w, sbs_h, eye_w, plan)?;
    }
    // `for_eye` borrows when every trim is off - the cheap way to ask
    // "does this plan differ per eye?" without duplicating the condition.
    let per_eye = matches!(plan.for_eye(true), std::borrow::Cow::Owned(_));
    if !per_eye || sbs_w != eye_w * 2 {
        return apply_color_stack_rgb8(pipeline, plan, rgb, sbs_w, sbs_h);
    }
    let row  = sbs_w as usize * 3;
    let half = eye_w as usize * 3;
    let rows = sbs_h as usize;
    let mut l = Vec::with_capacity(half * rows);
    let mut r = Vec::with_capacity(half * rows);
    for y in 0..rows {
        let o = y * row;
        l.extend_from_slice(&rgb[o..o + half]);
        r.extend_from_slice(&rgb[o + half..o + row]);
    }
    let l = apply_color_stack_rgb8(pipeline, &plan.for_eye(true),  l, eye_w, sbs_h)?;
    let r = apply_color_stack_rgb8(pipeline, &plan.for_eye(false), r, eye_w, sbs_h)?;
    let mut out = rgb;
    for y in 0..rows {
        let o = y * row;
        out[o..o + half].copy_from_slice(&l[y * half..(y + 1) * half]);
        out[o + half..o + row].copy_from_slice(&r[y * half..(y + 1) * half]);
    }
    Ok(out)
}

#[cfg(all(test, target_os = "windows"))]
mod arm_tests {
    use super::*;

    const NVIDIA: Machine = Machine { vulkan: true, p010: true, cuda: true, no_gpu_resident: false, force_cpu: false };
    /// A GPU that is not NVIDIA's (or an NVIDIA one whose CUDA library does
    /// not load): everything but the CUDA arms.
    const NO_CUDA: Machine = Machine { cuda: false, ..NVIDIA };

    fn ask(kind: SourceKind, encoder: EncoderBackend, bit_depth: u8) -> ArmAsk {
        ArmAsk { kind, segments: 1, mono: false, encoder, bit_depth, denoise: false }
    }

    /// The export that crashed on a PC with an AMD card: the default
    /// hardware H.265 of a camera's two-stream file. Without CUDA it never
    /// reaches the arm that calls the CUDA library, and still decodes and
    /// projects on the GPU.
    #[test]
    fn a_machine_without_cuda_never_takes_a_cuda_arm() {
        for encoder in [EncoderBackend::HevcNvenc, EncoderBackend::HevcAmf, EncoderBackend::HevcQsv] {
            for kind in [SourceKind::Insta360Insv, SourceKind::DjiOsv] {
                let arms = fisheye_arms(ask(kind, encoder, 10), NO_CUDA);
                assert_eq!(arms, FisheyeArms { gpu_resident: false, zero_copy: true, portable_note: None }, "{kind:?} {encoder:?}");
            }
            let arms = eac_arms(ask(SourceKind::GoProEac, encoder, 10), NO_CUDA);
            assert_eq!(arms, EacArms { gpu: true, cuda_tail: false, portable_note: None }, "{encoder:?}");
        }
        // With it, NVENC's ten-bit export is the CUDA one, and no other is.
        assert!(fisheye_arms(ask(SourceKind::Insta360Insv, EncoderBackend::HevcNvenc, 10), NVIDIA).gpu_resident);
        assert!(eac_arms(ask(SourceKind::GoProEac, EncoderBackend::HevcNvenc, 10), NVIDIA).cuda_tail);
        for encoder in [EncoderBackend::HevcAmf, EncoderBackend::HevcQsv, EncoderBackend::Libx265, EncoderBackend::ProResKs] {
            assert!(!fisheye_arms(ask(SourceKind::Insta360Insv, encoder, 10), NVIDIA).gpu_resident, "{encoder:?}");
            assert!(!eac_arms(ask(SourceKind::GoProEac, encoder, 10), NVIDIA).cuda_tail, "{encoder:?}");
        }
        assert!(!fisheye_arms(ask(SourceKind::Insta360Insv, EncoderBackend::HevcNvenc, 8), NVIDIA).gpu_resident);
    }

    /// What an NVIDIA machine was given before the decision was one
    /// function, case by case.
    #[test]
    fn an_nvidia_machine_takes_the_arms_it_took() {
        let fast = FisheyeArms { gpu_resident: false, zero_copy: true, portable_note: None };
        assert_eq!(fisheye_arms(ask(SourceKind::DjiOsv, EncoderBackend::HevcNvenc, 10), NVIDIA), FisheyeArms { gpu_resident: true, ..fast });
        assert_eq!(fisheye_arms(ask(SourceKind::DjiOsv, EncoderBackend::Libx265, 8), NVIDIA), fast);
        assert_eq!(fisheye_arms(ask(SourceKind::DjiOsv, EncoderBackend::ProResKs, 10), NVIDIA), fast);
        // One stream with both eyes: the readback arm, a single file only.
        assert_eq!(fisheye_arms(ask(SourceKind::KandaoQoocam, EncoderBackend::HevcNvenc, 10), NVIDIA), fast);
        let chained = ArmAsk { segments: 2, ..ask(SourceKind::SbsFisheye, EncoderBackend::HevcNvenc, 10) };
        assert_eq!(fisheye_arms(chained, NVIDIA).portable_note, Some("multi-segment single-stream (SBS / stacked) source has no GPU fast path"));
        // A raw take's loop is the portable one, and nothing is said of it.
        assert_eq!(fisheye_arms(ask(SourceKind::X6Raw, EncoderBackend::HevcNvenc, 10), NVIDIA), FisheyeArms { gpu_resident: false, zero_copy: false, portable_note: None });
        assert_eq!(fisheye_arms(ask(SourceKind::BlackmagicRaw, EncoderBackend::HevcNvenc, 10), NVIDIA).portable_note, Some("no GPU fast path for this source type"));
        let one_eye = ArmAsk { mono: true, ..ask(SourceKind::Insta360Insv, EncoderBackend::HevcNvenc, 10) };
        assert_eq!(fisheye_arms(one_eye, NVIDIA).portable_note, Some("a single-eye source has no GPU fast path yet"));
        // No Vulkan, no P010: the portable loop, and why.
        let osv = ask(SourceKind::DjiOsv, EncoderBackend::HevcNvenc, 10);
        assert_eq!(fisheye_arms(osv, Machine { vulkan: false, ..NVIDIA }), FisheyeArms { gpu_resident: false, zero_copy: false, portable_note: Some("DX12 backend (Vulkan unavailable)") });
        assert_eq!(fisheye_arms(osv, Machine { p010: false, ..NVIDIA }).portable_note, Some("GPU lacks P010 support"));
        // The switches: the CUDA arm off leaves the readback arm; every arm off says nothing.
        assert_eq!(fisheye_arms(osv, Machine { no_gpu_resident: true, ..NVIDIA }), fast);
        assert_eq!(fisheye_arms(osv, Machine { force_cpu: true, ..NVIDIA }), FisheyeArms { gpu_resident: false, zero_copy: false, portable_note: None });

        // `.360`: NVENC at ten bits alone, the others at either depth.
        let eac = |encoder, depth| eac_arms(ask(SourceKind::GoProEac, encoder, depth), NVIDIA);
        assert_eq!(eac(EncoderBackend::HevcNvenc, 10), EacArms { gpu: true, cuda_tail: true, portable_note: None });
        assert_eq!(eac(EncoderBackend::HevcNvenc, 8), EacArms { gpu: false, cuda_tail: false, portable_note: Some("encoder/bit-depth not GPU-path capable") });
        assert_eq!(eac(EncoderBackend::Libx265, 8), EacArms { gpu: true, cuda_tail: false, portable_note: None });
        assert_eq!(eac(EncoderBackend::ProResKs, 10), EacArms { gpu: true, cuda_tail: false, portable_note: None });
        let off = eac_arms(ask(SourceKind::GoProEac, EncoderBackend::HevcNvenc, 10), Machine { no_gpu_resident: true, ..NVIDIA });
        assert_eq!(off, EacArms { gpu: false, cuda_tail: false, portable_note: None });
    }
}

#[cfg(test)]
mod encoder_ladder_tests {
    use super::*;
    use crate::gpu::GpuVendor;

    /// "Hardware" is the encoder of the machine's own GPU, and an export
    /// that cannot open it goes on to the other makers' and ends on the
    /// software one.
    #[test]
    fn the_hardware_encoder_is_the_gpus_own_and_steps_down_to_software() {
        assert_eq!(EncoderBackend::hardware_h265(GpuVendor::Nvidia), EncoderBackend::HevcNvenc);
        assert_eq!(EncoderBackend::hardware_h265(GpuVendor::Amd), EncoderBackend::HevcAmf);
        assert_eq!(EncoderBackend::hardware_h265(GpuVendor::Intel), EncoderBackend::HevcQsv);
        assert_eq!(EncoderBackend::hardware_h265(GpuVendor::Other), EncoderBackend::HevcNvenc);
        assert_eq!(GpuVendor::of_pci(0x1002), GpuVendor::Amd);
        assert_eq!(GpuVendor::of_pci(0x10DE), GpuVendor::Nvidia);
        assert_eq!(GpuVendor::of_pci(0x8086), GpuVendor::Intel);
        assert_eq!(GpuVendor::of_pci(0x5143), GpuVendor::Other);

        for first in [EncoderBackend::HevcNvenc, EncoderBackend::HevcAmf, EncoderBackend::HevcQsv] {
            let ladder = first.h265_ladder();
            assert_eq!(ladder.len(), 4, "{first:?}");
            assert_eq!(ladder[0], first);
            assert!(ladder[..3].iter().all(|e| e.is_hw_h265()));
            assert_eq!(ladder[3], EncoderBackend::Libx265);
            let mut seen = ladder.clone();
            seen.dedup();
            assert_eq!(seen.len(), 4, "{first:?}: an encoder twice");
        }
        // The software encoder and ProRes are opened or the export fails.
        assert_eq!(EncoderBackend::Libx265.h265_ladder(), vec![EncoderBackend::Libx265]);
        assert_eq!(EncoderBackend::ProResKs.h265_ladder(), vec![EncoderBackend::ProResKs]);
        assert_eq!(EncoderBackend::VideoToolbox.h265_ladder(), vec![EncoderBackend::VideoToolbox]);

        // What the export bar says of a step down; nothing when there was none.
        assert_eq!(stepped_down_note(EncoderBackend::HevcNvenc, EncoderBackend::HevcNvenc, 8192, 4096), None);
        assert_eq!(stepped_down_note(EncoderBackend::HevcNvenc, EncoderBackend::Libx265, 8192, 4096).as_deref(), Some("NVENC unavailable — CPU H.265 encode"));
        assert_eq!(stepped_down_note(EncoderBackend::HevcNvenc, EncoderBackend::Libx265, 13120, 6560).as_deref(),
            Some("frame larger than the NVIDIA encoder takes (8192 px) — CPU H.265 encode"));
        assert_eq!(stepped_down_note(EncoderBackend::HevcAmf, EncoderBackend::Libx265, 8192, 4096).as_deref(),
            Some("the AMF hardware encoder did not open for this frame — CPU H.265 encode"));
        assert_eq!(stepped_down_note(EncoderBackend::HevcAmf, EncoderBackend::HevcQsv, 8192, 4096).as_deref(),
            Some("the AMF hardware encoder did not open for this frame — Quick Sync H.265 encode"));
    }
}

#[cfg(test)]
mod lens_frame_tests {
    use super::{axis_tilt_deg, lens_frame_request, size_lens_frame, LENS_FRAME_PICTURE_SLACK_DEG};
    use crate::lens_frame::LensFrame;
    use crate::panomap::ViewAdjust;

    fn frame() -> LensFrame {
        LensFrame::equidistant(3936, 3936, super::EAC_LENS_FRAME_HALF_FOV_DEG).expect("a lens")
    }

    /// A turn of the view moves the picture by as much as it tilts the
    /// forward axis; a roll about that axis moves no ray off it.
    #[test]
    fn a_turn_moves_the_picture_by_its_tilt() {
        let tilt = |v: ViewAdjust| { let (l, r) = v.per_eye_matrices(); axis_tilt_deg(&l).max(axis_tilt_deg(&r)) };
        assert!(tilt(ViewAdjust::IDENTITY) < 1e-3);
        assert!((tilt(ViewAdjust { pano_yaw_deg: 10.0, ..ViewAdjust::IDENTITY }) - 10.0).abs() < 1e-3);
        assert!((tilt(ViewAdjust { pano_pitch_deg: -6.0, ..ViewAdjust::IDENTITY }) - 6.0).abs() < 1e-3);
        assert!(tilt(ViewAdjust { pano_roll_deg: 30.0, upside_down: true, ..ViewAdjust::IDENTITY }) < 0.05);
        // The eyes' own offsets add to the one they turn further.
        assert!((tilt(ViewAdjust { pano_yaw_deg: 10.0, stereo_yaw_deg: 0.5, ..ViewAdjust::IDENTITY }) - 10.5).abs() < 1e-3);
    }

    /// With the stabilizer off the frame is the one asked for, and its lens
    /// is stated as far as the source's picture goes, the view adjust's turn
    /// included. A stabilized frame carries its margin and is stated to its
    /// corner; a reduced copy keeps its size and scales the lens instead.
    #[test]
    fn the_frame_is_sized_for_the_export() {
        let f = frame();
        let still = size_lens_frame(f, false, &ViewAdjust::IDENTITY, None, 92.25).unwrap();
        assert_eq!((still.width, still.height, still.focal), (3936, 3936, f.focal));
        assert!((still.picture_deg - (92.25 + LENS_FRAME_PICTURE_SLACK_DEG)).abs() < 1e-3);
        assert_eq!(still.apmp().limit_deg, 95.0);
        let turned = size_lens_frame(f, false, &ViewAdjust { pano_yaw_deg: 8.0, ..ViewAdjust::IDENTITY }, None, 92.25).unwrap();
        assert_eq!(turned.apmp().limit_deg, 103.0);
        // A reduced copy with the stabilizer off is simply the smaller frame.
        let small = LensFrame::equidistant(2048, 2048, super::EAC_LENS_FRAME_HALF_FOV_DEG).unwrap();
        assert_eq!(size_lens_frame(small, false, &ViewAdjust::IDENTITY, Some((2048, 2048)), 92.25).unwrap().width, 2048);

        let moved = size_lens_frame(f, true, &ViewAdjust::IDENTITY, None, 92.25).unwrap();
        assert_eq!((moved.width, moved.height), crate::lens_frame::stabilized_dims(3936, 3936));
        assert_eq!((moved.width, moved.focal, moved.picture_deg), (4328, f.focal, 180.0));
        let copy = size_lens_frame(small, true, &ViewAdjust::IDENTITY, Some((2048, 2048)), 92.25).unwrap();
        assert_eq!((copy.width, copy.height), (2048, 2048));
        assert!((copy.focal / small.focal - 2048.0 / 2252.0).abs() < 1e-6, "{}", copy.focal / small.focal);
    }

    /// What a size asked of a lens frame means against the recording's own:
    /// the same is the recorded frame, a smaller one a reduced copy, and a
    /// larger one never an enlargement, only the room the stabilized frame
    /// may take.
    #[test]
    fn a_size_beyond_the_recording_holds_the_stabilized_frame() {
        let src = (3840, 3840);
        // The recording's own size, and a reduced copy: as before.
        assert_eq!(lens_frame_request(src, src, true, false), (src, None));
        assert_eq!(lens_frame_request(src, src, false, false), (src, None));
        assert_eq!(lens_frame_request((2048, 2048), src, true, false), ((2048, 2048), Some((2048, 2048))));
        assert_eq!(lens_frame_request((2048, 2048), src, false, false), ((2048, 2048), Some((2048, 2048))));
        // 4096 asked of a 3840 eye: the frame is built at 3840 either way;
        // stabilized, its 4224 are held to 4096, and without, nothing is.
        assert_eq!(lens_frame_request((4096, 4096), src, true, false), (src, Some((4096, 4096))));
        assert_eq!(lens_frame_request((4096, 4096), src, false, false), (src, None));
        // Room enough for the margin: the recorded frame with its margin.
        assert_eq!(lens_frame_request((4096, 4096), (3712, 3712), true, false), ((3712, 3712), None));
        assert_eq!(lens_frame_request((4224, 4224), src, true, false), (src, None));

        // The frame that comes of it: 4096 a side, the whole stabilized field
        // in it, 4096 / 4224 of the recording's scale.
        let f = LensFrame::equidistant(3840, 3840, super::EAC_LENS_FRAME_HALF_FOV_DEG).unwrap();
        let (base, held) = lens_frame_request((4096, 4096), src, true, false);
        assert_eq!((base, f.width), (src, 3840));
        let out = size_lens_frame(f, true, &ViewAdjust::IDENTITY, held, 92.25).unwrap();
        assert_eq!((out.width, out.height), (4096, 4096));
        assert!((out.focal / f.focal - 4096.0 / 4224.0).abs() < 1e-6, "{}", out.focal / f.focal);
        let free = size_lens_frame(f, false, &ViewAdjust::IDENTITY, lens_frame_request((4096, 4096), src, false, false).1, 92.25).unwrap();
        assert_eq!((free.width, free.height, free.focal), (3840, 3840, f.focal));
    }

    /// A raw take read from its enhanced frames has pictures larger than its
    /// frame: a size asked beyond the frame is then the size of the frame,
    /// stabilized or not. At the take's own size, and below, nothing differs.
    #[test]
    fn a_size_beyond_the_frame_is_written_from_enhanced_pictures() {
        let src = (3840, 3840);
        for asked in [(6560, 6560), (8192, 8192)] {
            assert_eq!(lens_frame_request(asked, src, true, true), (asked, Some(asked)));
            assert_eq!(lens_frame_request(asked, src, false, true), (asked, Some(asked)));
        }
        for stabilized in [false, true] {
            assert_eq!(lens_frame_request(src, src, stabilized, true), lens_frame_request(src, src, stabilized, false));
            assert_eq!(lens_frame_request((2048, 2048), src, stabilized, true), lens_frame_request((2048, 2048), src, stabilized, false));
        }

        // The frames that come of it, from the lens of the take's own frame.
        let (l, r) = fisheye_lenses();
        let own = LensFrame::from_sources(&[&l, &r], 3840, 3840).expect("a lens frame");
        for side in [6560u32, 8192] {
            let (base, held) = lens_frame_request((side, side), src, true, true);
            let built = LensFrame::from_sources(&[&l, &r], base.0, base.1).expect("a lens frame");
            // Not stabilized: the take's frame at the size asked for, the same field.
            let still = size_lens_frame(built, false, &ViewAdjust::IDENTITY, held, 104.0).unwrap();
            assert_eq!((still.width, still.height), (side, side));
            assert!((still.focal / own.focal - side as f32 / 3840.0).abs() < 1e-5, "{side}: {}", still.focal / own.focal);
            assert_eq!((still.xi, still.k1, still.k2), (own.xi, own.k1, own.k2));
            let (a, b) = (still.half_angles(), own.half_angles());
            assert!((a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4, "{side}: {a:?} against {b:?}");
            // Stabilized: that size too, the stabilizer's margin inside it, so
            // the field is the one the take's own stabilized frame holds (the
            // margin is a whole number of pixel pairs at either size).
            let moved = size_lens_frame(built, true, &ViewAdjust::IDENTITY, held, 104.0).unwrap();
            assert_eq!((moved.width, moved.height), (side, side));
            let margin = built.margin_px();
            assert!((moved.focal / built.focal - side as f32 / (side + 2 * margin) as f32).abs() < 1e-6, "{side}: {}", moved.focal / built.focal);
            let grown = size_lens_frame(own, true, &ViewAdjust::IDENTITY, None, 104.0).unwrap();
            assert_eq!((grown.width, grown.height), (4224, 4224));
            let (a, b) = (moved.half_angles(), grown.half_angles());
            assert!((a[0] - b[0]).abs() < 5e-3 && (a[1] - b[1]).abs() < 5e-3, "{side}: {a:?} against {b:?}");
        }
    }

    /// The frame a plan counts on is the frame the export writes: however a
    /// size is asked of a lens frame, [`lens_frame_written`] names the size
    /// [`size_lens_frame`] gives the lens.
    #[test]
    fn the_frame_a_plan_counts_on_is_the_frame_written() {
        use super::lens_frame_written;
        let mut cases = 0;
        for src in [(3840u32, 3840u32), (3936, 3936), (4912, 4912)] {
            for asked in [src, (2048, 2048), (4096, 4096), (4224, 4224), (5400, 5400), (6560, 6560), (8192, 8192)] {
                for (stabilized, enhanced) in [(false, false), (true, false), (false, true), (true, true)] {
                    let (base, held) = lens_frame_request(asked, src, stabilized, enhanced);
                    let frame = LensFrame::equidistant(base.0, base.1, super::EAC_LENS_FRAME_HALF_FOV_DEG).unwrap();
                    let sized = size_lens_frame(frame, stabilized, &ViewAdjust::IDENTITY, held, 92.25).unwrap();
                    assert_eq!(lens_frame_written(asked, src, stabilized, enhanced), (sized.width, sized.height),
                        "{asked:?} asked of {src:?}, stabilized {stabilized}, enhanced {enhanced}");
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 84);
        // What that comes to for an eye of 3840: the recorded frame grows by
        // its margin when stabilized, a size asked for is kept.
        let src = (3840, 3840);
        assert_eq!((lens_frame_written(src, src, false, false), lens_frame_written(src, src, true, false)), ((3840, 3840), (4224, 4224)));
        assert_eq!(lens_frame_written((2048, 2048), src, true, false), (2048, 2048));
        assert_eq!((lens_frame_written((8192, 8192), src, false, false), lens_frame_written((8192, 8192), src, true, false)), ((3840, 3840), (4224, 4224)));
        assert_eq!((lens_frame_written((8192, 8192), src, false, true), lens_frame_written((8192, 8192), src, true, true)), ((8192, 8192), (8192, 8192)));
        // A frame that is not square keeps its shape either way.
        assert_eq!((lens_frame_written((3840, 3008), (3840, 3008), false, false), lens_frame_written((3840, 3008), (3840, 3008), true, false)),
            ((3840, 3008), crate::lens_frame::stabilized_dims(3840, 3008)));
    }

    /// A lens whose image would not hold the frame is refused, not written.
    #[test]
    fn a_lens_that_does_not_hold_its_frame_is_refused() {
        let bent = LensFrame { k1: -3.0, k2: 0.0, ..frame() };
        assert!(size_lens_frame(bent, false, &ViewAdjust::IDENTITY, None, 92.25).is_err());
        assert!(size_lens_frame(bent, true, &ViewAdjust::IDENTITY, None, 92.25).is_err());
    }

    /// A fisheye source's two lenses (a DJI Osmo 360's record), 3840² each.
    fn fisheye_lenses() -> (crate::gpu::FisheyeCalib, crate::gpu::FisheyeCalib) {
        let lens = |fx: f32, fy: f32, cx: f32, cy: f32, k: [f32; 4], k5: f32| {
            let mut c = crate::gpu::FisheyeCalib::new_pure_kb(fx, fy, cx, cy, k, 3840.0, 3840.0);
            c.k5 = k5;
            c
        };
        (lens(1047.42, 1047.42, 1916.4, 1915.8, [0.067321, -0.014563, 0.013371, -0.008182], 0.001192),
         lens(1043.10, 1043.10, 1914.2, 1923.7, [0.073225, -0.021113, 0.016638, -0.008891], 0.001242))
    }

    /// What a preview draws is the frame the export writes: the source's
    /// own frame through the lens fitted to it, the stabilizer's margin with
    /// it, whatever size the calibrations were resolved for.
    #[test]
    fn a_preview_draws_the_frame_the_export_writes() {
        let (l, r) = fisheye_lenses();
        let fitted = LensFrame::from_sources(&[&l, &r], 3840, 3840).expect("a lens frame");
        // As the export sizes it (`resolve_lens_frame` hands it the same fit).
        let export = size_lens_frame(fitted, true, &ViewAdjust::IDENTITY, None, 104.0).unwrap();
        let shown = super::source_lens_frame(&[&l, &r], true).expect("a lens frame");
        assert_eq!((shown.width, shown.height, shown.focal, shown.xi, shown.k1, shown.k2),
                   (export.width, export.height, export.focal, export.xi, export.k1, export.k2));
        assert_eq!((shown.width, shown.height), (4224, 4224));
        assert_eq!(super::source_lens_frame(&[&l, &r], false), Some(fitted));
        // Scaled for the screen it covers the same field.
        let small = shown.scaled_to(1024);
        assert_eq!((small.width, small.height), (1024, 1024));
        let (a, b) = (shown.half_angles(), small.half_angles());
        assert!((a[0] - b[0]).abs() < 2e-4 && (a[1] - b[1]).abs() < 2e-4, "{a:?} against {b:?}");
        // Calibrations resolved for a smaller decode give the same lens.
        let half = |c: &crate::gpu::FisheyeCalib| {
            let mut h = crate::gpu::FisheyeCalib::new_pure_kb(c.fx * 0.5, c.fy * 0.5, c.cx * 0.5, c.cy * 0.5, c.k, 1920.0, 1920.0);
            h.k5 = c.k5;
            h
        };
        let from_half = super::source_lens_frame(&[&half(&l), &half(&r)], true).expect("a lens frame").scaled_to(1024);
        assert!((from_half.focal / small.focal - 1.0).abs() < 1e-3 && (from_half.xi - small.xi).abs() < 1e-3,
            "{from_half:?} against {small:?}");
        // One eye alone, and a source that is no lens image.
        assert!(super::source_lens_frame(&[&l], false).is_some());
        assert_eq!(super::source_lens_frame(&[&l.with_equirect_input(), &r.with_equirect_input()], false), None);
        assert_eq!(super::source_lens_frame(&[], false), None);

        // A `.360` clip: the square the preview draws holds the field of the
        // export's frame, margin included (the margin is a whole number of
        // pixel pairs at either size: a fifth of a degree at this one).
        let export = size_lens_frame(frame(), true, &ViewAdjust::IDENTITY, None, 92.25).unwrap();
        let shown = super::eac_lens_frame(true, 1024).expect("a lens frame");
        assert_eq!((shown.width, shown.height), (1024, 1024));
        let (a, b) = (export.half_angles(), shown.half_angles());
        assert!((a[0] - b[0]).abs() < 5e-3 && (a[1] - b[1]).abs() < 5e-3, "{a:?} against {b:?}");
        let at_size = super::eac_lens_frame(true, export.width).expect("a lens frame").half_angles();
        assert!((a[0] - at_size[0]).abs() < 5e-4, "{a:?} against {at_size:?}");
        let plain = super::eac_lens_frame(false, 1024).expect("a lens frame");
        assert!((plain.half_angles()[0] - frame().half_angles()[0]).abs() < 1e-4);
        assert!(shown.half_angles()[0] > plain.half_angles()[0]);
    }

    /// The crop mask of a lens frame is taken from the frame's own edge, by
    /// the one function the export and the preview share; a source that is
    /// no crop has none.
    #[test]
    fn a_lens_frame_takes_its_mask_from_its_own_edge() {
        let (l, r) = fisheye_lenses();
        let frame = super::source_lens_frame(&[&l, &r], false).expect("a lens frame");
        let mask = crate::gpu::CropMask { amount: 0.2, feather: 0.1, round: 0.5 };
        // A whole-circle source: the lens goes in, no mask.
        let (wl, wr) = super::lens_frame_calib_pair(l, r, &frame, mask);
        assert_eq!(wl.out_lens, [frame.xi, frame.focal, frame.k1, frame.k2]);
        assert_eq!((wl.out_lens, wl.out_rim), (wr.out_lens, wr.out_rim));
        assert_eq!((wl.mask_half, wr.mask_half), (l.mask_half, r.mask_half));
        // A Crop source: the window is measured from the frame's half angles.
        let (cl, cr) = crate::gpu::apply_frame_crop(l, r, crate::gpu::CropMask::default());
        let (ml, mr) = super::lens_frame_calib_pair(cl, cr, &frame, mask);
        let (half, round, feather) = mask.window(frame.half_angles()).expect("a window");
        let want = cl.with_view_mask(half, round, feather);
        assert_eq!((ml.mask_half, ml.mask_round, ml.mask_feather), (want.mask_half, want.mask_round, want.mask_feather));
        assert!(ml.mask_half[0] > 0.0 && ml.mask_half == mr.mask_half);
        assert!(ml.frame_mask > 0.5 && ml.out_lens[1] > 0.0);
    }

    /// The equidistant disc states its own lens: within a fraction of a
    /// pixel of the disc the kernel draws, and no further than its edge.
    #[test]
    fn a_disc_states_its_own_lens() {
        for (side, half_deg) in [(3840u32, 97.5f64), (3936, super::EAC_LENS_FRAME_HALF_FOV_DEG), (1024, 97.5)] {
            let lens = super::disc_lens(side, side, half_deg).expect("a lens");
            assert_eq!((lens.width, lens.height), (side, side));
            assert_eq!(lens.apmp().limit_deg, (half_deg + 0.5).ceil() as f32);
            // The disc: radius = half the side · θ / half-FOV.
            let px_per_rad = 0.5 * side as f64 / half_deg.to_radians();
            let worst = (1..=390).map(|i| {
                let theta = (i as f64 * 0.25).min(half_deg).to_radians();
                let p = lens.project([theta.sin(), 0.0, theta.cos()]);
                (p[0] - 0.5 * side as f64 - px_per_rad * theta).abs()
            }).fold(0.0_f64, f64::max);
            assert!(worst < 0.35 * side as f64 / 3840.0 + 0.02, "{side} px, {half_deg}°: {worst:.3} px off the disc");
        }
        assert!(super::disc_lens(0, 3840, 97.5).is_none());
    }
}

#[cfg(test)]
mod spatial_tests {
    use super::{spatial_frame_hfov, FisheyeExportProjection};

    #[test]
    fn spatial_video_is_a_rectilinear_reframed_view() {
        let flat = FisheyeExportProjection::Reframe { hfov_deg: 92.5, defish: 0.0 };
        // The declared field of view is the viewport's own, square or 16:9.
        assert_eq!(spatial_frame_hfov(flat, 2160, 2160).unwrap(), 92.5);
        assert_eq!(spatial_frame_hfov(flat, 3840, 2160).unwrap(), 92.5);
        // Not rectilinear, not reframed, or a frame 4:2:0 cannot split: refused.
        let defished = FisheyeExportProjection::Reframe { hfov_deg: 92.5, defish: 0.3 };
        assert!(spatial_frame_hfov(defished, 2160, 2160).is_err());
        assert!(spatial_frame_hfov(FisheyeExportProjection::HalfEquirect, 4096, 4096).is_err());
        assert!(spatial_frame_hfov(FisheyeExportProjection::Fisheye, 4096, 4096).is_err());
        assert!(spatial_frame_hfov(flat, 1081, 1080).is_err());
        assert!(spatial_frame_hfov(flat, 1080, 1081).is_err());
        assert!(spatial_frame_hfov(flat, 0, 1080).is_err());
    }
}
