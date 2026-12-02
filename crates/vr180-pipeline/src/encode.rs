//! H.265 encode via `ffmpeg-next`. Two backends:
//!
//! - **`Libx265`** — software, cross-platform, slow but quality-controllable
//!   via a bitrate target.
//! - **`VideoToolbox`** — macOS-only hardware encode (`hevc_videotoolbox`).
//!   Phase 0.8.5 deliverable. 3-5× faster than libx265 on Apple Silicon at
//!   matched bitrate; refuses to fall back to software (`allow_sw=0`) so a
//!   missing HW encoder surfaces as a hard error instead of a silent perf
//!   cliff.
//!
//! Both backends produce a `.mov` / `.mp4` with `hvc1` codec tag (Apple /
//! Vision Pro compat) and an 8-bit yuv420p stream.
//!
//! Deferred to later phases:
//! - 10-bit Main10 output (would require `p010le` input plumbing).
//! - The Swift helpers (`mvhevc_encode` for MV-HEVC stereo, `apac_encode`
//!   for ambisonic audio, `vt_denoise`). Binaries exist in `helpers/swift/`;
//!   just need spawn glue (Phase 0.8.6).
//! - Audio passthrough from the source `.360` (Phase 0.8.6 too).
//! - sv3d / st3d / SA3D atom writers (Phase 0.8.7).

use crate::{Error, Result};
use ffmpeg_next as ffmpeg;
use std::ffi::CString;
use std::path::Path;

/// How a file's picture is coded, as the encoder states it: the stream's
/// own description (HEVC VUI) and the container's `colr` box. Video range
/// either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoColour {
    /// Rec.709 primaries, transfer and matrix: every SDR export.
    #[default]
    Rec709,
    /// P3-D65 primaries, the PQ transfer (SMPTE ST 2084), the BT.709
    /// matrix: an HDR export ([`crate::hdr_out`]), coded as Apple's own
    /// immersive files are (`colr`: 12, 16, 1).
    P3Pq,
}

impl VideoColour {
    fn tags(self) -> (ffmpeg::ffi::AVColorPrimaries, ffmpeg::ffi::AVColorTransferCharacteristic, ffmpeg::ffi::AVColorSpace) {
        use ffmpeg::ffi::{AVColorPrimaries as P, AVColorSpace as S, AVColorTransferCharacteristic as T};
        match self {
            Self::Rec709 => (P::AVCOL_PRI_BT709, T::AVCOL_TRC_BT709, S::AVCOL_SPC_BT709),
            Self::P3Pq => (P::AVCOL_PRI_SMPTE432, T::AVCOL_TRC_SMPTE2084, S::AVCOL_SPC_BT709),
        }
    }
}

/// Which encoder backend `H265Encoder` should use.
///
/// `VideoToolbox` is selectable on every target so the CLI can give a
/// uniform error ("vt is macOS-only") on Windows / Linux rather than
/// not compiling the variant — but `create` will refuse to open it
/// outside macOS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderBackend {
    /// `libx265` software encoder. Cross-platform, quality-tunable, slow.
    Libx265,
    /// `hevc_nvenc` NVIDIA hardware encoder. Windows / Linux with an
    /// NVIDIA GPU. Many times faster than libx265 at large resolutions
    /// (the VR180 SBS export is otherwise CPU-encode-bound). Falls back to
    /// libx265 at the call site if the encoder can't be opened.
    ///
    /// It is also what "the hardware H.265 encoder" is called in an export
    /// configuration before the machine is known: an export settles it to
    /// the encoder of the machine's own GPU ([`Self::hardware_h265`]).
    HevcNvenc,
    /// `hevc_amf`, the hardware encoder of an AMD GPU (Windows).
    HevcAmf,
    /// `hevc_qsv`, the hardware encoder of an Intel GPU (Quick Sync).
    HevcQsv,
    /// `hevc_videotoolbox` Apple hardware encoder. macOS only.
    VideoToolbox,
    /// `prores_videotoolbox` Apple hardware encoder. macOS only.
    /// Profile passed via the encoder config's `prores_profile` field.
    ProResVideoToolbox,
    /// `prores_ks` Kostya Shishkov's software encoder. Cross-platform.
    ProResKs,
}

impl EncoderBackend {
    pub fn codec_name(self) -> &'static str {
        match self {
            EncoderBackend::Libx265             => "libx265",
            EncoderBackend::HevcNvenc           => "hevc_nvenc",
            EncoderBackend::HevcAmf             => "hevc_amf",
            EncoderBackend::HevcQsv             => "hevc_qsv",
            EncoderBackend::VideoToolbox        => "hevc_videotoolbox",
            EncoderBackend::ProResVideoToolbox  => "prores_videotoolbox",
            EncoderBackend::ProResKs            => "prores_ks",
        }
    }

    pub fn is_prores(self) -> bool {
        matches!(self, EncoderBackend::ProResVideoToolbox | EncoderBackend::ProResKs)
    }

    /// One of the hardware H.265 encoders of a PC's GPU (not Apple's).
    pub fn is_hw_h265(self) -> bool {
        matches!(self, EncoderBackend::HevcNvenc | EncoderBackend::HevcAmf | EncoderBackend::HevcQsv)
    }

    /// The hardware H.265 encoder of a GPU by `vendor`. A maker with none
    /// known here gets NVIDIA's name, which does not open there, and the
    /// export goes down [`Self::h265_ladder`] from it.
    pub fn hardware_h265(vendor: crate::gpu::GpuVendor) -> Self {
        match vendor {
            crate::gpu::GpuVendor::Amd => EncoderBackend::HevcAmf,
            crate::gpu::GpuVendor::Intel => EncoderBackend::HevcQsv,
            _ => EncoderBackend::HevcNvenc,
        }
    }

    /// The encoders an H.265 export tries when it asked for `self`, in
    /// order: a hardware encoder first, then the other makers' (a PC can
    /// have two GPUs: one whose encoder refuses a frame size may sit beside
    /// one whose encoder takes it), then the software one. Anything else is
    /// tried alone.
    pub fn h265_ladder(self) -> Vec<Self> {
        if !self.is_hw_h265() {
            return vec![self];
        }
        let mut ladder = vec![self];
        for other in [EncoderBackend::HevcNvenc, EncoderBackend::HevcAmf, EncoderBackend::HevcQsv] {
            if other != self {
                ladder.push(other);
            }
        }
        ladder.push(EncoderBackend::Libx265);
        ladder
    }

    /// What a user is told the encoder is.
    pub fn display_name(self) -> &'static str {
        match self {
            EncoderBackend::Libx265 => "libx265",
            EncoderBackend::HevcNvenc => "NVENC",
            EncoderBackend::HevcAmf => "AMF",
            EncoderBackend::HevcQsv => "Quick Sync",
            EncoderBackend::VideoToolbox | EncoderBackend::ProResVideoToolbox => "VideoToolbox",
            EncoderBackend::ProResKs => "ProRes",
        }
    }
}

/// The first of the ProRes profiles (0..=5: Proxy, LT, Standard, HQ, 4444,
/// 4444 XQ) whose frames hold a chroma sample for every pixel.
pub const PRORES_FIRST_444: i32 = 4;

/// The layout of the 10-bit surface a VideoToolbox encoder is fed on a Mac
/// (`create_zero_copy_vt_*`), which is what the encoder is told to expect
/// and what the export composes its frames into: P010 for HEVC Main10 (and
/// for the MV-HEVC encoder); for ProRes, P210 (4:2:2) for the four 4:2:2
/// profiles and P410 (4:4:4) for ProRes 4444. From a P210 surface the
/// encoder writes a 4444 stream that holds the colour resolution of 4:2:2,
/// with an alpha channel besides.
pub fn wide_surface_chroma(backend: EncoderBackend, prores_profile: i32) -> crate::gpu::SurfaceChroma {
    use crate::gpu::SurfaceChroma;
    match backend {
        EncoderBackend::ProResVideoToolbox if prores_profile >= PRORES_FIRST_444 => SurfaceChroma::P410,
        EncoderBackend::ProResVideoToolbox => SurfaceChroma::P210,
        _ => SurfaceChroma::P010,
    }
}

/// One-shot H.265 encoder for `Rgba8`-style packed RGB8 frames.
/// Backend is libx265 (cross-platform software) or hevc_videotoolbox
/// (macOS hardware) — see `EncoderBackend`.
///
/// Usage:
/// ```ignore
/// let mut enc = H265Encoder::create(
///     out_path, w, h, 30.0, 8000,
///     EncoderBackend::VideoToolbox,
/// )?;
/// for frame in frames {
///     enc.encode_frame(&frame)?;
/// }
/// enc.finish()?;
/// ```
///
/// Phase 0.7.5.6: when `encode_path` is `EncodePath::ZeroCopyVt`, the
/// `scaler` field is unused and `encode_pixel_buffer` is the entry
/// point (instead of `encode_frame`). The encoder context has
/// `hw_device_ctx` + `hw_frames_ctx` set so it accepts AVFrames with
/// `format = AV_PIX_FMT_VIDEOTOOLBOX` and `data[3] = CVPixelBufferRef`.
/// Copy a packed 16-bit RGB(A) picture (little-endian words, `row_bytes` a
/// row, tightly packed) into a frame swscale will convert, moving every
/// sample from the GPU's scale to swscale's. On the GPU white is 65535;
/// swscale's 16-bit RGB is its 8-bit RGB shifted up, white = 255 << 8 =
/// 65280, and it converts 65535 to a luma 0.39 % over (code 943 of a 10-bit
/// 940). Each word is scaled by 65280 / 65535 on the way in; the conversion
/// is then exact to the rounding. Rows are split across threads: at 8K this
/// is over a hundred million words a frame.
fn load_rgb16(frame: &mut ffmpeg::frame::Video, packed: &[u8], row_bytes: usize) {
    let stride = frame.stride(0);
    let rows = packed.len() / row_bytes;
    let dst = &mut frame.data_mut(0)[..stride * rows];
    let threads = std::thread::available_parallelism().map(|n| n.get().min(16)).unwrap_or(1);
    let band = rows.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (dst_band, src_band) in dst.chunks_mut(stride * band).zip(packed.chunks(row_bytes * band)) {
            scope.spawn(move || {
                for (dst_row, src_row) in dst_band.chunks_mut(stride).zip(src_band.chunks_exact(row_bytes)) {
                    for (d, s) in dst_row[..row_bytes].chunks_exact_mut(2).zip(src_row.chunks_exact(2)) {
                        let v = u16::from_le_bytes([s[0], s[1]]) as u32;
                        d.copy_from_slice(&(((v * 65280 + 32767) / 65535) as u16).to_le_bytes());
                    }
                }
            });
        }
    });
}

/// A single-threaded swscale context from packed RGB to the encoder's
/// Y'CbCr, same size, with the Rec.709 matrix (`swscale::set_rgb_to_rec709`).
fn rgb_to_yuv_scaler(
    src: ffmpeg::format::Pixel,
    dst: ffmpeg::format::Pixel,
    w: u32, h: u32,
) -> Result<ffmpeg::software::scaling::Context> {
    let mut scaler = ffmpeg::software::scaling::Context::get(
        src, w, h, dst, w, h, ffmpeg::software::scaling::Flags::BICUBIC,
    ).map_err(|e| Error::Ffmpeg(format!("{src:?} → {dst:?} scaler: {e}")))?;
    unsafe { crate::swscale::set_rgb_to_rec709(scaler.as_mut_ptr()); }
    Ok(scaler)
}

/// The slice-threaded context of the software feed: packed RGB to the
/// encoder's Y'CbCr at the same size, Rec.709. Used for the CPU export
/// path's conversions, which are full-frame (up to 8192×4096 × 6 B/px).
struct ThreadedScaler(crate::swscale::ThreadedScaler);

impl ThreadedScaler {
    fn new(
        src: ffmpeg::format::Pixel,
        dst: ffmpeg::format::Pixel,
        w: u32, h: u32,
    ) -> Option<Self> {
        // 4 = SWS_BICUBIC, what the single-threaded contexts use.
        let mut scaler = crate::swscale::ThreadedScaler::build(src, w, h, dst, w, h, 4)?;
        unsafe { crate::swscale::set_rgb_to_rec709(scaler.as_mut_ptr()); }
        Some(Self(scaler))
    }

    /// Returns false on failure (caller falls back to the single-threaded
    /// context).
    fn run(&mut self, src: &ffmpeg::frame::Video, dst: &mut ffmpeg::frame::Video) -> bool {
        self.0.run(src, dst)
    }
}

/// GPU (Vulkan) ProRes encode support — FFmpeg 8.1's `prores_ks_vulkan`
/// compute-shader encoder (DCT, quantizer search, and VLC bitstream packing
/// all run in shaders; measured ~40 fps at 7680×3840 HQ on an RTX 4090 vs
/// ~8 fps for 16-thread CPU `prores_ks`, output fidelity identical).
///
/// Holds FFmpeg's own Vulkan device — created via `av_hwdevice_ctx_create`,
/// fully independent of wgpu's VkDevice, so no shared queues and Lesson #1
/// is untouched — plus the VULKAN-format frame pool the encoder consumes.
/// CPU `yuv422p10le` frames are uploaded per frame with
/// `av_hwframe_transfer_data`; a zero-copy wgpu→FFmpeg-Vulkan image import
/// is a possible follow-up (same external-memory mechanism as the NVENC
/// CUDA feed). Set `VR180_NO_PRORES_VULKAN` to force the CPU encoder.
struct VulkanProResHw {
    device_ref: *mut ffmpeg::ffi::AVBufferRef,
    frames_ref: *mut ffmpeg::ffi::AVBufferRef,
}

// Owned by H265Encoder, which moves onto the export's encode thread; the
// refs are only ever used from that one thread.
unsafe impl Send for VulkanProResHw {}

impl VulkanProResHw {
    /// Process-lifetime FFmpeg Vulkan device shared by every ProRes-Vulkan
    /// encoder. Device creation is cheap on a quiescent GPU (~0.2 s) but
    /// measured 21–63 s when the NVIDIA driver is already saturated by a
    /// concurrent NVDEC + wgpu export — so it's created ONCE and reused;
    /// every export after the first pays nothing. The static holds one ref
    /// forever (never freed — same posture as the other process caches).
    fn cached_device() -> Result<*mut ffmpeg::ffi::AVBufferRef> {
        use std::sync::OnceLock;
        static DEV: OnceLock<std::result::Result<usize, String>> = OnceLock::new();
        let r = DEV.get_or_init(|| {
            use ffmpeg::ffi::*;
            unsafe {
                let mut dev: *mut AVBufferRef = std::ptr::null_mut();
                let ret = av_hwdevice_ctx_create(
                    &mut dev,
                    AVHWDeviceType::AV_HWDEVICE_TYPE_VULKAN,
                    std::ptr::null(), std::ptr::null_mut(), 0,
                );
                if ret < 0 || dev.is_null() {
                    Err(format!("av_hwdevice_ctx_create VULKAN failed: ret={ret}"))
                } else {
                    Ok(dev as usize)
                }
            }
        });
        match r {
            Ok(p) => Ok(*p as *mut ffmpeg::ffi::AVBufferRef),
            Err(e) => Err(Error::Ffmpeg(e.clone())),
        }
    }

    /// Warm the process-wide Vulkan device + verify the encoder exists —
    /// call BEFORE spawning decode/GPU work so the (first-time) device
    /// creation happens on a quiescent driver. Cheap no-op afterwards.
    pub(crate) fn warm() -> bool {
        ffmpeg::codec::encoder::find_by_name("prores_ks_vulkan").is_some()
            && Self::cached_device().is_ok()
    }

    /// FFmpeg Vulkan device (shared, see [`Self::cached_device`]) + a frame
    /// pool for `w`×`h` of `sw_format` (`yuv422p10le`, or `yuv444p10le` for
    /// the two 4444 profiles). Any failure (encoder missing from the build,
    /// no Vulkan driver) returns Err and the caller falls back to CPU
    /// `prores_ks`.
    fn init(w: u32, h: u32, sw_format: ffmpeg::format::Pixel) -> Result<Self> {
        use ffmpeg::ffi::*;
        if ffmpeg::codec::encoder::find_by_name("prores_ks_vulkan").is_none() {
            return Err(Error::Ffmpeg(
                "prores_ks_vulkan not in this FFmpeg build".into()));
        }
        unsafe {
            // New ref on the shared device — this instance's Drop unrefs it;
            // the static's own ref keeps the device alive for the process.
            let dev = av_buffer_ref(Self::cached_device()?);
            if dev.is_null() {
                return Err(Error::Ffmpeg("av_buffer_ref (vulkan device) failed".into()));
            }
            let frames = av_hwframe_ctx_alloc(dev);
            if frames.is_null() {
                av_buffer_unref(&mut (dev as *mut _));
                return Err(Error::Ffmpeg("av_hwframe_ctx_alloc (vulkan) failed".into()));
            }
            let fctx = (*frames).data as *mut AVHWFramesContext;
            (*fctx).format    = AVPixelFormat::AV_PIX_FMT_VULKAN;
            (*fctx).sw_format = sw_format.into();
            (*fctx).width  = w as i32;
            (*fctx).height = h as i32;
            // Dynamic pool — frames are allocated as the encoder's
            // async_depth demands (~118 MB each at 8K SBS, 2-3 in flight).
            (*fctx).initial_pool_size = 0;
            let ret = av_hwframe_ctx_init(frames);
            if ret < 0 {
                av_buffer_unref(&mut (frames as *mut _));
                av_buffer_unref(&mut (dev as *mut _));
                return Err(Error::Ffmpeg(format!(
                    "av_hwframe_ctx_init (vulkan): ret={ret}")));
            }
            Ok(Self { device_ref: dev, frames_ref: frames })
        }
    }

    /// Upload one CPU frame into a pool frame (host→GPU copy), carrying the
    /// pts and the colours the frame states. Returns the VULKAN-format frame
    /// ready for `send_frame`.
    fn upload(&mut self, sw: &ffmpeg::frame::Video) -> Result<ffmpeg::frame::Video> {
        use ffmpeg::ffi::*;
        unsafe {
            let mut hw = ffmpeg::frame::Video::empty();
            let ret = av_hwframe_get_buffer(self.frames_ref, hw.as_mut_ptr(), 0);
            if ret < 0 {
                return Err(Error::Ffmpeg(format!(
                    "av_hwframe_get_buffer (vulkan): ret={ret}")));
            }
            let ret = av_hwframe_transfer_data(hw.as_mut_ptr(), sw.as_ptr(), 0);
            if ret < 0 {
                return Err(Error::Ffmpeg(format!(
                    "av_hwframe_transfer_data (vulkan upload): ret={ret}")));
            }
            let (to, from) = (hw.as_mut_ptr(), sw.as_ptr());
            (*to).pts = (*from).pts;
            (*to).color_range = (*from).color_range;
            (*to).color_primaries = (*from).color_primaries;
            (*to).color_trc = (*from).color_trc;
            (*to).colorspace = (*from).colorspace;
            Ok(hw)
        }
    }
}

impl Drop for VulkanProResHw {
    fn drop(&mut self) {
        unsafe {
            ffmpeg::ffi::av_buffer_unref(&mut self.frames_ref);
            ffmpeg::ffi::av_buffer_unref(&mut self.device_ref);
        }
    }
}

/// Pre-create the process-wide FFmpeg Vulkan device for the ProRes GPU
/// encoder while the GPU/driver is still quiescent (creating it mid-export,
/// under NVDEC + wgpu load, measured 21–63 s vs ~0.2 s idle). Returns
/// whether the GPU encoder is available; either way the encoder open later
/// resolves the same cached state. Call before spawning export threads.
pub(crate) fn warm_prores_vulkan() -> bool {
    VulkanProResHw::warm()
}

/// Lazily-created multi-threaded scalers for the CPU feed paths, one per
/// input format. `*_tried` prevents re-attempting a failed creation on
/// every frame (a failure falls back to the single-threaded contexts).
#[derive(Default)]
struct MtScalers {
    rgb24: Option<ThreadedScaler>,
    rgb24_tried: bool,
    rgb48: Option<ThreadedScaler>,
    rgb48_tried: bool,
    rgba64: Option<ThreadedScaler>,
    rgba64_tried: bool,
}

pub struct H265Encoder {
    octx: ffmpeg::format::context::Output,
    encoder: ffmpeg::codec::encoder::Video,
    /// Used only by the CPU-input path (`encode_frame`). On the
    /// zero-copy-VT path, we feed AVFrames with format=VIDEOTOOLBOX
    /// directly and skip swscale entirely; a 1×1 placeholder scaler
    /// fills the field so the struct shape stays uniform.
    scaler: ffmpeg::software::scaling::Context,
    stream_index: usize,
    time_base: ffmpeg::Rational,
    frame_count: i64,
    w: u32,
    h: u32,
    finished: bool,
    encode_path: EncodePath,
    /// Deferred to first encode call so post-construction setters
    /// (`tag_apmp_vr180_sbs`) can modify the stream's codecpar
    /// side-data before the muxer writes the moov header.
    header_written: bool,
    /// Target pixel format the scaler writes (one of YUV420P /
    /// YUV420P10LE / P010LE depending on backend × bit_depth). Used
    /// by `encode_frame` to allocate the destination frame.
    enc_pix_fmt: ffmpeg::format::Pixel,
    /// Lazy RGB48LE → enc_pix_fmt scaler. Initialised on first call
    /// to `encode_frame_rgb48`. Independent of the primary RGB24
    /// scaler so 10-bit and 8-bit input frames can both be handled
    /// without rebuilding swscale every frame.
    scaler_rgb48: Option<ffmpeg::software::scaling::Context>,
    /// Lazy RGBA64LE → enc_pix_fmt scaler. Like `scaler_rgb48` but for
    /// the 8-byte-per-pixel readback path: swscale drops the alpha and
    /// does the YUV conversion, so the GPU readback skips the per-pixel
    /// RGBA64→RGB48 repack (a 30M-iteration/frame CPU loop at 8K SBS).
    scaler_rgba64: Option<ffmpeg::software::scaling::Context>,
    /// Multi-threaded swscale contexts (preferred over the
    /// single-threaded ones above when available; see [`ThreadedScaler`]).
    mt_scalers: MtScalers,
    /// Present when the GPU (Vulkan) ProRes encoder is active: the CPU feed
    /// paths convert to `enc_pix_fmt` (yuv422p10le) as usual, then
    /// [`Self::send_cpu_frame`] uploads into this pool instead of sending
    /// the CPU frame directly. `None` for every other backend.
    vulkan_hw: Option<VulkanProResHw>,
    /// Optional ONE-PASS audio passthrough: the source's audio is muxed
    /// into the SAME output during encode (no `.video.tmp` + re-mux). See
    /// [`H265Encoder::attach_audio_passthrough`]. `None` → video-only
    /// output (the caller adds audio afterwards, the legacy path).
    audio: Option<AudioPassthrough>,
}

/// State for muxing the source's audio inline with the encoded video.
/// Packets are pulled from `a_in` and written, rebased onto the trim
/// window, interleaved with the video in `drain_packets`/`finish`, and
/// never past the picture ([`AudioPace`]).
struct AudioPassthrough {
    a_in: ffmpeg::format::context::Input,
    /// Source audio stream index, and the muxer's output audio stream.
    a_idx: usize,
    out_a_idx: usize,
    in_tb: ffmpeg::Rational,
    out_tb: ffmpeg::Rational,
    /// Trim window in SOURCE seconds: keep `[offset_s, offset_s + dur_s)`,
    /// rebased so the first kept packet lands at ≈0 on the output.
    offset_s: f64,
    dur_s: f64,
    off_ticks: i64,
    /// A packet read but not yet due (held until the video catches up).
    pending: Option<ffmpeg::Packet>,
    finished: bool,
    written: u64,
}

/// How far ahead of the video packet just written the inline audio is
/// handed to the muxer, in seconds.
const AUDIO_LEAD_S: f64 = 0.5;

/// What the inline-audio pump does with the next packet of the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AudioDue {
    /// It goes into the file now.
    Write,
    /// It is kept for a later call.
    Wait,
    /// It and everything after it stay out of the file.
    Over,
}

/// Where the picture is when the inline audio of a one-pass export is
/// pumped, and with it how far the audio may go. Times are seconds on the
/// output's clock, 0 at the start of the audio's window.
///
/// The rule, ONE for the two muxers that write inline audio (the encoder
/// here and the CUDA/NVENC one, `nvenc_cuda.rs`): **the sound never runs
/// past the picture**. The window handed over with the audio is the
/// export's PLANNED length; an export that is stopped (or whose source ends
/// early) has a shorter picture, and its sound ends with that picture, not
/// with the plan. A packet is in the file when it STARTS before the end, as
/// at the window's end.
#[derive(Clone, Copy, Debug)]
pub(crate) enum AudioPace {
    /// Frames are still coming. `video_s`: the time of the video packet
    /// just written. `picture_end_s`: where the frames handed to the
    /// encoder so far end (each of them will be in the file).
    Running { video_s: f64, picture_end_s: f64 },
    /// The output is being closed: every frame is in, the picture ends at
    /// `picture_end_s`, and one frame lasts `frame_s`.
    Closing { picture_end_s: f64, frame_s: f64 },
}

impl AudioPace {
    /// Where the sound of a closed file ends: the window's end, or the
    /// picture's where that is earlier. A picture within half a frame of
    /// the window's end IS the planned one (the two ends are the same
    /// number worked out twice), and then the window's end decides, to the
    /// last bit as it always did: an export that ran to its end writes the
    /// audio packets it wrote before this rule.
    pub(crate) fn sound_end_s(window_s: f64, picture_end_s: f64, frame_s: f64) -> f64 {
        if picture_end_s < window_s - 0.5 * frame_s { picture_end_s } else { window_s }
    }

    /// What becomes of an audio packet that starts at `out_s`, in a window
    /// of `window_s`.
    pub(crate) fn due(self, out_s: f64, window_s: f64) -> AudioDue {
        match self {
            Self::Running { video_s, picture_end_s } => {
                if out_s >= window_s {
                    AudioDue::Over                                  // past trim_out
                } else if out_s > video_s + AUDIO_LEAD_S || out_s >= picture_end_s {
                    // Not due yet; or due by the lead, but past the frames
                    // there are so far: were the export stopped now, it
                    // would outlast the picture.
                    AudioDue::Wait
                } else {
                    AudioDue::Write
                }
            }
            Self::Closing { picture_end_s, frame_s } => {
                if out_s >= Self::sound_end_s(window_s, picture_end_s, frame_s) {
                    AudioDue::Over
                } else {
                    AudioDue::Write
                }
            }
        }
    }
}

/// The closing log line of an output with inline audio: how many packets
/// went in, and where the sound was ended with the picture, that it was.
pub(crate) fn log_inline_audio(written: u64, window_s: f64, picture_end_s: f64, frame_s: f64) {
    let end_s = AudioPace::sound_end_s(window_s, picture_end_s, frame_s);
    if end_s < window_s {
        tracing::info!(
            "one-pass audio: {written} packets muxed inline; the sound ends with the picture \
             at {end_s:.3} s (the window ran to {window_s:.3} s)");
    } else {
        tracing::info!("one-pass audio: {written} packets muxed inline");
    }
}

/// Which `encode_*` entry point this encoder was configured for.
/// `CpuInput` is the legacy path (`encode_frame(&[u8])`); `ZeroCopyVt`
/// is the Phase 0.7.5.6 path (`encode_pixel_buffer(&EncodePixelBuffer)`).
/// Mixing them is a bug — methods of the wrong kind return `Err`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EncodePath {
    CpuInput,
    #[cfg(target_os = "macos")]
    ZeroCopyVt,
}

impl H265Encoder {
    /// Create a new encoder that writes a fresh `.mov` / `.mp4` at `path`.
    /// Container is picked from the file extension; HEVC-in-MP4 needs
    /// the `hvc1` codec tag (set automatically).
    ///
    /// `bitrate_kbps` is the target average bitrate, honored by both
    /// backends (libx265 maps it to its 1-pass ABR mode; VT maps it to
    /// the `bit_rate` AVCodecContext field).
    ///
    /// `backend` picks the codec. `VideoToolbox` is macOS-only and will
    /// return an `Err` on other platforms.
    /// Legacy 8-bit Main-profile entry point. New callers should use
    /// [`H265Encoder::create_with_bit_depth`] and pick 8 or 10.
    pub fn create(
        path: &Path,
        w: u32, h: u32,
        fps: f32,
        bitrate_kbps: u32,
        backend: EncoderBackend,
    ) -> Result<Self> {
        Self::create_with_bit_depth(path, w, h, fps, bitrate_kbps, backend, 8, -1)
    }

    /// `bit_depth = 8` → Main profile, YUV420P input to the encoder.
    /// `bit_depth = 10` → Main10 profile, YUV420P10LE (libx265) /
    /// P010LE (VideoToolbox). Caller still passes packed RGB8 frames
    /// to `encode_frame` — libswscale handles the 8 → 10 bit
    /// expansion. True 10-bit shader output is a follow-up; for now
    /// the codec gets a wider quantization grid (better gradation in
    /// shadows / sky) at the cost of larger files.
    /// `prores_profile` (0..=5) is the ProRes profile when `backend.is_prores()`.
    /// Pass `-1` (or any negative value) for HEVC.
    pub fn create_with_bit_depth(
        path: &Path,
        w: u32, h: u32,
        fps: f32,
        bitrate_kbps: u32,
        backend: EncoderBackend,
        bit_depth: u8,
        prores_profile: i32,
    ) -> Result<Self> {
        Self::create_with_colour(path, w, h, fps, bitrate_kbps, backend, bit_depth, prores_profile, VideoColour::Rec709)
    }

    /// [`Self::create_with_bit_depth`] for a picture coded as `colour`
    /// ([`VideoColour`]): what the stream and the file state of it.
    #[allow(clippy::too_many_arguments)]
    pub fn create_with_colour(
        path: &Path,
        w: u32, h: u32,
        fps: f32,
        bitrate_kbps: u32,
        backend: EncoderBackend,
        bit_depth: u8,
        prores_profile: i32,
        colour: VideoColour,
    ) -> Result<Self> {
        crate::decode::init(); // shared one-time ffmpeg_init

        if backend == EncoderBackend::VideoToolbox && !cfg!(target_os = "macos") {
            return Err(Error::Ffmpeg(
                "hevc_videotoolbox is macOS-only. Use EncoderBackend::Libx265 \
                 on Windows / Linux (NVENC + Vulkan interop arrive in Phase 0.8.5+W).".into()
            ));
        }
        if bit_depth != 8 && bit_depth != 10 {
            return Err(Error::Ffmpeg(format!(
                "H265Encoder: bit_depth must be 8 or 10, got {bit_depth}"
            )));
        }

        let mut octx = ffmpeg::format::output(&path)
            .map_err(|e| Error::Ffmpeg(format!("output ctx {path:?}: {e}")))?;

        let mut codec_name = backend.codec_name();
        // prores_ks / prores_ks_vulkan: the four 4:2:2 profiles take 4:2:2
        // frames, 4444 and 4444 XQ take 4:4:4 ones. (Handed 4:2:2 frames
        // with a 4444 profile they write an `ap4h` stream whose chroma is
        // 4:2:2, which is no ProRes 4444.) A 4:4:4 encoder takes no planes
        // (`wants_yuv422p10` is false), so its frames come as packed 16-bit
        // RGB through swscale, chroma at full resolution.
        let prores_ks_format = if prores_profile >= PRORES_FIRST_444 {
            ffmpeg::format::Pixel::YUV444P10LE
        } else {
            ffmpeg::format::Pixel::YUV422P10LE
        };
        // GPU (Vulkan) ProRes: try FFmpeg 8.1's `prores_ks_vulkan` compute
        // encoder first — same bitstream, same profiles, ~5× the throughput
        // of the threaded CPU encoder at 8K. ANY init failure (encoder not
        // in the build, no Vulkan device) falls back to CPU prores_ks
        // below, so defaulting to the attempt is strictly safe.
        let mut vulkan_hw: Option<VulkanProResHw> = None;
        if backend == EncoderBackend::ProResKs
            && std::env::var_os("VR180_NO_PRORES_VULKAN").is_none()
        {
            match VulkanProResHw::init(w, h, prores_ks_format) {
                Ok(hw) => {
                    codec_name = "prores_ks_vulkan";
                    vulkan_hw = Some(hw);
                    tracing::info!(
                        "ProRes: GPU (Vulkan) encoder prores_ks_vulkan ENGAGED \
                         ({w}x{h}, hwframe upload feed)");
                }
                Err(e) => {
                    // Users shouldn't need the log to know why ProRes is
                    // slow — warn AND surface it in the export bar.
                    tracing::warn!(
                        "ProRes: prores_ks_vulkan unavailable ({e}) — CPU prores_ks");
                    crate::fisheye_export::append_export_path_note(
                        "ProRes GPU encoder unavailable — CPU ProRes encode");
                }
            }
        }
        let codec = ffmpeg::codec::encoder::find_by_name(codec_name)
            .ok_or_else(|| Error::Ffmpeg(format!(
                "{codec_name} encoder not available in this FFmpeg build"
            )))?;

        // Add the output stream up front so we can finalize its params
        // after the encoder is opened. We grab the index here and drop
        // the borrow before any mut work on octx.
        let stream_index = {
            let stream = octx.add_stream(codec)
                .map_err(|e| Error::Ffmpeg(format!("add_stream: {e}")))?;
            stream.index()
        };

        // Pick a sensible AVRational fps (29.97 ≈ 30000/1001, etc.).
        let (num, den) = approx_rational(fps);
        let time_base = ffmpeg::Rational(den, num);

        // Pick encoder pixel format + corresponding swscale target by
        // bit_depth. VT prefers P010LE for hardware-native 10-bit
        // (semi-planar); libx265 wants YUV420P10LE (fully planar).
        let enc_pix_fmt = match (bit_depth, backend) {
            (10, EncoderBackend::VideoToolbox)        => ffmpeg::format::Pixel::P010LE,
            // NVENC consumes P010 (10-bit) / NV12 (8-bit) natively — both
            // semi-planar, the formats the HW encoder wants.
            (10, EncoderBackend::HevcNvenc)           => ffmpeg::format::Pixel::P010LE,
            (8,  EncoderBackend::HevcNvenc)           => ffmpeg::format::Pixel::NV12,
            // AMD's and Intel's take the same two.
            (10, EncoderBackend::HevcAmf | EncoderBackend::HevcQsv) => ffmpeg::format::Pixel::P010LE,
            (8,  EncoderBackend::HevcAmf | EncoderBackend::HevcQsv) => ffmpeg::format::Pixel::NV12,
            (10, EncoderBackend::Libx265)             => ffmpeg::format::Pixel::YUV420P10LE,
            // ffmpeg 8's prores_videotoolbox REJECTS yuv422p10le at open
            // (supported: yuv420p, nv12, ayuv64le, uyvy422, p010le, nv16).
            // AYUV64LE (16-bit packed 4:4:4:4) is the only listed input
            // that keeps ≥10-bit depth AND full chroma — VT downsamples to
            // the profile's 4:2:2/4:4:4 internally. p010le would halve the
            // chroma before a 4:2:2 codec; the rest are 8-bit.
            (_,  EncoderBackend::ProResVideoToolbox)  => ffmpeg::format::Pixel::AYUV64LE,
            (_,  EncoderBackend::ProResKs)            => prores_ks_format,
            _                                         => ffmpeg::format::Pixel::YUV420P,
        };

        let mut enc_ctx = ffmpeg::codec::context::Context::new_with_codec(codec);
        unsafe {
            let raw = enc_ctx.as_mut_ptr();
            (*raw).width = w as i32;
            (*raw).height = h as i32;
            // The Vulkan encoder's input contract is VULKAN hwframes; the
            // sw format (what the CPU feeds still produce and what
            // `enc_pix_fmt` stays set to) lives on the frames ctx.
            (*raw).pix_fmt = if vulkan_hw.is_some() {
                ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_VULKAN
            } else {
                enc_pix_fmt.into()
            };
            (*raw).time_base = time_base.into();
            (*raw).framerate = ffmpeg::Rational(num, den).into();
            (*raw).bit_rate = (bitrate_kbps as i64) * 1000;
            (*raw).gop_size = 60; // ~2s at 30 fps
            // MP4 needs hvc1 codec tag (vs hev1) for QuickTime / Vision Pro.
            (*raw).codec_tag = u32::from_le_bytes(*b"hvc1");
            // Colorimetry → HEVC VUI + the file's `colr` box. Our RGB→YUV
            // (swscale or the GPU compose) emits video-range Rec.709; without
            // these tags players guess full-range and lift the blacks
            // (washed-out). ProRes too: the muxer writes the `colr` box from
            // the context, and the three colour bytes of a ProRes frame's own
            // header come from the frame handed to the encoder
            // (`stamp_colours`). Without them a ProRes file from here stated
            // no colours at all: no `colr` box, "unspecified" in every frame.
            // An HDR export's picture is PQ codes in P3 primaries
            // ([`VideoColour::P3Pq`]); its Y'CbCr is BT.709's all the same.
            let (primaries, transfer, matrix) = colour.tags();
            (*raw).color_range     = ffmpeg::ffi::AVColorRange::AVCOL_RANGE_MPEG;
            (*raw).color_primaries = primaries;
            (*raw).color_trc       = transfer;
            (*raw).colorspace      = matrix;
            // Global header flag for mp4 / mov muxers.
            if octx.format().flags()
                .contains(ffmpeg::format::flag::Flags::GLOBAL_HEADER)
            {
                (*raw).flags |= ffmpeg::ffi::AV_CODEC_FLAG_GLOBAL_HEADER as i32;
            }

            // Backend-specific private-data tuning. Set via av_opt_set on
            // priv_data so we don't depend on ffmpeg-next's `Dictionary`
            // wrapper (whose API drifts between releases).
            match backend {
                EncoderBackend::VideoToolbox => {
                    // realtime=0: prioritize quality over latency. The default
                    // is "auto", which on macOS 14+ VT decides per-frame and
                    // usually picks fast → quality regression. Pin to 0.
                    set_opt(raw, "realtime",      "0")?;
                    // allow_sw=0: refuse the libavcodec→libx265 silent fallback
                    // if VT init fails for any reason. We want a hard error so
                    // the user knows the HW path is broken.
                    set_opt(raw, "allow_sw",      "0")?;
                    // profile = main / main10 depending on bit_depth.
                    let prof = if bit_depth == 10 { "main10" } else { "main" };
                    set_opt(raw, "profile", prof)?;
                    // power_efficient=0: don't let VT throttle to save battery
                    // when we're plugged in and want max throughput.
                    set_opt(raw, "power_efficient", "0")?;
                }
                EncoderBackend::Libx265 => {
                    // libx265 defaults are fine — ABR at the configured
                    // bit_rate, medium preset. Could expose --preset
                    // and --crf knobs later if we want a quality dial.
                }
                EncoderBackend::HevcNvenc => {
                    // NVIDIA hardware HEVC, set up as the GPU-resident arm
                    // sets it up (`nvenc_cuda`): the two have to write the
                    // same parameter sets, see `NVENC_PRESET`. tune=hq is
                    // high quality and still many times faster than libx265
                    // on a discrete GPU. VBR targets the configured bit_rate
                    // (set above); maxrate gives VBR headroom so high-detail
                    // VR180 frames aren't starved.
                    let prof = if bit_depth == 10 { "main10" } else { "main" };
                    set_opt(raw, "preset",  NVENC_PRESET)?;
                    set_opt(raw, "tune",    "hq")?;
                    set_opt(raw, "rc",      "vbr")?;
                    set_opt(raw, "profile", prof)?;
                    (*raw).rc_max_rate = ((bitrate_kbps as i64) * 1000 * 3) / 2;
                }
                EncoderBackend::HevcAmf => {
                    // AMD hardware HEVC: variable bit rate about the configured
                    // rate with the same headroom as NVENC's, the encoder's
                    // quality preset. An option a driver's build does not
                    // know is passed over (`try_opt`): the encoder is worth
                    // more than the option.
                    let prof = if bit_depth == 10 { "main10" } else { "main" };
                    try_opt(raw, "usage",   "transcoding");
                    try_opt(raw, "quality", "quality");
                    try_opt(raw, "rc",      "vbr_peak");
                    try_opt(raw, "profile", prof);
                    try_opt(raw, "bitdepth", if bit_depth == 10 { "10" } else { "8" });
                    (*raw).rc_max_rate = ((bitrate_kbps as i64) * 1000 * 3) / 2;
                }
                EncoderBackend::HevcQsv => {
                    // Intel hardware HEVC (Quick Sync): a bit rate with a
                    // maximum above it is its variable-rate mode.
                    let prof = if bit_depth == 10 { "main10" } else { "main" };
                    try_opt(raw, "profile", prof);
                    try_opt(raw, "preset",  "medium");
                    (*raw).rc_max_rate = ((bitrate_kbps as i64) * 1000 * 3) / 2;
                }
                EncoderBackend::ProResVideoToolbox | EncoderBackend::ProResKs => {
                    // ProRes ignores bit_rate (the profile picks the
                    // target rate). Codec tag is per-profile and the
                    // muxer derives it from the profile — leave the
                    // hvc1 we set above out by overwriting with 0 so
                    // the muxer picks the right tag (apch / apcn /
                    // apco / apcs / ap4h / ap4x).
                    (*raw).codec_tag = 0;
                    (*raw).bit_rate = 0;
                    // prores_videotoolbox is given the profile in the
                    // encoder context's `profile` field.
                    if prores_profile >= 0 {
                        (*raw).profile = prores_profile;
                    }
                    if matches!(backend, EncoderBackend::ProResKs) {
                        // prores_ks / prores_ks_vulkan do NOT: they go by
                        // their own `profile` option, whose default is
                        // "auto" = HQ for 4:2:2 frames, whatever the
                        // context's field says. Without this every profile
                        // asked for came out as the same HQ file.
                        if prores_profile >= 0 {
                            set_opt(raw, "profile", &prores_profile.to_string())?;
                        }
                        // Pin the QuickTime "Apple" vendor tag so QuickTime /
                        // FCP recognize the file as native ProRes (not
                        // "Other").
                        set_opt(raw, "vendor", "apl0")?;
                        if let Some(hw) = vulkan_hw.as_ref() {
                            // GPU encoder: the frames ctx carries the input
                            // contract; async_depth=2 pipelines upload and
                            // encode (each in-flight frame ≈118 MB @ 8K).
                            // No thread_count — it has no CPU threading.
                            (*raw).hw_frames_ctx =
                                ffmpeg::ffi::av_buffer_ref(hw.frames_ref);
                            set_opt(raw, "async_depth", "2")?;
                        } else {
                        // libavcodec defaults to thread_count = 1 through
                        // the API (the ffmpeg CLI sets threads=auto), so
                        // prores_ks was encoding single-threaded. Enable
                        // frame+slice threading: measured on 7680×3840 HQ,
                        // frame threading is ~11× vs single-thread (slice-
                        // only ~5×). Output is bit-identical (ProRes frames
                        // are independent; slice partitioning doesn't
                        // depend on thread count). Cap at 16 — frame
                        // threading holds ~thread_count frames in flight
                        // (~134 MB each at 8192×4096 yuv422p10).
                        (*raw).thread_type = (ffmpeg::ffi::FF_THREAD_FRAME
                            | ffmpeg::ffi::FF_THREAD_SLICE) as i32;
                        (*raw).thread_count = std::thread::available_parallelism()
                            .map(|n| n.get().min(16) as i32)
                            .unwrap_or(0); // 0 = let libavcodec pick
                        }
                    }
                }
            }
        }

        let encoder = enc_ctx.encoder().video()
            .map_err(|e| Error::Ffmpeg(format!("video encoder context: {e}")))?
            .open_as(codec)
            .map_err(|e| Error::Ffmpeg(format!("open {codec_name}: {e}")))?;

        // Hand the configured codec parameters to the output stream so
        // the muxer writes the correct sample description.
        {
            let mut stream = octx.stream_mut(stream_index)
                .ok_or_else(|| Error::Ffmpeg("output stream vanished".into()))?;
            stream.set_parameters(&encoder);
            stream.set_time_base(time_base);
        }

        // swscale: packed RGB24 → encoder's pix_fmt (handles 8 → 10
        // bit expansion internally for the P010LE / YUV420P10LE
        // targets).
        let scaler = rgb_to_yuv_scaler(ffmpeg::format::Pixel::RGB24, enc_pix_fmt, w, h)?;

        Ok(Self {
            octx, encoder, scaler, stream_index, time_base,
            frame_count: 0, w, h, finished: false,
            encode_path: EncodePath::CpuInput,
            header_written: false,
            enc_pix_fmt,
            scaler_rgb48: None,
            scaler_rgba64: None,
            mt_scalers: MtScalers::default(),
            vulkan_hw,
            audio: None,
        })
    }

    /// Send a CPU-side frame to the encoder, routing through the Vulkan
    /// hw-frame upload when the GPU ProRes encoder is active (its input
    /// contract is VULKAN-format frames, not CPU planes).
    fn send_cpu_frame(&mut self, sw_frame: &mut ffmpeg::frame::Video) -> Result<()> {
        self.stamp_colours(sw_frame);
        if let Some(hw) = self.vulkan_hw.as_mut() {
            let hw_frame = hw.upload(sw_frame)?;
            self.encoder.send_frame(&hw_frame)
                .map_err(|e| Error::Ffmpeg(format!("send_frame (vulkan hwframe): {e}")))
        } else {
            self.encoder.send_frame(sw_frame)
                .map_err(|e| Error::Ffmpeg(format!("send_frame: {e}")))
        }
    }

    /// A ProRes frame says in its own header which colours it holds, and the
    /// ProRes encoders read that from the FRAME they are handed, not from
    /// their context: a frame for one is given the context's colours
    /// (video-range Rec.709, set where the encoder is made). Frames for the
    /// HEVC encoders are left as they are: those state their colours once,
    /// from the context.
    fn stamp_colours(&self, frame: &mut ffmpeg::frame::Video) {
        unsafe {
            let ctx = self.encoder.as_ptr();
            if (*ctx).codec_id != ffmpeg::ffi::AVCodecID::AV_CODEC_ID_PRORES { return; }
            let f = frame.as_mut_ptr();
            (*f).color_range = (*ctx).color_range;
            (*f).color_primaries = (*ctx).color_primaries;
            (*f).color_trc = (*ctx).color_trc;
            (*f).colorspace = (*ctx).colorspace;
        }
    }

    /// Write the moov header if it hasn't been written yet. Called
    /// before the first encode dispatch on every path. Header writes
    /// are deferred from `create()` to here so post-construction
    /// setters (like `tag_apmp_vr180_sbs`) can modify the stream's
    /// codecpar side-data before the muxer locks in the moov.
    fn ensure_header_written(&mut self) -> Result<()> {
        if self.header_written { return Ok(()); }
        self.octx.write_header()
            .map_err(|e| Error::Ffmpeg(format!("write_header: {e}")))?;
        self.header_written = true;
        // The muxer finalizes the output time base in write_header; capture
        // it now so the inline audio rebases onto the right scale.
        if let Some(oa) = self.audio.as_ref().map(|a| a.out_a_idx) {
            let tb = self.octx.stream(oa).unwrap().time_base();
            if let Some(ap) = self.audio.as_mut() { ap.out_tb = tb; }
        }
        Ok(())
    }

    /// Mux the source's audio into THIS output during encode — one pass, no
    /// `.video.tmp` + re-mux. MUST be called before the first encode (the
    /// audio output stream is added before the muxer header). Keeps the trim
    /// window `[offset_s, offset_s + dur_s)` of the source's FIRST audio
    /// stream, rebased to start at 0, interleaved with the video. Returns
    /// `Ok(false)` (stays video-only) when the source has no audio.
    pub fn attach_audio_passthrough(
        &mut self,
        audio_src: &std::path::Path,
        offset_s: f64,
        dur_s: f64,
    ) -> Result<bool> {
        if self.header_written {
            return Err(Error::Ffmpeg("attach_audio_passthrough after header".into()));
        }
        if self.audio.is_some() {
            return Err(Error::Ffmpeg("audio passthrough already attached".into()));
        }
        let a_in = crate::audio::open_input_concat_aware(audio_src)
            .map_err(|e| Error::Ffmpeg(format!("open audio src {audio_src:?}: {e}")))?;
        let a_idx = match a_in.streams()
            .filter(|s| s.parameters().medium() == ffmpeg::media::Type::Audio)
            .map(|s| s.index()).next()
        {
            Some(i) => i,
            None => {
                tracing::info!("one-pass audio: no audio in {audio_src:?} — video-only output");
                return Ok(false);
            }
        };
        let in_tb = a_in.stream(a_idx).unwrap().time_base();
        let params = a_in.stream(a_idx).unwrap().parameters();
        // Add the output audio stream (params copy). Clear codec_tag so the
        // muxer picks the right MOV/MP4 tag; normalize any >2ch "ambisonic"
        // layout the MP4 muxer rejects (stereo never hits this).
        let out_a_idx = {
            let mut s = self.octx.add_stream(ffmpeg::codec::Id::None)
                .map_err(|e| Error::Ffmpeg(format!("add audio stream: {e}")))?;
            s.set_parameters(params);
            s.set_time_base(in_tb);
            unsafe {
                let raw = s.parameters().as_mut_ptr();
                (*raw).codec_tag = 0;
                let nch = (*raw).ch_layout.nb_channels;
                if nch >= 3 {
                    ffmpeg::ffi::av_channel_layout_uninit(&mut (*raw).ch_layout);
                    ffmpeg::ffi::av_channel_layout_default(&mut (*raw).ch_layout, nch);
                }
            }
            s.index()
        };
        let off_ticks = (offset_s * in_tb.denominator() as f64
            / in_tb.numerator() as f64).round() as i64;
        self.audio = Some(AudioPassthrough {
            a_in, a_idx, out_a_idx, in_tb, out_tb: in_tb /* fixed post-header */,
            offset_s, dur_s, off_ticks,
            pending: None, finished: false, written: 0,
        });
        tracing::info!(
            "one-pass audio: source audio muxed inline (offset {offset_s:.2}s, dur {dur_s:.2}s)");
        Ok(true)
    }

    /// One frame's time on the output's clock, in seconds.
    fn frame_s(&self) -> f64 {
        self.time_base.numerator() as f64 / self.time_base.denominator() as f64
    }

    /// Where the picture ends so far, in seconds on the output's clock: the
    /// frames handed to the encoder, each one frame long.
    fn picture_end_s(&self) -> f64 {
        self.frame_count as f64 * self.frame_s()
    }

    /// Write the source audio packets that are due at `pace` (see
    /// [`AudioPace`]): while frames are coming, those up to a little ahead
    /// of the video, interleaving with it so the muxer buffer stays
    /// bounded; as the output is closed, the rest up to the end of the
    /// sound.
    fn pump_audio(&mut self, pace: AudioPace) -> Result<()> {
        let mut ap = match self.audio.take() { Some(a) => a, None => return Ok(()) };
        let r = self.pump_audio_inner(&mut ap, pace);
        self.audio = Some(ap);
        r
    }

    fn pump_audio_inner(&mut self, ap: &mut AudioPassthrough, pace: AudioPace) -> Result<()> {
        if ap.finished { return Ok(()); }
        let in_per_s = ap.in_tb.numerator() as f64 / ap.in_tb.denominator() as f64;
        loop {
            let mut pkt = match ap.pending.take() {
                Some(p) => p,
                None => {
                    let mut got = None;
                    for (s, p) in ap.a_in.packets() {
                        if s.index() == ap.a_idx { got = Some(p); break; }
                    }
                    match got { Some(p) => p, None => { ap.finished = true; return Ok(()); } }
                }
            };
            let t = pkt.dts().or(pkt.pts()).unwrap_or(0);
            let src_s = t as f64 * in_per_s;
            if src_s < ap.offset_s - 1e-6 { continue; }        // before trim_in → drop
            let out_s = src_s - ap.offset_s;
            match pace.due(out_s, ap.dur_s) {
                AudioDue::Over => { ap.finished = true; return Ok(()); }
                AudioDue::Wait => { ap.pending = Some(pkt); return Ok(()); }
                AudioDue::Write => {}
            }
            if let Some(pts) = pkt.pts() { pkt.set_pts(Some((pts - ap.off_ticks).max(0))); }
            if let Some(dts) = pkt.dts() { pkt.set_dts(Some((dts - ap.off_ticks).max(0))); }
            pkt.set_stream(ap.out_a_idx);
            pkt.set_position(-1);
            pkt.rescale_ts(ap.in_tb, ap.out_tb);
            pkt.write_interleaved(&mut self.octx)
                .map_err(|e| Error::Ffmpeg(format!("write audio packet: {e}")))?;
            ap.written += 1;
        }
    }

    /// Encode one packed RGB8 frame. Length must equal `w * h * 3`.
    pub fn encode_frame(&mut self, rgb8: &[u8]) -> Result<()> {
        self.ensure_header_written()?;
        let want = (self.w as usize) * (self.h as usize) * 3;
        if rgb8.len() != want {
            return Err(Error::Ffmpeg(format!(
                "encode_frame: expected {want} bytes, got {}", rgb8.len()
            )));
        }

        // Source frame: packed RGB24. We have to fill its single plane
        // honoring linesize alignment (ffmpeg-next typically gives us
        // an aligned linesize ≥ w*3). Grab the stride before borrowing
        // the data buffer mutably.
        let mut rgb_frame = ffmpeg::frame::Video::new(
            ffmpeg::format::Pixel::RGB24, self.w, self.h
        );
        let stride = rgb_frame.stride(0);
        {
            let dst = rgb_frame.data_mut(0);
            let row_bytes = (self.w as usize) * 3;
            for y in 0..self.h as usize {
                let dst_off = y * stride;
                let src_off = y * row_bytes;
                dst[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&rgb8[src_off..src_off + row_bytes]);
            }
        }

        // Convert to the encoder's pixel format (YUV420P for 8-bit,
        // YUV420P10LE / P010LE for 10-bit). Prefer the multi-threaded
        // scaler; any failure falls back to the single-threaded one.
        let mut yuv_frame = ffmpeg::frame::Video::new(
            self.enc_pix_fmt, self.w, self.h
        );
        if !self.mt_scalers.rgb24_tried {
            self.mt_scalers.rgb24_tried = true;
            self.mt_scalers.rgb24 = ThreadedScaler::new(
                ffmpeg::format::Pixel::RGB24, self.enc_pix_fmt, self.w, self.h);
        }
        let mt_ok = self.mt_scalers.rgb24.as_mut()
            .map(|mt| mt.run(&rgb_frame, &mut yuv_frame))
            .unwrap_or(false);
        if !mt_ok {
            self.scaler.run(&rgb_frame, &mut yuv_frame)
                .map_err(|e| Error::Ffmpeg(format!("scaler run: {e}")))?;
        }
        yuv_frame.set_pts(Some(self.frame_count));
        self.frame_count += 1;

        // Send + drain.
        self.send_cpu_frame(&mut yuv_frame)?;
        self.drain_packets()?;
        Ok(())
    }

    /// Encode one packed RGB48LE frame (`w * h * 6` bytes, little-endian
    /// 16-bit per channel, alpha already stripped). Only meaningful for
    /// Main10 (bit_depth == 10) encoders — for 8-bit encoders we'd be
    /// scaling down to 8-bit at the swscale step anyway.
    ///
    /// Uses a lazily-initialised second swscale context (RGB48LE →
    /// `enc_pix_fmt`) since the primary scaler is set up for RGB24.
    pub fn encode_frame_rgb48(&mut self, rgb48le: &[u8]) -> Result<()> {
        self.ensure_header_written()?;
        let want = (self.w as usize) * (self.h as usize) * 6;
        if rgb48le.len() != want {
            return Err(Error::Ffmpeg(format!(
                "encode_frame_rgb48: expected {want} bytes, got {}", rgb48le.len()
            )));
        }
        // Multi-threaded scaler preferred; the single-threaded context is
        // only built if the threaded one is unavailable.
        if !self.mt_scalers.rgb48_tried {
            self.mt_scalers.rgb48_tried = true;
            self.mt_scalers.rgb48 = ThreadedScaler::new(
                ffmpeg::format::Pixel::RGB48LE, self.enc_pix_fmt, self.w, self.h);
        }
        if self.mt_scalers.rgb48.is_none() && self.scaler_rgb48.is_none() {
            self.scaler_rgb48 = Some(rgb_to_yuv_scaler(
                ffmpeg::format::Pixel::RGB48LE, self.enc_pix_fmt, self.w, self.h)?);
        }

        let mut rgb_frame = ffmpeg::frame::Video::new(
            ffmpeg::format::Pixel::RGB48LE, self.w, self.h
        );
        load_rgb16(&mut rgb_frame, rgb48le, (self.w as usize) * 6);

        let mut yuv_frame = ffmpeg::frame::Video::new(
            self.enc_pix_fmt, self.w, self.h
        );
        let mt_ok = self.mt_scalers.rgb48.as_mut()
            .map(|mt| mt.run(&rgb_frame, &mut yuv_frame))
            .unwrap_or(false);
        if !mt_ok {
            if self.scaler_rgb48.is_none() {
                self.scaler_rgb48 = Some(rgb_to_yuv_scaler(
                    ffmpeg::format::Pixel::RGB48LE, self.enc_pix_fmt, self.w, self.h)?);
            }
            self.scaler_rgb48.as_mut().unwrap().run(&rgb_frame, &mut yuv_frame)
                .map_err(|e| Error::Ffmpeg(format!("rgb48 scaler run: {e}")))?;
        }
        yuv_frame.set_pts(Some(self.frame_count));
        self.frame_count += 1;

        self.send_cpu_frame(&mut yuv_frame)?;
        self.drain_packets()?;
        Ok(())
    }

    /// Encode one packed RGBA64LE frame (`w * h * 8` bytes, little-endian
    /// 16-bit RGBA). swscale strips the alpha and converts to the encoder
    /// pixel format in one SIMD pass — so the GPU readback can hand us the
    /// raw 8-byte-per-pixel texture data via a bulk row copy instead of a
    /// per-pixel RGBA64→RGB48 repack (which is ~30M iterations/frame at 8K
    /// SBS and was the export's main-thread bottleneck).
    pub fn encode_frame_rgba64(&mut self, rgba64le: &[u8]) -> Result<()> {
        self.ensure_header_written()?;
        let want = (self.w as usize) * (self.h as usize) * 8;
        if rgba64le.len() != want {
            return Err(Error::Ffmpeg(format!(
                "encode_frame_rgba64: expected {want} bytes, got {}", rgba64le.len()
            )));
        }
        // Multi-threaded scaler preferred; single-threaded fallback.
        if !self.mt_scalers.rgba64_tried {
            self.mt_scalers.rgba64_tried = true;
            self.mt_scalers.rgba64 = ThreadedScaler::new(
                ffmpeg::format::Pixel::RGBA64LE, self.enc_pix_fmt, self.w, self.h);
        }

        let mut rgba_frame = ffmpeg::frame::Video::new(
            ffmpeg::format::Pixel::RGBA64LE, self.w, self.h
        );
        load_rgb16(&mut rgba_frame, rgba64le, (self.w as usize) * 8);

        let mut yuv_frame = ffmpeg::frame::Video::new(
            self.enc_pix_fmt, self.w, self.h
        );
        let mt_ok = self.mt_scalers.rgba64.as_mut()
            .map(|mt| mt.run(&rgba_frame, &mut yuv_frame))
            .unwrap_or(false);
        if !mt_ok {
            if self.scaler_rgba64.is_none() {
                self.scaler_rgba64 = Some(rgb_to_yuv_scaler(
                    ffmpeg::format::Pixel::RGBA64LE, self.enc_pix_fmt, self.w, self.h)?);
            }
            self.scaler_rgba64.as_mut().unwrap().run(&rgba_frame, &mut yuv_frame)
                .map_err(|e| Error::Ffmpeg(format!("rgba64 scaler run: {e}")))?;
        }
        yuv_frame.set_pts(Some(self.frame_count));
        self.frame_count += 1;

        self.send_cpu_frame(&mut yuv_frame)?;
        self.drain_packets()?;
        Ok(())
    }

    /// True when the encoder's native input format is P010LE (NVENC /
    /// VideoToolbox 10-bit). Callers can then GPU-compose straight to P010
    /// planes and use [`Self::encode_frame_p010`], skipping swscale.
    pub fn wants_p010(&self) -> bool {
        self.enc_pix_fmt == ffmpeg::format::Pixel::P010LE
    }

    /// Encode one P010LE frame from GPU-composed planes — NO swscale. The
    /// color-space conversion (RGB→YUV, chroma subsample, 10-bit MSB align)
    /// already happened on the GPU, so this just copies the two planes into
    /// an AVFrame whose pixel format already matches the encoder. This is
    /// the path that removes the single-threaded CPU swscale that otherwise
    /// caps the export's encode stage.
    ///
    /// `y`  = `w * h * 2` bytes (16-bit luma, tightly packed).
    /// `uv` = `w * (h/2) * 2` bytes (interleaved 16-bit Cb,Cr at half res).
    /// Only valid when [`Self::wants_p010`] is true.
    pub fn encode_frame_p010(&mut self, y: &[u8], uv: &[u8]) -> Result<()> {
        self.ensure_header_written()?;
        if self.enc_pix_fmt != ffmpeg::format::Pixel::P010LE {
            return Err(Error::Ffmpeg(
                "encode_frame_p010 called on a non-P010 encoder".into()
            ));
        }
        let w = self.w as usize;
        let h = self.h as usize;
        let y_row = w * 2;        // 16-bit luma
        let uv_row = w * 2;       // interleaved Cb,Cr (w/2 pairs × 2 samples × 2 bytes)
        if y.len() != y_row * h || uv.len() != uv_row * (h / 2) {
            return Err(Error::Ffmpeg(format!(
                "encode_frame_p010: bad plane sizes y={} (want {}) uv={} (want {})",
                y.len(), y_row * h, uv.len(), uv_row * (h / 2)
            )));
        }
        let mut frame = ffmpeg::frame::Video::new(
            ffmpeg::format::Pixel::P010LE, self.w, self.h
        );
        {
            let stride = frame.stride(0);
            let dst = frame.data_mut(0);
            for r in 0..h {
                dst[r * stride..r * stride + y_row]
                    .copy_from_slice(&y[r * y_row..r * y_row + y_row]);
            }
        }
        {
            let stride = frame.stride(1);
            let dst = frame.data_mut(1);
            for r in 0..h / 2 {
                dst[r * stride..r * stride + uv_row]
                    .copy_from_slice(&uv[r * uv_row..r * uv_row + uv_row]);
            }
        }
        frame.set_pts(Some(self.frame_count));
        self.frame_count += 1;
        self.encoder.send_frame(&frame)
            .map_err(|e| Error::Ffmpeg(format!("send_frame p010: {e}")))?;
        self.drain_packets()?;
        Ok(())
    }

    /// True when the encoder consumes planar `yuv422p10le` — ProRes, both
    /// CPU `prores_ks` and the Vulkan GPU encoder (whose hwframe pool's
    /// sw_format is yuv422p10le). Callers can then GPU-compose straight to
    /// P210 planes and use [`Self::encode_frame_yuv422p10_msb`]: no CPU
    /// RGB→YUV swscale, and half the readback bytes vs RGBA64.
    pub fn wants_yuv422p10(&self) -> bool {
        self.enc_pix_fmt == ffmpeg::format::Pixel::YUV422P10LE
    }

    /// Encode one frame from GPU-composed **P210-style planes** (10-bit
    /// MSB-aligned, range/matrix already applied on the GPU):
    /// `y` = `w*h*2` bytes (R16 luma), `uv` = `(w/2)*h*4` bytes (Rg16
    /// interleaved Cb,Cr at FULL vertical resolution — 4:2:2). Converts to
    /// the encoder's planar `yuv422p10le` (LSB-aligned, deinterleaved) with
    /// a fused `>>6` + split across a few threads — the only remaining CPU
    /// pixel work on the ProRes feed. The `>>6` is NOT optional: the
    /// shaders emit P210-style MSB-aligned samples; feeding them unshifted
    /// as yuv422p10le is the loud 64×-brightness failure.
    /// Only valid when [`Self::wants_yuv422p10`] is true.
    pub fn encode_frame_yuv422p10_msb(&mut self, y: &[u8], uv: &[u8]) -> Result<()> {
        self.ensure_header_written()?;
        if self.enc_pix_fmt != ffmpeg::format::Pixel::YUV422P10LE {
            return Err(Error::Ffmpeg(
                "encode_frame_yuv422p10_msb called on a non-yuv422p10 encoder".into()));
        }
        let w = self.w as usize;
        let h = self.h as usize;
        let y_row = w * 2;   // 16-bit luma, tightly packed
        let uv_row = w * 2;  // (w/2) texels × 4 bytes (Cb16,Cr16)
        if y.len() != y_row * h || uv.len() != uv_row * h {
            return Err(Error::Ffmpeg(format!(
                "encode_frame_yuv422p10_msb: bad plane sizes y={} (want {}) uv={} (want {})",
                y.len(), y_row * h, uv.len(), uv_row * h)));
        }

        // Row-parallel fill: split the destination plane into contiguous
        // row-chunks, one scoped thread each (memory-bound; a handful of
        // threads saturates). `f(row_index, dst_row)` writes one row.
        fn par_rows(
            dst: &mut [u8], stride: usize, h: usize,
            f: impl Fn(usize, &mut [u8]) + Sync,
        ) {
            let n = std::thread::available_parallelism()
                .map(|n| n.get()).unwrap_or(4).min(8).max(1);
            let rows_per = h.div_ceil(n);
            std::thread::scope(|s| {
                for (ci, chunk) in dst.chunks_mut(rows_per * stride).enumerate() {
                    let f = &f;
                    s.spawn(move || {
                        let base = ci * rows_per;
                        for (i, row) in chunk.chunks_mut(stride).enumerate() {
                            if base + i < h { f(base + i, row); }
                        }
                    });
                }
            });
        }

        let mut frame = ffmpeg::frame::Video::new(
            ffmpeg::format::Pixel::YUV422P10LE, self.w, self.h);
        {
            let stride = frame.stride(0);
            let dst = frame.data_mut(0);
            par_rows(dst, stride, h, |r, dst_row| {
                let src_row = &y[r * y_row..r * y_row + y_row];
                for (d, s) in dst_row[..y_row].chunks_exact_mut(2)
                    .zip(src_row.chunks_exact(2))
                {
                    let v = u16::from_le_bytes([s[0], s[1]]) >> 6;
                    d.copy_from_slice(&v.to_le_bytes());
                }
            });
        }
        for plane in 1..=2usize {
            let off = (plane - 1) * 2; // Cb at texel bytes 0..2, Cr at 2..4
            let stride = frame.stride(plane);
            let dst = frame.data_mut(plane);
            let half_row = w; // (w/2) samples × 2 bytes
            par_rows(dst, stride, h, |r, dst_row| {
                let src_row = &uv[r * uv_row..r * uv_row + uv_row];
                for (i, d) in dst_row[..half_row].chunks_exact_mut(2).enumerate() {
                    let s = i * 4 + off;
                    let v = u16::from_le_bytes([src_row[s], src_row[s + 1]]) >> 6;
                    d.copy_from_slice(&v.to_le_bytes());
                }
            });
        }
        frame.set_pts(Some(self.frame_count));
        self.frame_count += 1;
        self.send_cpu_frame(&mut frame)?;
        self.drain_packets()?;
        Ok(())
    }

    fn drain_packets(&mut self) -> Result<()> {
        use ffmpeg::util::error::EAGAIN;
        let mut packet = ffmpeg::Packet::empty();
        loop {
            match self.encoder.receive_packet(&mut packet) {
                Ok(()) => {
                    packet.set_stream(self.stream_index);
                    // Some encoders leave packet timing incomplete and movenc
                    // is strict about it:
                    // • dts = NOPTS → default to pts (exact for intra codecs;
                    //   reorder-capable encoders always set dts themselves).
                    // • duration = 0 (prores_ks) → movenc sets the LAST
                    //   sample's stts delta from pkt->duration, so the track
                    //   duration came up one frame short and the demuxer
                    //   DROPPED the final frame of every ProRes .mov (no
                    //   bitstream parser to recover timing, unlike HEVC).
                    //   Our exports are CFR with pts == frame index, so one
                    //   tick of the encoder time base (1/fps) is exact.
                    if packet.dts().is_none() {
                        packet.set_dts(packet.pts());
                    }
                    if packet.duration() == 0 {
                        packet.set_duration(1);
                    }
                    let stream_tb = self.octx.stream(self.stream_index).unwrap().time_base();
                    packet.rescale_ts(self.time_base, stream_tb);
                    // Video timestamp on the OUTPUT timeline — used to pace
                    // the inline audio (written just after, up to this time).
                    let v_time_s = packet.pts().map(|p|
                        p as f64 * stream_tb.numerator() as f64 / stream_tb.denominator() as f64);
                    tracing::trace!(
                        pts = packet.pts().unwrap_or(-1),
                        dts = packet.dts().unwrap_or(-1),
                        duration = packet.duration(),
                        size = packet.size(),
                        "encoder packet → muxer"
                    );
                    packet.write_interleaved(&mut self.octx)
                        .map_err(|e| Error::Ffmpeg(format!("write packet: {e}")))?;
                    // One-pass audio: write source audio up to this video
                    // time so both streams interleave incrementally (no-op
                    // when no audio passthrough is attached).
                    if let Some(video_s) = v_time_s {
                        let picture_end_s = self.picture_end_s();
                        self.pump_audio(AudioPace::Running { video_s, picture_end_s })?;
                    }
                }
                Err(ffmpeg::Error::Other { errno }) if errno == EAGAIN => break,
                Err(ffmpeg::Error::Eof) => break,
                Err(e) => return Err(Error::Ffmpeg(format!("receive_packet: {e}"))),
            }
        }
        Ok(())
    }

    /// Encode an IOSurface-backed BGRA pixel buffer directly via the
    /// hardware encoder — Phase 0.7.5.6 zero-copy path. The encoder
    /// must have been created with `create_zero_copy_vt`. The
    /// underlying CVPixelBuffer is `CFRetain`'d for the encoder's
    /// lifetime needs; an AVBufferRef with a `cv_release_cb`
    /// callback releases the retain when the AVFrame is freed.
    ///
    /// Caller is responsible for ensuring all wgpu writes to the
    /// IOSurface have completed before this call (e.g. via
    /// `device.poll(Maintain::Wait)`). Without that the encoder may
    /// see partially-written pixels.
    #[cfg(target_os = "macos")]
    pub fn encode_pixel_buffer(
        &mut self,
        pb: &crate::interop_macos::EncodePixelBuffer,
    ) -> Result<()> {
        self.encode_cv_pixel_buffer_raw(pb.pixel_buffer.as_raw() as *mut std::ffi::c_void)
    }

    /// Same as [`Self::encode_pixel_buffer`] but takes the 10-bit P010
    /// IOSurface variant. The encoder must have been created with
    /// `create_zero_copy_vt_p010`.
    #[cfg(target_os = "macos")]
    pub fn encode_pixel_buffer_p010(
        &mut self,
        pb: &crate::interop_macos::EncodePixelBufferP010,
    ) -> Result<()> {
        self.encode_cv_pixel_buffer_raw(pb.pixel_buffer.as_raw() as *mut std::ffi::c_void)
    }

    /// Internal: feed a raw CVPixelBufferRef (whether BGRA or P010) to
    /// the zero-copy VT encoder. The encoder must have been created
    /// with `create_zero_copy_vt` (or `_p010` variant).
    #[cfg(target_os = "macos")]
    fn encode_cv_pixel_buffer_raw(
        &mut self,
        pb_raw: *mut std::ffi::c_void,
    ) -> Result<()> {
        if self.encode_path != EncodePath::ZeroCopyVt {
            return Err(Error::Ffmpeg(
                "encode_pixel_buffer requires create_zero_copy_vt".into()
            ));
        }
        self.ensure_header_written()?;
        use ffmpeg::ffi::*;
        unsafe {
            let frame = av_frame_alloc();
            if frame.is_null() {
                return Err(Error::Ffmpeg("av_frame_alloc failed".into()));
            }
            (*frame).format = AVPixelFormat::AV_PIX_FMT_VIDEOTOOLBOX as i32;
            (*frame).width  = self.w as i32;
            (*frame).height = self.h as i32;
            (*frame).pts    = self.frame_count;

            let enc_raw = self.encoder.as_mut_ptr();
            let hwf_ref = (*enc_raw).hw_frames_ctx;
            if hwf_ref.is_null() {
                av_frame_free(&mut (frame as *mut _));
                return Err(Error::Ffmpeg(
                    "encoder has no hw_frames_ctx (zero-copy VT init failed)".into()
                ));
            }
            (*frame).hw_frames_ctx = av_buffer_ref(hwf_ref);

            cf_retain(pb_raw as *const _);
            (*frame).data[3] = pb_raw as *mut u8;

            let buf = av_buffer_create(
                std::ptr::null_mut(), 0,
                Some(cv_pixel_buffer_release_callback),
                pb_raw as *mut std::ffi::c_void,
                AV_BUFFER_FLAG_READONLY as i32,
            );
            if buf.is_null() {
                cf_release(pb_raw as *const _);
                av_buffer_unref(&mut (*frame).hw_frames_ctx);
                av_frame_free(&mut (frame as *mut _));
                return Err(Error::Ffmpeg("av_buffer_create failed".into()));
            }
            (*frame).buf[0] = buf;

            self.frame_count += 1;

            let ret = avcodec_send_frame(enc_raw, frame);
            if ret < 0 {
                av_frame_free(&mut (frame as *mut _));
                return Err(Error::Ffmpeg(format!("avcodec_send_frame: {ret}")));
            }
            av_frame_free(&mut (frame as *mut _));
        }
        self.drain_packets()?;
        Ok(())
    }

    /// Flush the encoder, write the trailer, and close the file.
    /// Must be called or the output `.mp4` will be unplayable.
    pub fn finish(mut self) -> Result<()> {
        self.finish_inner()
    }

    fn finish_inner(&mut self) -> Result<()> {
        if self.finished { return Ok(()); }
        self.ensure_header_written()?;
        self.encoder.send_eof()
            .map_err(|e| Error::Ffmpeg(format!("send_eof: {e}")))?;
        self.drain_packets()?;
        // The audio that is left, before the trailer: up to the end of its
        // window, or of the picture where the export was stopped short of
        // the window (the sound of a stopped export ends with its picture).
        // No-op without passthrough.
        let (picture_end_s, frame_s) = (self.picture_end_s(), self.frame_s());
        self.pump_audio(AudioPace::Closing { picture_end_s, frame_s })?;
        if let Some(ap) = self.audio.as_ref() {
            log_inline_audio(ap.written, ap.dur_s, picture_end_s, frame_s);
        }
        self.octx.write_trailer()
            .map_err(|e| Error::Ffmpeg(format!("write_trailer: {e}")))?;
        self.finished = true;
        Ok(())
    }
}

/// What an export loop feeds its frames to: the ffmpeg encoder, or — for a
/// spatial video export, macOS only — the MV-HEVC helper
/// ([`crate::mvhevc::MvHevcEncoder`]). The methods are the ones the loops
/// that can run a spatial export call, forwarded.
pub enum ExportEncoder {
    Ffmpeg(H265Encoder),
    #[cfg(target_os = "macos")]
    MvHevc(crate::mvhevc::MvHevcEncoder),
}

impl From<H265Encoder> for ExportEncoder {
    fn from(e: H265Encoder) -> Self { Self::Ffmpeg(e) }
}

/// The MV-HEVC encoder takes the composed P010 surface only: a spatial
/// export always renders through the zero-copy encode branch.
#[cfg(target_os = "macos")]
fn mvhevc_wrong_feed(what: &str) -> Error {
    Error::Ffmpeg(format!("the MV-HEVC encoder takes P010 surfaces only ({what} was offered)"))
}

impl ExportEncoder {
    /// See [`H265Encoder::attach_audio_passthrough`]. The MV-HEVC movie is
    /// video-only; its audio is muxed on afterwards.
    pub fn attach_audio_passthrough(
        &mut self,
        audio_src: &std::path::Path,
        offset_s: f64,
        dur_s: f64,
    ) -> Result<bool> {
        match self {
            Self::Ffmpeg(e) => e.attach_audio_passthrough(audio_src, offset_s, dur_s),
            #[cfg(target_os = "macos")]
            Self::MvHevc(_) => Err(mvhevc_wrong_feed("inline audio")),
        }
    }

    pub fn encode_frame(&mut self, rgb8: &[u8]) -> Result<()> {
        match self {
            Self::Ffmpeg(e) => e.encode_frame(rgb8),
            #[cfg(target_os = "macos")]
            Self::MvHevc(_) => Err(mvhevc_wrong_feed("an RGB8 frame")),
        }
    }

    pub fn encode_frame_rgb48(&mut self, rgb48le: &[u8]) -> Result<()> {
        match self {
            Self::Ffmpeg(e) => e.encode_frame_rgb48(rgb48le),
            #[cfg(target_os = "macos")]
            Self::MvHevc(_) => Err(mvhevc_wrong_feed("an RGB48 frame")),
        }
    }

    /// See [`H265Encoder::encode_frame_rgba64`].
    pub fn encode_frame_rgba64(&mut self, rgba64le: &[u8]) -> Result<()> {
        match self {
            Self::Ffmpeg(e) => e.encode_frame_rgba64(rgba64le),
            #[cfg(target_os = "macos")]
            Self::MvHevc(_) => Err(mvhevc_wrong_feed("an RGBA64 frame")),
        }
    }

    /// See [`H265Encoder::wants_p010`].
    pub fn wants_p010(&self) -> bool {
        match self {
            Self::Ffmpeg(e) => e.wants_p010(),
            #[cfg(target_os = "macos")]
            Self::MvHevc(_) => false,
        }
    }

    /// See [`H265Encoder::wants_yuv422p10`].
    pub fn wants_yuv422p10(&self) -> bool {
        match self {
            Self::Ffmpeg(e) => e.wants_yuv422p10(),
            #[cfg(target_os = "macos")]
            Self::MvHevc(_) => false,
        }
    }

    /// See [`H265Encoder::encode_frame_p010`].
    pub fn encode_frame_p010(&mut self, y: &[u8], uv: &[u8]) -> Result<()> {
        match self {
            Self::Ffmpeg(e) => e.encode_frame_p010(y, uv),
            #[cfg(target_os = "macos")]
            Self::MvHevc(_) => Err(mvhevc_wrong_feed("P010 planes in memory")),
        }
    }

    /// See [`H265Encoder::encode_frame_yuv422p10_msb`].
    pub fn encode_frame_yuv422p10_msb(&mut self, y: &[u8], uv: &[u8]) -> Result<()> {
        match self {
            Self::Ffmpeg(e) => e.encode_frame_yuv422p10_msb(y, uv),
            #[cfg(target_os = "macos")]
            Self::MvHevc(_) => Err(mvhevc_wrong_feed("P210 planes in memory")),
        }
    }

    #[cfg(target_os = "macos")]
    pub fn encode_pixel_buffer(
        &mut self,
        pb: &crate::interop_macos::EncodePixelBuffer,
    ) -> Result<()> {
        match self {
            Self::Ffmpeg(e) => e.encode_pixel_buffer(pb),
            Self::MvHevc(_) => Err(mvhevc_wrong_feed("a BGRA surface")),
        }
    }

    #[cfg(target_os = "macos")]
    pub fn encode_pixel_buffer_p010(
        &mut self,
        pb: &crate::interop_macos::EncodePixelBufferP010,
    ) -> Result<()> {
        match self {
            Self::Ffmpeg(e) => e.encode_pixel_buffer_p010(pb),
            Self::MvHevc(e) => e.encode_pixel_buffer_p010(pb),
        }
    }

    /// Flush and close the output.
    pub fn finish(self) -> Result<()> {
        match self {
            Self::Ffmpeg(e) => e.finish(),
            #[cfg(target_os = "macos")]
            Self::MvHevc(e) => e.finish(),
        }
    }
}

/// One frame as a readback hands it to the encoder: the planes a GPU
/// compose wrote, 10 bits in the top of 16, P010 (4:2:0, for
/// [`H265Encoder::encode_frame_p010`]) or P210 (4:2:2, for
/// [`H265Encoder::encode_frame_yuv422p10_msb`]); or the composed picture as
/// packed 16-bit RGB (for [`H265Encoder::encode_frame_rgb48`]), or the same
/// with the alpha the GPU's texture has left in (for
/// [`H265Encoder::encode_frame_rgba64`]: no pass over the frame to take it
/// out).
pub enum PlaneFrame {
    P010 { y: Vec<u8>, uv: Vec<u8> },
    P210 { y: Vec<u8>, uv: Vec<u8> },
    Rgb48(Vec<u8>),
    Rgba64(Vec<u8>),
}

enum PlaneJob {
    /// The frame, and how many times it is written (a frame before a hole
    /// of dropped frames fills the hole).
    Frame(PlaneFrame, u64),
    Finish,
}

fn encode_planes(encoder: &mut ExportEncoder, frame: &PlaneFrame, copies: u64) -> Result<()> {
    for _ in 0..copies {
        match frame {
            PlaneFrame::P010 { y, uv } => encoder.encode_frame_p010(y, uv)?,
            PlaneFrame::P210 { y, uv } => encoder.encode_frame_yuv422p10_msb(y, uv)?,
            PlaneFrame::Rgb48(rgb) => encoder.encode_frame_rgb48(rgb)?,
            PlaneFrame::Rgba64(rgba) => encoder.encode_frame_rgba64(rgba)?,
        }
    }
    Ok(())
}

/// The encoder of an export loop, either called in line (every loop as it
/// was) or on a thread of its own, fed whole [`PlaneFrame`]s: the copy into
/// the encoder's frame, the encode and the mux then overlap the next
/// frame's GPU work instead of adding to it.
///
/// In line it is the [`ExportEncoder`] itself (it derefs to one, so a loop's
/// calls read as before). On its thread only [`Self::encode_planes`] and
/// [`Self::finish`] reach it: a loop that hands the encoder over feeds it
/// nothing else.
pub struct EncodeStage {
    inline: Option<ExportEncoder>,
    worker: Option<(std::sync::mpsc::SyncSender<PlaneJob>, std::thread::JoinHandle<Result<()>>)>,
}

/// Frames waiting for the encoder at most (each is 100 to 135 MB at
/// 8192 × 4096): enough that neither side waits on the other's jitter.
const ENCODE_STAGE_QUEUE: usize = 2;

/// The NVENC preset (p1 fastest .. p7 slowest) of every arm that encodes
/// with `hevc_nvenc`: the encoder opened here, which the readback arms and
/// the portable loop feed, and the GPU-resident one (`nvenc_cuda`). It is
/// ONE value because the preset decides what the encoder writes into a
/// file's parameter sets, and the clips of a run that is joined into one
/// file may come through any of those arms: with p5 here and p4 there the
/// parts' picture parameter sets differed and the join refused them at the
/// end of the run ("encoded with different parameters"). With one preset
/// the three arms write the same sets, byte for byte, and a frame fed from
/// the same planes comes out as the same packet.
///
/// p4 is the GPU-resident arm's value from the start: visually transparent
/// at the bit rates an 8K export runs at, where p5 and up cost speed for
/// little.
pub(crate) const NVENC_PRESET: &str = "p4";

impl EncodeStage {
    pub fn inline(encoder: ExportEncoder) -> Self {
        Self { inline: Some(encoder), worker: None }
    }

    /// Move `encoder` to a thread of its own. It is used there and nowhere
    /// else from here on.
    pub fn on_thread(encoder: ExportEncoder) -> Result<Self> {
        struct Handed(ExportEncoder);
        // The encoder is moved once, whole, and only that thread touches it
        // afterwards (ffmpeg's contexts are not tied to the thread that
        // opened them).
        unsafe impl Send for Handed {}
        let handed = Handed(encoder);
        let (tx, rx) = std::sync::mpsc::sync_channel::<PlaneJob>(ENCODE_STAGE_QUEUE);
        let handle = std::thread::Builder::new().name("export-encode".into()).spawn(move || -> Result<()> {
            let handed = handed;
            let mut encoder = handed.0;
            while let Ok(job) = rx.recv() {
                match job {
                    PlaneJob::Frame(frame, copies) => encode_planes(&mut encoder, &frame, copies)?,
                    PlaneJob::Finish => return encoder.finish(),
                }
            }
            // The loop went away without finishing (an error on its side):
            // the output is left as an unfinished file, as in line.
            Ok(())
        }).map_err(|e| Error::Ffmpeg(format!("encode thread: {e}")))?;
        Ok(Self { inline: None, worker: Some((tx, handle)) })
    }

    /// Write `frame` `copies` times. On the encoder's thread this returns as
    /// soon as the frame is queued; an encoder error surfaces on a later
    /// call or at [`Self::finish`].
    pub fn encode_planes(&mut self, frame: PlaneFrame, copies: u64) -> Result<()> {
        if let Some(encoder) = self.inline.as_mut() {
            return encode_planes(encoder, &frame, copies);
        }
        let sent = match self.worker.as_ref() {
            Some((tx, _)) => tx.send(PlaneJob::Frame(frame, copies)).is_ok(),
            None => false,
        };
        if sent { Ok(()) } else { Err(self.worker_error()) }
    }

    /// Why the encoder's thread stopped taking frames.
    fn worker_error(&mut self) -> Error {
        match self.worker.take().map(|(tx, handle)| { drop(tx); handle.join() }) {
            Some(Ok(Err(e))) => e,
            Some(Err(_)) => Error::Ffmpeg("the encode thread panicked".into()),
            _ => Error::Ffmpeg("the encode thread stopped".into()),
        }
    }

    /// Flush and close the output.
    pub fn finish(mut self) -> Result<()> {
        if let Some(encoder) = self.inline.take() {
            return encoder.finish();
        }
        match self.worker.take() {
            Some((tx, handle)) => {
                let told = tx.send(PlaneJob::Finish).is_ok();
                drop(tx);
                match handle.join() {
                    Ok(Ok(())) if told => Ok(()),
                    Ok(Ok(())) => Err(Error::Ffmpeg("the encode thread stopped before the file was closed".into())),
                    Ok(Err(e)) => Err(e),
                    Err(_) => Err(Error::Ffmpeg("the encode thread panicked".into())),
                }
            }
            None => Err(Error::Ffmpeg("the encoder was already closed".into())),
        }
    }
}

impl std::ops::Deref for EncodeStage {
    type Target = ExportEncoder;
    fn deref(&self) -> &ExportEncoder {
        self.inline.as_ref().expect("the encoder is on its own thread: it takes planes only")
    }
}

impl std::ops::DerefMut for EncodeStage {
    fn deref_mut(&mut self) -> &mut ExportEncoder {
        self.inline.as_mut().expect("the encoder is on its own thread: it takes planes only")
    }
}

// ===== Phase 0.8.6: AVSphericalMapping (re-declared) =====
//
// `AVSphericalMapping` is defined in `libavutil/spherical.h` but
// ffmpeg-sys-next 8.1's bindgen header set doesn't include that file,
// so the type isn't available via `ffmpeg::ffi`. The C ABI is stable
// (the struct hasn't changed since FFmpeg 3.1 added it), so we
// re-declare it locally with the `M` prefix to avoid name clashes if
// ffmpeg-sys-next ever ships its own version. Field ordering and
// types must match `libavutil/spherical.h` exactly — verified
// against FFmpeg 7.x.
//
// `AVSphericalProjection` enum values match the C enum:
//   EQUIRECTANGULAR      = 0
//   CUBEMAP              = 1
//   EQUIRECTANGULAR_TILE = 2
//   HALF_EQUIRECTANGULAR = 3   ← what APMP "hequ" maps from
//   FISHEYE              = 4

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MAVSphericalMapping {
    /// AVSphericalProjection (C enum, sized as `c_int` = i32).
    projection:   i32,
    /// Rotation in 16.16 fixed-point degrees (per AVSphericalMapping
    /// docs). 0 = identity orientation, which is what we want — gyro
    /// stabilization has already aligned the frame upstream.
    yaw:          i32,
    pitch:        i32,
    roll:         i32,
    /// 0.32 fixed-point fractional bounds (0 = no crop / full image).
    bound_left:   u32,
    bound_top:    u32,
    bound_right:  u32,
    bound_bottom: u32,
    /// Padding-frame count for cubemaps; 0 for equi / half-equi.
    padding:      u32,
}

const M_AV_SPHERICAL_HALF_EQUIRECTANGULAR: i32 = 3;

// ===== Phase 0.8.6: APMP atom side-data injection =====
//
// FFmpeg's mov muxer writes the Apple Projected Media Profile atom
// tree (vexu/proj/prji/eyes/stri/pack/pkin + hfov) when:
//   (a) `strict_std_compliance ≤ FF_COMPLIANCE_UNOFFICIAL` (= -1), AND
//   (b) the output stream's `codecpar->coded_side_data` carries
//       both `AV_PKT_DATA_STEREO3D` and `AV_PKT_DATA_SPHERICAL`
//       entries with the right field values.
//
// We piggy-back on FFmpeg's writer rather than hand-rolling the box
// tree, because FFmpeg's writer is already validated against
// AVFoundation. The exact box layout is in
// `libavformat/movenc.c::mov_write_vexu_tag` and friends; the spec
// (Apple's QuickTime + ISOBMFF Spatial Media Extensions, v1.9.8 Beta)
// matches FFmpeg's output bit-for-bit.
//
// We side-step the AV_FRAME_DATA path (per-frame side-data) and set
// the side-data on the output stream's codecpar once at setup time —
// the muxer reads it when finalizing the moov atom.

impl H265Encoder {
    /// Tag the video track for VR180 SBS recognition by visionOS /
    /// Vision Pro. Adds APMP atoms (`vexu/proj/prji=hequ`,
    /// `vexu/eyes/stri=0x03`, `vexu/pack/pkin=side`, `hfov=180°`) to
    /// the `hvc1` sample description, plus Google sv3d/st3d for
    /// YouTube / Quest compat.
    ///
    /// Implementation: set side-data on the output stream's
    /// `codecpar->coded_side_data` via `av_packet_side_data_new`.
    /// FFmpeg's mov muxer reads from there when writing the moov.
    ///
    /// MUST be called before the first `encode_*` (the header write
    /// is deferred to first encode for exactly this reason).
    ///
    /// Requires FFmpeg ≥ 7.0 for the `av_packet_side_data_new` API
    /// on the codecpar array. ffmpeg-next 8.1's bundled `ffmpeg-sys-next`
    /// 8.1 binds against libavformat ≥ 62, which has this. Older
    /// FFmpegs (≤ 6.x) would compile but the atoms wouldn't show up
    /// (the muxer ignores side-data it doesn't recognize).
    pub fn tag_apmp_vr180_sbs(&mut self) -> Result<()> {
        if self.header_written {
            return Err(Error::Ffmpeg(
                "tag_apmp_vr180_sbs must be called before the first encode()".into()
            ));
        }
        use ffmpeg::ffi::*;

        // 1. Allow unofficial extensions on the codec (needed by the
        //    muxer's APMP write path). Set strict_std_compliance =
        //    FF_COMPLIANCE_UNOFFICIAL on the encoder context.
        const FF_COMPLIANCE_UNOFFICIAL: i32 = -1;
        unsafe {
            let raw = self.encoder.as_mut_ptr();
            (*raw).strict_std_compliance = FF_COMPLIANCE_UNOFFICIAL;
        }

        // 2. Get the output stream's codec parameters. The mov muxer
        //    reads side-data from here at write_trailer time.
        let codecpar = unsafe {
            let mut stream = self.octx.stream_mut(self.stream_index)
                .ok_or_else(|| Error::Ffmpeg("output stream missing".into()))?;
            // ffmpeg-next's Stream::parameters() returns a wrapper;
            // we need the raw AVCodecParameters* to use the
            // av_packet_side_data_new API.
            (*stream.as_mut_ptr()).codecpar
        };
        if codecpar.is_null() {
            return Err(Error::Ffmpeg("stream has no codecpar".into()));
        }

        // 3. AV_PKT_DATA_STEREO3D — frame-packed side-by-side, view=packed.
        unsafe {
            // AVStereo3D layout (libavutil/stereo3d.h). We zero-init
            // and set the fields the muxer needs. Don't use
            // av_stereo3d_alloc() — that returns a heap pointer we'd
            // have to free; av_packet_side_data_new gives us a buffer
            // of the right size to memcpy into.
            let mut stereo: AVStereo3D = std::mem::zeroed();
            stereo.type_ = AVStereo3DType::AV_STEREO3D_SIDEBYSIDE;
            stereo.view  = AVStereo3DView::AV_STEREO3D_VIEW_PACKED;
            // Optional: primary_eye=LEFT, baseline=0 (we don't know
            // the GoPro Max IPD precisely; AVFoundation accepts 0).
            stereo.primary_eye = AVStereo3DPrimaryEye::AV_PRIMARY_EYE_LEFT;

            let entry = av_packet_side_data_new(
                &mut (*codecpar).coded_side_data,
                &mut (*codecpar).nb_coded_side_data,
                AVPacketSideDataType::AV_PKT_DATA_STEREO3D,
                std::mem::size_of::<AVStereo3D>(),
                0,
            );
            if entry.is_null() {
                return Err(Error::Ffmpeg(
                    "av_packet_side_data_new STEREO3D returned NULL".into()
                ));
            }
            std::ptr::copy_nonoverlapping(
                &stereo as *const _ as *const u8,
                (*entry).data,
                std::mem::size_of::<AVStereo3D>(),
            );
        }

        // 4. AV_PKT_DATA_SPHERICAL — half-equirectangular (VR180).
        // `AVSphericalMapping` is in libavutil/spherical.h but not
        // exposed by ffmpeg-sys-next 8.1's bindgen header set. The
        // C ABI is stable, so we re-declare it locally — see the
        // module note above (`MAVSphericalMapping` etc.).
        unsafe {
            let mut sph = MAVSphericalMapping {
                projection: M_AV_SPHERICAL_HALF_EQUIRECTANGULAR,
                yaw: 0, pitch: 0, roll: 0,
                bound_left: 0, bound_top: 0, bound_right: 0, bound_bottom: 0,
                padding: 0,
            };
            // Half-equirect for VR180. FFmpeg movenc.c maps this to
            // prji.projection_kind = 'hequ' (the APMP code).

            let entry = av_packet_side_data_new(
                &mut (*codecpar).coded_side_data,
                &mut (*codecpar).nb_coded_side_data,
                AVPacketSideDataType::AV_PKT_DATA_SPHERICAL,
                std::mem::size_of::<MAVSphericalMapping>(),
                0,
            );
            if entry.is_null() {
                return Err(Error::Ffmpeg(
                    "av_packet_side_data_new SPHERICAL returned NULL".into()
                ));
            }
            std::ptr::copy_nonoverlapping(
                &mut sph as *mut _ as *const u8,
                (*entry).data,
                std::mem::size_of::<MAVSphericalMapping>(),
            );
        }

        tracing::info!("APMP VR180 SBS tagging applied to stream {}", self.stream_index);
        Ok(())
    }
}

impl Drop for H265Encoder {
    fn drop(&mut self) {
        // Best-effort flush if user forgot to call .finish() — keeps
        // the output file at least partially playable.
        let _ = self.finish_inner();
    }
}

// ===== Phase 0.7.5.6: zero-copy VT encode constructor + FFI =====

#[cfg(target_os = "macos")]
impl H265Encoder {
    /// Create an `hevc_videotoolbox` encoder that accepts AVFrames
    /// with `format = AV_PIX_FMT_VIDEOTOOLBOX` and `data[3] =
    /// CVPixelBufferRef`. Use `encode_pixel_buffer` to feed it.
    ///
    /// Internally:
    /// - Creates a VideoToolbox hardware device context
    ///   (`av_hwdevice_ctx_create`).
    /// - Creates a hwframes context (`av_hwframe_ctx_alloc` +
    ///   `av_hwframe_ctx_init`) with `format=VIDEOTOOLBOX` /
    ///   `sw_format=BGRA` matching the IOSurfaces we'll produce.
    /// - Configures the codec with `pix_fmt=VIDEOTOOLBOX`,
    ///   `hw_device_ctx`, `hw_frames_ctx`, plus the same VT private
    ///   options as the CPU-input VT path (realtime=0, allow_sw=0,
    ///   profile=main, power_efficient=0).
    pub fn create_zero_copy_vt(
        path: &Path,
        w: u32, h: u32,
        fps: f32,
        bitrate_kbps: u32,
    ) -> Result<Self> {
        Self::create_zero_copy_vt_with_format(path, w, h, fps, bitrate_kbps, 8, VideoColour::Rec709)
    }

    /// P010-input zero-copy: same as `create_zero_copy_vt` but the
    /// VT encoder is configured with `sw_format = P010LE` and
    /// `profile = main10` so the IOSurface VT reads is a 10-bit
    /// semi-planar YUV buffer (Y plane + UV plane). Pair with
    /// [`crate::interop_macos::create_p010_encode_buffer`] +
    /// `encode_pixel_buffer_p010`.
    pub fn create_zero_copy_vt_p010(
        path: &Path,
        w: u32, h: u32,
        fps: f32,
        bitrate_kbps: u32,
    ) -> Result<Self> {
        Self::create_zero_copy_vt_with_format(path, w, h, fps, bitrate_kbps, 10, VideoColour::Rec709)
    }

    /// [`Self::create_zero_copy_vt_p010`] for a picture coded as `colour`
    /// ([`VideoColour`]): the surfaces hold that picture's Y'CbCr, and the
    /// stream and the file state it.
    pub fn create_zero_copy_vt_p010_as(
        path: &Path,
        w: u32, h: u32,
        fps: f32,
        bitrate_kbps: u32,
        colour: VideoColour,
    ) -> Result<Self> {
        Self::create_zero_copy_vt_with_format(path, w, h, fps, bitrate_kbps, 10, colour)
    }

    /// ProRes flavour of the zero-copy VT encode: `prores_videotoolbox`
    /// (Apple's hardware ProRes engine) fed **P210** CVPixelBuffers
    /// (10-bit 4:2:2, `create_p210_encode_buffer` + `compose_sbs_to_p210`)
    /// via `encode_pixel_buffer_p010` — TRUE 4:2:2 chroma end-to-end.
    /// (Previously fed P010, which decimated chroma to 4:2:0 before a
    /// ≥4:2:2 codec; VT merely up-converted it back.) `prores_profile` =
    /// 0..=5 (Proxy/LT/Standard/HQ/4444/4444 XQ).
    ///
    /// The hardware engine is asked first. It has no session for a frame
    /// of more than about 67 megapixels (`-12903`; measured on an M5 Max:
    /// 11520×5760 and 8192×8190 are taken, 8192×8192, 13120×6560 and
    /// 16384×8192 are not), nor on a Mac without the engine. VideoToolbox's
    /// own software ProRes encoder is asked next: it takes the same
    /// surfaces at every size tried (to 16384×8192), so the frames still
    /// reach the encoder without a readback, at about four times the frames
    /// a second of `prores_ks` on a 13120×6560 frame and closer to the
    /// source. An error only when both refuse.
    pub fn create_zero_copy_vt_prores(
        path: &Path,
        w: u32, h: u32,
        fps: f32,
        prores_profile: i32,
    ) -> Result<Self> {
        let open = |allow_software: bool| Self::create_zero_copy_vt_impl(path, w, h, fps, 0, 10,
            EncoderBackend::ProResVideoToolbox, prores_profile, allow_software, VideoColour::Rec709);
        match open(false) {
            Ok(encoder) => Ok(encoder),
            Err(hardware) => {
                let encoder = open(true).map_err(|software| Error::Ffmpeg(format!(
                    "{hardware}; with VideoToolbox's software encoder allowed: {software}")))?;
                tracing::warn!("ProRes: the hardware encoder did not take {w}×{h} ({hardware}): VideoToolbox's software ProRes encoder takes the frames");
                crate::fisheye_export::append_export_path_note(
                    "frame not taken by the hardware ProRes encoder: Apple's software ProRes encoder");
                Ok(encoder)
            }
        }
    }

    fn create_zero_copy_vt_with_format(
        path: &Path,
        w: u32, h: u32,
        fps: f32,
        bitrate_kbps: u32,
        bit_depth: u8,
        colour: VideoColour,
    ) -> Result<Self> {
        Self::create_zero_copy_vt_impl(path, w, h, fps, bitrate_kbps, bit_depth,
            EncoderBackend::VideoToolbox, 0, false, colour)
    }

    /// `allow_software`: let VideoToolbox use its software encoder where
    /// the hardware one has no session (ProRes only: its software encoder
    /// is a fast one; a software HEVC encode is refused, so a broken
    /// hardware path shows instead of an export at a crawl).
    #[allow(clippy::too_many_arguments)]
    fn create_zero_copy_vt_impl(
        path: &Path,
        w: u32, h: u32,
        fps: f32,
        bitrate_kbps: u32,
        bit_depth: u8,
        backend: EncoderBackend,
        prores_profile: i32,
        allow_software: bool,
        colour: VideoColour,
    ) -> Result<Self> {
        crate::decode::init();
        use ffmpeg::ffi::*;

        let is_prores = backend == EncoderBackend::ProResVideoToolbox;
        let codec_name = if is_prores { "prores_videotoolbox" } else { "hevc_videotoolbox" };

        let mut octx = ffmpeg::format::output(&path)
            .map_err(|e| Error::Ffmpeg(format!("output ctx {path:?}: {e}")))?;

        let codec = ffmpeg::codec::encoder::find_by_name(codec_name)
            .ok_or_else(|| Error::Ffmpeg(format!(
                "{codec_name} encoder not available in this FFmpeg build"
            )))?;

        let stream_index = {
            let stream = octx.add_stream(codec)
                .map_err(|e| Error::Ffmpeg(format!("add_stream: {e}")))?;
            stream.index()
        };

        let (num, den) = approx_rational(fps);
        let time_base = ffmpeg::Rational(den, num);

        let mut enc_ctx = ffmpeg::codec::context::Context::new_with_codec(codec);

        // hw_device_ctx — VideoToolbox device.
        let hw_device: *mut AVBufferRef = unsafe {
            let mut d: *mut AVBufferRef = std::ptr::null_mut();
            let ret = av_hwdevice_ctx_create(
                &mut d,
                AVHWDeviceType::AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
                std::ptr::null(), std::ptr::null_mut(), 0,
            );
            if ret < 0 || d.is_null() {
                return Err(Error::Ffmpeg(format!(
                    "av_hwdevice_ctx_create VIDEOTOOLBOX (encode) failed: ret={ret}"
                )));
            }
            d
        };

        // hw_frames_ctx — pool descriptor (we don't actually use the
        // pool since we bring our own CVPixelBuffers, but the encoder
        // requires this to be set so it knows the input format).
        let hw_frames: *mut AVBufferRef = unsafe {
            let f = av_hwframe_ctx_alloc(hw_device);
            if f.is_null() {
                av_buffer_unref(&mut (hw_device as *mut _));
                return Err(Error::Ffmpeg("av_hwframe_ctx_alloc failed".into()));
            }
            let frames_ctx = (*f).data as *mut AVHWFramesContext;
            (*frames_ctx).format    = AVPixelFormat::AV_PIX_FMT_VIDEOTOOLBOX;
            (*frames_ctx).sw_format = if bit_depth != 10 && !is_prores {
                AVPixelFormat::AV_PIX_FMT_BGRA
            } else {
                // The surface the frames come on ([`wide_surface_chroma`]).
                // ProRes is a ≥4:2:2 codec: P210 (10-bit 4:2:2) for the
                // four 4:2:2 profiles, so the encoder gets full vertical
                // chroma, and P410 (4:4:4) for 4444. (`prores_videotoolbox`
                // lists p210le and p410le as supported.)
                match wide_surface_chroma(backend, prores_profile) {
                    crate::gpu::SurfaceChroma::P010 => AVPixelFormat::AV_PIX_FMT_P010LE,
                    crate::gpu::SurfaceChroma::P210 => AVPixelFormat::AV_PIX_FMT_P210LE,
                    crate::gpu::SurfaceChroma::P410 => AVPixelFormat::AV_PIX_FMT_P410LE,
                }
            };
            (*frames_ctx).width     = w as i32;
            (*frames_ctx).height    = h as i32;
            // initial_pool_size=0 → no pre-allocation; we feed our own
            // CVPixelBuffers per frame.
            (*frames_ctx).initial_pool_size = 0;
            let ret = av_hwframe_ctx_init(f);
            if ret < 0 {
                av_buffer_unref(&mut (f as *mut _));
                av_buffer_unref(&mut (hw_device as *mut _));
                return Err(Error::Ffmpeg(format!(
                    "av_hwframe_ctx_init failed: ret={ret}"
                )));
            }
            f
        };

        unsafe {
            let raw = enc_ctx.as_mut_ptr();
            (*raw).width = w as i32;
            (*raw).height = h as i32;
            (*raw).pix_fmt = AVPixelFormat::AV_PIX_FMT_VIDEOTOOLBOX;
            (*raw).time_base = time_base.into();
            (*raw).framerate = ffmpeg::Rational(num, den).into();
            if is_prores {
                // ProRes: bitrate is profile-determined (the field is
                // ignored); the codec tag (apcn/apch/ap4h/…) is set by the
                // encoder from the profile — leave 0 so it isn't clobbered.
                (*raw).profile = prores_profile;
            } else {
                (*raw).bit_rate = (bitrate_kbps as i64) * 1000;
                // MP4 needs hvc1 (vs hev1) for QuickTime / Vision Pro.
                (*raw).codec_tag = u32::from_le_bytes(*b"hvc1");
            }
            (*raw).gop_size = 60;
            if octx.format().flags()
                .contains(ffmpeg::format::flag::Flags::GLOBAL_HEADER)
            {
                (*raw).flags |= AV_CODEC_FLAG_GLOBAL_HEADER as i32;
            }
            (*raw).hw_device_ctx = hw_device;
            (*raw).hw_frames_ctx = hw_frames;

            // Colorimetry tags — these flow into the HEVC bitstream's
            // VUI (video usability info) and the mp4's colr atom so
            // players know how to inverse-transform our YCbCr back to
            // RGB. Critical on the P010 zero-copy path: we hand VT
            // pre-computed video-range Rec.709 YCbCr from our shader,
            // so the output MUST be tagged that way or players will
            // guess wrong (full-range interpretation → lifted blacks;
            // Rec.601 inverse on Rec.709 data → off saturation).
            // (An HDR export: PQ codes in P3 primaries, the same matrix.)
            let (primaries, transfer, matrix) = colour.tags();
            (*raw).color_range     = AVColorRange::AVCOL_RANGE_MPEG;       // video range
            (*raw).color_primaries = primaries;
            (*raw).color_trc       = transfer;
            (*raw).colorspace      = matrix;

            // Same VT private-data tuning as the CPU-input path. The
            // string `profile` opt is HEVC-only (main/main10); ProRes takes
            // its profile via the ctx field above.
            set_opt(raw, "realtime",        "0")?;
            set_opt(raw, "allow_sw",        if allow_software { "1" } else { "0" })?;
            if !is_prores {
                set_opt(raw, "profile", if bit_depth == 10 { "main10" } else { "main" })?;
            }
            set_opt(raw, "power_efficient", "0")?;
        }

        let encoder = enc_ctx.encoder().video()
            .map_err(|e| Error::Ffmpeg(format!("video encoder context: {e}")))?
            .open_as(codec)
            .map_err(|e| Error::Ffmpeg(format!("open {codec_name} (zero-copy): {e}")))?;

        {
            let mut stream = octx.stream_mut(stream_index)
                .ok_or_else(|| Error::Ffmpeg("output stream vanished".into()))?;
            stream.set_parameters(&encoder);
            stream.set_time_base(time_base);
        }

        // Placeholder scaler — never used on this path. We still need
        // *some* Context::get to satisfy the field type; 1×1 RGB→YUV
        // is the cheapest possible.
        let scaler = ffmpeg::software::scaling::Context::get(
            ffmpeg::format::Pixel::RGB24, 1, 1,
            ffmpeg::format::Pixel::YUV420P, 1, 1,
            ffmpeg::software::scaling::Flags::BICUBIC,
        ).map_err(|e| Error::Ffmpeg(format!("placeholder scaler: {e}")))?;

        Ok(Self {
            octx, encoder, scaler, stream_index, time_base,
            frame_count: 0, w, h, finished: false,
            encode_path: EncodePath::ZeroCopyVt,
            header_written: false,
            // Zero-copy VT path doesn't use the scaler — the encoder's
            // pix_fmt is AV_PIX_FMT_VIDEOTOOLBOX, the swscale field is
            // a 1×1 placeholder. Set this to YUV420P so any incidental
            // use of `enc_pix_fmt` does something sensible.
            enc_pix_fmt: ffmpeg::format::Pixel::YUV420P,
            scaler_rgb48: None,
            scaler_rgba64: None,
            mt_scalers: MtScalers::default(),
            vulkan_hw: None,
            audio: None,
        })
    }
}

/// CFRetain stub linked into encode.rs without pulling in the full
/// interop_macos module's FFI declarations. CoreFoundation is already
/// linked by other modules; the symbol resolves at link time.
#[cfg(target_os = "macos")]
unsafe fn cf_retain(p: *const std::ffi::c_void) {
    extern "C" {
        fn CFRetain(cf: *const std::ffi::c_void) -> *const std::ffi::c_void;
    }
    let _ = CFRetain(p);
}

#[cfg(target_os = "macos")]
unsafe fn cf_release(p: *const std::ffi::c_void) {
    extern "C" {
        fn CFRelease(cf: *const std::ffi::c_void);
    }
    CFRelease(p);
}

/// `av_buffer_create` callback: release the CVPixelBuffer retain we
/// took in `encode_pixel_buffer`. Called when the AVBufferRef's
/// refcount drops to zero (typically when the encoder is done with
/// the frame).
///
/// `_data` is the FFmpeg-side buffer (null because we passed null to
/// av_buffer_create); `opaque` is the CVPixelBufferRef we stashed.
#[cfg(target_os = "macos")]
unsafe extern "C" fn cv_pixel_buffer_release_callback(
    opaque: *mut std::ffi::c_void,
    _data: *mut u8,
) {
    if !opaque.is_null() {
        cf_release(opaque as *const _);
    }
}

/// Set a string-valued option on an AVCodecContext's encoder private data
/// (e.g. `realtime` / `allow_sw` / `profile` on `hevc_videotoolbox`).
///
/// We go through `av_opt_set` rather than ffmpeg-next's `Dictionary`
/// wrapper because we already hold the raw `AVCodecContext*` and want
/// errors surfaced inline at config time, not silently swallowed by
/// `open_as_with`.
///
/// # Safety
/// Caller must pass a valid `AVCodecContext*` that has not been opened
/// yet. The option name must be one the encoder actually recognizes;
/// passing an unknown name returns `AVERROR_OPTION_NOT_FOUND`.
unsafe fn set_opt(
    ctx: *mut ffmpeg::ffi::AVCodecContext,
    name: &str, value: &str,
) -> Result<()> {
    let name_c  = CString::new(name).unwrap();
    let value_c = CString::new(value).unwrap();
    // search_flags=AV_OPT_SEARCH_CHILDREN so we hit the encoder's priv_data
    // options (which live one level below the AVCodecContext options).
    let ret = ffmpeg::ffi::av_opt_set(
        (*ctx).priv_data,
        name_c.as_ptr(),
        value_c.as_ptr(),
        0,
    );
    if ret < 0 {
        return Err(Error::Ffmpeg(format!(
            "av_opt_set({name}={value}) failed: ret={ret}"
        )));
    }
    Ok(())
}

/// [`set_opt`] for an option the encoder is opened without when its build
/// does not have it: a warning, and the encoder's own default stands.
///
/// # Safety
/// As [`set_opt`].
unsafe fn try_opt(ctx: *mut ffmpeg::ffi::AVCodecContext, name: &str, value: &str) {
    if let Err(e) = set_opt(ctx, name, value) {
        tracing::warn!("encoder option passed over: {e}");
    }
}

/// Approximate an f32 fps as a rational (num/den).
/// 29.97 → 30000/1001, 59.94 → 60000/1001, integer fps → fps/1.
pub(crate) fn approx_rational(fps: f32) -> (i32, i32) {
    let candidates = [
        (24000, 1001), (24, 1),
        (25, 1),
        (30000, 1001), (30, 1),
        (50, 1),
        (60000, 1001), (60, 1),
    ];
    for (n, d) in candidates {
        let approx = n as f32 / d as f32;
        if (approx - fps).abs() < 0.01 { return (n, d); }
    }
    // Fallback: scale by 1000 (lossy on weird fps but always positive).
    ((fps * 1000.0).round() as i32, 1000)
}

#[cfg(all(test, target_os = "macos"))]
mod prores_surface_tests {
    use super::*;

    /// A ProRes frame gets an encoder for surfaces at a size the hardware
    /// engine takes and at one it does not (VideoToolbox's software encoder
    /// then).
    #[test]
    fn a_prores_frame_of_any_size_opens_on_the_surface_path() {
        let dir = std::env::temp_dir().join(format!("vr180-prores-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (w, h) in [(3840u32, 1920u32), (16384, 8192)] {
            if let Err(e) = H265Encoder::create_zero_copy_vt_prores(&dir.join(format!("{w}x{h}.mov")), w, h, 59.94, 2) {
                panic!("{w}x{h}: {e}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An eye of `w × h` whose columns take turns between two colours of
    /// about one luma: colour detail a pixel wide.
    fn striped_eye(gpu: &crate::gpu::Device, w: u32, h: u32) -> wgpu::Texture {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("striped_eye"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut data = Vec::with_capacity((w * h * 8) as usize);
        for i in 0..w * h {
            let rgb: [u16; 3] = if (i % w) % 2 == 0 { [0xC000, 0x4000, 0x4000] } else { [0x4000, 0x6B29, 0x4000] };
            for v in rgb.into_iter().chain([0xFFFF]) {
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        texture
    }

    /// The first frame of a ProRes file, decoded: its pixel format, and the
    /// mean of its Cr plane over the even and over the odd columns of the
    /// left `eye_w` columns, in 10-bit codes.
    fn cr_by_column(path: &Path, eye_w: usize) -> (ffmpeg::format::Pixel, f64, f64) {
        let mut ictx = ffmpeg::format::input(path).unwrap();
        let stream = ictx.streams().find(|s| s.parameters().medium() == ffmpeg::media::Type::Video).unwrap();
        let index = stream.index();
        let mut decoder = ffmpeg::codec::context::Context::from_parameters(stream.parameters()).unwrap().decoder().video().unwrap();
        let mut frame = ffmpeg::frame::Video::empty();
        for (s, packet) in ictx.packets() {
            if s.index() != index { continue; }
            decoder.send_packet(&packet).unwrap();
            if decoder.receive_frame(&mut frame).is_ok() { break; }
        }
        assert!(frame.width() > 0, "no frame decoded");
        let format = frame.format();
        let depth = match format {
            ffmpeg::format::Pixel::YUV422P10LE => 10,
            ffmpeg::format::Pixel::YUV444P12LE | ffmpeg::format::Pixel::YUVA444P12LE => 12,
            other => panic!("unexpected pixel format {other:?}"),
        };
        // Columns of the Cr plane that belong to the left eye, and how many pixels one of them stands for.
        let across = if format == ffmpeg::format::Pixel::YUV422P10LE { 2 } else { 1 };
        let (stride, data) = (frame.stride(2), frame.data(2));
        let (mut sums, mut counts) = ([0f64; 2], [0f64; 2]);
        for y in 0..frame.height() as usize {
            for x in 0..eye_w / across {
                let at = y * stride + 2 * x;
                let v = u16::from_le_bytes([data[at], data[at + 1]]) as f64 / (1u32 << (depth - 10)) as f64;
                sums[x % 2] += v;
                counts[x % 2] += 1.0;
            }
        }
        (format, sums[0] / counts[0], sums[1] / counts[1])
    }

    /// A 4444 file holds a colour sample for every pixel: the frame whose
    /// colour changes from one column to the next comes back with that
    /// change in it, and the file has no alpha channel. A 4:2:2 profile's
    /// file holds the two colours of a pair as one. Each profile goes in
    /// on the surface its encoder is fed ([`wide_surface_chroma`]).
    #[test]
    fn a_4444_file_holds_a_colour_sample_for_every_pixel() {
        crate::decode::init();
        let gpu = crate::gpu::Device::new().unwrap();
        let dir = std::env::temp_dir().join(format!("vr180-prores-444-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (eye_w, eye_h) = (512u32, 256u32);
        let (left, right) = (striped_eye(&gpu, eye_w, eye_h), striped_eye(&gpu, eye_w, eye_h));
        // The two colours' Cr in 10-bit video range, and their mean.
        let (even, odd) = (736.0f64, 443.4f64);
        for (profile, tag) in [(3, "apch"), (4, "ap4h")] {
            let out = dir.join(format!("{profile}.mov"));
            let chroma = wide_surface_chroma(EncoderBackend::ProResVideoToolbox, profile);
            let mut encoder = H265Encoder::create_zero_copy_vt_prores(&out, 2 * eye_w, eye_h, 30.0, profile).unwrap();
            for _ in 0..2 {
                let surface = crate::interop_macos::create_wide_encode_buffer(&gpu.device, 2 * eye_w, eye_h, chroma).unwrap();
                assert_eq!((surface.uv_tex.width(), surface.uv_tex.height()), chroma.plane_size(2 * eye_w, eye_h), "profile {profile}");
                gpu.compose_sbs_to_surface(&left, &right, &surface, eye_w, eye_h, chroma).unwrap();
                encoder.encode_pixel_buffer_p010(&surface).unwrap();
            }
            encoder.finish().unwrap();
            let got_tag = {
                let ictx = ffmpeg::format::input(&out).unwrap();
                let stream = ictx.streams().find(|s| s.parameters().medium() == ffmpeg::media::Type::Video).unwrap();
                String::from_utf8_lossy(&unsafe { (*stream.parameters().as_ptr()).codec_tag }.to_le_bytes()).into_owned()
            };
            assert_eq!(got_tag, tag, "profile {profile}");
            let (format, cr_even, cr_odd) = cr_by_column(&out, eye_w as usize);
            if profile >= PRORES_FIRST_444 {
                assert_eq!(chroma, crate::gpu::SurfaceChroma::P410);
                assert_eq!(format, ffmpeg::format::Pixel::YUV444P12LE, "a 4444 file of the hardware encoder has no alpha channel");
                assert!((cr_even - even).abs() < 3.0 && (cr_odd - odd).abs() < 3.0, "4444: Cr {cr_even:.1} and {cr_odd:.1}, the frame has {even} and {odd}");
            } else {
                assert_eq!(chroma, crate::gpu::SurfaceChroma::P210);
                assert_eq!(format, ffmpeg::format::Pixel::YUV422P10LE);
                let mean = 0.5 * (even + odd);
                assert!((cr_even - mean).abs() < 3.0 && (cr_odd - mean).abs() < 3.0, "4:2:2: Cr {cr_even:.1} and {cr_odd:.1}, a pair's mean is {mean}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod surface_chroma_tests {
    use super::*;
    use crate::gpu::SurfaceChroma;

    /// The surface a Mac's encoder is fed follows the codec and, for
    /// ProRes, the profile: 4:2:2 for the four 4:2:2 profiles, a chroma
    /// sample for every pixel from 4444 on.
    #[test]
    fn the_surface_follows_the_profile() {
        for profile in 0..=3 {
            assert_eq!(wide_surface_chroma(EncoderBackend::ProResVideoToolbox, profile), SurfaceChroma::P210, "profile {profile}");
        }
        for profile in [4, 5] {
            assert_eq!(wide_surface_chroma(EncoderBackend::ProResVideoToolbox, profile), SurfaceChroma::P410, "profile {profile}");
        }
        // HEVC takes no profile of ProRes into account, whatever the field holds.
        for profile in [-1, 0, 4] {
            assert_eq!(wide_surface_chroma(EncoderBackend::VideoToolbox, profile), SurfaceChroma::P010);
        }
        assert_eq!(SurfaceChroma::P010.plane_size(8192, 4096), (4096, 2048));
        assert_eq!(SurfaceChroma::P210.plane_size(8192, 4096), (4096, 4096));
        assert_eq!(SurfaceChroma::P410.plane_size(8192, 4096), (8192, 4096));
    }
}

#[cfg(test)]
mod prores_colour_tests {
    use super::*;
    use std::path::PathBuf;

    /// The colours a ProRes `.mov` states: the `colr` box of its sample
    /// entry (primaries, transfer, matrix) and the same three in the header
    /// of every ProRes frame.
    fn stated(path: &Path) -> (Option<(u16, u16, u16)>, Vec<(u8, u8, u8)>) {
        let data = std::fs::read(path).unwrap();
        let be16 = |o: usize| u16::from_be_bytes([data[o], data[o + 1]]);
        let colr = data.windows(8).position(|w| w == b"colrnclc")
            .map(|at| (be16(at + 8), be16(at + 10), be16(at + 12)));
        let mut ictx = ffmpeg::format::input(path).unwrap();
        let index = ictx.streams()
            .find(|s| s.parameters().medium() == ffmpeg::media::Type::Video)
            .map(|s| s.index())
            .expect("a video stream");
        let mut frames = Vec::new();
        for (stream, packet) in ictx.packets() {
            if stream.index() != index { continue; }
            // size(4) 'icpf' | header size(2) version(2) creator(4) width(2)
            // height(2) flags(1) reserved(1) | primaries transfer matrix
            let d = packet.data().unwrap();
            assert_eq!(&d[4..8], b"icpf");
            frames.push((d[22], d[23], d[24]));
        }
        (colr, frames)
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vr180_prores_colour_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A ProRes file from the readback encoders says it is Rec.709, in its
    /// `colr` box and in every frame, whichever way its frames come in:
    /// 8-bit RGB, 16-bit RGB with and without alpha, planes of 4:2:2. The
    /// encoder is whichever of the two this machine opens (the GPU one where
    /// there is a Vulkan device, the CPU one otherwise).
    #[test]
    fn a_prores_file_states_its_colours() {
        crate::decode::init();
        let dir = scratch("stated");
        const W: usize = 64;
        const H: usize = 64;
        let feeds: [(&str, &dyn Fn(&mut H265Encoder)); 4] = [
            ("rgb8", &|e| e.encode_frame(&vec![96u8; W * H * 3]).unwrap()),
            ("rgb48", &|e| e.encode_frame_rgb48(&vec![96u8; W * H * 6]).unwrap()),
            ("rgba64", &|e| e.encode_frame_rgba64(&vec![96u8; W * H * 8]).unwrap()),
            ("planes", &|e| {
                // 10 bits in the high bits of 16: grey.
                let y: Vec<u8> = (0..W * H).flat_map(|_| (512u16 << 6).to_le_bytes()).collect();
                let uv: Vec<u8> = (0..W * H).flat_map(|_| (512u16 << 6).to_le_bytes()).collect();
                e.encode_frame_yuv422p10_msb(&y, &uv).unwrap()
            }),
        ];
        for (name, feed) in feeds {
            let out = dir.join(format!("{name}.mov"));
            let mut encoder = H265Encoder::create_with_bit_depth(
                &out, W as u32, H as u32, 30.0, 0, EncoderBackend::ProResKs, 10, 3).unwrap();
            for _ in 0..3 { feed(&mut encoder); }
            encoder.finish().unwrap();
            let (colr, frames) = stated(&out);
            assert_eq!(colr, Some((1, 1, 1)), "{name}: the colr box");
            assert_eq!(frames, vec![(1, 1, 1); 3], "{name}: the frames' headers");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The profile a ProRes `.mov` is of (the sample entry's four letters)
    /// and the chroma its frames say they hold (2 = 4:2:2, 3 = 4:4:4), with
    /// the bytes of its video packets.
    fn profile_of(path: &Path) -> (String, Vec<u8>, usize) {
        let mut ictx = ffmpeg::format::input(path).unwrap();
        let (index, tag) = ictx.streams()
            .find(|s| s.parameters().medium() == ffmpeg::media::Type::Video)
            .map(|s| (s.index(), unsafe { (*s.parameters().as_ptr()).codec_tag }))
            .expect("a video stream");
        let (mut chroma, mut bytes) = (Vec::new(), 0);
        for (stream, packet) in ictx.packets() {
            if stream.index() != index { continue; }
            let d = packet.data().unwrap();
            assert_eq!(&d[4..8], b"icpf");
            chroma.push(d[20] >> 6);
            bytes += d.len();
        }
        (String::from_utf8_lossy(&tag.to_le_bytes()).into_owned(), chroma, bytes)
    }

    /// Each of the six profiles comes out as that profile: its own four
    /// letters, 4:2:2 frames for the first four and 4:4:4 frames for the two
    /// 4444 ones, and more bytes from one to the next on a picture with
    /// detail. Whichever way the frames come in.
    #[test]
    fn a_prores_file_is_of_the_profile_asked_for() {
        crate::decode::init();
        let dir = scratch("profile");
        const W: usize = 256;
        const H: usize = 128;
        // Noise that a profile has to spend bits on.
        let mut seed = 0x2545f491u32;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; (seed >> 24) as u8 }).collect()
        };
        let (rgb8, rgb48, rgba64) = (noise(W * H * 3), noise(W * H * 6), noise(W * H * 8));
        let want = [("apco", 2u8), ("apcs", 2), ("apcn", 2), ("apch", 2), ("ap4h", 3), ("ap4x", 3)];
        let mut sizes = Vec::new();
        for (profile, (tag, chroma)) in want.iter().enumerate() {
            for feed in ["rgb8", "rgb48", "rgba64"] {
                let out = dir.join(format!("{profile}_{feed}.mov"));
                let mut encoder = H265Encoder::create_with_bit_depth(
                    &out, W as u32, H as u32, 30.0, 0, EncoderBackend::ProResKs, 10, profile as i32).unwrap();
                assert_eq!(encoder.wants_yuv422p10(), *chroma == 2, "profile {profile}");
                for _ in 0..3 {
                    match feed {
                        "rgb8" => encoder.encode_frame(&rgb8).unwrap(),
                        "rgb48" => encoder.encode_frame_rgb48(&rgb48).unwrap(),
                        _ => encoder.encode_frame_rgba64(&rgba64).unwrap(),
                    }
                }
                encoder.finish().unwrap();
                let (got, frames, bytes) = profile_of(&out);
                assert_eq!(got, *tag, "profile {profile}, {feed}");
                assert_eq!(frames, vec![*chroma; 3], "profile {profile}, {feed}: the frames' chroma");
                let (colr, headers) = stated(&out);
                assert_eq!(colr, Some((1, 1, 1)), "profile {profile}, {feed}: the colr box");
                assert_eq!(headers, vec![(1, 1, 1); 3], "profile {profile}, {feed}");
                if feed == "rgb48" { sizes.push(bytes); }
            }
        }
        assert!(sizes.windows(2).all(|w| w[0] < w[1]), "bytes by profile: {sizes:?}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod rgb_to_yuv_tests {
    use super::*;
    use ffmpeg::format::Pixel;

    const SIDE: usize = 64;
    /// Pixels a side of one flat block: wide enough that a chroma filter of
    /// a few taps sees one colour at the block's middle.
    const BLOCK: usize = 16;

    /// A `SIDE`² picture of flat blocks, as 16-bit RGB (greys first).
    fn blocks() -> Vec<[u16; 3]> {
        let mut x = 0x5eed_1234u32;
        let mut next = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; (x >> 8) as u16 };
        let n = (SIDE / BLOCK) * (SIDE / BLOCK);
        (0..n).map(|i| if i < 6 { [[0, 13107, 26214, 39321, 52428, 65535][i]; 3] } else { [next(), next(), next()] }).collect()
    }

    /// Rec.709 at video range, exactly, in codes of `bits`.
    fn exact(c: [f64; 3], bits: u32) -> [f64; 3] {
        let k = (1u32 << (bits - 8)) as f64;
        let [r, g, b] = c;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        [16.0 * k + 219.0 * k * y, 128.0 * k + 224.0 * k * (b - y) / 1.8556, 128.0 * k + 224.0 * k * (r - y) / 1.5748]
    }

    /// The picture in `src`'s packing, loaded the way the feed loads it,
    /// and each block's colour as that packing holds it (the 8-bit packing
    /// rounds it).
    fn source(src: Pixel, blocks: &[[u16; 3]]) -> (ffmpeg::frame::Video, Vec<[f64; 3]>) {
        let mut frame = ffmpeg::frame::Video::new(src, SIDE as u32, SIDE as u32);
        let held: Vec<[f64; 3]> = blocks.iter().map(|c| match src {
            Pixel::RGB24 => c.map(|v| (v >> 8) as f64 / 255.0),
            _ => c.map(|v| v as f64 / 65535.0),
        }).collect();
        let at = |x: usize, y: usize| blocks[(y / BLOCK) * (SIDE / BLOCK) + x / BLOCK];
        match src {
            Pixel::RGB24 => {
                let stride = frame.stride(0);
                let data = frame.data_mut(0);
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        let c = at(x, y);
                        for ch in 0..3 { data[y * stride + x * 3 + ch] = (c[ch] >> 8) as u8; }
                    }
                }
            }
            Pixel::RGB48LE | Pixel::RGBA64LE => {
                let bpp = if src == Pixel::RGB48LE { 6 } else { 8 };
                let mut packed = Vec::with_capacity(SIDE * SIDE * bpp);
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        for v in at(x, y) { packed.extend_from_slice(&v.to_le_bytes()); }
                        if bpp == 8 { packed.extend_from_slice(&u16::MAX.to_le_bytes()); }
                    }
                }
                load_rgb16(&mut frame, &packed, SIDE * bpp);
            }
            other => panic!("no packing for {other:?}"),
        }
        (frame, held)
    }

    /// A converted frame against the exact matrix at the middle of every
    /// block, in the output's own codes: (worst luma, worst chroma, mean
    /// luma error).
    fn errors(dst: Pixel, out: &ffmpeg::frame::Video, held: &[[f64; 3]]) -> (f64, f64, f64) {
        let (bits, wide) = match dst { Pixel::YUV420P | Pixel::NV12 => (8, false), _ => (10, true) };
        let rd = |plane: usize, off: usize| -> f64 {
            let d = out.data(plane);
            if wide { u16::from_le_bytes([d[off], d[off + 1]]) as f64 } else { d[off] as f64 }
        };
        let bps = if wide { 2 } else { 1 };
        let p010 = dst == Pixel::P010LE;
        let chroma_rows_halved = dst != Pixel::YUV422P10LE;
        let (mut worst_y, mut worst_c, mut sum_y) = (0.0f64, 0.0f64, 0.0f64);
        let per_row = SIDE / BLOCK;
        for (i, colour) in held.iter().enumerate() {
            let want = exact(*colour, bits);
            // The block's middle pixel, and the chroma sample over it.
            let (x, y) = ((i % per_row) * BLOCK + BLOCK / 2, (i / per_row) * BLOCK + BLOCK / 2);
            let mut v = rd(0, y * out.stride(0) + x * bps);
            if p010 { v /= 64.0; }
            worst_y = worst_y.max((v - want[0]).abs());
            sum_y += v - want[0];
            let (cx, cy) = (x / 2, if chroma_rows_halved { y / 2 } else { y });
            let (cb, cr) = if p010 {
                let o = cy * out.stride(1) + cx * 4;
                (rd(1, o) / 64.0, rd(1, o + 2) / 64.0)
            } else if dst == Pixel::NV12 {
                let o = cy * out.stride(1) + cx * 2;
                (rd(1, o), rd(1, o + 1))
            } else {
                (rd(1, cy * out.stride(1) + cx * bps), rd(2, cy * out.stride(2) + cx * bps))
            };
            worst_c = worst_c.max((cb - want[1]).abs()).max((cr - want[2]).abs());
        }
        (worst_y, worst_c, sum_y / held.len() as f64)
    }

    /// Every (packed RGB, encoder layout) pair a feed can meet: 8-bit and
    /// 10-bit H.265 in software (planar) and through NVENC (semi-planar),
    /// and software ProRes (4:2:2).
    const PAIRS: [(Pixel, Pixel); 9] = [
        (Pixel::RGB24, Pixel::YUV420P),
        (Pixel::RGB24, Pixel::NV12),
        (Pixel::RGBA64LE, Pixel::NV12),
        (Pixel::RGB48LE, Pixel::YUV422P10LE),
        (Pixel::RGB48LE, Pixel::YUV420P10LE),
        (Pixel::RGB48LE, Pixel::P010LE),
        (Pixel::RGBA64LE, Pixel::YUV420P10LE),
        (Pixel::RGBA64LE, Pixel::YUV422P10LE),
        (Pixel::RGB24, Pixel::P010LE),
    ];

    /// Every RGB → Y'CbCr conversion the software feed does is Rec.709, as
    /// the streams are tagged: the threaded context and the single-threaded
    /// one, into each layout an encoder asks for.
    #[test]
    fn the_software_feed_converts_with_rec709() {
        crate::decode::init();
        let blocks = blocks();
        for (src, dst) in PAIRS {
            let (frame, held) = source(src, &blocks);
            let mut single = rgb_to_yuv_scaler(src, dst, SIDE as u32, SIDE as u32).expect("scaler");
            let mut out = ffmpeg::frame::Video::new(dst, SIDE as u32, SIDE as u32);
            single.run(&frame, &mut out).expect("run");
            let (y, c, mean) = errors(dst, &out, &held);
            eprintln!("{src:?} → {dst:?}, single: worst luma {y:.2}, worst chroma {c:.2}, mean luma {mean:+.3}");
            assert!(y <= SOFTWARE_FEED_TOLERANCE && c <= SOFTWARE_FEED_TOLERANCE, "{src:?} → {dst:?}: {y:.2} / {c:.2} codes from Rec.709");
            if let Some(mut threaded) = ThreadedScaler::new(src, dst, SIDE as u32, SIDE as u32) {
                let mut out = ffmpeg::frame::Video::new(dst, SIDE as u32, SIDE as u32);
                assert!(threaded.run(&frame, &mut out), "threaded run");
                let (y, c, mean) = errors(dst, &out, &held);
                eprintln!("{src:?} → {dst:?}, threaded: worst luma {y:.2}, worst chroma {c:.2}, mean luma {mean:+.3}");
                assert!(y <= SOFTWARE_FEED_TOLERANCE && c <= SOFTWARE_FEED_TOLERANCE, "{src:?} → {dst:?} (threaded): {y:.2} / {c:.2} codes from Rec.709");
            }
        }
    }

    /// Codes of the output a conversion may sit from the exact matrix: the
    /// rounding to a whole code, and little else. (Left to its defaults
    /// swscale converts with the BT.601 matrix, 20 codes off in an 8-bit
    /// luma and 81 in a 10-bit one on these colours; and it reads 16-bit
    /// RGB on a scale where white is 65280, 3 codes of a 10-bit luma over
    /// at white.) The widest case is a 16-bit picture into an 8-bit layout,
    /// which swscale does not round quite evenly (0.66, a mean of -0.28).
    const SOFTWARE_FEED_TOLERANCE: f64 = 0.7;

}

#[cfg(test)]
mod inline_audio_tests {
    use super::*;
    use std::path::PathBuf;

    /// What the pump did with a packet before the picture had a say: in the
    /// file when it starts inside the window.
    fn by_the_window_alone(out_s: f64, window_s: f64) -> AudioDue {
        if out_s >= window_s { AudioDue::Over } else { AudioDue::Write }
    }

    /// A number's neighbours in f64, `steps` of them to each side.
    fn around(x: f64, steps: i64) -> Vec<f64> {
        (-steps..=steps).map(|i| f64::from_bits((x.to_bits() as i64 + i) as u64)).collect()
    }

    #[test]
    fn an_export_that_ran_to_its_end_is_closed_by_its_window() {
        // The window as the export loops state it (frames over the clip's
        // f32 rate) and the picture as the encoder counts it (frames times
        // its rational frame time) are one length worked out twice: they
        // differ in their last bits, and by a millionth of a second over
        // minutes at 29.97. Whichever is the smaller, a packet at, just
        // under or just over either end fares as the window alone says.
        for fps in [23.976f32, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0] {
            let (num, den) = approx_rational(fps);
            let frame_s = den as f64 / num as f64;
            for total in [1u64, 2, 45, 48, 80, 96, 1879, 7566, 216_000] {
                let window_s = total as f64 / fps as f64;
                // The planned picture, and one that came out a few frames
                // longer (an out point between two frames).
                for frames in [total, total + 1, total + 7] {
                    let picture_end_s = frames as f64 * frame_s;
                    let pace = AudioPace::Closing { picture_end_s, frame_s };
                    assert_eq!(AudioPace::sound_end_s(window_s, picture_end_s, frame_s), window_s);
                    let mut starts = around(window_s, 64);
                    starts.extend(around(total as f64 * frame_s, 64));
                    starts.extend([0.0, window_s * 0.5, window_s - 0.021, window_s + 0.021, window_s + 60.0]);
                    for out_s in starts {
                        assert_eq!(pace.due(out_s, window_s), by_the_window_alone(out_s, window_s),
                            "{fps} fps, {total} planned, {frames} written, packet at {out_s}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_stopped_export_is_closed_by_its_picture() {
        // 45 frames of a 252.2 s clip at 30 fps: 1.5 s of picture.
        let frame_s = 1.0 / 30.0;
        let pace = AudioPace::Closing { picture_end_s: 45.0 * frame_s, frame_s };
        let window_s = 7566.0 / 30.0;
        assert_eq!(pace.due(0.0, window_s), AudioDue::Write);
        assert_eq!(pace.due(1.4933, window_s), AudioDue::Write);   // starts inside the last frame
        assert_eq!(pace.due(1.5, window_s), AudioDue::Over);
        assert_eq!(pace.due(1.5147, window_s), AudioDue::Over);
        assert_eq!(pace.due(200.0, window_s), AudioDue::Over);
        // Stopped before its first frame: no picture, no sound.
        let none = AudioPace::Closing { picture_end_s: 0.0, frame_s };
        assert_eq!(none.due(0.0, window_s), AudioDue::Over);
        // One frame short of the plan is short of it: the picture's end.
        let one_short = AudioPace::Closing { picture_end_s: 7565.0 * frame_s, frame_s };
        assert_eq!(one_short.due(7565.0 * frame_s + 0.001, window_s), AudioDue::Over);
        assert_eq!(one_short.due(7565.0 * frame_s - 0.001, window_s), AudioDue::Write);
    }

    #[test]
    fn while_frames_come_the_sound_stays_inside_them() {
        let frame_s = 1.0 / 30.0;
        let window_s = 10.0;
        // An encoder that hands a frame back at once: the packet of frame
        // 44 (1.4667 s) with 45 frames in. The lead alone would let the
        // audio run to 1.9667 s.
        let pace = AudioPace::Running { video_s: 44.0 * frame_s, picture_end_s: 45.0 * frame_s };
        assert_eq!(pace.due(1.4933, window_s), AudioDue::Write);
        assert_eq!(pace.due(1.5, window_s), AudioDue::Wait);
        assert_eq!(pace.due(1.9, window_s), AudioDue::Wait);
        // An encoder that holds frames back (40 in, the packet of frame 3
        // out): the lead decides, as it did.
        let held = AudioPace::Running { video_s: 3.0 * frame_s, picture_end_s: 40.0 * frame_s };
        assert_eq!(held.due(3.0 * frame_s + AUDIO_LEAD_S, window_s), AudioDue::Write);
        assert_eq!(held.due(3.0 * frame_s + AUDIO_LEAD_S + 0.001, window_s), AudioDue::Wait);
        // The window's end is the end, whatever the picture.
        assert_eq!(pace.due(window_s, window_s), AudioDue::Over);
        assert_eq!(held.due(window_s + 1.0, window_s), AudioDue::Over);
    }

    // ── Files written through the encoder ───────────────────────────────

    const FPS: f32 = 25.0;
    const RATE: u32 = 48_000;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vr180_inline_audio_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A 16-bit stereo WAV of a tone.
    fn write_tone(path: &Path, seconds: f64) {
        let n = (seconds * RATE as f64).round() as u32;
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + n * 4).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&RATE.to_le_bytes());
        wav.extend_from_slice(&(RATE * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(n * 4).to_le_bytes());
        for i in 0..n {
            let v = ((std::f32::consts::TAU * 440.0 * i as f32 / RATE as f32).sin() * 16384.0) as i16;
            wav.extend_from_slice(&v.to_le_bytes());
            wav.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, wav).unwrap();
    }

    /// Where each packet of a file's first audio stream starts and ends, in
    /// seconds, and the packets' bytes one after the other.
    fn sound_of(path: &Path) -> (Vec<(f64, f64)>, Vec<u8>) {
        let mut ictx = ffmpeg::format::input(path).unwrap();
        let (index, tb) = ictx.streams()
            .find(|s| s.parameters().medium() == ffmpeg::media::Type::Audio)
            .map(|s| (s.index(), s.time_base()))
            .expect("an audio stream");
        let per_s = tb.numerator() as f64 / tb.denominator() as f64;
        let (mut spans, mut bytes) = (Vec::new(), Vec::new());
        for (stream, packet) in ictx.packets() {
            if stream.index() != index { continue; }
            let start = packet.pts().or(packet.dts()).unwrap() as f64 * per_s;
            spans.push((start, start + packet.duration() as f64 * per_s));
            bytes.extend_from_slice(packet.data().unwrap_or(&[]));
        }
        (spans, bytes)
    }

    /// How many video packets a file holds.
    fn frames_of(path: &Path) -> usize {
        let mut ictx = ffmpeg::format::input(path).unwrap();
        let index = ictx.streams()
            .find(|s| s.parameters().medium() == ffmpeg::media::Type::Video)
            .map(|s| s.index())
            .expect("a video stream");
        ictx.packets().filter(|(stream, _)| stream.index() == index).count()
    }

    /// `frames` grey frames with the first `window_s` seconds of `sound`
    /// muxed inline: an export planned to be `window_s` long that wrote
    /// `frames` frames.
    fn export(dir: &Path, name: &str, sound: &Path, window_s: f64, frames: usize) -> PathBuf {
        let out = dir.join(format!("{name}.mov"));
        let mut encoder = H265Encoder::create_with_bit_depth(&out, 64, 64, FPS, 0, EncoderBackend::ProResKs, 10, 0).unwrap();
        assert!(encoder.attach_audio_passthrough(sound, 0.0, window_s).unwrap());
        let rgb = vec![96u8; 64 * 64 * 3];
        for _ in 0..frames {
            encoder.encode_frame(&rgb).unwrap();
        }
        encoder.finish().unwrap();
        out
    }

    /// How many samples of the source's sound an output holds when its
    /// sound ends at `end_s`: the source's packets that start before it.
    fn samples_before(source: &[(f64, f64)], end_s: f64) -> usize {
        let whole = source.iter().filter(|(start, _)| *start < end_s).map(|(start, end)| end - start).sum::<f64>();
        (whole * RATE as f64).round() as usize
    }

    #[test]
    fn a_stopped_file_has_the_sound_of_its_picture() {
        crate::decode::init();
        let dir = scratch("stopped");
        let wav = dir.join("tone.wav");
        write_tone(&wav, 6.0);
        let (source, source_bytes) = sound_of(&wav);
        // The source comes in packets well under the half second the audio
        // leads the video by (else the lead could not show).
        assert!(source.len() > 20 && source.iter().all(|(a, b)| b - a < 0.1), "{} packets", source.len());

        // Planned: 4 s (100 frames). Stopped after 10 frames: 0.4 s.
        let stopped = export(&dir, "stopped", &wav, 4.0, 10);
        assert_eq!(frames_of(&stopped), 10);
        let (_, bytes) = sound_of(&stopped);
        // Its sound is the source's up to the picture's end: the packets
        // that start before it, no more (the lead would add half a second,
        // the window 3.6 s).
        let want = samples_before(&source, 0.4);
        assert!(want >= (0.4 * RATE as f64) as usize && want < (0.5 * RATE as f64) as usize, "{want}");
        assert_eq!(bytes.len(), want * 4);
        assert!(bytes[..] == source_bytes[..bytes.len()]);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_file_that_ran_to_its_end_has_the_sound_of_its_window() {
        crate::decode::init();
        let dir = scratch("whole");
        let wav = dir.join("tone.wav");
        write_tone(&wav, 6.0);
        let (source, source_bytes) = sound_of(&wav);
        // Planned and written: 4 s, 100 frames; then a picture one frame
        // longer than the plan, which the window still closes.
        for (name, frames) in [("planned", 100), ("longer", 101)] {
            let out = export(&dir, name, &wav, 4.0, frames);
            let (_, bytes) = sound_of(&out);
            let want = samples_before(&source, 4.0);
            assert_eq!(bytes.len(), want * 4, "{name}");
            assert!(bytes[..] == source_bytes[..bytes.len()], "{name}");
        }
        // A source that ends before the window does: all of it.
        let short = dir.join("short.wav");
        write_tone(&short, 1.0);
        let (_, short_bytes) = sound_of(&short);
        let out = export(&dir, "short", &short, 4.0, 100);
        assert!(sound_of(&out).1 == short_bytes);

        std::fs::remove_dir_all(&dir).ok();
    }
}
