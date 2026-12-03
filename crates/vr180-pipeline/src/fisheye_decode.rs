//! Fisheye-source decoders — SBS `.mp4`, dual-stream OSV, BRAW.
//!
//! Counterpart to `decode.rs`'s GoPro EAC-pair iterators. Each
//! concrete iterator emits [`FisheyePair`]s — one frame of left-eye
//! and right-eye fisheye image, packed RGBA8. The downstream
//! pipeline doesn't care which kind of camera produced the pair.
//!
//! ## Layouts
//!
//! - [`SbsFisheyeIter`] — one HEVC video stream, each frame split
//!   horizontally into L/R halves. Matches the Python "sbs" path at
//!   `vr180_gui.py:3563-3631`.
//! - [`DualStreamFisheyeIter`] — two video streams in one container
//!   (DJI OSV, custom dual-camera rigs). Each frame is one full eye.
//!   Matches the Python "dual_stream" path at
//!   `vr180_gui.py:3551-3560`.
//! - [`BrawFisheyeIter`] — Blackmagic RAW via the `braw_helper`
//!   subprocess. The helper auto-composites multi-track stereo (URSA
//!   Cine Immersive, Pyxis 12K) into SBS BGRA, so this is essentially
//!   "SBS but the bytes come from a pipe instead of ffmpeg". Matches
//!   the Python "braw" path at `vr180_gui.py:3541-3550`.
//!
//! ## Working colour
//!
//! Output is always RGBA8 (4 bytes/pixel). For BRAW we tell
//! `braw_helper` to emit BGRA8 (the BMD SDK's default), and swizzle
//! B↔R on the Rust side. For ffmpeg paths we use the existing
//! BILINEAR scaler set to RGBA.

use crate::decode::{init as ffmpeg_init, HwDecode, DecodePath};
use crate::source_kind::EyeLayout;
use crate::{Error, Result};
use std::path::{Path, PathBuf};

/// Tell a demuxer's genuine end of stream apart from a READ ERROR. ffmpeg's
/// `av_read_frame` answers `AVERROR_EOF` for both: a failed read on the
/// `file` protocol (a network share that stalls or drops mid-read) sets the
/// avio context's `eof_reached` AND its `error`, and the mov demuxer then
/// reports EOF. `packets().next()` folds that into `None`, which every
/// iterator read as a clean end of stream — a preview decoder exited
/// "cleanly" after ZERO frames and the GUI sat on "Click ▶ Play" (a QooCam
/// clip on an SMB share, 2026-10-17: the thread ended 240 ms after
/// construction, no frame, no error). `Ok(())` for a true EOF; `Err` naming
/// the errno when the avio context carries one, so the caller fails loudly
/// and the GUI can respawn instead of believing the clip ended.
fn demux_eof_or_error(ictx: &ffmpeg_next::format::context::Input, what: &str) -> Result<()> {
    // SAFETY: read-only access to the AVFormatContext's `pb` pointer and the
    // AVIOContext's POD `error` field; both are owned by `ictx`, which the
    // shared borrow keeps alive.
    let err = unsafe {
        let pb = (*ictx.as_ptr()).pb;
        if pb.is_null() { 0 } else { (*pb).error }
    };
    if err == 0 { return Ok(()); }
    Err(Error::Ffmpeg(format!(
        "{what}: demuxer read error {} (not the end of the stream)",
        ffmpeg_next::Error::from(err)
    )))
}

/// Per-stream packet staging for dual-stream files.
///
/// DJI OSV interleaves its two video streams frame by frame; Insta360 INSV
/// writes them in ~1 s chunks (all of stream 0's GOP, then all of stream
/// 1's). The old pairing loops pulled packets straight from the demuxer and
/// pushed each into its decoder — on a chunked file the decoder that is a
/// GOP ahead fills its output queue, `send_packet` fails with EAGAIN and the
/// packet was silently dropped: a GOP of missing frames after every seek,
/// reference errors, and eyes paired from different instants. Staging
/// packets per stream lets each decoder be fed only when a frame is asked
/// of it; the pair is then PTS-matched so a hiccup on one stream can never
/// desynchronise the eyes. Frame-interleaved files behave exactly as before.
#[derive(Default)]
struct DualPacketPump {
    queues: [std::collections::VecDeque<ffmpeg_next::codec::packet::Packet>; 2],
    /// Demuxer hit EOF (no more packets to stage).
    eof: bool,
    /// Per slot: EOF has been sent to the decoder (draining).
    drained: [bool; 2],
    /// Learned stream-0 frame step in pts ticks (for the pairing tolerance).
    step: Option<i64>,
    last_pts0: Option<i64>,
    split_eof: [bool; 2],
    kept: Option<(usize, ffmpeg_next::frame::Video)>,
}

impl DualPacketPump {
    /// Forget staged packets + drain state (after a seek / reopen).
    fn reset(&mut self) {
        self.queues[0].clear();
        self.queues[1].clear();
        self.eof = false;
        self.drained = [false; 2];
        self.last_pts0 = None;
        self.split_eof = [false; 2];
        self.kept = None;
    }

    /// Next packet for decoder slot `pos`, reading (and staging the other
    /// stream's packets) from the demuxer as needed. `None` at EOF.
    fn next_packet(
        &mut self,
        ictx: &mut ffmpeg_next::format::context::Input,
        video_indices: &[usize; 2],
        pos: usize,
    ) -> Option<ffmpeg_next::codec::packet::Packet> {
        loop {
            if let Some(p) = self.queues[pos].pop_front() {
                return Some(p);
            }
            if self.eof {
                return None;
            }
            match ictx.packets().next() {
                Some((stream, packet)) => {
                    let idx = stream.index();
                    if let Some(slot) = video_indices.iter().position(|&i| i == idx) {
                        self.queues[slot].push_back(packet);
                    }
                }
                None => {
                    self.eof = true;
                    // The pump's callers read `None` as the end of the stream;
                    // at least say so when it was a read error instead.
                    if let Err(e) = demux_eof_or_error(ictx, "dual-stream demux") {
                        tracing::warn!("{e} — treated as end of stream");
                    }
                }
            }
        }
    }

    fn frame_with(
        &mut self,
        decoder: &mut ffmpeg_next::codec::decoder::Video,
        pos: usize,
        out: &mut ffmpeg_next::frame::Video,
        mut packet: impl FnMut(&mut Self) -> Option<ffmpeg_next::codec::packet::Packet>,
    ) -> Option<i64> {
        loop {
            if decoder.receive_frame(out).is_ok() {
                return Some(out.pts().unwrap_or(0));
            }
            match packet(self) {
                Some(pkt) => {
                    // The output queue was just drained, so this can't be
                    // EAGAIN; a decode error on a damaged packet is skipped and
                    // the decoder resyncs at the next keyframe.
                    if let Err(e) = decoder.send_packet(&pkt) {
                        tracing::debug!("dual-stream slot {pos}: send_packet: {e}");
                    }
                }
                None => {
                    if !self.drained[pos] {
                        self.drained[pos] = true;
                        let _ = decoder.send_eof();
                        continue;
                    }
                    return None;
                }
            }
        }
    }

    fn pts_pair_with(
        &mut self,
        decoders: &mut [ffmpeg_next::codec::decoder::Video],
        mut frame: impl FnMut(
            &mut Self, &mut ffmpeg_next::codec::decoder::Video, usize, &mut ffmpeg_next::frame::Video,
        ) -> Option<i64>,
    ) -> Option<([ffmpeg_next::frame::Video; 2], i64)> {
        let (d0, d1) = decoders.split_at_mut(1);
        let mut f0 = ffmpeg_next::frame::Video::empty();
        let mut f1 = ffmpeg_next::frame::Video::empty();
        let mut pts0 = frame(self, &mut d0[0], 0, &mut f0)?;
        let mut pts1 = frame(self, &mut d1[0], 1, &mut f1)?;
        let tol = self.step.map(|st| st / 2).unwrap_or(i64::MAX / 4);
        let mut guard = 0;
        while (pts0 - pts1).abs() > tol && guard < 256 {
            guard += 1;
            if pts0 < pts1 {
                pts0 = frame(self, &mut d0[0], 0, &mut f0)?;
            } else {
                pts1 = frame(self, &mut d1[0], 1, &mut f1)?;
            }
        }
        if guard > 0 {
            tracing::debug!("dual-stream: re-paired eyes after {guard} dropped frame(s)");
        }
        if let (Some(last), None) = (self.last_pts0, self.step) {
            if pts0 > last {
                self.step = Some(pts0 - last);
            }
        }
        self.last_pts0 = Some(pts0);
        Some(([f0, f1], pts0))
    }

    fn packet_for(&mut self, demux: &mut DualDemux, pos: usize) -> Option<ffmpeg_next::codec::packet::Packet> {
        if demux.inputs.len() == 1 {
            let indices = [demux.slots[0].1, demux.slots[1].1];
            return self.next_packet(&mut demux.inputs[0], &indices, pos);
        }
        let (input, index) = demux.slots[pos];
        loop {
            if self.split_eof[pos] {
                return None;
            }
            match demux.inputs[input].packets().next() {
                Some((stream, packet)) => {
                    if stream.index() == index {
                        return Some(packet);
                    }
                }
                None => {
                    self.split_eof[pos] = true;
                    if let Err(e) = demux_eof_or_error(&demux.inputs[input], "dual-stream demux") {
                        tracing::warn!("{e} — treated as end of stream");
                    }
                }
            }
        }
    }

    fn frame_for(
        &mut self,
        demux: &mut DualDemux,
        decoder: &mut ffmpeg_next::codec::decoder::Video,
        pos: usize,
        out: &mut ffmpeg_next::frame::Video,
    ) -> Option<i64> {
        self.frame_with(decoder, pos, out, |pump| pump.packet_for(demux, pos))
    }

    fn pair_for(
        &mut self,
        demux: &mut DualDemux,
        decoders: &mut [ffmpeg_next::codec::decoder::Video],
    ) -> Option<([ffmpeg_next::frame::Video; 2], f64)> {
        if demux.take.is_some() {
            return self.take_pair(demux, decoders);
        }
        let time_base_s = demux.time_base_s(0);
        if demux.solo {
            let mut f0 = ffmpeg_next::frame::Video::empty();
            let pts0 = self.frame_for(demux, &mut decoders[0], 0, &mut f0)?;
            let f1 = ref_frame(&f0);
            return Some(([f0, f1], pts0 as f64 * time_base_s));
        }
        let (frames, pts0) = self.pts_pair_with(decoders, |pump, decoder, pos, out| pump.frame_for(demux, decoder, pos, out))?;
        Some((frames, pts0 as f64 * time_base_s))
    }

    fn take_pair(
        &mut self,
        demux: &mut DualDemux,
        decoders: &mut [ffmpeg_next::codec::decoder::Video],
    ) -> Option<([ffmpeg_next::frame::Video; 2], f64)> {
        let take = demux.take.clone()?;
        let time_base_s = [demux.time_base_s(0), demux.time_base_s(1)];
        let (d0, d1) = decoders.split_at_mut(1);
        loop {
            let mut f0 = ffmpeg_next::frame::Video::empty();
            let pts0 = self.frame_for(demux, &mut d0[0], 0, &mut f0)?;
            let frame0 = take.clip_timelines[0].row(pts0 as f64 * time_base_s[0]);
            if frame0 < take.range.start {
                continue;
            }
            if frame0 >= take.range.end {
                return None;
            }
            let row = frame0 - take.range.start;
            let want = *take.partner.get(row)? as usize;
            let ahead = loop {
                match &self.kept {
                    Some((frame1, _)) if *frame1 == want => break false,
                    Some((frame1, _)) if *frame1 > want => break true,
                    _ => {}
                }
                let mut f1 = ffmpeg_next::frame::Video::empty();
                let pts1 = self.frame_for(demux, &mut d1[0], 1, &mut f1)?;
                self.kept = Some((take.clip_timelines[1].row(pts1 as f64 * time_base_s[1]), f1));
            };
            if ahead {
                continue;
            }
            let again = take.partner.get(row + 1).is_some_and(|&next| next as usize == want);
            let f1 = match (again, self.kept.take()) {
                (true, Some((frame1, kept))) => {
                    let handle = ref_frame(&kept);
                    self.kept = Some((frame1, kept));
                    handle
                }
                (_, Some((_, kept))) => kept,
                (_, None) => return None,
            };
            return Some(([f0, f1], take.timeline.pts(row).unwrap_or(0.0)));
        }
    }
}

fn ref_frame(src: &ffmpeg_next::frame::Video) -> ffmpeg_next::frame::Video {
    let mut dst = ffmpeg_next::frame::Video::empty();
    unsafe {
        ffmpeg_next::ffi::av_frame_ref(dst.as_mut_ptr(), src.as_ptr());
    }
    dst
}

struct DualDemux {
    inputs: Vec<ffmpeg_next::format::context::Input>,
    slots: [(usize, usize); 2],
    take: Option<std::sync::Arc<crate::x6_pair::PairPlan>>,
    solo: bool,
}

impl DualDemux {
    fn open(path: &Path) -> Result<Self> {
        ffmpeg_init();
        let open = |p: &Path| {
            ffmpeg_next::format::input(p).map_err(|e| Error::Ffmpeg(format!("open {p:?}: {e}")))
        };
        let video_streams = |ictx: &ffmpeg_next::format::context::Input| -> Vec<usize> {
            ictx.streams()
                .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
                .map(|s| s.index())
                .collect()
        };
        if let Some(take) = crate::x6_pair::plan_for(path) {
            let inputs = vec![open(&take.paths[0])?, open(&take.paths[1])?];
            let mut slots = [(0, 0), (1, 0)];
            for (slot, ictx) in inputs.iter().enumerate() {
                slots[slot].1 = *video_streams(ictx).first().ok_or_else(|| {
                    Error::Ffmpeg(format!("{:?}: no video stream", take.paths[slot]))
                })?;
            }
            let mut demux = Self { inputs, slots, take: Some(take), solo: false };
            if let Err(e) = demux.seek(0.0) {
                tracing::warn!("{e} — reading from the start");
            }
            return Ok(demux);
        }
        let ictx = open(path)?;
        let video = video_streams(&ictx);
        if video.len() == 1 && crate::x6_pair::single_eye(path) {
            return Ok(Self { inputs: vec![ictx], slots: [(0, video[0]), (0, video[0])], take: None, solo: true });
        }
        if video.len() < 2 {
            return Err(Error::Ffmpeg(format!(
                "expected 2 video streams (OSV / dual-camera), found {}",
                video.len()
            )));
        }
        Ok(Self { inputs: vec![ictx], slots: [(0, video[0]), (0, video[1])], take: None, solo: false })
    }

    fn stream(&self, slot: usize) -> ffmpeg_next::format::stream::Stream<'_> {
        let (input, index) = self.slots[slot];
        self.inputs[input].stream(index).expect("a stream index taken from this container")
    }

    fn time_base_s(&self, slot: usize) -> f64 {
        let tb = self.stream(slot).time_base();
        tb.numerator() as f64 / tb.denominator().max(1) as f64
    }

    fn seek(&mut self, target_s: f64) -> Result<()> {
        let target_s = target_s.max(0.0);
        for input in 0..self.inputs.len() {
            let clip_s = match &self.take {
                Some(take) => take.clip_time(input, target_s),
                None => target_s,
            };
            let ts = (clip_s * 1_000_000.0) as i64;
            self.inputs[input]
                .seek(ts, ..ts)
                .map_err(|e| Error::Ffmpeg(format!("seek {target_s:.3}s: {e}")))?;
        }
        Ok(())
    }
}

/// One pair of fisheye eyes (left + right) ready for the GPU.
///
/// Both buffers contain packed pixel data; `bit_depth` tells the
/// consumer how to interpret. Default 8 (RGBA8, 4 bytes/pixel — what
/// the preview path uses). 16 = RGBA64LE (8 bytes/pixel, little-endian
/// 16-bit per channel) — used by the true-10-bit export path so
/// projection input is genuinely 10-bit-precise after the source
/// HEVC's P010 → RGB conversion.
#[derive(Debug, Clone)]
pub struct FisheyePair {
    pub left: Vec<u8>,
    /// Empty when the source holds one eye only ([`Self::single_eye`]).
    pub right: Vec<u8>,
    pub eye_w: u32,
    pub eye_h: u32,
    /// `8` (RGBA8) or `16` (RGBA64LE).
    pub bit_depth: u8,
    /// Presentation timestamp in seconds, or `0.0` if unknown.
    pub pts_s: f64,
    /// The eyes already on the GPU (`left`/`right` empty): a zero-copy
    /// source. A consumer that renders from textures takes these; the
    /// export and the CPU consumers only ever see `None`.
    pub gpu: Option<std::sync::Arc<GpuPair>>,
}

impl FisheyePair {
    /// One eye only: `left` is the picture and there is no `right` (on the
    /// GPU: [`GpuPair::one_eye`]).
    pub fn single_eye(&self) -> bool {
        match &self.gpu {
            Some(gpu) => gpu.one_eye,
            None => self.right.is_empty() && !self.left.is_empty(),
        }
    }
}

/// A pair of eyes resident on the GPU — `eye_w × eye_h` RGBA8 textures
/// (the same canvas as the CPU pair) — and whatever keeps their memory
/// valid (a zero-copy slot guard). The guard drops with the LAST clone of
/// the `Arc`, so a renderer that must outlive its submission keeps a clone
/// until the queue reports that work done.
pub struct GpuPair {
    pub left: wgpu::Texture,
    pub right: wgpu::Texture,
    /// The source holds one eye: `right` is `left` again.
    pub one_eye: bool,
    pub keep: Box<dyn std::any::Any + Send + Sync>,
}

impl std::fmt::Debug for GpuPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuPair").field("left", &self.left.size()).field("right", &self.right.size()).finish()
    }
}

/// Common iterator interface for the three fisheye sources. Hand-
/// rolled instead of `Iterator` because `next()` borrows `self` and
/// returns a `Result` that needs to bubble out cleanly.
pub trait FisheyePairIter {
    /// Pull the next L/R fisheye pair. Returns `Ok(None)` at EOF.
    fn next_pair(&mut self) -> Result<Option<FisheyePair>>;

    /// Seek to `target_s` (clip-relative seconds). Subsequent
    /// `next_pair` calls return frames at or after this timestamp.
    /// Implementations call into ffmpeg `seek` + decoder `flush`, or
    /// restart the BRAW helper at a new `--start` index.
    fn seek(&mut self, target_s: f64) -> Result<()>;

    /// Eye dimensions (one fisheye, not the SBS-composed frame).
    fn eye_dims(&self) -> (u32, u32);

    /// Frames the SOURCE skips between the pairs it emits (1 = every
    /// frame). A BRAW preview asks the helper for every 2nd frame of a
    /// >30 fps clip; a consumer that thins frames itself must not thin
    /// such a source again. `pts_s` always carries the true frame time.
    fn source_decimation(&self) -> u32 { 1 }

    /// Blackmagic RAW only: change the SDK's colour processing (colour
    /// science, gamma/gamut, white balance, exposure/ISO, tone curve) for
    /// the frames that follow. Sources without such a stage ignore it. The
    /// caller re-seeks to the frame on screen afterwards so it is decoded
    /// again with the new look.
    fn apply_braw_color(&mut self, _params: &vr180_braw::BrawColorParams) -> Result<()> { Ok(()) }

    /// Decode-forward to the first frame at/after `target_pts_s` (within half
    /// a frame `dt`), returning ONLY that frame. Call after `seek`.
    ///
    /// The default scans via `next_pair`, so every intermediate GOP frame
    /// still pays the full HW→CPU download + swscale. Iterators where that
    /// conversion dominates the seek cost (the dual-stream OSV detail-still
    /// path) override this to decode the intermediates on the hardware engine
    /// but convert only the target frame. Returns the last decoded frame if
    /// the target is past EOF, or `Ok(None)` if nothing decodes.
    fn decode_forward_to(&mut self, target_pts_s: f64, dt: f64)
        -> Result<Option<FisheyePair>>
    {
        let cutoff = target_pts_s - dt * 0.5;
        let mut latest: Option<FisheyePair> = None;
        for _ in 0..4000 {
            match self.next_pair()? {
                Some(p) => {
                    let reached = p.pts_s >= cutoff;
                    latest = Some(p);
                    if reached { break; }
                }
                None => break,
            }
        }
        Ok(latest)
    }
}

// ── Segmented fisheye (chain several files of one recording) ───────

/// Chains several fisheye files (DJI OSV / SBS / BRAW segments of one
/// recording) into a single continuous `FisheyePairIter`, mirroring the
/// EAC [`crate::decode::SegmentedStreamPairIter`]. The per-segment opener
/// is supplied by the caller (it varies by source kind). Yielded `pts_s`
/// is rebased onto the GLOBAL clip timeline so stabilization-by-pts and
/// trim stay aligned across segment boundaries.
pub struct SegmentedFisheyeIter {
    seg_paths: Vec<std::path::PathBuf>,
    /// Cumulative clip-time start of each segment (seconds).
    seg_start_s: Vec<f64>,
    total_dur_s: f64,
    cur_idx: usize,
    cur: Box<dyn FisheyePairIter>,
    opener: Box<dyn FnMut(&Path) -> Result<Box<dyn FisheyePairIter>>>,
    /// The last colour change, re-applied to every segment opened later.
    braw_color: Option<vr180_braw::BrawColorParams>,
}

impl SegmentedFisheyeIter {
    /// `opener` opens one segment into a `FisheyePairIter` (source-kind
    /// specific — e.g. a `DualStreamFisheyeIter` for OSV). `seg_durations_s`
    /// are the per-segment durations (probed by the caller) used to rebase
    /// timestamps and to map a global seek to (segment, local time).
    pub fn new(
        segments: &[std::path::PathBuf],
        seg_durations_s: &[f64],
        mut opener: Box<dyn FnMut(&Path) -> Result<Box<dyn FisheyePairIter>>>,
    ) -> Result<Self> {
        assert!(!segments.is_empty(), "segments must be non-empty");
        let mut seg_start_s = Vec::with_capacity(segments.len());
        let mut acc = 0.0_f64;
        for i in 0..segments.len() {
            seg_start_s.push(acc);
            acc += seg_durations_s.get(i).copied().unwrap_or(0.0);
        }
        let cur = opener(&segments[0])?;
        Ok(Self {
            seg_paths: segments.to_vec(),
            seg_start_s,
            total_dur_s: acc,
            cur_idx: 0,
            cur,
            opener,
            braw_color: None,
        })
    }

    /// Open segment `idx` (the colour change, if any, goes with it).
    fn open_segment(&mut self, idx: usize) -> Result<()> {
        let path = self.seg_paths[idx].clone();
        self.cur = (self.opener)(&path)?;
        self.cur_idx = idx;
        if let Some(p) = &self.braw_color { self.cur.apply_braw_color(p)?; }
        Ok(())
    }

    /// Total clip duration across all segments (seconds).
    pub fn total_duration_s(&self) -> f64 { self.total_dur_s }
}

impl FisheyePairIter for SegmentedFisheyeIter {
    fn next_pair(&mut self) -> Result<Option<FisheyePair>> {
        loop {
            if let Some(mut p) = self.cur.next_pair()? {
                p.pts_s += self.seg_start_s[self.cur_idx]; // local → global
                return Ok(Some(p));
            }
            // Current segment exhausted — advance to the next, if any.
            if self.cur_idx + 1 >= self.seg_paths.len() {
                return Ok(None);
            }
            let next = self.cur_idx + 1;
            self.open_segment(next)?;
        }
    }

    fn seek(&mut self, target_s: f64) -> Result<()> {
        let t = target_s.clamp(0.0, self.total_dur_s);
        let idx = self.seg_start_s.iter().rposition(|&s| s <= t).unwrap_or(0);
        if idx != self.cur_idx {
            self.open_segment(idx)?;
        }
        self.cur.seek(t - self.seg_start_s[idx])
    }

    fn eye_dims(&self) -> (u32, u32) { self.cur.eye_dims() }
    fn source_decimation(&self) -> u32 { self.cur.source_decimation() }
    fn apply_braw_color(&mut self, params: &vr180_braw::BrawColorParams) -> Result<()> {
        self.braw_color = Some(params.clone());
        self.cur.apply_braw_color(params)
    }
}

// ── SBS fisheye (single ffmpeg stream, split horizontally) ─────────

/// SBS fisheye `.mp4` iterator. One ffmpeg video stream, each frame
/// split into left/right halves. Same code path as the Python
/// `_decode_sbs_thread` at `vr180_gui.py:3606-3631`.
pub struct SbsFisheyeIter {
    ictx: ffmpeg_next::format::context::Input,
    video_idx: usize,
    decoder: ffmpeg_next::codec::decoder::Video,
    scaler: Option<crate::swscale::YuvToRgb>,
    /// `(pixel format, width, height)` the cached `scaler` was built for.
    /// Revalidated every frame — see `repack_split`.
    scaler_def: Option<(ffmpeg_next::format::Pixel, u32, u32)>,
    /// Reusable destination for `av_hwframe_transfer_data`. Held across
    /// frames on purpose: transferring into an EMPTY frame makes ffmpeg
    /// allocate the full plane buffer every time (~136 MB for one 4128²
    /// P010 eye pair), which cost ~40 ms/frame and made hardware decode
    /// measurably SLOWER than threaded software decode. Transferring into
    /// an already-allocated frame of matching format/dims reuses it.
    sw_storage: ffmpeg_next::frame::Video,
    /// `color_range == JPEG` on the stream; passed to swscale as `src_range`.
    full_range: bool,
    eye_w: u32,
    eye_h: u32,
    frame_limit: u32,
    frames_yielded: u32,
    /// Output bit depth (8 = RGBA8, 16 = RGBA64LE). Export passes 16 so a
    /// 10-bit SBS source keeps its precision through the scaler — and so
    /// the 16-bit projection kernels get the 8-bytes/px buffer they
    /// expect (an 8-bit pair fed to them overruns `write_texture`).
    output_bit_depth: u8,
    /// Frames-per-second from the stream metadata. Used to convert
    /// PTS ticks to seconds when the packet stream lacks pts info.
    time_base_s: f64,
    /// How the frame packs its two eyes: side by side (the generic SBS
    /// file) or stacked top/bottom (Kandao QooCam).
    layout: EyeLayout,
    /// Stream `colorspace` tag is BT.2020 → swscale inverts with the 2020
    /// matrix (the QooCam's HLG stream).
    bt2020: bool,
}

impl std::fmt::Debug for SbsFisheyeIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SbsFisheyeIter")
            .field("video_idx", &self.video_idx)
            .field("eye_w", &self.eye_w)
            .field("eye_h", &self.eye_h)
            .field("frames_yielded", &self.frames_yielded)
            .finish_non_exhaustive()
    }
}

impl SbsFisheyeIter {
    /// Open an SBS fisheye file. `hw` controls VideoToolbox decode
    /// (Auto = use VT on macOS if available, fall back to software).
    /// Yields 8-bit RGBA pairs (the preview path).
    pub fn new(path: &Path, hw: HwDecode, frame_limit: u32) -> Result<Self> {
        Self::new_with_bit_depth(path, hw, frame_limit, 8)
    }

    /// [`SbsFisheyeIter::new`] with the pair bit depth chosen: 8 (RGBA8)
    /// or 16 (RGBA64LE, what the export's 10-bit arms consume).
    pub fn new_with_bit_depth(
        path: &Path, hw: HwDecode, frame_limit: u32, output_bit_depth: u8,
    ) -> Result<Self> {
        Self::new_with_layout(path, hw, frame_limit, output_bit_depth, EyeLayout::SideBySide)
    }

    /// [`SbsFisheyeIter::new_with_bit_depth`] for either single-stream
    /// layout: `TopBottom` splits each frame into its upper (left eye) and
    /// lower (right eye) halves instead of left/right.
    pub fn new_with_layout(
        path: &Path, hw: HwDecode, frame_limit: u32, output_bit_depth: u8, layout: EyeLayout,
    ) -> Result<Self> {
        if output_bit_depth != 8 && output_bit_depth != 16 {
            return Err(Error::Ffmpeg(format!(
                "SbsFisheyeIter: bit_depth must be 8 or 16, got {output_bit_depth}"
            )));
        }
        ffmpeg_init();
        let ictx = ffmpeg_next::format::input(path)
            .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;
        let video = ictx
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
            .max_by_key(|s| {
                // Largest stream wins — protects against random data
                // streams (timecode, etc.).
                let p = s.parameters();
                unsafe {
                    let codec_pars = &*p.as_ptr();
                    (codec_pars.width as u64) * (codec_pars.height as u64)
                }
            })
            .ok_or_else(|| Error::Ffmpeg("no video stream".into()))?;
        let video_idx = video.index();
        let time_base = video.time_base();
        let time_base_s = time_base.numerator() as f64 / time_base.denominator() as f64;

        let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(video.parameters())
            .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
        // Tracks whether a hwaccel actually attached, so the threading block
        // further down can leave the decoder single-threaded when the GPU is
        // doing the work. Frame threads buy nothing there and cost real
        // memory (measured +885 MB at 8K), and on Windows extra frame threads
        // enlarge the d3d11va surface pool that `interop_windows`'s VRAM
        // pre-flight budgets for without a thread_count term.
        #[allow(unused_mut, unused_assignments)]
        let mut hw_attached = false;
        // macOS: VideoToolbox hardware decode. Mirrors the Windows d3d11va
        // attach below and `DualStreamFisheyeIter::new_with_options` — the
        // `hw` flag was accepted and then dropped here, so every generic
        // side-by-side source decoded in software on macOS while every other
        // source kind got VT. Decoded frames are GPU-resident
        // (`Pixel::VIDEOTOOLBOX`); `repack_split` downloads them before
        // swscale, which cannot consume them.
        //
        // OPT-IN ONLY (`VR180_SBS_VT=1`): it MEASURED SLOWER than the threaded
        // software decode above, on an M5 Max, for this path —
        //
        //   8256x4128 10-bit HEVC, per frame     software   VideoToolbox
        //     decode + repack to RGBA8              51 ms       69 ms
        //     decode + repack to RGBA64            144 ms      160 ms
        //   full 301-frame reframe export         52.7 s      61.2 s
        //
        // The reason is structural, and it is exactly why "mirror the Windows
        // d3d11va attach" does NOT transfer to macOS: on Windows the decoded
        // surface STAYS on the GPU and feeds a zero-copy pipeline. Here it has
        // to come straight back to host memory through
        // av_hwframe_transfer_data so swscale can reach it, and that download
        // costs more than the multi-threaded decode it replaces. (Reusing the
        // download buffer across frames — done above — did not close the gap.)
        // The macOS equivalent of the Windows win is the zero-copy IOSurface
        // path the dual-stream sources already use, where frames never leave
        // the GPU; not a hwaccel attach in front of a CPU pipeline.
        //
        // Kept, off by default, because the trade flips on a machine with few
        // cores: software decode scales with core count, the download does
        // not. The env var makes the comparison above one command to re-run.
        // `VR180_NO_HW_DECODE=1` additionally forces software everywhere here.
        //
        // Restricted to H.264 / HEVC, the codecs where VT decode was MEASURED
        // byte-identical to the software decode through this whole path (both
        // hand back NV12 / P010, which swscale converts to the same RGB).
        // ProRes is deliberately excluded: VT returns p210le for 422 and
        // ayuv64le for 4444 instead of the software yuv422p10le / yuva444p12le,
        // and the exported frames differ visibly (max 10/255 on 422,
        // 66/255 on 4444). ProRes software decode is cheap and now threaded,
        // so it loses little by staying on that path. Widen this list only
        // with a fresh A/B (VR180_SBS_VT=1 vs unset).
        #[cfg(target_os = "macos")]
        let vt_codec_ok = matches!(
            video.parameters().id(),
            ffmpeg_next::codec::Id::H264 | ffmpeg_next::codec::Id::HEVC
        );
        // ...and never for an 8-bit FULL-RANGE source. VideoToolbox maps both
        // the video-range and full-range biplanar CVPixelBuffer types onto a
        // plain `nv12` AVFrame, so the range tag is gone after the download.
        // swscale here takes its entire colour interpretation from that one
        // pixel-format enum (`Context::run` calls raw `sws_scale` and never
        // sees the frame's tags), and `sws_getContext`'s handle_jpeg() gives
        // `yuvj420p` full range but `nv12` limited range. A full-range clip
        // would therefore decode with crushed blacks and clipped whites under
        // VT while the software path — and the `HwDecode::Software`
        // zoom-still worker — got it right, so the same frame would not even
        // match itself across the UI. 10-bit is unaffected (yuv420p10le and
        // p010le are both limited-range as far as swscale is concerned).
        // SAFETY: read-only access to a POD field of AVCodecParameters.
        let full_range = unsafe { (*video.parameters().as_ptr()).color_range }
            == ffmpeg_next::ffi::AVColorRange::AVCOL_RANGE_JPEG;
        // SAFETY: read-only access to a POD field of AVCodecParameters.
        let bt2020 = matches!(unsafe { (*video.parameters().as_ptr()).color_space },
            ffmpeg_next::ffi::AVColorSpace::AVCOL_SPC_BT2020_NCL
            | ffmpeg_next::ffi::AVColorSpace::AVCOL_SPC_BT2020_CL);
        #[cfg(target_os = "macos")]
        let vt_range_ok = {
            let par = video.parameters();
            // SAFETY: read-only access to a POD field of AVCodecParameters.
            let range = unsafe { (*par.as_ptr()).color_range };
            let depth = codecpar_luma_depth(&par);
            !(range == ffmpeg_next::ffi::AVColorRange::AVCOL_RANGE_JPEG
                && depth <= 8)
        };
        #[cfg(target_os = "macos")]
        if vt_codec_ok
            && vt_range_ok
            && matches!(hw, HwDecode::Auto | HwDecode::VideoToolbox)
            && std::env::var_os("VR180_SBS_VT").is_some()
            && std::env::var_os("VR180_NO_HW_DECODE").is_none()
        {
            if crate::decode::try_enable_videotoolbox_decode(&mut codec_ctx) {
                hw_attached = true;
                tracing::info!("SbsFisheyeIter: VideoToolbox hardware decode attached");
            } else if matches!(hw, HwDecode::VideoToolbox) {
                return Err(Error::Ffmpeg(
                    "VideoToolbox requested but unavailable".into(),
                ));
            }
        }
        // Windows: hardware decode via d3d11va (NVDEC) — the flag was
        // accepted but silently ignored here, so every generic-SBS source
        // decoded in software. Decoded frames are GPU-resident; repack_split
        // downloads them with `download_hw_frame` before the swscale split.
        #[cfg(target_os = "windows")]
        if matches!(hw, HwDecode::Auto)
            && crate::decode::try_enable_d3d11va_decode(&mut codec_ctx)
        {
            hw_attached = true;
            tracing::info!("SbsFisheyeIter: d3d11va (NVDEC) hardware decode attached");
        }
        // Multi-threaded SOFTWARE decode. libavcodec defaults `thread_count`
        // to 1 and no decoder in this workspace ever set it, so every software
        // decode here ran on ONE core: measured 228 ms/frame on 8256x4128
        // 10-bit HEVC versus 27 ms multi-threaded, which was ~59% of a whole
        // side-by-side export frame budget. This is the change that took the
        // 301-frame reframe export from 114.6 s to 52.1 s.
        //
        // Deliberately AFTER the hwaccel attaches, and skipped when one did:
        // frame threads add nothing when the GPU video engine is decoding,
        // they cost ~+885 MB at 8K, and on Windows they would enlarge the
        // d3d11va surface pool that the VRAM pre-flight in `interop_windows`
        // sizes without a thread_count term — which could push a clip that
        // passed that check over the real limit. Leaving hardware decodes at
        // thread_count 1 keeps Windows byte-for-byte as it was.
        //
        // Capped at 6, which is the knee of the curve. Measured decoding 60
        // frames of 8256x4128 10-bit HEVC (wall time / peak RSS):
        //
        //     threads   1     2     4     6     8
        //     fps      4.3   8.2  12.0  17.7  19.2
        //     RSS     1263  1345  1505  1760  2069 MB
        //
        // 6 -> 8 buys 8% more speed for another ~300 MB, and each frame thread
        // holds its own reference frames — which matters here because the
        // preview worker, the zoom-still worker and an export can each hold a
        // decoder open at once (see the construction sites in
        // vr180-gui::decoder). Machines with fewer cores land below the cap
        // anyway.
        if !hw_attached {
            let n = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 6);
            let mut tc = ffmpeg_next::threading::Config::kind(
                ffmpeg_next::threading::Type::Frame,
            );
            tc.count = n;
            codec_ctx.set_threading(tc);
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        let _ = hw;
        let decoder = codec_ctx.decoder().video()
            .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?;

        let frame_w = decoder.width();
        let frame_h = decoder.height();
        if !layout.split_axis_ok(frame_w, frame_h) || frame_w == 0 || frame_h == 0 {
            return Err(Error::Ffmpeg(format!(
                "{layout:?} frame {frame_w}x{frame_h} not splittable (the split axis must be even)"
            )));
        }
        let (eye_w, eye_h) = layout.eye_dims(frame_w, frame_h);

        Ok(Self {
            ictx, video_idx, decoder, scaler: None, scaler_def: None,
            sw_storage: ffmpeg_next::frame::Video::empty(),
            full_range,
            eye_w, eye_h,
            frame_limit, frames_yielded: 0,
            output_bit_depth,
            time_base_s,
            layout,
            bt2020,
        })
    }
}

impl FisheyePairIter for SbsFisheyeIter {
    fn next_pair(&mut self) -> Result<Option<FisheyePair>> {
        if self.frame_limit > 0 && self.frames_yielded >= self.frame_limit {
            return Ok(None);
        }
        let mut decoded = ffmpeg_next::frame::Video::empty();

        // Try buffered output first.
        loop {
            if self.decoder.receive_frame(&mut decoded).is_ok() {
                let pts_ticks = decoded.pts().unwrap_or(0);
                let pts_s = pts_ticks as f64 * self.time_base_s;
                let (left, right) = self.repack_split(&mut decoded)?;
                self.frames_yielded += 1;
                return Ok(Some(FisheyePair {
                    left, right,
                    eye_w: self.eye_w, eye_h: self.eye_h,
                    bit_depth: self.output_bit_depth,
                    pts_s, gpu: None,
                }));
            }

            // Need more packets.
            let eof = match self.ictx.packets().next() {
                Some((stream, packet)) => {
                    if stream.index() != self.video_idx { continue; }
                    let _ = self.decoder.send_packet(&packet);
                    false
                }
                None => true,
            };
            if eof {
                    // A read ERROR reports as EOF too — never end the stream
                    // "cleanly" on one (see `demux_eof_or_error`).
                    demux_eof_or_error(&self.ictx, "SBS decode")?;
                    // Drain.
                    let _ = self.decoder.send_eof();
                    if self.decoder.receive_frame(&mut decoded).is_ok() {
                        let pts_ticks = decoded.pts().unwrap_or(0);
                        let pts_s = pts_ticks as f64 * self.time_base_s;
                        let (left, right) = self.repack_split(&mut decoded)?;
                        self.frames_yielded += 1;
                        return Ok(Some(FisheyePair {
                            left, right,
                            eye_w: self.eye_w, eye_h: self.eye_h,
                            bit_depth: self.output_bit_depth,
                            pts_s, gpu: None,
                        }));
                    }
                    return Ok(None);
            }
        }
    }

    fn seek(&mut self, target_s: f64) -> Result<()> {
        let ts = (target_s.max(0.0) * 1_000_000.0) as i64;
        self.ictx.seek(ts, ..ts)
            .map_err(|e| Error::Ffmpeg(format!("seek {target_s:.3}s: {e}")))?;
        self.decoder.flush();
        self.frames_yielded = 0;
        Ok(())
    }

    fn eye_dims(&self) -> (u32, u32) {
        (self.eye_w, self.eye_h)
    }
}

impl SbsFisheyeIter {
    /// Scale to RGBA8 (or RGBA64LE at `output_bit_depth` 16) and split the
    /// frame down the middle. Returns (left, right), each
    /// `eye_w × eye_h × (4 | 8)` bytes.
    /// Lend the struct-owned `sw_storage` to [`Self::repack_split_with`].
    /// Swapped out and back so the borrow checker sees one `&mut self`;
    /// the buffer is restored on every path, including the error one.
    fn repack_split(
        &mut self,
        decoded: &mut ffmpeg_next::frame::Video,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut sw = std::mem::replace(
            &mut self.sw_storage,
            ffmpeg_next::frame::Video::empty(),
        );
        let out = self.repack_split_with(decoded, &mut sw);
        self.sw_storage = sw;
        out
    }

    fn repack_split_with(
        &mut self,
        decoded: &mut ffmpeg_next::frame::Video,
        sw_storage: &mut ffmpeg_next::frame::Video,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        // Hardware-decoded surfaces live in GPU memory — download to host
        // (NV12 / P010) before swscale, which cannot consume them. Covers
        // both VideoToolbox (macOS) and D3D11VA/NVDEC (Windows); software
        // frames pass through untouched.
        //
        // Testing the per-frame FORMAT rather than a stored "hwaccel
        // attached" flag is deliberate: when a hwaccel declines during init
        // ffmpeg silently falls back to software, and only the format tells
        // the truth. These two formats never appear on a software frame.
        let decoded: &ffmpeg_next::frame::Video =
            if matches!(
                decoded.format(),
                ffmpeg_next::format::Pixel::VIDEOTOOLBOX
                    | ffmpeg_next::format::Pixel::D3D11
            ) {
                crate::decode::download_hw_frame(decoded, sw_storage)?;
                sw_storage
            } else {
                decoded
            };
        let frame_w = decoded.width();
        let frame_h = decoded.height();
        // The frame converts at its own size, so `YuvToRgb` uses its exact,
        // threaded context whatever these flags say; they are what a
        // scaling conversion would use.
        let is_16bit = self.output_bit_depth == 16;
        let target_pix_fmt = if is_16bit {
            ffmpeg_next::format::Pixel::RGBA64LE
        } else {
            ffmpeg_next::format::Pixel::RGBA
        };
        let scaler_flags = if is_16bit {
            ffmpeg_next::software::scaling::Flags::BICUBIC
                | ffmpeg_next::software::scaling::Flags::FULL_CHR_H_INT
        } else {
            ffmpeg_next::software::scaling::Flags::FAST_BILINEAR
        };
        // Rebuild the cached scaler when the source definition changes.
        // It used to be built once from frame 0 and reused forever, which
        // was safe only because software decode never changes pixel format
        // mid-stream. A hwaccel can: if VideoToolbox / d3d11va declines
        // partway through init, ffmpeg falls back to software and frames
        // arrive as yuv420p10le instead of p010le. `Context::run` then
        // returns `InputChanged` for every remaining frame — which surfaces
        // as a preview that stops dead and reads as EOF, and as a zoom still
        // that never appears. Keyed on dims too, so a resolution change is
        // caught the same way.
        // `eye_w`/`eye_h` were fixed at construction from the container's
        // dimensions, and the L/R split below slices by them — so a frame that
        // changes SIZE mid-stream must not be quietly re-scaled at the old
        // split point. At HEAD the cached scaler turned that into a clean
        // `Error::InputChanged`; keep it an error now that the cache rebuilds.
        // A pixel-FORMAT change is the intended rebuild (it is the hwaccel
        // falling back to software) and is safe, because the split does not
        // depend on format.
        let (exp_w, exp_h) = match self.layout {
            EyeLayout::SideBySide => (self.eye_w * 2, self.eye_h),
            EyeLayout::TopBottom => (self.eye_w, self.eye_h * 2),
        };
        if frame_w != exp_w || frame_h != exp_h {
            return Err(Error::Ffmpeg(format!(
                "{:?} frame changed size mid-stream: expected {}x{}, got {}x{}",
                self.layout, exp_w, exp_h, frame_w, frame_h
            )));
        }
        let src_def = (decoded.format(), frame_w, frame_h);
        if self.scaler_def != Some(src_def) {
            if self.scaler.is_some() {
                tracing::info!(
                    "SbsFisheyeIter: source changed to {:?} {}x{} — rebuilding scaler",
                    src_def.0, frame_w, frame_h
                );
            }
            self.scaler = None;
        }
        let scaler = match &mut self.scaler {
            Some(s) => s,
            None => {
                // The source's matrix and range go to swscale through the
                // context (`sws_setColorspaceDetails`): it never sees the
                // frame's tags, and left alone it converts with Rec.601
                // coefficients while the GPU shaders, and every other source
                // kind, use Rec.709. Zero error on neutrals, up to ~20/255
                // on a saturated primary. Same size in and out, so this is
                // the exact, threaded conversion (`swscale::YuvToRgb`).
                self.scaler = Some(crate::swscale::YuvToRgb::new(
                    src_def.0, frame_w, frame_h,
                    target_pix_fmt, frame_w, frame_h,
                    scaler_flags, self.full_range, self.bt2020,
                )?);
                self.scaler_def = Some(src_def);
                self.scaler.as_mut().unwrap()
            }
        };

        let mut rgba_frame = ffmpeg_next::frame::Video::empty();
        scaler.run(decoded, &mut rgba_frame)?;

        // Repack with stride → contiguous, then split L/R.
        let stride = rgba_frame.stride(0);
        let data = rgba_frame.data(0);
        let eye_w = self.eye_w as usize;
        let eye_h = self.eye_h as usize;
        let bpp = if is_16bit { 8 } else { 4 };
        let mut left = Vec::with_capacity(eye_w * eye_h * bpp);
        let mut right = Vec::with_capacity(eye_w * eye_h * bpp);
        match self.layout {
            EyeLayout::SideBySide => {
                for y in 0..eye_h {
                    let row_start = y * stride;
                    // Each row is 2*eye_w pixels = 2*eye_w*bpp bytes.
                    let left_start = row_start;
                    let left_end = row_start + eye_w * bpp;
                    let right_end = row_start + 2 * eye_w * bpp;
                    left.extend_from_slice(&data[left_start..left_end]);
                    right.extend_from_slice(&data[left_end..right_end]);
                }
            }
            EyeLayout::TopBottom => {
                // Stacked: the top `eye_h` rows are the left eye, the next
                // `eye_h` the right — whole rows, no horizontal split.
                let row_bytes = eye_w * bpp;
                for y in 0..eye_h {
                    let s = y * stride;
                    left.extend_from_slice(&data[s..s + row_bytes]);
                }
                for y in eye_h..2 * eye_h {
                    let s = y * stride;
                    right.extend_from_slice(&data[s..s + row_bytes]);
                }
            }
        }
        Ok((left, right))
    }
}

// ── Dual-stream OSV (two video streams in one container) ───────────

/// DJI OSV (and other dual-camera) iterator. Two video streams,
/// decoded in lockstep, one per eye. Eyes are NOT split — each
/// stream is one full fisheye image.
///
/// Mirrors `_decode_osv_thread` at `vr180_gui.py:3551-3560`. Uses
/// VideoToolbox decode on macOS (the source streams are 10-bit HEVC
/// Main10 at 3840×3840 — software decode is way too slow for
/// real-time preview). The downloaded NV12/P010 frames are
/// scaled-down to at most `MAX_DECODE_SIDE` per axis to keep the
/// CPU→GPU upload bounded.
pub struct DualStreamFisheyeIter {
    demux: DualDemux,
    decoders: Vec<ffmpeg_next::codec::decoder::Video>,
    scalers: Vec<Option<crate::swscale::YuvToRgb>>,
    /// Per-stream: true if VideoToolbox decode is active for this
    /// stream (i.e. we need to download HW frames before scaling).
    hw_active: [bool; 2],
    /// Eye dimensions AFTER scaler downsampling — what
    /// `next_pair` yields to the consumer.
    eye_w: u32,
    eye_h: u32,
    /// Native per-stream dimensions (decoder.width()/height()).
    /// Used by the scaler setup; the consumer doesn't see these.
    native_w: u32,
    native_h: u32,
    /// Output bit depth (8 = RGBA8, 16 = RGBA64LE). The scaler is
    /// configured for this on first frame.
    output_bit_depth: u8,
    frame_limit: u32,
    frames_yielded: u32,
    time_base_s: f64,
    /// Temporary decode-stage profiling: cumulative seconds spent in the
    /// HW-frame download and in swscale, summed across both eyes.
    dbg_download_s: f64,
    dbg_scale_s: f64,
    /// If true, output left = stream[1], right = stream[0]. Default
    /// false: left = stream[0]. The Python OSV path swaps based on
    /// `cfg.swap_eyes` (`vr180_gui.py:3554`).
    pub swap_eyes: bool,
    pump: DualPacketPump,
}

/// Per-axis cap on the working fisheye resolution after CPU
/// downsampling. 3840-pixel-square OSV / Pyxis sources are decoded
/// at full resolution by VT (zero CPU cost) but THEN the scaler
/// downsamples to this cap before the CPU→GPU upload — 1280² × RGBA
/// = ~6.25 MiB per eye, vs 3840² × RGBA = ~60 MiB per eye.
///
/// 1280 is still 1.67× the default preview eye width (768) so
/// projection quality stays good. Bumping the preview eye width
/// past 1280 will start losing detail; the eventual fix is to make
/// this scale with preview_eye_w. Lower bound is "real-time decode
/// throughput on M-series" — measured ~30 fps at 1280, ~23 fps at
/// 1920 on M5 Max for 3840×3840 10-bit HEVC × 2 streams via VT.
const MAX_DECODE_SIDE: u32 = 1280;

/// FPS-aware working-resolution cap. The 1280 baseline was tuned at
/// 30 fps — VT throughput at 3840×3840 dual-stream HEVC peaks around
/// 30 fps at that working res. At higher fps the per-frame decode
/// budget shrinks (20 ms at 50 fps vs 33 ms at 30 fps), so we step
/// down the working res to keep decode within budget.
///
/// Roughly `floor(1280 · √(30 / fps))`, snapped to a multiple of 32
/// for shader-friendly dispatch sizes.
pub fn max_decode_side_for_fps(fps: f32) -> u32 {
    if fps <= 30.5 {
        return MAX_DECODE_SIDE;
    }
    let scaled = (MAX_DECODE_SIDE as f32) * (30.0 / fps).sqrt();
    let side = scaled as u32;
    let snapped = side & !31u32; // round down to multiple of 32
    snapped.max(384)
}

fn clamp_decode_dim(w: u32, h: u32) -> (u32, u32) {
    clamp_decode_dim_to(w, h, MAX_DECODE_SIDE)
}

fn clamp_decode_dim_to(w: u32, h: u32, max_side: u32) -> (u32, u32) {
    let s = (max_side as f32 / w.max(h) as f32).min(1.0);
    if s >= 1.0 { (w, h) }
    else {
        // Even dims for any downstream that prefers them.
        let cw = (((w as f32) * s) as u32 + 1) & !1u32;
        let ch = (((h as f32) * s) as u32 + 1) & !1u32;
        (cw.max(2), ch.max(2))
    }
}

impl std::fmt::Debug for DualStreamFisheyeIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualStreamFisheyeIter")
            .field("streams", &self.demux.slots)
            .field("eye_w", &self.eye_w)
            .field("eye_h", &self.eye_h)
            .field("swap_eyes", &self.swap_eyes)
            .field("frames_yielded", &self.frames_yielded)
            .finish_non_exhaustive()
    }
}

impl DualStreamFisheyeIter {
    /// Open a dual-stream container with the default eye order
    /// (left = stream 0). For DJI OSV use `new_with_swap(path, _, _, true)` —
    /// the OSV convention is the reverse (stream 0 = Lens A = right
    /// eye, stream 1 = Lens B = left eye; see `vr180_gui.py:6149`).
    pub fn new(path: &Path, hw: HwDecode, frame_limit: u32) -> Result<Self> {
        Self::new_with_options(path, hw, frame_limit, false, MAX_DECODE_SIDE, 8)
    }

    pub fn new_with_swap(path: &Path, hw: HwDecode, frame_limit: u32, swap_eyes: bool) -> Result<Self> {
        Self::new_with_options(path, hw, frame_limit, swap_eyes, MAX_DECODE_SIDE, 8)
    }

    /// Full options constructor.
    /// - `max_decode_side = 0` → no clamp (full native resolution).
    /// - `output_bit_depth` = 8 (RGBA8) or 16 (RGBA64LE). Export uses
    ///   16 to preserve 10-bit P010 source precision through the
    ///   scaler instead of quantizing to 8.
    pub fn new_with_options(
        path: &Path,
        hw: HwDecode,
        frame_limit: u32,
        swap_eyes: bool,
        max_decode_side: u32,
        output_bit_depth: u8,
    ) -> Result<Self> {
        if output_bit_depth != 8 && output_bit_depth != 16 {
            return Err(Error::Ffmpeg(format!(
                "DualStreamFisheyeIter: bit_depth must be 8 or 16, got {output_bit_depth}"
            )));
        }
        let demux = DualDemux::open(path)?;
        let mut decoders = Vec::with_capacity(2);
        let mut hw_active = [false, false];
        for i in 0..2 {
            let stream = demux.stream(i);
            let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
                .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
            // VideoToolbox decode is critical at OSV resolution (3840×3840
            // 10-bit HEVC × 2 streams). Software decode is roughly an
            // order of magnitude too slow for real-time preview.
            #[cfg(target_os = "macos")]
            {
                let want_vt = matches!(hw, HwDecode::Auto | HwDecode::VideoToolbox);
                if want_vt {
                    if crate::decode::try_enable_videotoolbox_decode(&mut codec_ctx) {
                        hw_active[i] = true;
                    } else if matches!(hw, HwDecode::VideoToolbox) {
                        return Err(Error::Ffmpeg(
                            "VideoToolbox requested but unavailable".into()
                        ));
                    }
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                if matches!(hw, HwDecode::VideoToolbox) {
                    return Err(Error::Ffmpeg(
                        "VideoToolbox is macOS-only".into()
                    ));
                }
                // Windows: offload HEVC decode to the GPU video engine via
                // D3D11VA (NVDEC on NVIDIA, equivalent on Intel/AMD). `Auto`
                // falls back to software if the hwaccel can't attach.
                // Decoded surfaces arrive as AV_PIX_FMT_D3D11 and are
                // downloaded to host memory in `scale_one`.
                #[cfg(target_os = "windows")]
                if matches!(hw, HwDecode::Auto)
                    && crate::decode::try_enable_d3d11va_decode_n(&mut codec_ctx, 2)
                {
                    hw_active[i] = true;
                    tracing::info!(
                        "DualStreamFisheyeIter: D3D11VA hw decode active on stream {i}"
                    );
                }
                #[cfg(not(target_os = "windows"))]
                { let _ = i; }
            }
            let dec = codec_ctx.decoder().video()
                .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?;
            decoders.push(dec);
        }
        let (w0, h0) = (decoders[0].width(), decoders[0].height());
        let (w1, h1) = (decoders[1].width(), decoders[1].height());
        if (w0, h0) != (w1, h1) {
            return Err(Error::Ffmpeg(format!(
                "OSV streams disagree on dims: {w0}x{h0} vs {w1}x{h1}"
            )));
        }
        let (eye_w, eye_h) = if max_decode_side == 0 {
            (w0, h0)
        } else {
            clamp_decode_dim_to(w0, h0, max_decode_side)
        };
        tracing::info!(
            "DualStreamFisheyeIter: native {}x{}, hw={}/{}, working {}x{} (cap={})",
            w0, h0, hw_active[0], hw_active[1], eye_w, eye_h,
            if max_decode_side == 0 { "off".into() } else { max_decode_side.to_string() }
        );

        let time_base_s = demux.time_base_s(0);

        Ok(Self {
            demux, decoders,
            scalers: vec![None, None],
            hw_active,
            eye_w, eye_h,
            native_w: w0, native_h: h0,
            output_bit_depth,
            frame_limit, frames_yielded: 0,
            time_base_s,
            dbg_download_s: 0.0,
            dbg_scale_s: 0.0,
            swap_eyes,
            pump: DualPacketPump::default(),
        })
    }
}

impl FisheyePairIter for DualStreamFisheyeIter {
    fn next_pair(&mut self) -> Result<Option<FisheyePair>> {
        if self.frame_limit > 0 && self.frames_yielded >= self.frame_limit {
            return Ok(None);
        }
        let mut sw_storage = ffmpeg_next::frame::Video::empty();
        // Per-stream staged packets + PTS-matched pairing (see DualPacketPump).
        let Some(([mut d0, mut d1], pts_s)) = self.pump.pair_for(&mut self.demux, &mut self.decoders)
        else {
            return Ok(None);
        };
        self.pair_from(&mut d0, &mut d1, &mut sw_storage, pts_s).map(Some)
    }

    fn decode_forward_to(&mut self, target_pts_s: f64, dt: f64)
        -> Result<Option<FisheyePair>>
    {
        // Decode-forward on the HW video engine, running the HW→CPU download +
        // swscale ONLY for the target frame. Intermediate GOP frames are still
        // decoded (the decoder needs them as references) but their surfaces are
        // dropped without the ~200 ms/frame conversion — the dominant cost when
        // seeking deep into a GOP for a single still (≈11 s → ≈2 s at 8K).
        let cutoff = target_pts_s - dt * 0.5;
        let mut result: [Option<(Vec<u8>, i64)>; 2] = [None, None];
        let mut decoded = ffmpeg_next::frame::Video::empty();
        let mut sw_storage = ffmpeg_next::frame::Video::empty();
        if self.demux.take.is_some() || self.demux.solo {
            loop {
                let Some(([mut d0, mut d1], pts_s)) = self.pump.pair_for(&mut self.demux, &mut self.decoders)
                else {
                    return Ok(None);
                };
                if pts_s < cutoff {
                    continue;
                }
                return self.pair_from(&mut d0, &mut d1, &mut sw_storage, pts_s).map(Some);
            }
        }
        // Each stream is fed from its own staged queue (DualPacketPump), so a
        // chunk-interleaved file can't lose packets while one decoder runs
        // ahead of the other.
        for pos in 0..2 {
            for _ in 0..8000 {
                let Some(pts) = self.pump.frame_for(
                    &mut self.demux, &mut self.decoders[pos], pos, &mut decoded,
                ) else { break };
                if (pts as f64 * self.time_base_s) >= cutoff {
                    let rgba = self.scale_one(pos, &mut decoded, &mut sw_storage)?;
                    result[pos] = Some((rgba, pts));
                    break;
                }
                // else: intermediate frame — decoded for reference, dropped.
            }
        }
        let (Some((f0, pts0)), Some((f1, _))) = (result[0].take(), result[1].take())
        else {
            return Ok(None);
        };
        let pts_s = pts0 as f64 * self.time_base_s;
        let (left, right) = if self.swap_eyes { (f1, f0) } else { (f0, f1) };
        self.frames_yielded += 1;
        Ok(Some(FisheyePair {
            left, right,
            eye_w: self.eye_w, eye_h: self.eye_h,
            bit_depth: self.output_bit_depth,
            pts_s, gpu: None,
        }))
    }

    fn seek(&mut self, target_s: f64) -> Result<()> {
        self.demux.seek(target_s)?;
        for d in &mut self.decoders {
            d.flush();
        }
        self.pump.reset();
        self.frames_yielded = 0;
        Ok(())
    }

    fn eye_dims(&self) -> (u32, u32) {
        (self.eye_w, self.eye_h)
    }
}

impl DualStreamFisheyeIter {
    fn pair_from(
        &mut self,
        d0: &mut ffmpeg_next::frame::Video,
        d1: &mut ffmpeg_next::frame::Video,
        sw_storage: &mut ffmpeg_next::frame::Video,
        pts_s: f64,
    ) -> Result<FisheyePair> {
        let f0 = self.scale_one(0, d0, sw_storage)?;
        let (left, right) = if self.demux.solo {
            (f0, Vec::new())
        } else {
            let f1 = self.scale_one(1, d1, sw_storage)?;
            if self.swap_eyes { (f1, f0) } else { (f0, f1) }
        };
        self.frames_yielded += 1;
        Ok(FisheyePair {
            left, right,
            eye_w: self.eye_w, eye_h: self.eye_h,
            bit_depth: self.output_bit_depth,
            pts_s, gpu: None,
        })
    }

    /// Download HW frame (if VT-active), build/reuse the lazy scaler
    /// (sized at self.eye_w × self.eye_h — the clamped working
    /// dims), and pack the result as RGBA8. Shared between the
    /// receive-buffered branch and the packet-driven branch in
    /// `next_pair`.
    fn scale_one(
        &mut self,
        pos: usize,
        decoded: &mut ffmpeg_next::frame::Video,
        sw_storage: &mut ffmpeg_next::frame::Video,
    ) -> Result<Vec<u8>> {
        // Hardware-resident frame? Download to host memory. Covers both
        // the macOS VideoToolbox surface and the Windows D3D11VA surface
        // (NV12 for 8-bit, P010 for 10-bit Main10) — swscale handles both.
        let src_ref: &mut ffmpeg_next::frame::Video = if self.hw_active[pos]
            && matches!(
                decoded.format(),
                ffmpeg_next::format::Pixel::VIDEOTOOLBOX
                    | ffmpeg_next::format::Pixel::D3D11
            )
        {
            let t_dl = std::time::Instant::now();
            crate::decode::download_hw_frame(decoded, sw_storage)?;
            self.dbg_download_s += t_dl.elapsed().as_secs_f64();
            sw_storage
        } else {
            decoded
        };

        // Explicitly tag the source AVFrame with Rec.709 video range
        // before swscale picks it up. VT-decoded frames often arrive
        // with colorspace/color_range UNSPECIFIED, in which case
        // swscale's defaults kick in (typically Rec.601 for the YCbCr
        // matrix and full-range for chroma scaling) — both wrong for
        // HD OSV footage and very visible in the 16-bit code path
        // (the 8-bit one is more forgiving). Setting the tags on the
        // SOURCE frame tells swscale exactly how to invert the YCbCr.
        unsafe {
            let raw = src_ref.as_mut_ptr();
            use ffmpeg_next::ffi::*;
            (*raw).colorspace      = AVColorSpace::AVCOL_SPC_BT709;
            (*raw).color_range     = AVColorRange::AVCOL_RANGE_MPEG;
            (*raw).color_primaries = AVColorPrimaries::AVCOL_PRI_BT709;
            (*raw).color_trc       = AVColorTransferCharacteristic::AVCOL_TRC_BT709;
        }

        let is_16bit = self.output_bit_depth == 16;
        let target_pix_fmt = if is_16bit {
            ffmpeg_next::format::Pixel::RGBA64LE
        } else {
            ffmpeg_next::format::Pixel::RGBA
        };
        // The flags of a conversion that also SCALES (the working-size
        // preview): BICUBIC with full chroma for 16-bit colour, the fast
        // bilinear one for 8-bit, where speed is the point (and swscale's
        // 8-bit output is about 2 of 255 dark: see `swscale`). At the
        // source's own size `YuvToRgb` uses its exact, threaded context.
        let scaler_flags = if is_16bit {
            ffmpeg_next::software::scaling::Flags::BICUBIC
                | ffmpeg_next::software::scaling::Flags::FULL_CHR_H_INT
        } else {
            ffmpeg_next::software::scaling::Flags::FAST_BILINEAR
        };
        let scaler = match &mut self.scalers[pos] {
            Some(s) => s,
            None => {
                // Rec.709 at video range (camera files are; this keeps
                // OSV / X6 as they were), told to swscale through the
                // context. At the source's own size this is the exact,
                // threaded conversion; a working-size preview scales with
                // the flags above.
                self.scalers[pos] = Some(crate::swscale::YuvToRgb::new(
                    src_ref.format(), src_ref.width(), src_ref.height(),
                    target_pix_fmt, self.eye_w, self.eye_h,
                    scaler_flags, false, false,
                )?);
                self.scalers[pos].as_mut().unwrap()
            }
        };
        let mut rgba_frame = ffmpeg_next::frame::Video::empty();
        let t_scale = std::time::Instant::now();
        let run_res = scaler.run(src_ref, &mut rgba_frame);
        let scale_elapsed = t_scale.elapsed().as_secs_f64();
        run_res?;
        self.dbg_scale_s += scale_elapsed;
        let bpp = if is_16bit { 8 } else { 4 };
        Ok(extract_packed_rgba_n(&rgba_frame, bpp))
    }

    /// Temporary profiling accessor: cumulative (download, swscale)
    /// seconds since open, summed across both eyes.
    pub fn debug_timing_s(&self) -> (f64, f64) {
        (self.dbg_download_s, self.dbg_scale_s)
    }
}

// ── Windows zero-copy dual-stream (d3d11va, GPU-resident) ──────────
//
// The Windows analogue of the macOS `ZeroCopyDualStreamFisheyeIter`
// below. Both OSV streams decode via `d3d11va` (NVDEC on NVIDIA) and
// stay GPU-resident as `AV_PIX_FMT_D3D11` P010 textures. Instead of the
// `DualStreamFisheyeIter` download + swscale → RGBA `Vec<u8>` (the 54%
// download + 29% swscale the profiler flagged), each eye's decoder DPB
// slice is `CopySubresourceRegion`'d into a fresh shareable texture and
// exported as an NT handle. The consumer imports those handles into
// wgpu's Vulkan device (zero-copy memory alias) and projects the P010
// planes directly (plane-aspect views into the projection kernel).
//
// Used by the GUI preview's `run_fisheye_zerocopy` path. Export still has
// its own path; this is preview-only for now.

/// One GPU-resident fisheye pair — each eye is a D3D11 P010 texture shared
/// out as an NT handle (see [`crate::interop_windows::D3d11SharedTexture`]).
/// Hold this alive until the projection GPU work that imports + reads it has
/// been submitted; dropping it closes the NT handles and releases the D3D11
/// textures.
#[cfg(target_os = "windows")]
pub struct SharedFisheyePair {
    pub left: crate::interop_windows::D3d11SharedTexture,
    pub right: crate::interop_windows::D3d11SharedTexture,
    /// Native fisheye dims (the full-res P010 — calibration resolves against
    /// these, NOT a downscaled working res).
    pub eye_w: u32,
    pub eye_h: u32,
    /// Presentation timestamp in seconds, `0.0` if unknown.
    pub pts_s: f64,
}

// SAFETY: the COM interfaces inside `D3d11SharedTexture` are windows-rs agile
// wrappers (Send + Sync) and the NT handle is a process-global value valid on
// any thread. We move the pair from the decode worker thread to the consuming
// (project) thread and there only (a) import via the NT handle on the Vulkan
// side and (b) Release/CloseHandle on drop — we never issue D3D11 immediate-
// context calls on the consuming thread. Moving it across threads is sound.
#[cfg(target_os = "windows")]
unsafe impl Send for SharedFisheyePair {}

#[cfg(target_os = "windows")]
impl std::fmt::Debug for SharedFisheyePair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedFisheyePair")
            .field("eye_w", &self.eye_w)
            .field("eye_h", &self.eye_h)
            .field("pts_s", &self.pts_s)
            .finish_non_exhaustive()
    }
}

/// Dual-stream OSV iterator that keeps frames GPU-resident via `d3d11va` and
/// yields [`SharedFisheyePair`]s of single-plane **RGBA16** textures. Each
/// eye's P010 is converted to RGBA16 (+ box downscale to the working res) on
/// the D3D11 side ([`crate::interop_windows::P010Converter`]) — the multi-plane
/// P010 imports into Vulkan with a broken chroma-plane offset, so we hand the
/// importer a single-plane RGBA16 instead. No CPU download, no swscale.
#[cfg(target_os = "windows")]
pub struct D3d11SharedDualStreamIter {
    demux: DualDemux,
    decoders: Vec<ffmpeg_next::codec::decoder::Video>,
    /// Native decoded fisheye dims.
    native_w: u32,
    native_h: u32,
    /// Working (downscaled) dims the converter outputs / we yield.
    work_w: u32,
    work_h: u32,
    /// One converter per stream (each stream decodes on its own d3d11va
    /// device), built lazily on the first frame.
    converters: [Option<crate::interop_windows::P010Converter>; 2],
    frames_yielded: u32,
    /// If true, output left = stream[1], right = stream[0] (DJI OSV
    /// convention; see `DualStreamFisheyeIter`).
    swap_eyes: bool,
    pump: DualPacketPump,
}

#[cfg(target_os = "windows")]
impl std::fmt::Debug for D3d11SharedDualStreamIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3d11SharedDualStreamIter")
            .field("slots", &self.demux.slots)
            .field("native", &(self.native_w, self.native_h))
            .field("work", &(self.work_w, self.work_h))
            .field("swap_eyes", &self.swap_eyes)
            .field("frames_yielded", &self.frames_yielded)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "windows")]
impl D3d11SharedDualStreamIter {
    /// Open a dual-stream OSV and enable `d3d11va` HEVC decode on both streams.
    /// `work_w`/`work_h` is the preview working resolution the P010 is converted
    /// + downscaled to (clamped to never upscale past native). Returns an error
    /// (so the caller can fall back to the CPU path) if there aren't two video
    /// streams or `d3d11va` can't attach to either stream.
    pub fn new(path: &Path, swap_eyes: bool, work_w: u32, work_h: u32, adapter_luid: Option<[u8; 8]>) -> Result<Self> {
        let demux = DualDemux::open(path)?;
        let mut decoders = Vec::with_capacity(2);
        for slot in 0..2 {
            let stream = demux.stream(slot);
            let mut codec_ctx =
                ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
                    .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
            crate::decode::enable_d3d11va_decode_on_adapter(&mut codec_ctx, adapter_luid, 2)?;
            decoders.push(
                codec_ctx.decoder().video()
                    .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?,
            );
        }
        let (w0, h0) = (decoders[0].width(), decoders[0].height());
        let (w1, h1) = (decoders[1].width(), decoders[1].height());
        if (w0, h0) != (w1, h1) {
            return Err(Error::Ffmpeg(format!(
                "OSV zero-copy streams disagree on dims: {w0}x{h0} vs {w1}x{h1}"
            )));
        }
        let work_w = work_w.clamp(2, w0);
        let work_h = work_h.clamp(2, h0);
        tracing::info!(
            "D3d11SharedDualStreamIter: native {}x{} → work {}x{} (D3D11 P010→RGBA16 + downscale), swap_eyes={}",
            w0, h0, work_w, work_h, swap_eyes
        );
        Ok(Self {
            demux, decoders,
            native_w: w0, native_h: h0,
            work_w, work_h,
            converters: [None, None],
            frames_yielded: 0,
            swap_eyes,
            pump: DualPacketPump::default(),
        })
    }

    /// Working (downscaled) dims — what `next_pair` yields.
    pub fn eye_dims(&self) -> (u32, u32) { (self.work_w, self.work_h) }
    /// Native decoded dims (before downscale).
    pub fn native_dims(&self) -> (u32, u32) { (self.native_w, self.native_h) }

    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        self.demux.seek(target_s)?;
        for d in &mut self.decoders {
            d.flush();
        }
        self.pump.reset();
        self.frames_yielded = 0;
        Ok(())
    }

    /// Pull the next GPU-resident pair. Decodes one frame from each stream
    /// (holding both simultaneously), shares each eye's DPB slice into a fresh
    /// NT-handle texture, then releases the source frames. Returns `Ok(None)`
    /// at EOF.
    pub fn next_pair(&mut self) -> Result<Option<SharedFisheyePair>> {
        // Per-stream staged packets + PTS-matched pairing (see DualPacketPump).
        let Some(([f0, f1], pts_s)) = self.pump.pair_for(&mut self.demux, &mut self.decoders)
        else {
            return Ok(None);
        };

        // Convert each eye P010 → shareable RGBA16 (D3D11-side YCbCr→RGB +
        // downscale, then NT-handle share). After this the source frames can
        // drop — their pixels live in our converted copies.
        let (work_w, work_h) = (self.work_w, self.work_h);
        let s0 = unsafe {
            crate::interop_windows::share_eye_converted(&f0, &mut self.converters[0], work_w, work_h, false, false)
        }
        .ok_or_else(|| Error::Ffmpeg("zero-copy: convert eye0 failed".into()))?;
        let s1 = unsafe {
            crate::interop_windows::share_eye_converted(&f1, &mut self.converters[1], work_w, work_h, false, false)
        }
        .ok_or_else(|| Error::Ffmpeg("zero-copy: convert eye1 failed".into()))?;
        // Both eyes' decode+convert were submitted (on their two separate
        // d3d11va devices) WITHOUT an intervening fence, so the GPU runs them
        // concurrently. Now fence both before handing the pair off — the
        // importer must see completed pixels (the chroma fix depends on it).
        unsafe { s0.wait_gpu_idle(); s1.wait_gpu_idle(); }
        drop(f0);
        drop(f1);

        let (left, right) = if self.swap_eyes { (s1, s0) } else { (s0, s1) };
        self.frames_yielded += 1;
        Ok(Some(SharedFisheyePair {
            left, right,
            eye_w: self.work_w, eye_h: self.work_h,
            pts_s,
        }))
    }
}

/// One VideoToolbox zero-copy OSV pair: each eye's Y + UV planes wrapped as
/// wgpu textures that ALIAS the decoded P010 IOSurface (no host download, no
/// swscale). The consumer box-downscales to the preview working res with
/// `Device::resolve_p010_planes_to_rgba16` and projects from there — same
/// anti-aliased working res as the CPU path, but kept on the GPU. Hold the
/// pair alive until the resolve pass that reads it has been submitted (and
/// given the GPU a frame to finish); dropping it releases the IOSurface
/// retains. macOS analogue of [`SharedFisheyePair`].
#[cfg(target_os = "macos")]
pub struct VtSharedFisheyePair {
    pub left_y:   crate::interop_macos::IOSurfacePlaneTexture,
    pub left_uv:  crate::interop_macos::IOSurfacePlaneTexture,
    pub right_y:  crate::interop_macos::IOSurfacePlaneTexture,
    pub right_uv: crate::interop_macos::IOSurfacePlaneTexture,
    /// Native fisheye (Y-plane) dims — the resolve downscales from these.
    pub native_w: u32,
    pub native_h: u32,
    /// Presentation timestamp in seconds, `0.0` if unknown.
    pub pts_s: f64,
}

/// Dual-stream OSV iterator that keeps frames GPU-resident via VideoToolbox
/// and yields [`VtSharedFisheyePair`]s of P010 plane textures. macOS analogue
/// of [`D3d11SharedDualStreamIter`]; the EAC sibling is
/// [`crate::decode::ZeroCopyStreamPairIter`] (same IOSurface-plane recipe,
/// different output topology). Single-segment only — merged OSV recordings
/// stay on the CPU path for now.
#[cfg(target_os = "macos")]
pub struct VtSharedDualStreamIter {
    demux: DualDemux,
    decoders: Vec<ffmpeg_next::codec::decoder::Video>,
    native_w: u32,
    native_h: u32,
    /// When true output left = stream[1], right = stream[0] (DJI OSV
    /// convention; the caller XORs in the user swap, same as
    /// [`DualStreamFisheyeIter`]).
    swap_eyes: bool,
    /// Nominal frame duration (1/fps) for the precise-seek run-in window.
    dt_s: f64,
    frames_yielded: u32,
    /// Precise-seek state — `next_pair` decodes-and-discards the keyframe→target
    /// run-in so the first pair returned is the exact requested frame (matches
    /// [`crate::decode::ZeroCopyStreamPairIter::seek`]).
    skip_until_s: Option<f64>,
    pump: DualPacketPump,
}

#[cfg(target_os = "macos")]
impl std::fmt::Debug for VtSharedDualStreamIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VtSharedDualStreamIter")
            .field("native", &(self.native_w, self.native_h))
            .field("swap_eyes", &self.swap_eyes)
            .field("frames_yielded", &self.frames_yielded)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "macos")]
impl VtSharedDualStreamIter {
    /// Open a dual-stream OSV and force VideoToolbox decode on both streams.
    /// Returns an error (so the caller can fall back to the CPU path) if there
    /// aren't two matching video streams or VT can't attach to either.
    pub fn new(path: &Path, swap_eyes: bool) -> Result<Self> {
        let demux = DualDemux::open(path)?;
        let mut decoders = Vec::with_capacity(2);
        for slot in 0..2 {
            let stream = demux.stream(slot);
            let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
                .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
            if !crate::decode::try_enable_videotoolbox_decode(&mut codec_ctx) {
                return Err(Error::Ffmpeg(format!(
                    "VT zero-copy OSV path requires VideoToolbox — setup failed on stream {slot}"
                )));
            }
            decoders.push(codec_ctx.decoder().video()
                .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?);
        }
        let (w0, h0) = (decoders[0].width(), decoders[0].height());
        let (w1, h1) = (decoders[1].width(), decoders[1].height());
        if (w0, h0) != (w1, h1) {
            return Err(Error::Ffmpeg(format!(
                "OSV VT streams disagree on dims: {w0}x{h0} vs {w1}x{h1}"
            )));
        }
        let fr = demux.stream(0).avg_frame_rate();
        let dt_s = if fr.numerator() > 0 {
            fr.denominator() as f64 / fr.numerator() as f64
        } else { 1.0 / 30.0 };
        Ok(Self {
            demux, decoders,
            native_w: w0, native_h: h0,
            swap_eyes, dt_s,
            frames_yielded: 0, skip_until_s: None,
            pump: DualPacketPump::default(),
        })
    }

    /// Native fisheye dims — the consumer downscales to the working res itself.
    pub fn eye_dims(&self) -> (u32, u32) { (self.native_w, self.native_h) }

    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let target_s = target_s.max(0.0);
        self.demux.seek(target_s)?;
        for d in &mut self.decoders { d.flush(); }
        self.pump.reset();
        self.frames_yielded = 0;
        self.skip_until_s = Some(target_s);
        Ok(())
    }

    /// Wrap a VT-decoded P010 frame's IOSurface as (Y: `R16Unorm`,
    /// UV: `Rg16Unorm`) plane textures aliasing the surface — the proven
    /// `ZeroCopyStreamPairIter` recipe (10-bit GoPro/OSV both produce P010).
    fn wrap_p010_planes(
        device: &wgpu::Device,
        frame: &ffmpeg_next::frame::Video,
    ) -> Result<(crate::interop_macos::IOSurfacePlaneTexture,
                 crate::interop_macos::IOSurfacePlaneTexture)> {
        use crate::interop_macos::{
            extract_iosurface_from_vt_frame, wgpu_texture_from_iosurface_plane,
            IOSurfaceNv12Descriptor, RetainedIOSurface,
        };
        let surf = extract_iosurface_from_vt_frame(frame)?;
        let desc = IOSurfaceNv12Descriptor::new(surf)?;
        let y_surf  = unsafe { RetainedIOSurface::retain(desc.surface.as_raw()) };
        let uv_surf = unsafe { RetainedIOSurface::retain(desc.surface.as_raw()) };
        let y = wgpu_texture_from_iosurface_plane(
            device, y_surf, 0,
            metal::MTLPixelFormat::R16Unorm, wgpu::TextureFormat::R16Unorm,
            desc.width, desc.height, "osv_vt_y")?;
        let uv = wgpu_texture_from_iosurface_plane(
            device, uv_surf, 1,
            metal::MTLPixelFormat::RG16Unorm, wgpu::TextureFormat::Rg16Unorm,
            desc.width / 2, desc.height / 2, "osv_vt_uv")?;
        drop(desc);
        Ok((y, uv))
    }

    /// Decode the next (s0, s1) frame pair, wrap each eye's P010 planes, apply
    /// the eye swap, and return them. Honours the precise-seek run-in discard.
    pub fn next_pair(&mut self, device: &wgpu::Device)
        -> Result<Option<VtSharedFisheyePair>>
    {
        // Per-stream staged packets + PTS-matched pairing (see DualPacketPump).
        let (f0, f1, pts_s) = loop {
            let Some(([f0, f1], pts_s)) = self.pump.pair_for(&mut self.demux, &mut self.decoders)
            else {
                return Ok(None);
            };
            // Precise-seek run-in: discard pairs before the target frame.
            if let Some(target) = self.skip_until_s {
                if pts_s < target - 0.5 * self.dt_s { continue; }
                self.skip_until_s = None;
            }
            break (f0, f1, pts_s);
        };

        let (s0_y, s0_uv) = Self::wrap_p010_planes(device, &f0)?;
        let (s1_y, s1_uv) = Self::wrap_p010_planes(device, &f1)?;
        self.frames_yielded += 1;
        // Eye mapping mirrors DualStreamFisheyeIter: swap → left = stream[1].
        let (left_y, left_uv, right_y, right_uv) = if self.swap_eyes {
            (s1_y, s1_uv, s0_y, s0_uv)
        } else {
            (s0_y, s0_uv, s1_y, s1_uv)
        };
        Ok(Some(VtSharedFisheyePair {
            left_y, left_uv, right_y, right_uv,
            native_w: self.native_w, native_h: self.native_h,
            pts_s,
        }))
    }
}

/// One VideoToolbox zero-copy frame from a GENERIC side-by-side source
/// (plain `.mp4`/`.mov`, `SourceKind::SbsFisheye`): the WHOLE
/// `2·eye_w × eye_h` frame's Y + UV planes wrapped as wgpu textures that
/// ALIAS the decoded IOSurface — P010 planes as `R16Unorm`/`Rg16Unorm`, or
/// NV12 planes as `R8Unorm`/`Rg8Unorm` for an 8-bit source. Consumers sample
/// each eye IN PLACE: the P010 kernels take the eye's x offset
/// (`FisheyeCalib::src_x0`) and clamp their taps to the eye rect, and the
/// preview's resolve does the same per eye. `yuv_range` carries the sample
/// encoding (depth + range) the kernels expand with.
/// macOS analogue of the Windows [`SharedSbsFrame`]. Deliberately NOT `Send`
/// (like [`VtSharedFisheyePair`]) — the IOSurface textures must not cross a
/// thread. Hold it alive until every kernel reading it has COMPLETED —
/// the preview retires frames through a queue; the export drops after a
/// compose that polls the device to idle.
#[cfg(target_os = "macos")]
pub struct VtSharedSbsFrame {
    pub frame_y:  crate::interop_macos::IOSurfacePlaneTexture,
    pub frame_uv: crate::interop_macos::IOSurfacePlaneTexture,
    /// WHOLE-frame (Y-plane) dims of the wrapped planes (both eyes).
    pub frame_w: u32,
    pub frame_h: u32,
    /// PER-EYE native dims (`frame_w / 2`, `frame_h`) — the eye rect the
    /// kernels sample (right eye at `src_x0 = eye_w`) and what the calib
    /// resolver wants.
    pub eye_w: u32,
    pub eye_h: u32,
    /// Presentation timestamp in seconds, `0.0` if unknown.
    pub pts_s: f64,
    /// Sample range expansion for these planes — `yuv_range_constants(depth,
    /// full_range)` of the source. Consumers copy it into the calib / resolve.
    pub yuv_range: [f32; 4],
    /// YCbCr→RGB coefficients for these planes — `yuv_matrix_constants` of
    /// the stream's colorspace tag (BT.2020 for the QooCam's HLG stream).
    pub yuv_mat: [f32; 4],
    /// How the two eyes sit in the frame; `eye_origin` gives each one's
    /// `(x0, y0)` for the kernels' `src_x0` / `src_y0`.
    pub layout: EyeLayout,
}

#[cfg(target_os = "macos")]
impl VtSharedSbsFrame {
    /// Origin of eye `idx` (0 = left, 1 = right) in the wrapped planes.
    pub fn eye_origin(&self, idx: u32) -> (u32, u32) {
        self.layout.eye_origin(idx, self.eye_w, self.eye_h)
    }
}

#[cfg(target_os = "macos")]
impl std::fmt::Debug for VtSharedSbsFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VtSharedSbsFrame")
            .field("frame", &(self.frame_w, self.frame_h))
            .field("eye", &(self.eye_w, self.eye_h))
            .field("pts_s", &self.pts_s)
            .finish_non_exhaustive()
    }
}

/// Single-stream VideoToolbox zero-copy iterator for GENERIC side-by-side
/// sources — [`VtSharedDualStreamIter`] collapsed to ONE stream the way
/// Windows' [`D3d11SharedSbsIter`] collapses `D3d11SharedStreamPairIter`.
///
/// Two deliberate differences from the Windows sibling:
///  * NO work-res downscale. VT hands back the native IOSurface and cannot
///    convert on the way out, so the box filter is the consumer's resolve —
///    `eye_dims()` reports NATIVE per-eye dims, same convention as
///    [`VtSharedDualStreamIter::eye_dims`].
///  * NO eye swap, same as Windows: the halves come out in frame order,
///    exactly like the CPU [`SbsFisheyeIter`] (whose constructor takes no
///    swap flag either), so the user toggle is applied exactly once,
///    downstream. Adding one here would double-apply it against the CPU
///    fallback.
///
/// Single-segment only — there is no segmented VT SBS chaining, so a merged
/// SBS clip must stay on the CPU iterator (the callers gate on that).
#[cfg(target_os = "macos")]
pub struct VtSharedSbsIter {
    ictx: ffmpeg_next::format::context::Input,
    video_idx: usize,
    decoder: ffmpeg_next::codec::decoder::Video,
    /// Native WHOLE-frame dims (`frame_w == 2 · eye_w`).
    frame_w: u32,
    frame_h: u32,
    /// Native PER-EYE dims.
    eye_w: u32,
    eye_h: u32,
    time_base_s: f64,
    /// Nominal frame duration (1/fps) for the precise-seek run-in window.
    dt_s: f64,
    frames_yielded: u32,
    /// Precise-seek state — `next_frame` decodes-and-discards the
    /// keyframe→target run-in so the first frame returned is the exact
    /// requested one (same contract as every other zero-copy iterator).
    skip_until_s: Option<f64>,
    /// Source luma depth: 8 → VT yields NV12 (wrapped R8/Rg8), 10 → P010.
    bit_depth: u8,
    /// `yuv_range_constants(bit_depth, color_range == JPEG)`.
    yuv_range: [f32; 4],
    /// `yuv_matrix_constants(colorspace is BT.2020)`.
    yuv_mat: [f32; 4],
    /// Side by side or stacked top/bottom.
    layout: EyeLayout,
}

#[cfg(target_os = "macos")]
impl std::fmt::Debug for VtSharedSbsIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VtSharedSbsIter")
            .field("video_idx", &self.video_idx)
            .field("frame", &(self.frame_w, self.frame_h))
            .field("eye", &(self.eye_w, self.eye_h))
            .field("frames_yielded", &self.frames_yielded)
            .finish_non_exhaustive()
    }
}

/// `av_pix_fmt_desc_get` for a raw `AVCodecParameters::format`, null when
/// the value is outside the enum's range. The bindgen enum is `#[repr(i32)]`,
/// so building it from an arbitrary `c_int` by transmute would be UB for any
/// non-discriminant; libavcodec only ever writes valid discriminants or
/// `AV_PIX_FMT_NONE` (−1), but the check costs nothing and makes the
/// transmute sound by construction.
fn pix_fmt_desc(fmt: i32) -> *const ffmpeg_next::ffi::AVPixFmtDescriptor {
    use ffmpeg_next::ffi::AVPixelFormat;
    if fmt < AVPixelFormat::AV_PIX_FMT_NONE as i32 || fmt >= AVPixelFormat::AV_PIX_FMT_NB as i32 {
        return std::ptr::null();
    }
    // SAFETY: range-checked above, so the transmute yields a valid discriminant.
    unsafe { ffmpeg_next::ffi::av_pix_fmt_desc_get(std::mem::transmute::<i32, AVPixelFormat>(fmt)) }
}

/// Luma bit depth of a stream, from `AVCodecParameters`.
///
/// `bits_per_raw_sample` is the obvious field but is frequently **0** even
/// after `avformat_find_stream_info` — a genuine `hvc1` Main10 clip muxed by
/// x265 reports 0, which is why this is not a one-liner. So fall back to the
/// pixel format, which the mov/mp4 demuxer fills from hvcC/avcC (`ffprobe`
/// prints it as `pix_fmt`) and which carries the real depth in its component
/// descriptor. Returns 0 only when BOTH are unknown — callers must treat that
/// as "not 10-bit", never guess.
fn codecpar_luma_depth(par: &ffmpeg_next::codec::Parameters) -> i32 {
    // SAFETY: read-only access to POD fields of AVCodecParameters, and
    // `av_pix_fmt_desc_get` on a value that came out of that struct (it
    // returns null for AV_PIX_FMT_NONE / out-of-range, which we check).
    unsafe {
        let p = &*par.as_ptr();
        if p.bits_per_raw_sample > 0 {
            return p.bits_per_raw_sample;
        }
        let desc = pix_fmt_desc(p.format);
        if desc.is_null() {
            return 0;
        }
        let d = &*desc;
        if d.nb_components == 0 { 0 } else { d.comp[0].depth }
    }
}

/// True when the stream's pixel format is 4:2:0 (chroma subsampled by two on
/// both axes) — the only layout the two-plane wrap and the half-res UV
/// sampling in the kernels are built for. Unknown format → false.
#[cfg(target_os = "macos")]
fn codecpar_is_420(par: &ffmpeg_next::codec::Parameters) -> bool {
    // SAFETY: read-only access to a POD field; `pix_fmt_desc` range-checks.
    unsafe {
        let desc = pix_fmt_desc((*par.as_ptr()).format);
        !desc.is_null() && (*desc).log2_chroma_w == 1 && (*desc).log2_chroma_h == 1
    }
}

#[cfg(target_os = "macos")]
impl VtSharedSbsIter {
    /// Open a generic SBS file and force VideoToolbox decode.
    ///
    /// Returns `Err` — so every caller falls back to the CPU
    /// [`SbsFisheyeIter`] with nothing consumed — when:
    ///  * there is no video stream;
    ///  * the codec is not H.264/HEVC. VT returns `p210le` (4:2:2) for ProRes
    ///    422 and `ayuv64le` for 4444, which breaks the half-res-UV
    ///    assumption baked into `p010_resolve_rgba16.wgsl`'s `uv_uv`;
    ///  * the source is not 8- or 10-bit 4:2:0. The plane wrap picks
    ///    R8/Rg8 vs R16/Rg16 from the depth and the kernels expand the range
    ///    from `yuv_range`, so both depths work; a 4:2:2 profile would come
    ///    out of VT as P210 (full-height chroma), which the half-height UV
    ///    geometry would render as garbage. See `codecpar_luma_depth` for
    ///    why the depth cannot just read `bits_per_raw_sample`; a depth of 0
    ///    (both sources unknown) is a REFUSAL because guessing is exactly
    ///    what produces silent garbage. `wrap_planes` re-checks the actual
    ///    surface (bytes per element, chroma plane height) on every frame;
    ///  * the frame width is not a multiple of 4, the height is odd, or a
    ///    dimension is zero (an odd eye width splits a chroma pair across the
    ///    seam; an odd height gives VT a ⌈h/2⌉-row chroma plane that the
    ///    per-frame 4:2:0 check in `wrap_planes` would then reject with no
    ///    CPU fallback left — refusing HERE is what makes it a fallback);
    ///  * VideoToolbox will not attach, or `VR180_NO_HW_DECODE` is set.
    ///
    /// Deliberately NOT gated on `VR180_SBS_VT`. That gate exists on
    /// [`SbsFisheyeIter`] because VT there is followed by an
    /// `av_hwframe_transfer_data` download that measured SLOWER than threaded
    /// software decode; this path has no download, so the trade does not
    /// apply. Do not remove the gate from `SbsFisheyeIter` either.
    pub fn new(path: &Path) -> Result<Self> {
        Self::new_with_layout(path, EyeLayout::SideBySide)
    }

    /// [`VtSharedSbsIter::new`] for either single-stream layout — stacked
    /// (top/bottom) frames are sampled in place too, the bottom eye at
    /// `src_y0 = eye_h`. The split axis must be a multiple of four so the
    /// seam never cuts a chroma pair (same reasoning as the width rule).
    pub fn new_with_layout(path: &Path, layout: EyeLayout) -> Result<Self> {
        ffmpeg_init();
        if std::env::var_os("VR180_NO_HW_DECODE").is_some() {
            return Err(Error::Ffmpeg(
                "VR180_NO_HW_DECODE set — VT zero-copy SBS path disabled".into()));
        }
        let ictx = ffmpeg_next::format::input(path)
            .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;
        // Largest video stream wins — same selection as `SbsFisheyeIter` and
        // `D3d11SharedSbsIter` (protects against thumbnail / data streams).
        let video = ictx
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
            .max_by_key(|s| {
                let p = s.parameters();
                unsafe {
                    let cp = &*p.as_ptr();
                    (cp.width as u64) * (cp.height as u64)
                }
            })
            .ok_or_else(|| Error::Ffmpeg("no video stream".into()))?;
        let video_idx = video.index();

        // ── Open-time refusals. BEFORE the VT attach, which replaces
        //    `decoder.format()` with VIDEOTOOLBOX and hides the source format.
        let par = video.parameters();
        if !matches!(
            par.id(),
            ffmpeg_next::codec::Id::H264 | ffmpeg_next::codec::Id::HEVC
        ) {
            return Err(Error::Ffmpeg(format!(
                "VT zero-copy SBS path is H.264/HEVC only; source is {:?} \
                 — falling back to the CPU iterator", par.id())));
        }
        let depth = codecpar_luma_depth(&par);
        if depth != 8 && depth != 10 {
            return Err(Error::Ffmpeg(format!(
                "VT zero-copy SBS path takes 8- or 10-bit 4:2:0; source luma \
                 depth is {depth} (0 = unknown) — falling back to the CPU iterator")));
        }
        if !codecpar_is_420(&par) {
            return Err(Error::Ffmpeg(
                "VT zero-copy SBS path takes 4:2:0 only (a 4:2:2 profile decodes to \
                 P210, full-height chroma) — falling back to the CPU iterator".into()));
        }
        // SAFETY: read-only access to a POD field of AVCodecParameters.
        let full_range = unsafe { (*par.as_ptr()).color_range }
            == ffmpeg_next::ffi::AVColorRange::AVCOL_RANGE_JPEG;
        let yuv_range = crate::gpu::yuv_range_constants(depth as u8, full_range);
        // SAFETY: read-only access to a POD field of AVCodecParameters.
        let bt2020 = matches!(unsafe { (*par.as_ptr()).color_space },
            ffmpeg_next::ffi::AVColorSpace::AVCOL_SPC_BT2020_NCL
            | ffmpeg_next::ffi::AVColorSpace::AVCOL_SPC_BT2020_CL);
        let yuv_mat = crate::gpu::yuv_matrix_constants(bt2020);

        let time_base = video.time_base();
        let time_base_s = time_base.numerator() as f64 / time_base.denominator().max(1) as f64;
        let fr = video.avg_frame_rate();
        let dt_s = if fr.numerator() > 0 {
            fr.denominator() as f64 / fr.numerator() as f64
        } else {
            1.0 / 30.0
        };

        let mut codec_ctx =
            ffmpeg_next::codec::context::Context::from_parameters(video.parameters())
                .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
        if !crate::decode::try_enable_videotoolbox_decode(&mut codec_ctx) {
            return Err(Error::Ffmpeg(
                "VT zero-copy SBS path requires VideoToolbox — setup failed".into()));
        }
        let decoder = codec_ctx.decoder().video()
            .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?;
        let (fw, fh) = (decoder.width(), decoder.height());
        // Width must be a multiple of FOUR, not two: each eye is sampled in
        // place from the shared 4:2:0 planes, so an odd eye width would put
        // the seam through the middle of a chroma pair that both eyes then
        // share — no clamp can make that column right for either eye.
        let splittable = match layout {
            EyeLayout::SideBySide => fw % 4 == 0 && fh % 2 == 0,
            EyeLayout::TopBottom => fh % 4 == 0 && fw % 2 == 0,
        };
        if !splittable || fw == 0 || fh == 0 {
            return Err(Error::Ffmpeg(format!(
                "{layout:?} frame {fw}x{fh} not splittable in place (the split axis must be a multiple of 4, the other even)")));
        }
        let (eye_w, eye_h) = layout.eye_dims(fw, fh);
        tracing::info!(
            "VtSharedSbsIter: {fw}x{fh} {layout:?} (native {eye_w}x{eye_h} per eye), \
             {depth}-bit {} range, {} matrix, VideoToolbox {} IOSurface zero-copy",
            if full_range { "full" } else { "limited" },
            if bt2020 { "BT.2020" } else { "BT.709" },
            if depth == 8 { "NV12" } else { "P010" });
        Ok(Self {
            ictx, video_idx, decoder,
            frame_w: fw, frame_h: fh,
            eye_w, eye_h,
            time_base_s, dt_s,
            frames_yielded: 0,
            skip_until_s: None,
            bit_depth: depth as u8,
            yuv_range,
            yuv_mat,
            layout,
        })
    }

    /// Native PER-EYE dims — same convention as
    /// [`VtSharedDualStreamIter::eye_dims`]; the consumer downscales itself.
    pub fn eye_dims(&self) -> (u32, u32) { (self.eye_w, self.eye_h) }
    /// Source luma depth the planes are wrapped at: 8 (NV12) or 10 (P010).
    pub fn bit_depth(&self) -> u8 { self.bit_depth }

    /// Native WHOLE-frame (Y-plane) dims of the decoded planes; diagnostics
    /// only — consumers work in per-eye dims (`eye_dims`) plus `src_x0`.
    pub fn frame_dims(&self) -> (u32, u32) { (self.frame_w, self.frame_h) }

    /// PRECISE seek — arms the run-in discard, like every zero-copy iterator.
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let target_s = target_s.max(0.0);
        let ts = (target_s * 1_000_000.0) as i64;
        self.ictx.seek(ts, ..ts)
            .map_err(|e| Error::Ffmpeg(format!("seek {target_s:.3}s: {e}")))?;
        self.decoder.flush();
        self.frames_yielded = 0;
        self.skip_until_s = Some(target_s);
        Ok(())
    }

    /// Wrap the decoded frame's two planes. Formats follow `bit_depth`; the
    /// surface is re-checked because `IOSurfaceNv12Descriptor::new` only
    /// validates `plane_count() == 2`, which NV12, P010 AND P210 all satisfy —
    /// a mismatch here would otherwise render garbage, never error.
    fn wrap_planes(
        &self,
        device: &wgpu::Device,
        frame: &ffmpeg_next::frame::Video,
    ) -> Result<(crate::interop_macos::IOSurfacePlaneTexture,
                 crate::interop_macos::IOSurfacePlaneTexture)> {
        use crate::interop_macos::{
            extract_iosurface_from_vt_frame, wgpu_texture_from_iosurface_plane,
            IOSurfaceNv12Descriptor, RetainedIOSurface,
        };
        let surf = extract_iosurface_from_vt_frame(frame)?;
        let desc = IOSurfaceNv12Descriptor::new(surf)?;
        let (bpe, mfy, wfy, mfuv, wfuv) = if self.bit_depth == 8 {
            (1usize, metal::MTLPixelFormat::R8Unorm, wgpu::TextureFormat::R8Unorm,
             metal::MTLPixelFormat::RG8Unorm, wgpu::TextureFormat::Rg8Unorm)
        } else {
            (2usize, metal::MTLPixelFormat::R16Unorm, wgpu::TextureFormat::R16Unorm,
             metal::MTLPixelFormat::RG16Unorm, wgpu::TextureFormat::Rg16Unorm)
        };
        let (got_bpe, uv_h) = (desc.surface.plane_bytes_per_element(0), desc.surface.plane_height(1) as u32);
        if got_bpe != bpe || uv_h * 2 != desc.height {
            return Err(Error::Ffmpeg(format!(
                "VT surface does not match the {}-bit 4:2:0 layout the wrap expects: \
                 {got_bpe} bytes/element, chroma plane {uv_h} rows for {} luma rows",
                self.bit_depth, desc.height)));
        }
        let y_surf  = unsafe { RetainedIOSurface::retain(desc.surface.as_raw()) };
        let uv_surf = unsafe { RetainedIOSurface::retain(desc.surface.as_raw()) };
        let y = wgpu_texture_from_iosurface_plane(
            device, y_surf, 0, mfy, wfy, desc.width, desc.height, "sbs_vt_y")?;
        let uv = wgpu_texture_from_iosurface_plane(
            device, uv_surf, 1, mfuv, wfuv, desc.width / 2, desc.height / 2, "sbs_vt_uv")?;
        drop(desc);
        Ok((y, uv))
    }

    /// Decode the next SBS frame and wrap its P010 planes. `Ok(None)` at EOF.
    /// Honours the precise-seek run-in — discarding BEFORE the wrap, so no
    /// IOSurface retain is taken against the decoder's surface pool for a
    /// frame that is thrown away.
    pub fn next_frame(&mut self, device: &wgpu::Device)
        -> Result<Option<VtSharedSbsFrame>>
    {
        let mut decoded = ffmpeg_next::frame::Video::empty();
        loop {
            let got = if self.decoder.receive_frame(&mut decoded).is_ok() {
                true
            } else {
                // Need more packets; drain at EOF.
                let mut got = false;
                loop {
                    let eof = match self.ictx.packets().next() {
                        Some((stream, packet)) => {
                            if stream.index() != self.video_idx { continue; }
                            let _ = self.decoder.send_packet(&packet);
                            if self.decoder.receive_frame(&mut decoded).is_ok() {
                                got = true;
                                break;
                            }
                            false
                        }
                        None => true,
                    };
                    if eof {
                        // A read ERROR reports as EOF too — never end the
                        // stream "cleanly" on one (see `demux_eof_or_error`).
                        demux_eof_or_error(&self.ictx, "zero-copy single-stream")?;
                        let _ = self.decoder.send_eof();
                        got = self.decoder.receive_frame(&mut decoded).is_ok();
                        break;
                    }
                }
                got
            };
            if !got { return Ok(None); }

            let pts_s = decoded.pts().unwrap_or(0) as f64 * self.time_base_s;
            // Precise-seek run-in: decode-and-discard WITHOUT wrapping.
            if let Some(target) = self.skip_until_s {
                if pts_s < target - 0.5 * self.dt_s { continue; }
                self.skip_until_s = None;
            }

            // A mid-stream resolution change would leave the wrapped
            // IOSurface at the NEW size while `frame_w`/`eye_w` still
            // describe the old one — every eye sub-rect the kernels clamp to
            // would be stale. Error out exactly like
            // `SbsFisheyeIter::repack_split` rather than silently sampling
            // the wrong eye rect.
            if decoded.width() != self.frame_w || decoded.height() != self.frame_h {
                return Err(Error::Ffmpeg(format!(
                    "SBS frame changed size mid-stream: expected {}x{}, got {}x{}",
                    self.frame_w, self.frame_h, decoded.width(), decoded.height())));
            }
            let (frame_y, frame_uv) = self.wrap_planes(device, &decoded)?;
            self.frames_yielded += 1;
            return Ok(Some(VtSharedSbsFrame {
                frame_y, frame_uv,
                frame_w: self.frame_w, frame_h: self.frame_h,
                eye_w: self.eye_w, eye_h: self.eye_h,
                pts_s,
                yuv_range: self.yuv_range,
                yuv_mat: self.yuv_mat,
                layout: self.layout,
            }));
        }
    }
}

/// Chains a merged OSV recording's segments through the VideoToolbox
/// zero-copy preview iterator — the macOS preview analog of the export's
/// segmented [`ZeroCopyDualStreamFisheyeIter`] (and of Windows'
/// `SegmentedD3d11SharedDualStreamIter`). Yielded `pts_s` is rebased onto
/// the GLOBAL clip timeline so stabilization-by-pts and the timeline stay
/// aligned across seams. Segment boundaries MUST come from the VIDEO
/// track's duration (`probe_video_duration_via_moov`) — the movie
/// duration's audio overhang shifts every post-seam frame onto the next
/// stab quat.
#[cfg(target_os = "macos")]
pub struct SegmentedVtSharedDualStreamIter {
    seg_paths: Vec<std::path::PathBuf>,
    /// Cumulative clip-time start of each segment (seconds).
    seg_start_s: Vec<f64>,
    total_dur_s: f64,
    cur_idx: usize,
    cur: VtSharedDualStreamIter,
    swap_eyes: bool,
    native: (u32, u32),
}

#[cfg(target_os = "macos")]
impl SegmentedVtSharedDualStreamIter {
    pub fn new(segments: &[std::path::PathBuf], swap_eyes: bool) -> Result<Self> {
        assert!(!segments.is_empty(), "segments must be non-empty");
        let mut seg_start_s = Vec::with_capacity(segments.len());
        let mut acc = 0.0_f64;
        for seg in segments {
            seg_start_s.push(acc);
            acc += crate::decode::probe_video_duration_via_moov(seg).ok()
                .or_else(|| crate::decode::probe_video(seg).ok().map(|p| p.duration_sec))
                .unwrap_or(0.0);
        }
        let cur = VtSharedDualStreamIter::new(&segments[0], swap_eyes)?;
        let native = cur.eye_dims();
        tracing::info!(
            "SegmentedVtSharedDualStreamIter: {} segment(s), {:.1}s total, native {}x{}",
            segments.len(), acc, native.0, native.1,
        );
        Ok(Self {
            seg_paths: segments.to_vec(),
            seg_start_s,
            total_dur_s: acc,
            cur_idx: 0,
            cur,
            swap_eyes,
            native,
        })
    }

    pub fn eye_dims(&self) -> (u32, u32) { self.native }

    fn open_segment(&mut self, idx: usize) -> Result<()> {
        let next = VtSharedDualStreamIter::new(&self.seg_paths[idx], self.swap_eyes)?;
        // Same stance as the export iter: refuse a mid-chain resolution
        // change rather than feeding the projector mismatched planes.
        let nd = next.eye_dims();
        if nd != self.native {
            return Err(crate::Error::Ffmpeg(format!(
                "segment {} native dims {}x{} != chain {}x{}",
                idx, nd.0, nd.1, self.native.0, self.native.1
            )));
        }
        self.cur = next;
        self.cur_idx = idx;
        Ok(())
    }

    /// Next pair with pts rebased local → global. Rolls into the next
    /// segment at EOF.
    pub fn next_pair(&mut self, device: &wgpu::Device)
        -> Result<Option<VtSharedFisheyePair>>
    {
        loop {
            if let Some(mut p) = self.cur.next_pair(device)? {
                p.pts_s += self.seg_start_s[self.cur_idx];
                return Ok(Some(p));
            }
            if self.cur_idx + 1 >= self.seg_paths.len() {
                return Ok(None);
            }
            let idx = self.cur_idx + 1;
            self.open_segment(idx)?;
        }
    }

    /// Global seek: map to (segment, local time), reopen if needed.
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let t = target_s.clamp(0.0, self.total_dur_s);
        let idx = self.seg_start_s.iter().rposition(|&s| s <= t).unwrap_or(0);
        if idx != self.cur_idx {
            self.open_segment(idx)?;
        }
        self.cur.seek(t - self.seg_start_s[idx])
    }
}

/// The macOS zero-copy fisheye preview's frame source: a segment-chained
/// dual-stream camera (`.osv`/`.insv`) or a single-stream generic SBS file.
/// One enum instead of a trait so the (inline, render-thread) preview loop
/// keeps a plain owned value. Mirror of the Windows [`ZcFisheyeSource`].
#[cfg(target_os = "macos")]
pub enum VtZcFisheyeSource {
    Dual(SegmentedVtSharedDualStreamIter),
    Sbs(VtSharedSbsIter),
}

#[cfg(target_os = "macos")]
impl VtZcFisheyeSource {
    /// Native PER-EYE dims for BOTH variants — so the consumer's working-res
    /// derivation, the calib resolver and `preview_out_dims` see exactly what
    /// they see for a dual-stream source today.
    /// Luma depth of the wrapped planes; dual-stream camera files are P010.
    pub fn bit_depth(&self) -> u8 {
        match self { Self::Dual(_) => 10, Self::Sbs(i) => i.bit_depth() }
    }
    pub fn eye_dims(&self) -> (u32, u32) {
        match self {
            Self::Dual(i) => i.eye_dims(),
            Self::Sbs(i) => i.eye_dims(),
        }
    }
    pub fn seek(&mut self, t: f64) -> Result<()> {
        match self {
            Self::Dual(i) => i.seek(t),
            Self::Sbs(i) => i.seek(t),
        }
    }
    /// Named `next_pair` so the preview loop's existing call sites are
    /// unchanged; an SBS source yields ONE whole-frame plane pair.
    pub fn next_pair(&mut self, device: &wgpu::Device)
        -> Result<Option<VtZcFisheyeFrame>>
    {
        match self {
            Self::Dual(i) => Ok(i.next_pair(device)?.map(VtZcFisheyeFrame::Pair)),
            Self::Sbs(i)  => Ok(i.next_frame(device)?.map(VtZcFisheyeFrame::Sbs)),
        }
    }
}

/// One frame from [`VtZcFisheyeSource`]. Deliberately NOT `Send`: both
/// variants alias a VideoToolbox IOSurface and must stay on the thread that
/// decoded them (see [`VtSharedFisheyePair`]).
#[cfg(target_os = "macos")]
pub enum VtZcFisheyeFrame {
    Pair(VtSharedFisheyePair),
    Sbs(VtSharedSbsFrame),
}

#[cfg(target_os = "macos")]
impl VtZcFisheyeFrame {
    /// Presentation timestamp, verbatim. Non-finite / negative values are the
    /// caller's cue to fall back to the pacing clock — keep that branch alive
    /// rather than normalising to 0.0 here: `stab_idx` → `absolute_frame_idx`
    /// → `timestamp_s` is what the zoom-still DetailCache keys on.
    pub fn pts_s(&self) -> f64 {
        match self {
            Self::Pair(p) => p.pts_s,
            Self::Sbs(f) => f.pts_s,
        }
    }
}

/// One GPU-resident EAC stream pair — the two GoPro `.360` HEVC streams
/// (s0, s4), each decoded P010 by `d3d11va`/NVDEC and converted to a
/// single-plane Rgba16Unorm D3D11 texture shared out as an NT handle. The
/// EAC cross assembly (`Device::rgba*_to_eac_cross`) reads BOTH streams to
/// build each lens's cross, so — unlike the OSV [`SharedFisheyePair`] —
/// these stay in STREAM order (s0/s4), not eye order; the lens→eye mapping
/// happens in the cross shader. Hold alive until the import + GPU read has
/// been submitted; dropping closes the NT handles.
#[cfg(target_os = "windows")]
pub struct SharedEacPair {
    pub s0: crate::interop_windows::D3d11SharedTexture,
    pub s4: crate::interop_windows::D3d11SharedTexture,
    /// EAC layout (stream/tile/cross dims), derived from the s0 stream.
    pub dims: vr180_core::eac::Dims,
    /// Presentation timestamp in seconds, `0.0` if unknown.
    pub pts_s: f64,
}

// SAFETY: identical reasoning to `SharedFisheyePair` — the COM interfaces are
// agile and the NT handles are process-global; we only import (Vulkan side)
// and CloseHandle on drop on the consuming thread, never D3D11 immediate-
// context calls. Moving across the decode→project thread boundary is sound.
#[cfg(target_os = "windows")]
unsafe impl Send for SharedEacPair {}

#[cfg(target_os = "windows")]
impl std::fmt::Debug for SharedEacPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedEacPair")
            .field("dims", &self.dims)
            .field("pts_s", &self.pts_s)
            .finish_non_exhaustive()
    }
}

/// A full converted side-by-side frame from [`D3d11SharedSbsIter`]: ONE
/// shared RGBA16 texture holding the whole `2·eye_w × eye_h` SBS frame at
/// native res. The consumer imports it once and splits the halves with two
/// GPU subregion copies (`gpu::Device::split_sbs_texture_16`) — cheaper and
/// simpler than a D3D11-side split into two shared textures.
#[cfg(target_os = "windows")]
pub struct SharedSbsFrame {
    pub tex: crate::interop_windows::D3d11SharedTexture,
    /// Native PER-EYE dims (frame is `2·eye_w × eye_h` side by side, or
    /// `eye_w × 2·eye_h` stacked).
    pub eye_w: u32,
    pub eye_h: u32,
    /// Presentation timestamp in seconds, `0.0` if unknown.
    pub pts_s: f64,
    /// Side by side or stacked — the consumer's split (`split_pair_texture_16`).
    pub layout: EyeLayout,
}

// SAFETY: identical reasoning to `SharedFisheyePair` — the COM interfaces are
// agile and the NT handle is process-global; the consuming thread only
// imports (Vulkan side) and CloseHandle on drop, never issues D3D11
// immediate-context calls. Moving across the decode→project boundary is sound.
#[cfg(target_os = "windows")]
unsafe impl Send for SharedSbsFrame {}

#[cfg(target_os = "windows")]
impl std::fmt::Debug for SharedSbsFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedSbsFrame")
            .field("eye_w", &self.eye_w)
            .field("eye_h", &self.eye_h)
            .field("pts_s", &self.pts_s)
            .finish_non_exhaustive()
    }
}

/// Windows zero-copy decoder for GENERIC side-by-side sources (plain
/// `.mp4`/`.mov`, `SourceKind::SbsFisheye`) — the single-stream sibling of
/// [`D3d11SharedStreamPairIter`]: `d3d11va` (NVDEC) decode, P010 → RGBA16
/// convert of the WHOLE SBS frame at native res on the D3D11 side, NT-share.
/// Same precise-seek run-in convention (`skip_until_s`). Requires 4:2:0
/// HW-decodable input (HEVC/H.264 8/10-bit — what cameras and our own
/// exports produce); anything else fails `new` and the caller falls back
/// to the portable path.
#[cfg(target_os = "windows")]
pub struct D3d11SharedSbsIter {
    ictx: ffmpeg_next::format::context::Input,
    video_idx: usize,
    decoder: ffmpeg_next::codec::decoder::Video,
    /// Native PER-EYE dims (decoded frame is `2·native_eye_w × native_eye_h`).
    native_eye_w: u32,
    native_eye_h: u32,
    /// Working (optionally downscaled) PER-EYE dims — what the shared frame
    /// actually holds, i.e. a `2·eye_w × eye_h` texture. The export asks for
    /// native (no downscale); the live preview asks for ~1280 like the
    /// dual-stream iterator, so the D3D11 convert also does the downscale.
    eye_w: u32,
    eye_h: u32,
    converter: Option<crate::interop_windows::P010Converter>,
    time_base_s: f64,
    dt_s: f64,
    /// Precise-seek run-in target — see `D3d11SharedStreamPairIter`.
    skip_until_s: Option<f64>,
    /// Stream `color_range == JPEG`; selects the expansion constants.
    full_range: bool,
    /// Stream `colorspace` is BT.2020: the converter applies the 2020 matrix
    /// (the QooCam's HLG stream); BT.709 otherwise.
    bt2020: bool,
    /// Side by side or stacked top/bottom.
    layout: EyeLayout,
}

#[cfg(target_os = "windows")]
impl std::fmt::Debug for D3d11SharedSbsIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3d11SharedSbsIter")
            .field("video_idx", &self.video_idx)
            .field("eye", &(self.eye_w, self.eye_h))
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "windows")]
impl D3d11SharedSbsIter {
    /// Native-resolution (no downscale) — what the export wants.
    pub fn new(path: &Path, adapter_luid: Option<[u8; 8]>) -> Result<Self> {
        Self::new_with_layout(path, u32::MAX, u32::MAX, adapter_luid, EyeLayout::SideBySide)
    }

    /// `work_w`/`work_h` are the PER-EYE working dims, clamped to native
    /// (same convention as [`D3d11SharedDualStreamIter::new`]): the D3D11
    /// P010→RGBA16 convert downscales to `2·work_w × work_h` so the live
    /// preview doesn't push full 8K frames through the projection.
    pub fn new_with_work(
        path: &Path,
        work_w: u32,
        work_h: u32,
        adapter_luid: Option<[u8; 8]>,
    ) -> Result<Self> {
        Self::new_with_layout(path, work_w, work_h, adapter_luid, EyeLayout::SideBySide)
    }

    /// [`D3d11SharedSbsIter::new_with_work`] for either single-stream
    /// layout: a stacked frame converts to `work_w × 2·work_h` and the
    /// consumer splits it top/bottom.
    pub fn new_with_layout(
        path: &Path,
        work_w: u32,
        work_h: u32,
        adapter_luid: Option<[u8; 8]>,
        layout: EyeLayout,
    ) -> Result<Self> {
        ffmpeg_init();
        let ictx = ffmpeg_next::format::input(path)
            .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;
        // Largest video stream wins — same selection as `SbsFisheyeIter`
        // (protects against thumbnail/data streams).
        let video = ictx
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
            .max_by_key(|s| {
                let p = s.parameters();
                unsafe {
                    let cp = &*p.as_ptr();
                    (cp.width as u64) * (cp.height as u64)
                }
            })
            .ok_or_else(|| Error::Ffmpeg("no video stream".into()))?;
        let video_idx = video.index();
        let time_base = video.time_base();
        let time_base_s = time_base.numerator() as f64 / time_base.denominator().max(1) as f64;
        let fr = video.avg_frame_rate();
        let dt_s = if fr.numerator() > 0 {
            fr.denominator() as f64 / fr.numerator() as f64
        } else {
            1.0 / 30.0
        };

        // Unlike the camera-specific iterators, this one is handed ARBITRARY
        // files, so the source's pixel format is not known in advance. Refuse
        // anything the D3D11 plane converter can't sample BEFORE committing:
        // every caller reads a successful constructor as "zero-copy is on" and
        // has no fallback left once frames start, so a format miss has to
        // decline here to reach the portable path.
        // The stream's range tag, read the same way the CPU `SbsFisheyeIter`
        // reads it, so a full-range clip expands identically on both paths.
        // SAFETY: read-only access to a POD field of AVCodecParameters.
        let full_range = unsafe { (*video.parameters().as_ptr()).color_range }
            == ffmpeg_next::ffi::AVColorRange::AVCOL_RANGE_JPEG;
        // The matrix tag too, the same choice the CPU path makes for swscale.
        // SAFETY: read-only access to a POD field of AVCodecParameters.
        let bt2020 = matches!(unsafe { (*video.parameters().as_ptr()).color_space },
            ffmpeg_next::ffi::AVColorSpace::AVCOL_SPC_BT2020_NCL
            | ffmpeg_next::ffi::AVColorSpace::AVCOL_SPC_BT2020_CL);
        let src_pix_fmt = unsafe { (*video.parameters().as_ptr()).format };
        if !crate::interop_windows::hw_convert_supports_pix_fmt(src_pix_fmt) {
            return Err(Error::Ffmpeg(format!(
                "zero-copy SBS path: source pixel format {src_pix_fmt} is not an \
                 NV12/P010-convertible layout — using the portable path")));
        }

        let mut codec_ctx =
            ffmpeg_next::codec::context::Context::from_parameters(video.parameters())
                .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
        // One stream here, so budget one decoder. Same per-adapter attach as
        // the dual-stream arms: this frame is imported into Vulkan, so the
        // decoder has to sit on the wgpu adapter.
        crate::decode::enable_d3d11va_decode_on_adapter(&mut codec_ctx, adapter_luid, 1)?;
        let decoder = codec_ctx.decoder().video()
            .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?;
        let (fw, fh) = (decoder.width(), decoder.height());
        if !layout.split_axis_ok(fw, fh) || fw == 0 || fh == 0 {
            return Err(Error::Ffmpeg(format!(
                "{layout:?} frame {fw}x{fh} not splittable (the split axis must be even)")));
        }
        let (native_eye_w, native_eye_h) = layout.eye_dims(fw, fh);
        let eye_w = work_w.clamp(2, native_eye_w);
        let eye_h = work_h.clamp(2, native_eye_h);
        tracing::info!(
            "D3d11SharedSbsIter: {fw}x{fh} {layout:?} (native {native_eye_w}x{native_eye_h} \
             per eye → work {eye_w}x{eye_h}), d3d11va → RGBA16, {} range, {} matrix",
            if full_range { "full" } else { "limited" },
            if bt2020 { "BT.2020" } else { "BT.709" });
        Ok(Self {
            ictx, video_idx, decoder,
            native_eye_w, native_eye_h,
            eye_w, eye_h,
            converter: None,
            time_base_s, dt_s,
            skip_until_s: None,
            full_range,
            bt2020,
            layout,
        })
    }

    /// Working (possibly downscaled) per-eye dims — what `next_frame` yields.
    pub fn eye_dims(&self) -> (u32, u32) { (self.eye_w, self.eye_h) }
    /// Native decoded per-eye dims (before any downscale).
    pub fn native_dims(&self) -> (u32, u32) { (self.native_eye_w, self.native_eye_h) }

    /// PRECISE seek — see [`D3d11SharedStreamPairIter::seek`].
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let target_s = target_s.max(0.0);
        let ts = (target_s * 1_000_000.0) as i64;
        self.ictx.seek(ts, ..ts)
            .map_err(|e| Error::Ffmpeg(format!("seek {target_s:.3}s: {e}")))?;
        self.decoder.flush();
        self.skip_until_s = Some(target_s);
        Ok(())
    }

    /// Pull the next GPU-resident full-SBS frame. `Ok(None)` at EOF.
    pub fn next_frame(&mut self) -> Result<Option<SharedSbsFrame>> {
        let mut decoded = ffmpeg_next::frame::Video::empty();
        loop {
            let got = if self.decoder.receive_frame(&mut decoded).is_ok() {
                true
            } else {
                // Need more packets; drain at EOF.
                let mut got = false;
                loop {
                    let eof = match self.ictx.packets().next() {
                        Some((stream, packet)) => {
                            if stream.index() != self.video_idx { continue; }
                            let _ = self.decoder.send_packet(&packet);
                            if self.decoder.receive_frame(&mut decoded).is_ok() {
                                got = true;
                                break;
                            }
                            false
                        }
                        None => true,
                    };
                    if eof {
                        // A read ERROR reports as EOF too — never end the
                        // stream "cleanly" on one (see `demux_eof_or_error`).
                        demux_eof_or_error(&self.ictx, "zero-copy single-stream")?;
                        let _ = self.decoder.send_eof();
                        got = self.decoder.receive_frame(&mut decoded).is_ok();
                        break;
                    }
                }
                got
            };
            if !got { return Ok(None); }

            let pts_s = decoded.pts().unwrap_or(0) as f64 * self.time_base_s;
            // Precise-seek run-in: decode-and-discard WITHOUT the convert.
            if let Some(target) = self.skip_until_s {
                if pts_s < target - 0.5 * self.dt_s { continue; }
                self.skip_until_s = None;
            }

            let (full_w, full_h) = match self.layout {
                EyeLayout::SideBySide => (self.eye_w * 2, self.eye_h),
                EyeLayout::TopBottom => (self.eye_w, self.eye_h * 2),
            };
            let tex = unsafe {
                crate::interop_windows::share_eye_converted(
                    &decoded, &mut self.converter, full_w, full_h,
                    self.full_range, self.bt2020)
            }
            .ok_or_else(|| Error::Ffmpeg("zero-copy SBS: convert failed".into()))?;
            // Fence the decode+convert before handing the texture to the
            // importer — same contract as the dual-stream / EAC iterators.
            // Without it the consumer can import and sample memory the D3D11
            // GPU has not finished writing (reads as black / torn).
            unsafe { tex.wait_gpu_idle(); }
            return Ok(Some(SharedSbsFrame {
                tex, eye_w: self.eye_w, eye_h: self.eye_h, pts_s, layout: self.layout,
            }));
        }
    }
}

/// The zero-copy fisheye export arm's frame source: dual-stream cameras
/// (`.osv`/`.insv`, segment-chained) or a generic single-stream SBS file.
/// One enum instead of a trait so the arm's decode thread stays a plain
/// owned value.
#[cfg(target_os = "windows")]
pub enum ZcFisheyeSource {
    Dual(SegmentedD3d11SharedDualStreamIter),
    Sbs(D3d11SharedSbsIter),
}

#[cfg(target_os = "windows")]
impl ZcFisheyeSource {
    pub fn eye_dims(&self) -> (u32, u32) {
        match self {
            Self::Dual(i) => i.eye_dims(),
            Self::Sbs(i) => i.eye_dims(),
        }
    }
    pub fn native_dims(&self) -> (u32, u32) {
        match self {
            Self::Dual(i) => i.native_dims(),
            Self::Sbs(i) => i.native_dims(),
        }
    }
    pub fn seek(&mut self, t: f64) -> Result<()> {
        match self {
            Self::Dual(i) => i.seek(t),
            Self::Sbs(i) => i.seek(t),
        }
    }
    pub fn next(&mut self) -> Result<Option<ZcFisheyeFrame>> {
        match self {
            Self::Dual(i) => Ok(i.next_pair()?.map(ZcFisheyeFrame::Pair)),
            Self::Sbs(i) => Ok(i.next_frame()?.map(ZcFisheyeFrame::Sbs)),
        }
    }
}

/// One frame from [`ZcFisheyeSource`].
#[cfg(target_os = "windows")]
#[derive(Debug)]
pub enum ZcFisheyeFrame {
    Pair(SharedFisheyePair),
    Sbs(SharedSbsFrame),
}

#[cfg(target_os = "windows")]
impl ZcFisheyeFrame {
    pub fn pts_s(&self) -> f64 {
        match self {
            Self::Pair(p) => p.pts_s,
            Self::Sbs(f) => f.pts_s,
        }
    }
}

/// Windows zero-copy EAC decoder — the GoPro `.360` analog of
/// [`D3d11SharedDualStreamIter`]. Decodes both EAC HEVC streams with
/// `d3d11va` (NVDEC), converts each P010 frame to single-plane Rgba16Unorm
/// at NATIVE stream resolution (the cross assembly indexes exact stream
/// pixels, so there is NO downscale), shares each as an NT-handle texture,
/// and yields [`SharedEacPair`]s. No CPU download, no swscale, no CPU
/// `assemble_lens_*`. Returns an error from `new` (so the caller can fall
/// back to the CPU `StreamPairIter` path) if there aren't two video streams,
/// they disagree on dims, the width isn't a valid EAC layout, or `d3d11va`
/// can't attach.
#[cfg(target_os = "windows")]
pub struct D3d11SharedStreamPairIter {
    ictx: ffmpeg_next::format::context::Input,
    video_indices: [usize; 2],
    decoders: Vec<ffmpeg_next::codec::decoder::Video>,
    dims: vr180_core::eac::Dims,
    /// One converter per stream (each stream decodes on its own d3d11va
    /// device), built lazily on the first frame.
    converters: [Option<crate::interop_windows::P010Converter>; 2],
    frames_yielded: u32,
    time_base_s: f64,
    /// Nominal frame duration (1 / avg_frame_rate), for the precise-seek
    /// run-in window.
    dt_s: f64,
    /// PRECISE-seek state — mirrors `ZeroCopyStreamPairIter::skip_until_s`.
    /// After `seek(t)` the container lands on the keyframe ≤ t; `next_pair`
    /// decodes-and-discards the keyframe→target run-in (WITHOUT the expensive
    /// P010→RGBA convert) so the first pair RETURNED is the exact target frame.
    /// Without this, the consumer's stab/RS index `round(t/dt)+n` is off by up
    /// to a GOP after every scrub and the stabilization visibly fights the
    /// content (the preview shakes).
    skip_until_s: Option<f64>,
    /// The streams' range tag (`decode::stream_full_range`): selects the
    /// converter's expansion constants, as in `D3d11SharedSbsIter`. A GoPro
    /// `.360` is tagged full range, and is.
    full_range: bool,
}

#[cfg(target_os = "windows")]
impl std::fmt::Debug for D3d11SharedStreamPairIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3d11SharedStreamPairIter")
            .field("video_indices", &self.video_indices)
            .field("dims", &self.dims)
            .field("frames_yielded", &self.frames_yielded)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "windows")]
impl D3d11SharedStreamPairIter {
    /// Open a GoPro `.360` and enable `d3d11va` HEVC decode on both EAC
    /// streams. The two video streams (s0, s4) are the first two video
    /// tracks — same selection as `StreamPairIter` / the macOS
    /// `ZeroCopyStreamPairIter`.
    pub fn new(path: &Path, adapter_luid: Option<[u8; 8]>) -> Result<Self> {
        ffmpeg_init();
        let ictx = ffmpeg_next::format::input(path)
            .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;
        let video_indices: Vec<usize> = ictx
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
            .map(|s| s.index())
            .take(2)
            .collect();
        if video_indices.len() < 2 {
            return Err(Error::Ffmpeg(format!(
                "expected 2 video streams (.360 EAC), found {}",
                video_indices.len()
            )));
        }
        let video_indices = [video_indices[0], video_indices[1]];
        let mut decoders = Vec::with_capacity(2);
        for &idx in video_indices.iter() {
            let stream = ictx.stream(idx).unwrap();
            let mut codec_ctx =
                ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
                    .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
            crate::decode::enable_d3d11va_decode_on_adapter(&mut codec_ctx, adapter_luid, 2)?;
            decoders.push(
                codec_ctx.decoder().video()
                    .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?,
            );
        }
        let (w0, h0) = (decoders[0].width(), decoders[0].height());
        let (w1, h1) = (decoders[1].width(), decoders[1].height());
        if (w0, h0) != (w1, h1) {
            return Err(Error::Ffmpeg(format!(
                "EAC zero-copy streams disagree on dims: {w0}x{h0} vs {w1}x{h1}"
            )));
        }
        let dims = vr180_core::eac::Dims::new(w0, h0);
        if !dims.is_valid() {
            return Err(Error::Ffmpeg(format!(
                "EAC zero-copy: stream width {w0} not a valid EAC layout"
            )));
        }
        let s0_stream = ictx.stream(video_indices[0]).unwrap();
        // The same question the portable `StreamPairIter` and the macOS
        // iterator ask, so that the arms cannot differ in range.
        let full_range = crate::decode::stream_full_range(&s0_stream);
        let time_base = s0_stream.time_base();
        let time_base_s = time_base.numerator() as f64 / time_base.denominator().max(1) as f64;
        let fr = s0_stream.avg_frame_rate();
        let dt_s = if fr.numerator() > 0 {
            fr.denominator() as f64 / fr.numerator() as f64
        } else {
            1.0 / 30.0
        };
        tracing::info!(
            "D3d11SharedStreamPairIter: EAC streams {:?}, native {}x{}, cross_w={} \
             (D3D11 P010→RGBA16, no downscale)",
            video_indices, w0, h0, dims.cross_w()
        );
        Ok(Self {
            ictx, video_indices, decoders, dims,
            converters: [None, None],
            frames_yielded: 0,
            time_base_s,
            dt_s,
            skip_until_s: None,
            full_range,
        })
    }

    pub fn dims(&self) -> vr180_core::eac::Dims { self.dims }
    pub fn native_dims(&self) -> (u32, u32) { (self.dims.stream_w, self.dims.stream_h) }

    /// PRECISE seek: the next `next_pair` returns the frame AT `target_s`
    /// (±½ frame). `av_seek_frame` lands on the keyframe ≤ target; arming
    /// `skip_until_s` makes `next_pair` decode-and-discard the keyframe→target
    /// run-in before returning, so the consumer's frame-index-keyed stab/RS
    /// stays aligned after a scrub (otherwise the preview shakes — see the
    /// `skip_until_s` field doc and `ZeroCopyStreamPairIter::seek`).
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let target_s = target_s.max(0.0);
        let ts = (target_s * 1_000_000.0) as i64;
        self.ictx.seek(ts, ..ts)
            .map_err(|e| Error::Ffmpeg(format!("seek {target_s:.3}s: {e}")))?;
        for d in &mut self.decoders { d.flush(); }
        self.frames_yielded = 0;
        self.skip_until_s = Some(target_s);
        Ok(())
    }

    /// Pull the next GPU-resident `(s0, s4)` pair. Decodes one frame from
    /// each stream (held simultaneously), converts + shares each at native
    /// res, then releases the source frames. Returns `Ok(None)` at EOF.
    pub fn next_pair(&mut self) -> Result<Option<SharedEacPair>> {
        // Outer loop so a precise-seek run-in pair can be decoded+dropped and
        // the next pair pulled, all without converting/sharing the discards.
        loop {
            let mut frames: [Option<(ffmpeg_next::frame::Video, i64)>; 2] = [None, None];
            let mut decoded = ffmpeg_next::frame::Video::empty();

            // Drain any pre-buffered frames first.
            for pos in 0..2 {
                if frames[pos].is_some() { continue; }
                if self.decoders[pos].receive_frame(&mut decoded).is_ok() {
                    let pts = decoded.pts().unwrap_or(0);
                    frames[pos] = Some((
                        std::mem::replace(&mut decoded, ffmpeg_next::frame::Video::empty()),
                        pts,
                    ));
                }
            }

            if frames.iter().any(|f| f.is_none()) {
                loop {
                    let (stream, packet) = match self.ictx.packets().next() {
                        Some(x) => x,
                        None => break,
                    };
                    let pos = match self.video_indices.iter().position(|&i| i == stream.index()) {
                        Some(p) => p,
                        None => continue,
                    };
                    // Feed every packet to its decoder even if that stream's
                    // frame is already in hand, so the decoders stay in lockstep.
                    if self.decoders[pos].send_packet(&packet).is_err() { continue; }
                    if frames[pos].is_none()
                        && self.decoders[pos].receive_frame(&mut decoded).is_ok()
                    {
                        let pts = decoded.pts().unwrap_or(0);
                        frames[pos] = Some((
                            std::mem::replace(&mut decoded, ffmpeg_next::frame::Video::empty()),
                            pts,
                        ));
                    }
                    if frames.iter().all(|f| f.is_some()) { break; }
                }
            }

            if frames.iter().any(|f| f.is_none()) {
                // The demuxer ran out before both eyes arrived — a read ERROR
                // reports as EOF too (see `demux_eof_or_error`).
                demux_eof_or_error(&self.ictx, "zero-copy EAC")?;
            }
            let (Some((f0, pts0)), Some((f4, _pts4))) = (frames[0].take(), frames[1].take()) else {
                return Ok(None);
            };
            let pts_s = pts0 as f64 * self.time_base_s;

            // Precise-seek run-in: drop pairs before the target WITHOUT the
            // expensive P010→RGBA convert — only the target frame is converted.
            // (Same convention as `ZeroCopyStreamPairIter`; keeps the consumer's
            // stab/RS frame index aligned after a scrub so the preview doesn't
            // shake.)
            if let Some(target) = self.skip_until_s {
                if pts_s < target - 0.5 * self.dt_s {
                    drop(f0);
                    drop(f4);
                    continue;
                }
                self.skip_until_s = None;
            }

            // Convert each stream P010 → shareable single-plane Rgba16Unorm at
            // NATIVE res (D3D11-side BT.709 YCbCr→RGB, no downscale), then NT
            // share. After this the source frames can drop.
            let (nw, nh) = (self.dims.stream_w, self.dims.stream_h);
            let full_range = self.full_range;
            let s0 = unsafe {
                crate::interop_windows::share_eye_converted(&f0, &mut self.converters[0], nw, nh, full_range, false)
            }
            .ok_or_else(|| Error::Ffmpeg("zero-copy EAC: convert s0 failed".into()))?;
            let s4 = unsafe {
                crate::interop_windows::share_eye_converted(&f4, &mut self.converters[1], nw, nh, full_range, false)
            }
            .ok_or_else(|| Error::Ffmpeg("zero-copy EAC: convert s4 failed".into()))?;
            // Both stream converts were submitted on their own d3d11va devices
            // with no intervening fence (concurrent on the GPU). Fence both
            // before handing off — the importer must see completed pixels.
            unsafe { s0.wait_gpu_idle(); s4.wait_gpu_idle(); }
            drop(f0);
            drop(f4);

            self.frames_yielded += 1;
            return Ok(Some(SharedEacPair { s0, s4, dims: self.dims, pts_s }));
        }
    }
}

/// Windows zero-copy counterpart to [`crate::decode::SegmentedStreamPairIter`]
/// — chains GoPro `.360` segments (a long recording GoPro splits into
/// GS01…/GS02…/…) through [`D3d11SharedStreamPairIter`], so a merged clip
/// previews on the fast NVDEC→D3D11→Vulkan path instead of falling back to the
/// CPU-assemble path. Single-element passthrough. Yielded pts are GLOBALIZED to
/// clip time (segment start + local pts) so the consumer's frame-index-keyed
/// stab/RS stays continuous across segment boundaries.
#[cfg(target_os = "windows")]
pub struct SegmentedD3d11SharedStreamPairIter {
    segments: Vec<std::path::PathBuf>,
    seg_start_s: Vec<f64>,
    total_dur_s: f64,
    cur_idx: usize,
    cur: D3d11SharedStreamPairIter,
    adapter_luid: Option<[u8; 8]>,
}

#[cfg(target_os = "windows")]
impl std::fmt::Debug for SegmentedD3d11SharedStreamPairIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentedD3d11SharedStreamPairIter")
            .field("segments", &self.segments.len())
            .field("cur_idx", &self.cur_idx)
            .field("total_dur_s", &self.total_dur_s)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "windows")]
impl SegmentedD3d11SharedStreamPairIter {
    pub fn new(segments: &[std::path::PathBuf], adapter_luid: Option<[u8; 8]>) -> Result<Self> {
        assert!(!segments.is_empty(), "segments must be non-empty");
        let mut seg_start_s = Vec::with_capacity(segments.len());
        let mut acc = 0.0_f64;
        for seg in segments {
            seg_start_s.push(acc);
            // VIDEO-track duration (not mvhd/ffmpeg movie duration): the
            // seam boundary feeds the pts rebase AND the stab quat index —
            // an audio overhang here lags stabilization by a frame past
            // every seam. Frame-exact by construction.
            acc += crate::decode::probe_video_duration_via_moov(seg).ok()
                .or_else(|| crate::decode::probe_video(seg).ok().map(|p| p.duration_sec))
                .unwrap_or(0.0);
        }
        let cur = D3d11SharedStreamPairIter::new(&segments[0], adapter_luid)?;
        tracing::info!(
            "SegmentedD3d11SharedStreamPairIter: {} segment(s), {:.1}s total",
            segments.len(), acc,
        );
        Ok(Self {
            adapter_luid,
            segments: segments.to_vec(),
            seg_start_s, total_dur_s: acc, cur_idx: 0, cur,
        })
    }

    pub fn dims(&self) -> vr180_core::eac::Dims { self.cur.dims() }
    pub fn native_dims(&self) -> (u32, u32) { self.cur.native_dims() }
    pub fn total_duration_s(&self) -> f64 { self.total_dur_s }

    /// PRECISE seek to a GLOBAL clip time: map to the owning segment + local
    /// time, (re)open that segment, and precise-seek within it.
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let t = target_s.clamp(0.0, self.total_dur_s);
        let idx = self.seg_start_s.iter().rposition(|&s| s <= t).unwrap_or(0);
        if idx != self.cur_idx {
            self.cur = D3d11SharedStreamPairIter::new(&self.segments[idx], self.adapter_luid)?;
            self.cur_idx = idx;
        }
        self.cur.seek(t - self.seg_start_s[idx])
    }

    pub fn next_pair(&mut self) -> Result<Option<SharedEacPair>> {
        loop {
            if let Some(mut p) = self.cur.next_pair()? {
                // Segment-local → global clip time.
                p.pts_s += self.seg_start_s[self.cur_idx];
                return Ok(Some(p));
            }
            if self.cur_idx + 1 >= self.segments.len() {
                return Ok(None);
            }
            self.cur_idx += 1;
            self.cur = D3d11SharedStreamPairIter::new(&self.segments[self.cur_idx], self.adapter_luid)?;
        }
    }
}

/// Segment-chaining wrapper around [`D3d11SharedDualStreamIter`] — the OSV
/// analog of [`SegmentedD3d11SharedStreamPairIter`]. A merged (auto-merge)
/// DJI recording's `.osv` parts play as ONE continuous zero-copy stream:
/// yielded pts are rebased onto the global clip timeline (so stab-by-pts,
/// trim and the per-frame IMU index — `parse_multi` concatenates quats
/// across segments — stay aligned across seams), EOF rolls over to the next
/// segment transparently, and seek maps a global time to the owning
/// segment. One entry behaves exactly like the plain iterator. Before this,
/// merged recordings were gated OFF the Windows GPU-resident/zero-copy
/// export arms (2 fps portable loop vs ~35 fps) and the zero-copy preview
/// froze past segment 0.
#[cfg(target_os = "windows")]
pub struct SegmentedD3d11SharedDualStreamIter {
    segments: Vec<std::path::PathBuf>,
    seg_start_s: Vec<f64>,
    total_dur_s: f64,
    cur_idx: usize,
    cur: D3d11SharedDualStreamIter,
    // Re-open parameters for the next segment (same convert/downscale).
    swap_eyes: bool,
    work_w: u32,
    work_h: u32,
    adapter_luid: Option<[u8; 8]>,
}

#[cfg(target_os = "windows")]
impl std::fmt::Debug for SegmentedD3d11SharedDualStreamIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentedD3d11SharedDualStreamIter")
            .field("segments", &self.segments.len())
            .field("cur_idx", &self.cur_idx)
            .field("total_dur_s", &self.total_dur_s)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "windows")]
impl SegmentedD3d11SharedDualStreamIter {
    pub fn new(
        segments: &[std::path::PathBuf],
        swap_eyes: bool,
        work_w: u32,
        work_h: u32,
        adapter_luid: Option<[u8; 8]>,
    ) -> Result<Self> {
        assert!(!segments.is_empty(), "segments must be non-empty");
        let mut seg_start_s = Vec::with_capacity(segments.len());
        let mut acc = 0.0_f64;
        for seg in segments {
            seg_start_s.push(acc);
            // VIDEO-track duration (not mvhd/ffmpeg movie duration): the
            // seam boundary feeds the pts rebase AND the stab quat index —
            // an audio overhang here lags stabilization by a frame past
            // every seam. Frame-exact by construction.
            acc += crate::decode::probe_video_duration_via_moov(seg).ok()
                .or_else(|| crate::decode::probe_video(seg).ok().map(|p| p.duration_sec))
                .unwrap_or(0.0);
        }
        let cur = D3d11SharedDualStreamIter::new(&segments[0], swap_eyes, work_w, work_h, adapter_luid)?;
        tracing::info!(
            "SegmentedD3d11SharedDualStreamIter: {} segment(s), {:.1}s total",
            segments.len(), acc,
        );
        Ok(Self {
            segments: segments.to_vec(),
            seg_start_s, total_dur_s: acc, cur_idx: 0, cur,
            swap_eyes, work_w, work_h, adapter_luid,
        })
    }

    pub fn eye_dims(&self) -> (u32, u32) { self.cur.eye_dims() }
    pub fn native_dims(&self) -> (u32, u32) { self.cur.native_dims() }
    pub fn total_duration_s(&self) -> f64 { self.total_dur_s }

    fn open_segment(&self, idx: usize) -> Result<D3d11SharedDualStreamIter> {
        D3d11SharedDualStreamIter::new(
            &self.segments[idx], self.swap_eyes, self.work_w, self.work_h, self.adapter_luid)
    }

    /// PRECISE seek to a GLOBAL clip time: map to the owning segment + local
    /// time, (re)open that segment, and precise-seek within it.
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        // If every per-segment probe failed (total 0), don't clamp the
        // target to 0 — pass it through like the plain iterator would.
        let t = if self.total_dur_s > 0.0 {
            target_s.clamp(0.0, self.total_dur_s)
        } else {
            target_s.max(0.0)
        };
        let idx = self.seg_start_s.iter().rposition(|&s| s <= t).unwrap_or(0);
        if idx != self.cur_idx {
            self.cur = self.open_segment(idx)?;
            self.cur_idx = idx;
        }
        self.cur.seek(t - self.seg_start_s[idx])
    }

    pub fn next_pair(&mut self) -> Result<Option<SharedFisheyePair>> {
        loop {
            if let Some(mut p) = self.cur.next_pair()? {
                // Segment-local → global clip time.
                p.pts_s += self.seg_start_s[self.cur_idx];
                return Ok(Some(p));
            }
            if self.cur_idx + 1 >= self.segments.len() {
                return Ok(None);
            }
            self.cur_idx += 1;
            let expect = self.cur.native_dims();
            self.cur = self.open_segment(self.cur_idx)?;
            // Downstream textures/calib are sized off segment 0 — a chain
            // with mismatched native dims would render garbage. Real DJI
            // chains never differ; warn loudly if one somehow does (same
            // stance as the macOS zero-copy iter's reopen).
            if self.cur.native_dims() != expect {
                tracing::warn!(
                    "segmented OSV: segment {} native dims {:?} != {:?} — \
                     output may be wrong",
                    self.cur_idx, self.cur.native_dims(), expect);
            }
        }
    }
}

// ── Zero-copy dual-stream (macOS only) ─────────────────────────────
//
// Mirrors the GoPro `ZeroCopyStreamPairIter` in decode.rs, but for the
// fisheye dual-stream layout (OSV / dual-camera). Instead of yielding
// (RGBA8 left, RGBA8 right) Vec<u8>s — which requires
// `av_hwframe_transfer_data` → swscale P010LE → RGBA64LE → CPU→GPU
// upload (~840 MB/frame at native OSV res) — this iterator wraps each
// VideoToolbox-decoded CVPixelBuffer's two planes (Y at full res, UV
// at half res) as wgpu textures via the IOSurface bridge. Downstream
// consumers (the export's plane-sourced projection, `EyePicture::Planes`)
// read the planes directly and do YCbCr→RGB inline in the projection
// shader.
//
// Used by `fisheye_export.rs` when running 10-bit OSV export on macOS
// with VideoToolbox encode active. Preview still uses
// `DualStreamFisheyeIter` because the egui texture path expects RGBA.

/// One zero-copy fisheye pair — four `IOSurfacePlaneTexture`s
/// (Y + UV for each eye). Hold onto the returned struct while the
/// projection dispatch is in flight; dropping it releases the
/// IOSurface retains.
#[cfg(target_os = "macos")]
pub struct ZeroCopyFisheyePair {
    pub left_y:  crate::interop_macos::IOSurfacePlaneTexture,
    pub left_uv: crate::interop_macos::IOSurfacePlaneTexture,
    pub right_y: crate::interop_macos::IOSurfacePlaneTexture,
    pub right_uv: crate::interop_macos::IOSurfacePlaneTexture,
    /// Native fisheye dims (matches the Y plane). Calibration MUST be
    /// resolved against these.
    pub eye_w: u32,
    pub eye_h: u32,
    /// Presentation timestamp in seconds, `0.0` if unknown.
    pub pts_s: f64,
}

#[cfg(target_os = "macos")]
pub struct ZeroCopyDualStreamFisheyeIter {
    demux: DualDemux,
    decoders: Vec<ffmpeg_next::codec::decoder::Video>,
    /// Native per-stream dimensions (decoder.width()/height()) — also
    /// the Y plane dims of the IOSurface we surface to the consumer.
    eye_w: u32,
    eye_h: u32,
    frame_limit: u32,
    frames_yielded: u32,
    /// If true, output left = stream[1], right = stream[0] (matches
    /// DJI OSV convention: stream 0 = Lens A = right eye after the
    /// yaw-mod-equivalent ordering in the protobuf).
    swap_eyes: bool,
    /// Segment chain (a merged recording's OSV parts). One entry for a lone
    /// file. The decoder transparently rolls over to the next segment at EOF,
    /// so a consumer (incl. the temporal denoiser) sees ONE continuous stream.
    seg_paths: Vec<std::path::PathBuf>,
    /// Cumulative clip-time start of each segment (s); yielded pts are rebased
    /// onto this GLOBAL timeline so stab-by-pts + trim stay aligned across seams.
    seg_start_s: Vec<f64>,
    cur_idx: usize,
    pump: DualPacketPump,
}

/// Open one OSV/dual-camera file's two VT-hwaccel video decoders. Shared by the
/// single-file and segmented constructors and by the segment roll-over.
#[cfg(target_os = "macos")]
fn open_dual_stream_vt(path: &Path) -> Result<(
    DualDemux,
    Vec<ffmpeg_next::codec::decoder::Video>,
    u32, u32,
)> {
    let demux = DualDemux::open(path)?;
    let mut decoders = Vec::with_capacity(2);
    for slot in 0..2 {
        let stream = demux.stream(slot);
        let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
            .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
        if !crate::decode::try_enable_videotoolbox_decode(&mut codec_ctx) {
            return Err(Error::Ffmpeg(format!(
                "zero-copy fisheye path requires VideoToolbox hwaccel \
                 — VT setup failed on stream {slot}"
            )));
        }
        decoders.push(codec_ctx.decoder().video()
            .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?);
    }
    let (w0, h0) = (decoders[0].width(), decoders[0].height());
    let (w1, h1) = (decoders[1].width(), decoders[1].height());
    if (w0, h0) != (w1, h1) {
        return Err(Error::Ffmpeg(format!(
            "OSV zero-copy streams disagree on dims: {w0}x{h0} vs {w1}x{h1}"
        )));
    }
    Ok((demux, decoders, w0, h0))
}

#[cfg(target_os = "macos")]
impl ZeroCopyDualStreamFisheyeIter {
    pub fn new(path: &Path, frame_limit: u32, swap_eyes: bool) -> Result<Self> {
        let (demux, decoders, eye_w, eye_h) = open_dual_stream_vt(path)?;
        tracing::info!(
            "ZeroCopyDualStreamFisheyeIter: native {}x{}, swap_eyes={}",
            eye_w, eye_h, swap_eyes
        );
        Ok(Self {
            demux, decoders,
            eye_w, eye_h,
            frame_limit, frames_yielded: 0,
            swap_eyes,
            seg_paths: vec![path.to_path_buf()],
            seg_start_s: vec![0.0],
            cur_idx: 0,
            pump: DualPacketPump::default(),
        })
    }

    /// Chain several OSV segments of one recording into one continuous zero-copy
    /// stream. `seg_durations_s` are per-segment durations (used to rebase pts +
    /// map a global seek to a segment). Yielded pts are GLOBAL (chain-relative).
    pub fn new_segmented(
        segments: &[std::path::PathBuf],
        seg_durations_s: &[f64],
        frame_limit: u32,
        swap_eyes: bool,
    ) -> Result<Self> {
        assert!(!segments.is_empty(), "segments must be non-empty");
        let (demux, decoders, eye_w, eye_h) = open_dual_stream_vt(&segments[0])?;
        let mut seg_start_s = Vec::with_capacity(segments.len());
        let mut acc = 0.0_f64;
        for i in 0..segments.len() {
            seg_start_s.push(acc);
            acc += seg_durations_s.get(i).copied().unwrap_or(0.0);
        }
        tracing::info!(
            "ZeroCopyDualStreamFisheyeIter: {} segments ({:.1}s), native {}x{}, swap_eyes={}",
            segments.len(), acc, eye_w, eye_h, swap_eyes
        );
        Ok(Self {
            demux, decoders,
            eye_w, eye_h,
            frame_limit, frames_yielded: 0,
            swap_eyes,
            seg_paths: segments.to_vec(),
            seg_start_s,
            cur_idx: 0,
            pump: DualPacketPump::default(),
        })
    }

    /// Re-open the decoder onto `path` (a segment roll-over or a cross-segment
    /// seek). Keeps the recording's eye dims (warns if a segment disagrees).
    fn reopen(&mut self, path: &Path) -> Result<()> {
        let (demux, decoders, w, h) = open_dual_stream_vt(path)?;
        if (w, h) != (self.eye_w, self.eye_h) {
            tracing::warn!(
                "ZeroCopy segment {path:?} dims {w}x{h} != first {}x{} — keeping first",
                self.eye_w, self.eye_h
            );
        }
        self.demux = demux;
        self.decoders = decoders;
        self.pump.reset();
        Ok(())
    }

    pub fn eye_dims(&self) -> (u32, u32) { (self.eye_w, self.eye_h) }

    /// The source holds one eye: both eyes of every pair are the same picture.
    pub fn single_eye(&self) -> bool { self.demux.solo }

    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        // Map the global target to (segment, local time) across the chain.
        let t = target_s.max(0.0);
        let idx = self.seg_start_s.iter().rposition(|&s| s <= t).unwrap_or(0);
        if idx != self.cur_idx {
            let path = self.seg_paths[idx].clone();
            self.reopen(&path)?;
            self.cur_idx = idx;
        }
        let local = (t - self.seg_start_s.get(idx).copied().unwrap_or(0.0)).max(0.0);
        self.demux.seek(local)?;
        for d in &mut self.decoders {
            d.flush();
        }
        self.pump.reset();
        self.frames_yielded = 0;
        Ok(())
    }

    /// Pull the next zero-copy fisheye pair. Wraps each stream's
    /// VT-decoded CVPixelBuffer Y and UV planes as wgpu textures
    /// backed by the same IOSurface. Returns `Ok(None)` at EOF /
    /// frame-limit.
    /// Decode the next paired frame from both streams. Shared by
    /// [`next_pair`](Self::next_pair) (texture wrapping, the clean path) and
    /// [`next_p010_pair`](Self::next_p010_pair) (raw `CVPixelBuffer`s for the
    /// zero-copy denoise path). Returns the two VT frames + clip-time pts.
    /// Decode the next pair, rolling over to the next segment at EOF and
    /// rebasing the pts onto the global chain timeline.
    fn decode_frame_pair(
        &mut self,
    ) -> Result<Option<([ffmpeg_next::frame::Video; 2], f64)>> {
        loop {
            match self.decode_one_segment()? {
                Some(([f0, f1], local_pts)) => {
                    let pts_s = local_pts
                        + self.seg_start_s.get(self.cur_idx).copied().unwrap_or(0.0);
                    return Ok(Some(([f0, f1], pts_s)));
                }
                None => {
                    if self.cur_idx + 1 >= self.seg_paths.len() {
                        return Ok(None);
                    }
                    self.cur_idx += 1;
                    let path = self.seg_paths[self.cur_idx].clone();
                    tracing::info!(
                        "ZeroCopyDualStreamFisheyeIter: → segment {}/{}",
                        self.cur_idx + 1, self.seg_paths.len()
                    );
                    self.reopen(&path)?;
                }
            }
        }
    }

    /// Decode one pair from the CURRENT segment (local pts). `None` at this
    /// segment's EOF — [`decode_frame_pair`] then advances the chain.
    fn decode_one_segment(
        &mut self,
    ) -> Result<Option<([ffmpeg_next::frame::Video; 2], f64)>> {
        if self.frame_limit > 0 && self.frames_yielded >= self.frame_limit {
            return Ok(None);
        }
        // Per-stream staged packets + PTS-matched pairing (see DualPacketPump).
        let Some(([f0, f1], pts_s)) = self.pump.pair_for(&mut self.demux, &mut self.decoders)
        else {
            return Ok(None);
        };
        self.frames_yielded += 1;
        Ok(Some(([f0, f1], pts_s)))
    }

    /// Pull the next pair as raw VT-decoded P010 `CVPixelBuffer`s (retained),
    /// for the zero-copy denoise path. Same swap convention as
    /// [`next_pair`](Self::next_pair). The buffers feed
    /// `VTPixelTransferSession`; the caller may drop them once denoised.
    #[allow(clippy::type_complexity)]
    pub fn next_p010_pair(
        &mut self,
    ) -> Result<Option<(
        crate::interop_macos::RetainedCVPixelBuffer,
        crate::interop_macos::RetainedCVPixelBuffer,
        f64,
    )>> {
        use crate::interop_macos::extract_cvpixelbuffer_from_vt_frame;
        let ([f0, f1], pts_s) = match self.decode_frame_pair()? {
            Some(x) => x,
            None => return Ok(None),
        };
        let pb0 = extract_cvpixelbuffer_from_vt_frame(&f0)?;
        let pb1 = extract_cvpixelbuffer_from_vt_frame(&f1)?;
        let (left, right) = if self.swap_eyes { (pb1, pb0) } else { (pb0, pb1) };
        Ok(Some((left, right, pts_s)))
    }

    /// Pull the next zero-copy fisheye pair. Wraps each stream's
    /// VT-decoded CVPixelBuffer Y and UV planes as wgpu textures
    /// backed by the same IOSurface. Returns `Ok(None)` at EOF /
    /// frame-limit.
    pub fn next_pair(
        &mut self,
        wgpu_device: &wgpu::Device,
    ) -> Result<Option<ZeroCopyFisheyePair>> {
        use crate::interop_macos::{
            extract_iosurface_from_vt_frame, wgpu_texture_from_iosurface_plane,
            IOSurfaceNv12Descriptor, RetainedIOSurface,
        };
        let ([f0, f1], pts_s) = match self.decode_frame_pair()? {
            Some(x) => x,
            None => return Ok(None),
        };

        // Extract IOSurfaces + wrap planes for both eyes. Each plane
        // wrapper holds its own retain on the IOSurface so the original
        // descriptor can be dropped safely.
        let surf0 = extract_iosurface_from_vt_frame(&f0)?;
        let desc0 = IOSurfaceNv12Descriptor::new(surf0)?;
        let s0_y_surf  = unsafe { RetainedIOSurface::retain(desc0.surface.as_raw()) };
        let s0_uv_surf = unsafe { RetainedIOSurface::retain(desc0.surface.as_raw()) };
        let s0_y = wgpu_texture_from_iosurface_plane(
            wgpu_device, s0_y_surf, 0,
            metal::MTLPixelFormat::R16Unorm,  wgpu::TextureFormat::R16Unorm,
            desc0.width, desc0.height, "osv_s0_y",
        )?;
        let s0_uv = wgpu_texture_from_iosurface_plane(
            wgpu_device, s0_uv_surf, 1,
            metal::MTLPixelFormat::RG16Unorm, wgpu::TextureFormat::Rg16Unorm,
            desc0.width / 2, desc0.height / 2, "osv_s0_uv",
        )?;
        drop(desc0);

        let surf1 = extract_iosurface_from_vt_frame(&f1)?;
        let desc1 = IOSurfaceNv12Descriptor::new(surf1)?;
        let s1_y_surf  = unsafe { RetainedIOSurface::retain(desc1.surface.as_raw()) };
        let s1_uv_surf = unsafe { RetainedIOSurface::retain(desc1.surface.as_raw()) };
        let s1_y = wgpu_texture_from_iosurface_plane(
            wgpu_device, s1_y_surf, 0,
            metal::MTLPixelFormat::R16Unorm,  wgpu::TextureFormat::R16Unorm,
            desc1.width, desc1.height, "osv_s1_y",
        )?;
        let s1_uv = wgpu_texture_from_iosurface_plane(
            wgpu_device, s1_uv_surf, 1,
            metal::MTLPixelFormat::RG16Unorm, wgpu::TextureFormat::Rg16Unorm,
            desc1.width / 2, desc1.height / 2, "osv_s1_uv",
        )?;
        drop(desc1);

        let (left_y, left_uv, right_y, right_uv) = if self.swap_eyes {
            (s1_y, s1_uv, s0_y, s0_uv)
        } else {
            (s0_y, s0_uv, s1_y, s1_uv)
        };

        Ok(Some(ZeroCopyFisheyePair {
            left_y, left_uv, right_y, right_uv,
            eye_w: self.eye_w, eye_h: self.eye_h,
            pts_s,
        }))
    }
}

/// Repackage a pair of denoised P010 [`EncodePixelBufferP010`]s as a
/// [`ZeroCopyFisheyePair`] — splitting each into its Y + UV plane textures.
/// The plane textures retain the IOSurface, so the source CVPixelBuffer can
/// drop while the pixels stay alive for the projection dispatch.
#[cfg(target_os = "macos")]
fn epb_pair_to_zerocopy(
    left: crate::interop_macos::EncodePixelBufferP010,
    // `None`: a single-eye source — the right planes are the left's.
    right: Option<crate::interop_macos::EncodePixelBufferP010>,
    eye_w: u32,
    eye_h: u32,
    pts_s: f64,
) -> ZeroCopyFisheyePair {
    use crate::interop_macos::{EncodePixelBufferP010, IOSurfacePlaneTexture};
    fn split(epb: EncodePixelBufferP010) -> (IOSurfacePlaneTexture, IOSurfacePlaneTexture) {
        let (w, h) = (epb.width, epb.height);
        let y = IOSurfacePlaneTexture {
            surface: epb.iosurface.clone(),
            texture: epb.y_tex,
            width: w,
            height: h,
            format: wgpu::TextureFormat::R16Unorm,
        };
        let uv = IOSurfacePlaneTexture {
            surface: epb.iosurface,
            texture: epb.uv_tex,
            width: w / 2,
            height: h / 2,
            format: wgpu::TextureFormat::Rg16Unorm,
        };
        (y, uv)
    }
    let (left_y, left_uv) = split(left);
    let again = |p: &IOSurfacePlaneTexture| IOSurfacePlaneTexture {
        surface: p.surface.clone(),
        texture: p.texture.clone(),
        width: p.width,
        height: p.height,
        format: p.format,
    };
    let (right_y, right_uv) = match right {
        Some(right) => split(right),
        None => (again(&left_y), again(&left_uv)),
    };
    ZeroCopyFisheyePair { left_y, left_uv, right_y, right_uv, eye_w, eye_h, pts_s }
}

/// Wraps [`ZeroCopyDualStreamFisheyeIter`] and runs each eye's P010 frames
/// through an in-process [`P010Denoiser`](crate::vt_denoise::P010Denoiser)
/// — temporal noise reduction with NO CPU readback, so the zero-copy OSV
/// export keeps its speed. Yields denoised [`ZeroCopyFisheyePair`]s with the
/// same shape as the raw iterator, so the export loop is unchanged. Output
/// count/order preserved 1:1 (delayed by the filter look-ahead, drained at
/// EOF); pts mapped FIFO.
#[cfg(target_os = "macos")]
pub struct DenoisingZeroCopyIter {
    inner: ZeroCopyDualStreamFisheyeIter,
    left: crate::vt_denoise::P010Denoiser,
    /// `None` for a single-eye source: its one picture arrives as both eyes,
    /// and filtering it twice would be the same work twice.
    right: Option<crate::vt_denoise::P010Denoiser>,
    eye_w: u32,
    eye_h: u32,
    strength: f32,
    pending_pts: std::collections::VecDeque<f64>,
    ready: std::collections::VecDeque<ZeroCopyFisheyePair>,
    inner_done: bool,
    /// Don't denoise frames before this pts (the trim-in, set by `seek`): pre-trim
    /// frames are still DECODED (P-frame dependency) but skipping their denoise
    /// avoids burning GPU on frames the export's trim discards — which is what
    /// made a deep trim_in take a long time to produce the first output frame.
    /// `NEG_INFINITY` = denoise everything.
    skip_until_pts: f64,
    n_skipped: u64,
}

#[cfg(target_os = "macos")]
impl DenoisingZeroCopyIter {
    pub fn new(inner: ZeroCopyDualStreamFisheyeIter, strength: f32) -> Result<Self> {
        let (eye_w, eye_h) = inner.eye_dims();
        let left = crate::vt_denoise::P010Denoiser::new(eye_w, eye_h, strength)?;
        let right = if inner.single_eye() { None } else {
            Some(crate::vt_denoise::P010Denoiser::new(eye_w, eye_h, strength)?)
        };
        Ok(Self {
            inner,
            left,
            right,
            eye_w,
            eye_h,
            strength,
            pending_pts: std::collections::VecDeque::new(),
            ready: std::collections::VecDeque::new(),
            inner_done: false,
            skip_until_pts: f64::NEG_INFINITY,
            n_skipped: 0,
        })
    }

    pub fn eye_dims(&self) -> (u32, u32) {
        (self.eye_w, self.eye_h)
    }

    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        self.inner.seek(target_s)?;
        // Temporal window is meaningless across a seek — rebuild the
        // denoisers so the next frame restarts the filter cleanly.
        self.left = crate::vt_denoise::P010Denoiser::new(self.eye_w, self.eye_h, self.strength)?;
        if self.right.is_some() {
            self.right = Some(crate::vt_denoise::P010Denoiser::new(self.eye_w, self.eye_h, self.strength)?);
        }
        self.pending_pts.clear();
        self.ready.clear();
        self.inner_done = false;
        // The seek target is the trim-in: skip denoising everything before it
        // (decode-only) so a deep trim doesn't denoise thousands of dropped frames.
        self.skip_until_pts = target_s;
        self.n_skipped = 0;
        Ok(())
    }

    /// Pair up what the filters released (frame by frame, in order) with the
    /// pts waiting for them; without a right filter the left's frame serves
    /// both eyes.
    fn queue_denoised(
        &mut self,
        left: Vec<crate::interop_macos::EncodePixelBufferP010>,
        right: Option<Vec<crate::interop_macos::EncodePixelBufferP010>>,
    ) {
        let mut right = right.map(|r| r.into_iter());
        for lo in left {
            let ro = match &mut right {
                Some(r) => match r.next() {
                    Some(ro) => Some(ro),
                    None => break,
                },
                None => None,
            };
            let pts = self.pending_pts.pop_front().unwrap_or(0.0);
            self.ready.push_back(epb_pair_to_zerocopy(lo, ro, self.eye_w, self.eye_h, pts));
        }
    }

    pub fn next_pair(
        &mut self,
        device: &wgpu::Device,
    ) -> Result<Option<ZeroCopyFisheyePair>> {
        loop {
            if let Some(p) = self.ready.pop_front() {
                return Ok(Some(p));
            }
            if self.inner_done {
                return Ok(None);
            }
            match self.inner.next_p010_pair()? {
                Some((l_src, r_src, pts)) => {
                    // Pre-trim frames: decode is required (P-frame chain) but skip
                    // the denoise — the export's trim discards them anyway, and the
                    // filter restarts at the trim point regardless.
                    if pts < self.skip_until_pts {
                        drop(l_src);
                        drop(r_src);
                        self.n_skipped += 1;
                        continue;
                    }
                    if self.n_skipped > 0 {
                        tracing::info!(
                            "DenoisingZeroCopyIter: skipped denoise on {} pre-trim frames (decode-only)",
                            self.n_skipped
                        );
                        self.n_skipped = 0;
                    }
                    self.pending_pts.push_back(pts);
                    let louts = self.left.push(device, l_src.as_raw())?;
                    let routs = match &mut self.right {
                        Some(right) => Some(right.push(device, r_src.as_raw())?),
                        None => None,
                    };
                    // Source P010 buffers are now converted into the windows.
                    drop(l_src);
                    drop(r_src);
                    self.queue_denoised(louts, routs);
                }
                None => {
                    self.inner_done = true;
                    let louts = self.left.finish(device)?;
                    let routs = match &mut self.right {
                        Some(right) => Some(right.finish(device)?),
                        None => None,
                    };
                    self.queue_denoised(louts, routs);
                }
            }
        }
    }
}

/// Either the raw zero-copy decoder or the denoising wrapper — lets the
/// export loop call `next_pair`/`seek`/`eye_dims` uniformly.
#[cfg(target_os = "macos")]
pub enum ZcDecoder {
    Raw(ZeroCopyDualStreamFisheyeIter),
    Denoising(DenoisingZeroCopyIter),
    /// Generic side-by-side source — ONE VideoToolbox stream, whole-frame
    /// P010 planes. No denoise sibling on purpose: `DenoisingZeroCopyIter`
    /// takes a `ZeroCopyDualStreamFisheyeIter` BY VALUE, so SBS + NR must stay
    /// on the portable export path (the gate enforces that).
    Sbs(VtSharedSbsIter),
}

/// One frame from [`ZcDecoder`]: a dual-stream per-eye plane pair, or a
/// generic SBS source's whole-frame plane pair. macOS mirror of the Windows
/// [`ZcFisheyeFrame`].
#[cfg(target_os = "macos")]
pub enum ZcMacFrame {
    Pair(ZeroCopyFisheyePair),
    Sbs(VtSharedSbsFrame),
}

#[cfg(target_os = "macos")]
impl ZcMacFrame {
    pub fn pts_s(&self) -> f64 {
        match self {
            Self::Pair(p) => p.pts_s,
            Self::Sbs(f) => f.pts_s,
        }
    }
}

#[cfg(target_os = "macos")]
impl ZcDecoder {
    /// PER-EYE dims for every variant (SBS reports decoded width / 2), so
    /// `resolve_calib_pair` and the projections' src_w/src_h normalisation
    /// are identical across kinds.
    pub fn eye_dims(&self) -> (u32, u32) {
        match self {
            Self::Raw(d) => d.eye_dims(),
            Self::Denoising(d) => d.eye_dims(),
            Self::Sbs(d) => d.eye_dims(),
        }
    }
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        match self {
            Self::Raw(d) => d.seek(target_s),
            Self::Denoising(d) => d.seek(target_s),
            Self::Sbs(d) => d.seek(target_s),
        }
    }
    pub fn next_frame(
        &mut self,
        device: &wgpu::Device,
    ) -> Result<Option<ZcMacFrame>> {
        match self {
            Self::Raw(d) => Ok(d.next_pair(device)?.map(ZcMacFrame::Pair)),
            Self::Denoising(d) => Ok(d.next_pair(device)?.map(ZcMacFrame::Pair)),
            Self::Sbs(d) => Ok(d.next_frame(device)?.map(ZcMacFrame::Sbs)),
        }
    }
}

// Helper: pull packed RGBA bytes out of an ffmpeg Video frame, honoring stride.
fn extract_packed_rgba(frame: &ffmpeg_next::frame::Video) -> Vec<u8> {
    extract_packed_rgba_n(frame, 4)
}

/// Generalised stride-aware row repack. `bytes_per_pixel` is 4 for
/// RGBA8 / 8 for RGBA64LE.
fn extract_packed_rgba_n(frame: &ffmpeg_next::frame::Video, bytes_per_pixel: usize) -> Vec<u8> {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let stride = frame.stride(0);
    let data = frame.data(0);
    let row_bytes = w * bytes_per_pixel;
    let mut out = Vec::with_capacity(row_bytes * h);
    for y in 0..h {
        let row_start = y * stride;
        out.extend_from_slice(&data[row_start..row_start + row_bytes]);
    }
    out
}

// ── BRAW (braw_helper subprocess pipe) ──────────────────────────────

/// Blackmagic RAW pair source: the SDK helper decodes each frame to BGRA
/// (8- or 16-bit) at a chosen fraction of the recorded size, and the two
/// eyes are the two halves of the frame — a VR180 lens on one sensor puts
/// its circles side by side; a two-track clip (URSA Cine Immersive) is
/// composed side by side by the helper. Each eye is then fitted on a
/// SQUARE canvas of its own width (the pair = a 2:1 frame), the way the
/// "fisheyecenter" web tool and DeoVR treat a non-square eye: a shorter
/// eye (PYXIS 12288×5112 → 6144×5112) is padded black top and bottom to
/// 6144², a taller one (12288×6480 → 6144×6480) is cropped top and bottom
/// to 6144². Everything downstream — lens parameters, the Override UI, the
/// per-row rolling-shutter table — speaks that canvas. A `mono` clip (one
/// fisheye circle, `BrawLayout`) is one eye shown to both, as recorded.
/// `swap_eyes` exchanges the halves, like the dual-stream iterators.
/// `step` > 1 asks the helper for every `step`-th frame (BRAW is intra-
/// only, so the skipped frames are never decoded; `pts_s` stays the true
/// frame time and [`FisheyePairIter::source_decimation`] reports it).
/// The current helper emits RGBA / RGBA64LE straight from the SDK, copied
/// row by row; an older build's BGRA is swizzled (`format` absent).
/// Seeking restarts the helper at the target frame (`--start`), lazily on
/// the next pull.
pub struct BrawFisheyeIter {
    path: PathBuf,
    opts: vr180_braw::decoder::DecodeOptions,
    swap_eyes: bool,
    mono: bool,
    decoder: Option<vr180_braw::BrawDecoder>,
    frame_buf: Vec<u8>,
    /// Eye size at the decode scale.
    eye_w: u32,
    eye_h: u32,
    /// Output bit depth (8 → RGBA8, 16 → RGBA64LE), as requested.
    bit_depth: u8,
    /// 1.0 / fps — frame indices to seconds.
    dt_s: f64,
    /// Next frame to emit (absolute index in the clip).
    frame_idx: u64,
    frame_count: u64,
    frame_limit: u32,
    /// Frames between emitted pairs (the helper's `--step`).
    step: u64,
    /// The helper emits RGBA (current builds) rather than BGRA (older).
    rgba: bool,
    /// One opaque black eye row at the decode size, for the canvas pad.
    black_row: Vec<u8>,
}

impl std::fmt::Debug for BrawFisheyeIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrawFisheyeIter")
            .field("eye_w", &self.eye_w)
            .field("eye_h", &self.eye_h)
            .field("bit_depth", &self.bit_depth)
            .field("dt_s", &self.dt_s)
            .field("frame_idx", &self.frame_idx)
            .field("scale", &self.opts.scale)
            .finish_non_exhaustive()
    }
}

impl BrawFisheyeIter {
    /// Open a BRAW file. `info` is a prior `BrawInfo::probe(path)` (so the
    /// callers don't pay it twice). `bit_depth` 8 or 16 (the output codec's);
    /// `scale` the SDK decode fraction (preview caps); `look` the colour
    /// preset (`Film` = the log the clip was shot in, for the app's LUT).
    pub fn new_with_options(
        path: &Path,
        info: &vr180_braw::BrawInfo,
        bit_depth: u8,
        scale: vr180_braw::DecodeScale,
        look: vr180_braw::DecodeLook,
        swap_eyes: bool,
        mono: bool,
        step: u32,
        frame_limit: u32,
        color: &vr180_braw::BrawColorParams,
    ) -> Result<Self> {
        // `VR180_BRAW_PIPELINE=cpu|metal|auto` forces the helper's decode
        // pipeline for A/B tests; unset = the helper's default (Metal when
        // the SDK offers a device, else the CPU).
        let step = step.max(1);
        let opts = vr180_braw::decoder::DecodeOptions {
            bit_16: bit_depth >= 10, scale, look, color: color.clone(),
            pipeline: std::env::var("VR180_BRAW_PIPELINE").ok().filter(|p| !p.is_empty()),
            step: (step > 1).then_some(step),
            ..Default::default()
        };
        // Nominal until the helper's header arrives: the canvas for a stereo
        // pair, the recorded frame for a mono clip.
        let (fw, fh) = if mono { info.raw_frame_dims() } else { info.frame_dims() };
        let d = scale.divisor();
        let dt_s = if info.frame_rate > 0.0 { 1.0 / info.frame_rate } else { 1.0 / 24.0 };
        let mut it = Self {
            path: path.to_path_buf(), opts, swap_eyes, mono, decoder: None, frame_buf: Vec::new(),
            eye_w: if mono { fw / d } else { (fw / d) / 2 }, eye_h: fh / d, bit_depth: if bit_depth >= 10 { 16 } else { 8 },
            dt_s, frame_idx: 0, frame_count: info.frame_count, frame_limit,
            step: step as u64, rgba: false, black_row: Vec::new(),
        };
        // Start now so an unopenable file fails here, not on the first pull,
        // and so the eye size comes from the helper's processed dimensions.
        it.start_at(0)?;
        Ok(it)
    }

    /// A still / zoom source: one frame per helper run (`--count 1`), and
    /// the helper only starts at the first pull after a seek — nothing is
    /// read until a frame is asked for, and the following 12K frames are
    /// never decoded or held. The eye size before that first pull is the
    /// clip's own at `scale` (nominal); the helper's header replaces it.
    pub fn new_single_frame(
        path: &Path,
        info: &vr180_braw::BrawInfo,
        bit_depth: u8,
        scale: vr180_braw::DecodeScale,
        look: vr180_braw::DecodeLook,
        swap_eyes: bool,
        mono: bool,
        color: &vr180_braw::BrawColorParams,
    ) -> Self {
        let opts = vr180_braw::decoder::DecodeOptions {
            bit_16: bit_depth >= 10, scale, look, color: color.clone(),
            pipeline: std::env::var("VR180_BRAW_PIPELINE").ok().filter(|p| !p.is_empty()),
            count: Some(1),
            ..Default::default()
        };
        let (fw, fh) = if mono { info.raw_frame_dims() } else { info.frame_dims() };
        let d = scale.divisor();
        let dt_s = if info.frame_rate > 0.0 { 1.0 / info.frame_rate } else { 1.0 / 24.0 };
        let eye_w = if mono { fw / d } else { (fw / d) / 2 };
        Self {
            path: path.to_path_buf(), opts, swap_eyes, mono, decoder: None, frame_buf: Vec::new(),
            eye_w, eye_h: if mono { fh / d } else { eye_w }, bit_depth: if bit_depth >= 10 { 16 } else { 8 },
            dt_s, frame_idx: 0, frame_count: info.frame_count, frame_limit: 0,
            step: 1, rgba: false, black_row: Vec::new(),
        }
    }

    fn start_at(&mut self, frame: u64) -> Result<()> {
        self.decoder = None;
        let mut opts = self.opts.clone();
        opts.start_frame = Some(frame);
        let dec = vr180_braw::BrawDecoder::start(&self.path, &opts)
            .map_err(|e| Error::Ffmpeg(format!("braw decode start at {frame}: {e}")))?;
        let h = dec.header();
        if h.bit_depth != self.bit_depth as u32 {
            return Err(Error::Ffmpeg(format!("braw helper decoded {}-bit, {} requested", h.bit_depth, self.bit_depth)));
        }
        // The helper reports the processed size: L|R halves on the square
        // canvas, or the whole frame as recorded for a mono clip.
        self.eye_w = if self.mono { h.width } else { h.width / 2 };
        self.eye_h = if self.mono { h.height } else { self.eye_w };
        self.rgba = h.format.as_deref() == Some("rgba");
        self.black_row = black_row(self.eye_w as usize, h.bytes_per_pixel());
        self.frame_idx = frame;
        self.decoder = Some(dec);
        Ok(())
    }
}

impl FisheyePairIter for BrawFisheyeIter {
    fn next_pair(&mut self) -> Result<Option<FisheyePair>> {
        if self.frame_limit > 0 && self.frame_idx >= self.frame_limit as u64 {
            return Ok(None);
        }
        if self.frame_count > 0 && self.frame_idx >= self.frame_count {
            return Ok(None);
        }
        if self.decoder.is_none() {
            let at = self.frame_idx;
            self.start_at(at)?;
        }
        let got = self.decoder.as_mut().unwrap()
            .next_frame(&mut self.frame_buf)
            .map_err(|e| Error::Ffmpeg(format!("braw next_frame: {e}")))?;
        if !got {
            // The helper is done (end of clip, or its `--count`): a later
            // pull or seek starts a fresh one at `frame_idx`.
            self.decoder = None;
            return Ok(None);
        }
        let pts_s = self.frame_idx as f64 * self.dt_s;
        self.frame_idx += self.step;

        let header = self.decoder.as_ref().unwrap().header();
        let bpp = header.bytes_per_pixel(); // 4 or 8 (BGRA8 / BGRA16)
        let frame_w = header.width as usize;
        let frame_h = header.height as usize;
        let eye_w = self.eye_w as usize;
        let eye_h = self.eye_h as usize;
        let rgba = self.rgba;
        let mut left = Vec::with_capacity(eye_w * eye_h * bpp);
        let mut right = Vec::with_capacity(eye_w * eye_h * bpp);
        if self.mono {
            for y in 0..frame_h {
                let row = y * frame_w * bpp;
                copy_row(&self.frame_buf[row..row + frame_w * bpp], bpp, rgba, &mut left);
            }
            right = left.clone();
        } else {
            // The square canvas: rows above/below the recorded eye are black
            // (pad), or recorded rows outside the canvas are dropped (crop).
            let pad = canvas_pad_rows(frame_h, eye_h);
            for y_out in 0..eye_h {
                let y_src = y_out as i64 - pad as i64;
                if y_src < 0 || y_src >= frame_h as i64 {
                    left.extend_from_slice(&self.black_row);
                    right.extend_from_slice(&self.black_row);
                    continue;
                }
                let row = y_src as usize * frame_w * bpp;
                copy_row(&self.frame_buf[row..row + eye_w * bpp], bpp, rgba, &mut left);
                let r0 = row + eye_w * bpp;
                copy_row(&self.frame_buf[r0..r0 + eye_w * bpp], bpp, rgba, &mut right);
            }
            if self.swap_eyes { std::mem::swap(&mut left, &mut right); }
        }
        Ok(Some(FisheyePair {
            left, right,
            eye_w: self.eye_w, eye_h: self.eye_h,
            bit_depth: self.bit_depth,
            pts_s, gpu: None,
        }))
    }

    fn seek(&mut self, target_s: f64) -> Result<()> {
        let target = (target_s.max(0.0) / self.dt_s).round() as u64;
        let target = if self.frame_count > 0 { target.min(self.frame_count.saturating_sub(1)) } else { target };
        if target == self.frame_idx && self.decoder.is_some() { return Ok(()); }
        // Restart lazily: the next pull spawns the helper at `target`.
        self.decoder = None;
        self.frame_idx = target;
        Ok(())
    }

    fn eye_dims(&self) -> (u32, u32) {
        (self.eye_w, self.eye_h)
    }

    fn source_decimation(&self) -> u32 { self.step as u32 }

    fn apply_braw_color(&mut self, params: &vr180_braw::BrawColorParams) -> Result<()> {
        if self.opts.color == *params { return Ok(()); }
        self.opts.color = params.clone();
        // A fresh helper with the new flags at the next pull (the caller
        // seeks to the frame on screen first).
        self.decoder = None;
        Ok(())
    }
}

// ── Blackmagic RAW zero-copy (macOS) ────────────────────────────────────
//
// `braw_helper --zerocopy` decodes on the GPU and blits each frame into a
// slot of global IOSurfaces — one per eye, already on the 2:1 canvas — so
// only "F <frame> <slot>" crosses the pipe. This iterator maps every
// slot's surfaces as wgpu textures once per helper run and hands out
// `FisheyePair`s whose `gpu` payload holds the textures and a guard that
// returns the slot to the helper when the LAST clone of the pair drops;
// the preview loop keeps a clone until the queue reports its submissions
// done. No pixels pass through the CPU at any size: a 12K frame costs the
// SDK's decode plus two GPU blits.

/// Returns a zero-copy slot to the helper when dropped.
/// One eye of a zero-copy slot as a wgpu texture: an IOSurface wrap on
/// macOS, an imported shared D3D11 texture on Windows (the helper's
/// `braw_zc.mm` / `braw_zc_win.cpp` twins). Both expose `.texture`.
#[cfg(target_os = "macos")]
type ZcEyeTexture = crate::interop_macos::IOSurfacePlaneTexture;
#[cfg(target_os = "windows")]
type ZcEyeTexture = crate::interop_windows::ImportedSharedTexture;

#[cfg(any(target_os = "macos", target_os = "windows"))]
struct ZcSlotGuard {
    slot: u32,
    releaser: std::sync::Arc<vr180_braw::ZcReleaser>,
    _surfaces: [std::sync::Arc<ZcEyeTexture>; 2],
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
impl Drop for ZcSlotGuard {
    fn drop(&mut self) { self.releaser.release(self.slot); }
}

/// Blackmagic RAW pair source with the frames left on the GPU (see above).
/// Same step / seek / canvas semantics as [`BrawFisheyeIter`].
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub struct BrawZcIter {
    device: std::sync::Arc<wgpu::Device>,
    /// Windows: the Vulkan import context (the helper's textures are
    /// imported through `VK_KHR_external_memory_win32`) and the adapter LUID
    /// the helper is told to create them on.
    #[cfg(target_os = "windows")]
    import: crate::interop_windows::VulkanImportCtx,
    adapter_luid: Option<[u8; 8]>,
    path: PathBuf,
    opts: vr180_braw::decoder::DecodeOptions,
    swap_eyes: bool,
    mono: bool,
    slots: u32,
    decoder: Option<vr180_braw::BrawZcDecoder>,
    textures: Vec<[std::sync::Arc<ZcEyeTexture>; 2]>,
    releaser: Option<std::sync::Arc<vr180_braw::ZcReleaser>>,
    eye_w: u32,
    eye_h: u32,
    dt_s: f64,
    frame_idx: u64,
    frame_count: u64,
    step: u64,
    /// A seek sent to the live helper, not yet acknowledged: frames that
    /// arrive before the ack belong to the old position and are dropped
    /// (their slots returned at once).
    pending_seek: Option<u32>,
    seek_gen: u32,
    /// The clip's colour processing (from the probe), to turn overrides
    /// into the effective values the live helper is told about.
    color_info: Option<vr180_braw::BrawColorInfo>,
    /// What the running helper currently has (the effective values).
    sent_color: Option<vr180_braw::BrawColorValues>,
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
impl BrawZcIter {
    /// `slots`: the helper's pool (≥ 3: one being shown, one whose GPU work
    /// may still be in flight, one decoding ahead). `adapter` is the wgpu
    /// adapter of `device` (Windows: the helper's textures must be created
    /// on that GPU and the device must be on the Vulkan backend).
    pub fn new(
        adapter: std::sync::Arc<wgpu::Adapter>,
        device: std::sync::Arc<wgpu::Device>,
        path: &Path,
        info: &vr180_braw::BrawInfo,
        scale: vr180_braw::DecodeScale,
        look: vr180_braw::DecodeLook,
        swap_eyes: bool,
        mono: bool,
        step: u32,
        slots: u32,
        color: &vr180_braw::BrawColorParams,
    ) -> Result<Self> {
        let step = step.max(1);
        let opts = vr180_braw::decoder::DecodeOptions {
            bit_16: false, scale, look, color: color.clone(),
            pipeline: std::env::var("VR180_BRAW_PIPELINE").ok().filter(|p| !p.is_empty()),
            step: (step > 1).then_some(step),
            ..Default::default()
        };
        let dt_s = if info.frame_rate > 0.0 { 1.0 / info.frame_rate } else { 1.0 / 24.0 };
        #[cfg(target_os = "windows")]
        let import = crate::interop_windows::VulkanImportCtx::from_wgpu(&adapter, &device)
            .ok_or_else(|| Error::Ffmpeg("braw zero-copy needs the Vulkan backend".into()))?;
        #[cfg(target_os = "windows")]
        let adapter_luid = crate::interop_windows::vulkan_device_luid(&import);
        #[cfg(not(target_os = "windows"))]
        let adapter_luid = None;
        let _ = &adapter;
        let mut it = Self {
            device,
            #[cfg(target_os = "windows")]
            import,
            adapter_luid,
            path: path.to_path_buf(), opts, swap_eyes, mono, slots: slots.max(3),
            decoder: None, textures: Vec::new(), releaser: None,
            eye_w: 0, eye_h: 0, dt_s, frame_idx: 0, frame_count: info.frame_count, step: step as u64,
            pending_seek: None, seek_gen: 0,
            color_info: info.color.clone(), sent_color: None,
        };
        it.start_at(0)?;
        Ok(it)
    }

    fn start_at(&mut self, frame: u64) -> Result<()> {
        self.decoder = None;
        self.textures.clear();
        let mut opts = self.opts.clone();
        opts.start_frame = Some(frame);
        let dec = vr180_braw::BrawZcDecoder::start(&self.path, &opts, self.slots, self.mono, self.adapter_luid)
            .map_err(|e| Error::Ffmpeg(format!("braw zero-copy start at {frame}: {e}")))?;
        let h = dec.header().clone();
        #[cfg(target_os = "macos")]
        let wrap = |id: u64| -> Result<std::sync::Arc<ZcEyeTexture>> {
            let id = id as u32;
            let surface = crate::interop_macos::RetainedIOSurface::lookup(id)
                .ok_or_else(|| Error::Ffmpeg(format!("IOSurface {id} from braw_helper not found")))?;
            let t = crate::interop_macos::wgpu_texture_from_iosurface_plane(
                &self.device, surface, 0,
                metal::MTLPixelFormat::RGBA8Unorm, wgpu::TextureFormat::Rgba8Unorm,
                h.eye_width, h.eye_height, "braw_zc_eye",
            )?;
            Ok(std::sync::Arc::new(t))
        };
        #[cfg(target_os = "windows")]
        let wrap = |handle: u64| -> Result<std::sync::Arc<ZcEyeTexture>> {
            let pid = h.helper_pid
                .ok_or_else(|| Error::Ffmpeg("braw_helper's zero-copy header names no helper_pid".into()))?;
            // SAFETY: the handle names a live R8G8B8A8 texture of the header's
            // eye size in the helper process, created on this device's adapter
            // (the helper was told the LUID); the import validates the handle.
            let t = unsafe { self.import.import_foreign_rgba8(&self.device, pid, handle, h.eye_width, h.eye_height)? };
            Ok(std::sync::Arc::new(t))
        };
        for ids in &h.surfaces {
            let l = wrap(ids[0])?;
            let r = if ids[1] == ids[0] { l.clone() } else { wrap(ids[1])? };
            self.textures.push([l, r]);
        }
        self.eye_w = h.eye_width;
        self.eye_h = h.eye_height;
        self.releaser = Some(dec.releaser());
        self.frame_idx = frame;
        self.pending_seek = None;
        // A fresh helper starts from the flags = these effective values.
        self.sent_color = self.color_info.as_ref().map(|i| self.opts.color.resolve(i));
        self.decoder = Some(dec);
        Ok(())
    }
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
impl FisheyePairIter for BrawZcIter {
    fn next_pair(&mut self) -> Result<Option<FisheyePair>> {
        if self.decoder.is_none() {
            if self.frame_count > 0 && self.frame_idx >= self.frame_count { return Ok(None); }
            let at = self.frame_idx;
            self.start_at(at)?;
        }
        let f = loop {
            let ev = match self.decoder.as_mut().unwrap().next_event() {
                Ok(ev) => ev,
                Err(e) => { self.decoder = None; return Err(Error::Ffmpeg(format!("braw zero-copy: {e}"))); }
            };
            match ev {
                vr180_braw::ZcEvent::SeekAck(g) => { if self.pending_seek == Some(g) { self.pending_seek = None; } }
                vr180_braw::ZcEvent::Frame(f) => {
                    if self.pending_seek.is_some() {
                        // Decoded for the position we just left.
                        if let Some(r) = &self.releaser { r.release(f.slot); }
                        continue;
                    }
                    break f;
                }
                vr180_braw::ZcEvent::End => {
                    if self.pending_seek.is_some() { continue; }
                    // The helper idles for a later seek; the consumer sees EOS.
                    return Ok(None);
                }
            }
        };
        let [l, r] = &self.textures[f.slot as usize];
        let (l, r) = if self.swap_eyes { (r, l) } else { (l, r) };
        let guard = ZcSlotGuard {
            slot: f.slot,
            releaser: self.releaser.clone().expect("releaser set with the decoder"),
            _surfaces: [l.clone(), r.clone()],
        };
        self.frame_idx = f.index + self.step;
        Ok(Some(FisheyePair {
            left: Vec::new(), right: Vec::new(),
            eye_w: self.eye_w, eye_h: self.eye_h,
            bit_depth: 8,
            pts_s: f.index as f64 * self.dt_s,
            gpu: Some(std::sync::Arc::new(GpuPair {
                left: l.texture.clone(), right: r.texture.clone(),
                one_eye: false,
                keep: Box::new(guard),
            })),
        }))
    }

    fn seek(&mut self, target_s: f64) -> Result<()> {
        let target = (target_s.max(0.0) / self.dt_s).round() as u64;
        let target = if self.frame_count > 0 { target.min(self.frame_count.saturating_sub(1)) } else { target };
        if target == self.frame_idx && self.decoder.is_some() && self.pending_seek.is_none() { return Ok(()); }
        self.frame_idx = target;
        // The live helper keeps its pool: tell it where to continue and drop
        // what it reports until it acknowledges. Without a helper (an error
        // ended it), the next pull starts one at the target.
        if self.decoder.is_some() {
            self.seek_gen = self.seek_gen.wrapping_add(1);
            let gen = self.seek_gen;
            if self.releaser.as_ref().map_or(false, |r| r.seek(target, gen)) {
                self.pending_seek = Some(gen);
            } else {
                self.decoder = None;
            }
        }
        Ok(())
    }

    fn eye_dims(&self) -> (u32, u32) { (self.eye_w, self.eye_h) }

    fn source_decimation(&self) -> u32 { self.step as u32 }

    fn apply_braw_color(&mut self, params: &vr180_braw::BrawColorParams) -> Result<()> {
        if self.opts.color == *params { return Ok(()); }
        self.opts.color = params.clone();
        // The live helper keeps its pool: tell it the EFFECTIVE values that
        // changed (so a cleared override goes back to the clip's own). The
        // caller's seek that follows re-decodes the frame on screen. Without
        // the clip's values (an older helper's probe), restart the helper
        // with the new flags instead.
        let live = match (&self.color_info, self.sent_color.as_ref(), self.releaser.as_ref(), self.decoder.is_some()) {
            (Some(info), Some(prev), Some(r), true) => {
                let now = params.resolve(info);
                let lines = now.changed_lines(prev);
                tracing::info!("braw zero-copy: colour change → {} option(s) to the live helper", lines.len());
                let ok = lines.is_empty() || r.set_params(&lines);
                if ok { self.sent_color = Some(now); }
                ok
            }
            _ => false,
        };
        if !live { self.decoder = None; }
        Ok(())
    }
}

/// Rows the square canvas adds above (and below) a recorded eye of
/// `raw_h` rows — negative when the canvas is shorter and CROPS instead.
/// The canvas and the eye share their centre row, so the sensor's centre
/// row (the stabilization pose's time) stays the canvas centre.
pub fn canvas_pad_rows(raw_h: usize, canvas_h: usize) -> i32 {
    (canvas_h as i32 - raw_h as i32) / 2
}

/// One opaque black row of `w` pixels at `bpp` bytes per pixel (RGBA8 /
/// RGBA64LE), built once per stream for the canvas padding.
fn black_row(w: usize, bpp: usize) -> Vec<u8> {
    let px: &[u8] = match bpp {
        4 => &[0, 0, 0, 255],
        8 => &[0, 0, 0, 0, 0, 0, 255, 255],
        _ => { tracing::error!("unexpected BRAW bpp={bpp}"); return vec![0; w * bpp]; }
    };
    px.repeat(w)
}

/// Append one eye row from the helper's frame: a straight copy when the
/// helper emits RGBA (current builds), a swizzle for an older BGRA build.
#[inline]
fn copy_row(src: &[u8], bpp: usize, rgba: bool, dst: &mut Vec<u8>) {
    if rgba { dst.extend_from_slice(src); } else { bgra_to_rgba_row(src, bpp, dst); }
}

/// Copy one row of BGRA (8- or 16-bit) into an RGBA accumulator of the SAME
/// depth (RGBA8 / RGBA64LE) — a channel swizzle, nothing lost.
fn bgra_to_rgba_row(src: &[u8], bpp: usize, dst: &mut Vec<u8>) {
    match bpp {
        4 => for px in src.chunks_exact(4) { dst.extend_from_slice(&[px[2], px[1], px[0], px[3]]); },
        8 => for px in src.chunks_exact(8) {
            dst.extend_from_slice(&[px[4], px[5], px[2], px[3], px[0], px[1], px[6], px[7]]);
        },
        _ => tracing::error!("unexpected BRAW bpp={bpp}"),
    }
}

// ── Temporal noise reduction wrapper (macOS VideoToolbox) ─────────
//
// Wraps any [`FisheyePairIter`] and runs each eye's frames through an
// in-process `VTTemporalNoiseFilter` (see [`crate::vt_denoise`]) — the
// same algorithm the Python app reaches through its Swift helper, matched
// here without a subprocess. Source-domain denoise (before projection),
// mirroring the Python pipeline. Output order and frame count are
// preserved 1:1 (delayed by the filter's look-ahead, drained at EOF), so
// stabilization-by-index and audio sync downstream stay aligned.
/// Hands a source's 16-bit camera-linear eyes on as GPU pairs.
///
/// A raw take's frames normally arrive on the GPU, and what follows goes by
/// that: a view other than the half-equirect is developed from a reference
/// frame drawn from the pair's textures. When the frames have to pass
/// through memory first (the noise filter), they come out of it as buffers;
/// this puts them back on the GPU, so the same frame is developed the same
/// way whichever route it took.
pub struct CameraEyeUploader {
    inner: Box<dyn FisheyePairIter>,
    device: std::sync::Arc<crate::gpu::Device>,
}

impl CameraEyeUploader {
    pub fn new(inner: Box<dyn FisheyePairIter>, device: std::sync::Arc<crate::gpu::Device>) -> Self {
        Self { inner, device }
    }

    /// `pair` with its eyes on the GPU (a pair that is there already, or is
    /// not 16-bit, is handed back as it came).
    fn upload(&self, pair: FisheyePair) -> FisheyePair {
        let need = pair.eye_w as usize * pair.eye_h as usize * 8;
        // A pair of one eye has no right: its left goes up alone.
        let one_eye = pair.gpu.is_none() && pair.single_eye();
        if pair.gpu.is_some() || pair.bit_depth < 16 || pair.left.len() < need || (!one_eye && pair.right.len() < need) {
            return pair;
        }
        let eye = |bytes: &[u8]| -> wgpu::Texture {
            let tex = self.device.new_camera_eye_texture(pair.eye_w, pair.eye_h);
            // The buffer is RGBA64, little-endian: sixteen-bit samples as
            // they are where it is aligned for them, copied where it is not.
            match bytemuck::try_cast_slice::<u8, u16>(&bytes[..need]) {
                Ok(samples) if cfg!(target_endian = "little") => self.device.write_camera_eye_texture(&tex, samples),
                _ => {
                    let samples: Vec<u16> = bytes[..need].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                    self.device.write_camera_eye_texture(&tex, &samples);
                }
            }
            tex
        };
        let left = eye(&pair.left);
        let right = if one_eye { left.clone() } else { eye(&pair.right) };
        let gpu = GpuPair { left, right, one_eye, keep: Box::new(()) };
        FisheyePair {
            left: Vec::new(), right: Vec::new(),
            eye_w: pair.eye_w, eye_h: pair.eye_h, bit_depth: pair.bit_depth, pts_s: pair.pts_s,
            gpu: Some(std::sync::Arc::new(gpu)),
        }
    }
}

impl FisheyePairIter for CameraEyeUploader {
    fn next_pair(&mut self) -> Result<Option<FisheyePair>> {
        Ok(self.inner.next_pair()?.map(|pair| self.upload(pair)))
    }
    fn seek(&mut self, target_s: f64) -> Result<()> {
        self.inner.seek(target_s)
    }
    fn eye_dims(&self) -> (u32, u32) {
        self.inner.eye_dims()
    }
    fn source_decimation(&self) -> u32 {
        self.inner.source_decimation()
    }
    fn apply_braw_color(&mut self, params: &vr180_braw::BrawColorParams) -> Result<()> {
        self.inner.apply_braw_color(params)
    }
}

/// The coding camera-linear eyes go through the noise filter in.
///
/// The filter works on 10-bit video (YCbCr 4:2:0). A raw take's eyes are
/// 16-bit camera-linear values, not white-balanced: handed over as they
/// are, the deep shadows would get a handful of codes and every grey edge
/// would sit in the half-resolution colour planes. So each channel is first
/// scaled to the camera's neutral (a grey then has no colour to subsample)
/// and put through a logarithmic curve (`log(1 + x / TOE) / log(1 + 1 /
/// TOE)`: at black one of the sensor's 14-bit codes spans four to nine
/// 10-bit codes, depending on the channel, and at white a 10-bit code is
/// 0.7 % of full scale, both finer than the sensor's own noise there), and
/// the filter's output is taken back the same way.
pub struct LinearCoding {
    encode: [Vec<u16>; 3],
    decode: [Vec<u16>; 3],
}

impl LinearCoding {
    /// Where the curve turns from linear to logarithmic, as a share of white.
    pub const TOE: f64 = 1.0 / 1024.0;

    /// The coding for a camera whose neutral (a grey's camera values over
    /// its green) is `neutral`.
    pub fn new(neutral: [f32; 3]) -> Self {
        let least = neutral.iter().cloned().fold(f32::INFINITY, f32::min).max(1e-3) as f64;
        let span = (1.0 + 1.0 / Self::TOE).ln();
        let table = |gain: f64, forward: bool| -> Vec<u16> {
            (0..=u16::MAX as u32).map(|code| {
                let v = code as f64 / 65535.0;
                let out = if forward {
                    ((1.0 + (v * gain).min(1.0) / Self::TOE).ln() / span).min(1.0)
                } else {
                    (Self::TOE * ((v * span).exp() - 1.0) / gain).min(1.0)
                };
                (out * 65535.0).round() as u16
            }).collect()
        };
        let gains = neutral.map(|n| least / (n.max(1e-3) as f64));
        Self {
            encode: gains.map(|g| table(g, true)),
            decode: gains.map(|g| table(g, false)),
        }
    }

    /// Code (`forward`) or decode an eye of `width` RGBA64LE pixels a row, in place.
    pub fn apply(&self, rgba64: &mut [u8], width: usize, forward: bool) {
        let tables = if forward { &self.encode } else { &self.decode };
        crate::bayer::fill_rows(rgba64, width.max(1) * 8, |_, row| {
            for px in row.chunks_exact_mut(8) {
                for c in 0..3 {
                    let v = u16::from_le_bytes([px[2 * c], px[2 * c + 1]]);
                    px[2 * c..2 * c + 2].copy_from_slice(&tables[c][v as usize].to_le_bytes());
                }
            }
        });
    }
}

#[cfg(target_os = "macos")]
pub struct DenoisingFisheyeIter {
    inner: Box<dyn FisheyePairIter>,
    /// Camera-linear eyes are coded for the filter and decoded after it.
    linear: Option<LinearCoding>,
    strength: f32,
    eye_w: u32,
    eye_h: u32,
    bit_depth: u8,
    // Lazily created on the first pair (we need its bit depth).
    left: Option<crate::vt_denoise::VtDenoiser>,
    right: Option<crate::vt_denoise::VtDenoiser>,
    pending_pts: std::collections::VecDeque<f64>,
    ready: std::collections::VecDeque<FisheyePair>,
    /// First pair, kept only as the passthrough fallback for the
    /// degenerate single-frame clip (no temporal reference possible).
    first_pair: Option<FisheyePair>,
    pushed: usize,
    emitted: usize,
    inner_done: bool,
}

#[cfg(target_os = "macos")]
impl DenoisingFisheyeIter {
    /// Wrap `inner`, denoising at `strength` (0.0–1.0). Cheap — the
    /// VideoToolbox sessions are built lazily on the first frame.
    pub fn new(inner: Box<dyn FisheyePairIter>, strength: f32) -> Result<Self> {
        let (eye_w, eye_h) = inner.eye_dims();
        Ok(Self {
            inner,
            linear: None,
            strength,
            eye_w,
            eye_h,
            bit_depth: 8,
            left: None,
            right: None,
            pending_pts: std::collections::VecDeque::new(),
            ready: std::collections::VecDeque::new(),
            first_pair: None,
            pushed: 0,
            emitted: 0,
            inner_done: false,
        })
    }

    /// The source's eyes are 16-bit camera-linear values of a camera with
    /// this neutral (a raw take's): they pass the filter in [`LinearCoding`].
    pub fn with_linear_source(mut self, neutral: [f32; 3]) -> Self {
        self.linear = Some(LinearCoding::new(neutral));
        self
    }

    /// The two eyes' filters, or the left one alone for a source of one eye
    /// (`one_eye`: its pairs have no right).
    fn ensure_denoisers(&mut self, bit_depth: u8, one_eye: bool) -> Result<()> {
        if self.left.is_none() {
            self.bit_depth = bit_depth;
            self.left = Some(crate::vt_denoise::VtDenoiser::new(
                self.eye_w, self.eye_h, bit_depth, self.strength,
            )?);
            self.right = if one_eye { None } else {
                Some(crate::vt_denoise::VtDenoiser::new(self.eye_w, self.eye_h, bit_depth, self.strength)?)
            };
        }
        Ok(())
    }

    /// Hand out filtered frames: each left with its right, or with none
    /// where the source has one eye (`rights` is then empty).
    fn emit(&mut self, lefts: Vec<Vec<u8>>, rights: Vec<Vec<u8>>) {
        let mut rights = rights.into_iter();
        for mut l in lefts {
            let mut r = rights.next().unwrap_or_default();
            if let Some(code) = &self.linear {
                code.apply(&mut l, self.eye_w as usize, false);
                if !r.is_empty() {
                    code.apply(&mut r, self.eye_w as usize, false);
                }
            }
            let pts = self.pending_pts.pop_front().unwrap_or(0.0);
            self.emitted += 1;
            self.ready.push_back(FisheyePair {
                left: l,
                right: r,
                eye_w: self.eye_w,
                eye_h: self.eye_h,
                bit_depth: self.bit_depth,
                pts_s: pts,
                gpu: None,
            });
        }
    }
}

#[cfg(target_os = "macos")]
impl FisheyePairIter for DenoisingFisheyeIter {
    fn next_pair(&mut self) -> Result<Option<FisheyePair>> {
        loop {
            if let Some(p) = self.ready.pop_front() {
                return Ok(Some(p));
            }
            if self.inner_done {
                return Ok(None);
            }
            match self.inner.next_pair()? {
                Some(mut pair) => {
                    self.ensure_denoisers(pair.bit_depth, pair.single_eye())?;
                    if self.pushed == 0 {
                        self.first_pair = Some(pair.clone());
                    }
                    self.pushed += 1;
                    self.pending_pts.push_back(pair.pts_s);
                    if let Some(code) = self.linear.as_ref().filter(|_| pair.bit_depth >= 16) {
                        code.apply(&mut pair.left, self.eye_w as usize, true);
                        if self.right.is_some() {
                            code.apply(&mut pair.right, self.eye_w as usize, true);
                        }
                    }
                    let lefts = self.left.as_mut().unwrap().push(&pair.left)?;
                    let rights = match self.right.as_mut() {
                        Some(right) => right.push(&pair.right)?,
                        None => Vec::new(),
                    };
                    self.emit(lefts, rights);
                }
                None => {
                    self.inner_done = true;
                    if let Some(l) = self.left.as_mut() {
                        let lefts = l.finish()?;
                        let rights = match self.right.as_mut() {
                            Some(right) => right.finish()?,
                            None => Vec::new(),
                        };
                        self.emit(lefts, rights);
                    }
                    // Single-frame clip: nothing could be denoised — pass the
                    // one frame through untouched so the count is preserved.
                    if self.emitted == 0 {
                        if let Some(fp) = self.first_pair.take() {
                            self.ready.push_back(fp);
                        }
                    }
                }
            }
        }
    }

    fn seek(&mut self, target_s: f64) -> Result<()> {
        self.inner.seek(target_s)?;
        // The temporal window is meaningless across a seek — reset so the
        // next frame restarts the filter (fresh discontinuity).
        self.left = None;
        self.right = None;
        self.pending_pts.clear();
        self.ready.clear();
        self.first_pair = None;
        self.pushed = 0;
        self.emitted = 0;
        self.inner_done = false;
        Ok(())
    }

    fn eye_dims(&self) -> (u32, u32) {
        (self.eye_w, self.eye_h)
    }
    fn source_decimation(&self) -> u32 { self.inner.source_decimation() }
    fn apply_braw_color(&mut self, params: &vr180_braw::BrawColorParams) -> Result<()> {
        self.inner.apply_braw_color(params)
    }
}

/// Suppress "unused" warnings on the public symbol — every consumer
/// uses the trait by-value or by-reference.
#[allow(dead_code)]
fn _force_link(_: &dyn FisheyePairIter) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Camera-linear values pass the noise filter coded: a grey has the
    /// same code in every channel, the darkest sensor codes get codes of
    /// their own, and decoding gives the values back.
    #[test]
    fn linear_coding_balances_spreads_the_shadows_and_comes_back() {
        let neutral = [0.565_429_7f32, 1.0, 0.401_367_2];
        let code = LinearCoding::new(neutral);
        let px = |rgb: [u16; 3]| -> Vec<u8> { rgb.iter().chain(&[65535u16]).flat_map(|v| v.to_le_bytes()).collect() };
        let read = |b: &[u8]| -> [u16; 4] { [0, 1, 2, 3].map(|c| u16::from_le_bytes([b[2 * c], b[2 * c + 1]])) };
        // A grey: camera values in the neutral's ratio.
        for level in [0.002f32, 0.02, 0.18, 0.6, 1.0] {
            let grey = neutral.map(|n| (level * n * 65535.0).round() as u16);
            let mut b = px(grey);
            code.apply(&mut b, 1, true);
            let c = read(&b);
            assert!(c[0].abs_diff(c[1]) <= 40 && c[2].abs_diff(c[1]) <= 40, "grey at {level}: {c:?}");
            assert_eq!(c[3], 65535, "alpha is left alone");
            code.apply(&mut b, 1, false);
            let back = read(&b);
            for k in 0..3 {
                let tol = 2 + grey[k] / 2000;
                assert!(back[k].abs_diff(grey[k]) <= tol, "level {level} channel {k}: {} -> {}", grey[k], back[k]);
            }
        }
        // Black stays black, and the curve rises all the way.
        let mut b = px([0, 0, 0]);
        code.apply(&mut b, 1, true);
        assert_eq!(&read(&b)[..3], &[0, 0, 0]);
        for c in 0..3 {
            assert!(code.encode[c].windows(2).all(|w| w[1] >= w[0]) && code.decode[c].windows(2).all(|w| w[1] >= w[0]));
        }
        // One 14-bit sensor code above black (4 of these 16-bit codes) moves
        // the 10-bit picture (64 of these codes a step) by more than three of
        // its codes even in the channel with the least gain, green, and by
        // about nine in blue.
        assert!(code.encode[1][4] >= 3 * 64 && code.encode[2][4] >= 8 * 64, "one sensor code: green {} blue {}", code.encode[1][4], code.encode[2][4]);
        // At white the step of a 10-bit code is under one percent of full scale.
        let top = code.encode[2][65535] as usize;
        let below = code.decode[2][top - 64] as f64 / 65535.0;
        assert!(1.0 - below < 0.01, "blue at white: one 10-bit code = {}", 1.0 - below);
        // A whole eye in rows: every pixel is coded (rows on several cores).
        let (w, h) = (96usize, 200usize);
        let mut eye: Vec<u8> = (0..w * h).flat_map(|i| px([(i % 60000) as u16, (i * 7 % 60000) as u16, (i * 13 % 60000) as u16])).collect();
        let before = eye.clone();
        code.apply(&mut eye, w, true);
        assert!(eye.chunks_exact(8).zip(before.chunks_exact(8)).skip(1).all(|(a, b)| read(a)[1] >= read(b)[1] / 2 && read(a)[3] == 65535));
        code.apply(&mut eye, w, false);
        let worst = eye.chunks_exact(8).zip(before.chunks_exact(8)).flat_map(|(a, b)| (0..3).map(move |k| read(a)[k].abs_diff(read(b)[k]))).max().unwrap();
        assert!(worst <= 40, "round trip of an eye: worst {worst}");
    }

    /// Camera-linear eyes that had to pass through memory go back on the GPU
    /// as they are: the pair that comes out has its eyes there and nothing in
    /// memory, and what is read back from them is what went in. A pair that
    /// is on the GPU already, or is not 16-bit, is left as it came.
    #[test]
    fn eyes_that_passed_through_memory_go_back_on_the_gpu() {
        struct Once(Option<FisheyePair>);
        impl FisheyePairIter for Once {
            fn next_pair(&mut self) -> Result<Option<FisheyePair>> { Ok(self.0.take()) }
            fn seek(&mut self, _t: f64) -> Result<()> { Ok(()) }
            fn eye_dims(&self) -> (u32, u32) { (16, 8) }
        }
        let dev = std::sync::Arc::new(crate::gpu::Device::new().expect("device"));
        let eye = |seed: u16| -> Vec<u8> {
            (0..16u16 * 8).flat_map(|i| [i * 300 + seed, i * 111 + 7, 65535 - i * 200, 65535]).flat_map(|v| v.to_le_bytes()).collect()
        };
        let pair = FisheyePair { left: eye(1), right: eye(2), eye_w: 16, eye_h: 8, bit_depth: 16, pts_s: 1.25, gpu: None };
        let mut up = CameraEyeUploader::new(Box::new(Once(Some(pair.clone()))), dev.clone());
        assert_eq!(up.eye_dims(), (16, 8));
        let out = up.next_pair().unwrap().expect("a pair");
        assert!(out.left.is_empty() && out.right.is_empty());
        assert_eq!((out.eye_w, out.eye_h, out.bit_depth, out.pts_s), (16, 8, 16, 1.25));
        let gpu = out.gpu.as_deref().expect("eyes on the GPU");
        assert_eq!(dev.read_texture_rgba64(&gpu.left, 16, 8).unwrap(), pair.left);
        assert_eq!(dev.read_texture_rgba64(&gpu.right, 16, 8).unwrap(), pair.right);
        assert!(up.next_pair().unwrap().is_none());
        // An 8-bit pair is nothing of the sort: handed on untouched.
        let small = FisheyePair { left: vec![9u8; 16 * 8 * 4], right: vec![8u8; 16 * 8 * 4], eye_w: 16, eye_h: 8, bit_depth: 8, pts_s: 0.0, gpu: None };
        let out = CameraEyeUploader::new(Box::new(Once(Some(small.clone()))), dev).next_pair().unwrap().unwrap();
        assert!(out.gpu.is_none() && out.left == small.left && out.right == small.right);
    }

    /// The noise filter refuses a frame that is not in memory instead of
    /// reading past it (a raw take's eyes used to arrive that way), and a raw
    /// take's frames pass it with their tone where it was. Skipped where the
    /// filter does not run or the sample is not there.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_noise_filter_takes_a_raw_takes_frames_in_memory() {
        if !crate::vt_denoise::is_supported() { return; }
        let mut filter = crate::vt_denoise::VtDenoiser::new(1024, 1024, 16, 0.5).unwrap();
        let e = filter.push(&[]).unwrap_err().to_string();
        assert!(e.contains("not in memory"), "{e}");
        assert!(filter.push(&vec![0u8; 1024 * 1024 * 8 - 1]).is_err());
        let take = std::path::Path::new("/Volumes/Database/x6/1116 Raw Video/RAWVIDEO-20261116-162217");
        if !take.exists() { return; }
        // The take without a device hands out frames in memory.
        let mut plain = crate::x6_raw::X6RawIter::new(take, false, false, 1, None).unwrap();
        plain.seek(5.0).unwrap();
        let first = plain.next_pair().unwrap().unwrap();
        assert_eq!((first.left.len(), first.bit_depth, first.gpu.is_none()), (3840 * 3840 * 8, 16, true));
        let mut source = crate::x6_raw::X6RawIter::new(take, false, false, 1, None).unwrap();
        source.seek(5.0).unwrap();
        let mut filtered = DenoisingFisheyeIter::new(Box::new(source), 0.7).unwrap().with_linear_source(crate::x6_raw::BAYER.neutral);
        let out = filtered.next_pair().unwrap().unwrap();
        assert_eq!((out.left.len(), out.eye_w, out.bit_depth), (3840 * 3840 * 8, 3840, 16));
        assert!((out.pts_s - first.pts_s).abs() < 1e-9);
        // The middle of the eye: the same picture, to a part in a hundred of its level.
        let mean = |eye: &[u8]| -> [f64; 3] {
            let mut sum = [0f64; 3];
            let mut n = 0f64;
            for y in (1400..2400).step_by(7) {
                for x in (1400..2400).step_by(7) {
                    let at = (y * 3840 + x) * 8;
                    for c in 0..3 { sum[c] += u16::from_le_bytes([eye[at + 2 * c], eye[at + 2 * c + 1]]) as f64; }
                    n += 1.0;
                }
            }
            sum.map(|s| s / n)
        };
        let (a, b) = (mean(&first.left), mean(&out.left));
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() <= a[c] * 0.01 + 2.0, "channel {c}: {} -> {}", a[c], b[c]);
        }
    }

    /// Build a P010LE AVFrame filled with a single Y/U/V triple
    /// (10-bit video range values, e.g. Y=940 for white). Stores the
    /// 10-bit value in the top 10 bits of each 16-bit sample, which
    /// is the P010 convention.
    fn make_p010_frame(w: u32, h: u32, y10: u16, cb10: u16, cr10: u16)
        -> ffmpeg_next::frame::Video
    {
        let mut f = ffmpeg_next::frame::Video::new(
            ffmpeg_next::format::Pixel::P010LE, w, h,
        );
        // P010 stores the 10-bit value in the top 10 bits of each
        // 16-bit word — i.e. value_in_word = real_value << 6.
        let y_word  = (y10  as u32) << 6;
        let cb_word = (cb10 as u32) << 6;
        let cr_word = (cr10 as u32) << 6;

        // Y plane: w*h, 2 bytes each (LE).
        let y_stride = f.stride(0);
        let y_data = f.data_mut(0);
        for row in 0..h as usize {
            let off = row * y_stride;
            for col in 0..w as usize {
                let p = off + col * 2;
                y_data[p    ] = (y_word & 0xFF) as u8;
                y_data[p + 1] = ((y_word >> 8) & 0xFF) as u8;
            }
        }
        // UV plane: (w/2)*(h/2) pixels, interleaved Cb Cr (4 bytes per UV pixel).
        let uv_stride = f.stride(1);
        let uv_data = f.data_mut(1);
        for row in 0..(h / 2) as usize {
            let off = row * uv_stride;
            for col in 0..(w / 2) as usize {
                let p = off + col * 4;
                uv_data[p    ] = (cb_word & 0xFF) as u8;
                uv_data[p + 1] = ((cb_word >> 8) & 0xFF) as u8;
                uv_data[p + 2] = (cr_word & 0xFF) as u8;
                uv_data[p + 3] = ((cr_word >> 8) & 0xFF) as u8;
            }
        }
        f
    }

    /// Convert a single P010 (Y, Cb, Cr) triple through swscale into
    /// RGBA64LE using the same configuration that
    /// DualStreamFisheyeIter::scale_one applies (Rec.709 source +
    /// full-range destination + colorspace details). Returns the
    /// 16-bit RGBA at pixel (0,0).
    fn swscale_p010_to_rgba64(
        y10: u16, cb10: u16, cr10: u16,
    ) -> (u16, u16, u16, u16) {
        let w = 4;
        let h = 4;
        crate::decode::init();
        let mut src = make_p010_frame(w, h, y10, cb10, cr10);
        unsafe {
            let raw = src.as_mut_ptr();
            use ffmpeg_next::ffi::*;
            (*raw).colorspace      = AVColorSpace::AVCOL_SPC_BT709;
            (*raw).color_range     = AVColorRange::AVCOL_RANGE_MPEG;
            (*raw).color_primaries = AVColorPrimaries::AVCOL_PRI_BT709;
            (*raw).color_trc       = AVColorTransferCharacteristic::AVCOL_TRC_BT709;
        }
        let mut sws = crate::swscale::YuvToRgb::new(
            ffmpeg_next::format::Pixel::P010LE, w, h,
            ffmpeg_next::format::Pixel::RGBA64LE, w, h,
            ffmpeg_next::software::scaling::Flags::BICUBIC
                | ffmpeg_next::software::scaling::Flags::FULL_CHR_H_INT,
            false, false,
        ).expect("sws ctx");
        let mut dst = ffmpeg_next::frame::Video::empty();
        sws.run(&src, &mut dst).expect("sws run");
        // Pixel (0, 0) = first 8 bytes (RGBA, 2 bytes per channel LE).
        let d = dst.data(0);
        let r = u16::from_le_bytes([d[0], d[1]]);
        let g = u16::from_le_bytes([d[2], d[3]]);
        let b = u16::from_le_bytes([d[4], d[5]]);
        let a = u16::from_le_bytes([d[6], d[7]]);
        (r, g, b, a)
    }

    /// The P010LE → RGBA64LE conversion against Rec.709 at video range,
    /// computed here from each test colour's own 10-bit codes, and on the
    /// scale the GPU reads the result on (white = 65535).
    #[test]
    fn p010_to_rgba64_color_roundtrip() {
        // (description, y10, cb10, cr10): black, white, greys, and the codes
        // nearest the primaries and a few colours inside the gamut.
        let cases: &[(&str, u16, u16, u16)] = &[
            ("black", 64, 512, 512),
            ("white", 940, 512, 512),
            ("gray", 502, 512, 512),
            ("dark gray", 150, 512, 512),
            ("red", 250, 410, 960),
            ("green", 691, 167, 105),
            ("blue", 127, 960, 471),
            ("skin", 600, 450, 580),
            ("teal", 400, 580, 400),
        ];
        // Half a 10-bit code. (The bound used to be ±2 %, wide enough to
        // hide swscale's own 16-bit scale: white came back as 65283.)
        let tolerance = 32.0;
        for (name, y, cb, cr) in cases {
            let (r, g, b, _a) = swscale_p010_to_rgba64(*y, *cb, *cr);
            let (yn, pb, pr) = ((*y as f64 - 64.0) / 876.0, (*cb as f64 - 512.0) / 896.0, (*cr as f64 - 512.0) / 896.0);
            let er = yn + 1.5748 * pr;
            let eb = yn + 1.8556 * pb;
            let eg = (yn - 0.2126 * er - 0.0722 * eb) / 0.7152;
            let want = [er, eg, eb].map(|v| v.clamp(0.0, 1.0) * 65535.0);
            let d = [r as f64 - want[0], g as f64 - want[1], b as f64 - want[2]];
            eprintln!("{name}: Y/Cb/Cr=({y},{cb},{cr}) → R/G/B=({r},{g},{b}), exact ({:.0},{:.0},{:.0}), Δ=({:+.0},{:+.0},{:+.0})",
                want[0], want[1], want[2], d[0], d[1], d[2]);
            assert!(d.iter().all(|v| v.abs() <= tolerance), "{name}: out=({r},{g},{b}) against ({:.0},{:.0},{:.0})", want[0], want[1], want[2]);
        }
    }

    /// Decode-throughput micro-benchmark against a real .osv file (if
    /// present). Times pulling N frames through DualStreamFisheyeIter
    /// with VT decode + scaler downsample, reports fps.
    ///
    /// Useful for spot-checking that VT is actually engaged (sw decode
    /// of 3840×3840 10-bit HEVC × 2 streams runs at single-digit fps).
    #[test]
    fn bench_osv_decode_throughput() {
        let candidates = [
            "/Volumes/Silver/250826OSV Swap/CAM_20250811172419_0044_D.OSV",
            "/Volumes/Silver/develop/vr180_fisheye_converter/CAM_20260225224810_0003_D.osv",
        ];
        for path_str in candidates {
            let path = std::path::Path::new(path_str);
            if !path.exists() { continue; }
            let mut it = match DualStreamFisheyeIter::new_with_swap(
                path, crate::decode::HwDecode::Auto, 60, true,
            ) {
                Ok(it) => it,
                Err(e) => { eprintln!("skip bench {path_str}: {e}"); continue; }
            };
            let (w, h) = it.eye_dims();
            eprintln!("VT engaged: {:?}", it.hw_active);
            let t = std::time::Instant::now();
            let mut n = 0u32;
            while let Ok(Some(_pair)) = it.next_pair() { n += 1; }
            let elapsed = t.elapsed();
            let fps = n as f64 / elapsed.as_secs_f64();
            eprintln!(
                "BENCH {} → {} frames @ {}x{} in {:.2?} = {:.1} fps",
                path_str, n, w, h, elapsed, fps
            );
            // 30 fps real-time threshold for the typical 29.97 fps OSV.
            if n >= 30 {
                assert!(fps >= 20.0, "decode too slow for real-time: {fps:.1} fps");
            }
            break;
        }
    }

    #[test]
    fn braw_canvas_pad_and_crop_rows() {
        // PYXIS 12288×5112 → 6144² eyes: 516 black rows above and below.
        assert_eq!(canvas_pad_rows(5112, 6144), 516);
        // 12288×6480 (17:9) → 6144²: 168 rows cropped top and bottom.
        assert_eq!(canvas_pad_rows(6480, 6144), -168);
        // URSA 8160×7200 tracks → 8160²: 480 padded.
        assert_eq!(canvas_pad_rows(7200, 8160), 480);
        assert_eq!(black_row(2, 4), vec![0, 0, 0, 255, 0, 0, 0, 255]);
        assert_eq!(black_row(1, 8), vec![0, 0, 0, 0, 0, 0, 255, 255]);
        let mut row = Vec::new();
        copy_row(&[1, 2, 3, 4], 4, true, &mut row);
        copy_row(&[1, 2, 3, 4], 4, false, &mut row);
        assert_eq!(row, vec![1, 2, 3, 4, 3, 2, 1, 4]);
    }

    #[test]
    fn bgra8_to_rgba8_swizzle() {
        // One BGRA8 pixel: B=10, G=20, R=30, A=255 → R=30, G=20, B=10, A=255.
        let src = vec![10u8, 20, 30, 255];
        let mut dst = Vec::new();
        bgra_to_rgba_row(&src, 4, &mut dst);
        assert_eq!(dst, vec![30, 20, 10, 255]);
    }

    #[test]
    fn bgra16le_to_rgba64le_keeps_both_bytes() {
        // BGRA16 LE: B = 0x0102 = bytes [02, 01], G = 0x0304 = [04, 03],
        // R = 0x0506 = [06, 05], A = 0x0708 = [08, 07] → RGBA64LE
        // [06 05, 04 03, 02 01, 08 07]: a swizzle, no truncation.
        let src = vec![0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07];
        let mut dst = Vec::new();
        bgra_to_rgba_row(&src, 8, &mut dst);
        assert_eq!(dst, vec![0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x08, 0x07]);
    }
}
