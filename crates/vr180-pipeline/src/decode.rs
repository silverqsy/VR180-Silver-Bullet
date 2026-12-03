//! ffmpeg-next decode wrapper.
//!
//! Phase 0.2 deliverable: `extract_gpmf_stream` — pull all packets
//! from the .360 file's GoPro metadata data-stream into a single
//! byte buffer. This replaces the Python pipeline's
//! `ffmpeg -i <path> -map 0:3 -c copy -f rawvideo -` subprocess
//! call: in-process libav, no fork, no stdout pipe.
//!
//! Phase 0.4 — software video decode of the two HEVC streams (s0 + s4).
//! Phase 0.6 — hardware decode (VideoToolbox / NVDEC) with
//! IOSurface ↔ Metal or CUDA ↔ Vulkan interop into wgpu.

use crate::{Error, Result};
use crate::spherical_inject::find_atom;
use std::path::Path;

/// Initialize libav once per process (idempotent — `ffmpeg::init()`
/// guards itself internally). Call before the first ffmpeg-next op.
pub fn init() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // `init()` returns Result but the only failure mode is "already
        // initialized," which we want to ignore.
        let _ = ffmpeg_next::init();
        // Quiet libav's per-frame stderr chatter unless the user opts in
        // via RUST_LOG / FFREPORT.
        ffmpeg_next::util::log::set_level(ffmpeg_next::util::log::Level::Error);
    });
}

/// FourCC `'gpmd'` as a little-endian `u32` — the codec tag GoPro
/// uses for the GPMF telemetry data stream in `.360` / `.mp4` files.
/// Stored as bytes `g`,`p`,`m`,`d` on disk; the libav `AVCodecParameters::codec_tag`
/// field is a u32 in host (LE) byte order on Apple Silicon / x86.
const GPMD_TAG: u32 = u32::from_le_bytes(*b"gpmd");

/// Progress sink for a long, scattered metadata read — e.g. the DJI `djmd`
/// per-frame quaternion track, which is one tiny sample per video frame
/// interleaved across the whole file and takes tens of seconds to read cold
/// over a high-latency mount (SMB/NAS). `total` is the chunk count of the
/// dominant track (set once the sample table is parsed); `done` is bumped per
/// chunk as the concurrent reader completes it. The GUI polls
/// [`ReadProgress::percent`] to show a "% loaded" while stabilization data
/// streams in.
#[derive(Default)]
pub struct ReadProgress {
    pub done: std::sync::atomic::AtomicUsize,
    pub total: std::sync::atomic::AtomicUsize,
    /// PAUSE the scattered read between chunks: the chunk reader sleeps (keeping
    /// the buffer + `done` count) until resumed or aborted, so it can RESUME
    /// later — used when the user toggles stabilization off then on. The reader
    /// thread stays alive (and holds the file handle) while paused.
    pub pause: std::sync::atomic::AtomicBool,
    /// ABORT the read entirely (the chunk reader bails with an error). Set on
    /// decoder teardown so a paused read doesn't leak its thread / file handle.
    pub abort: std::sync::atomic::AtomicBool,
}

impl ReadProgress {
    /// Completion as 0..=100. Returns 0 until `total` is known (the sample
    /// table is still being parsed), then climbs monotonically to 100.
    pub fn percent(&self) -> u32 {
        use std::sync::atomic::Ordering::Relaxed;
        let total = self.total.load(Relaxed);
        if total == 0 { return 0; }
        let done = self.done.load(Relaxed).min(total);
        ((done as u64 * 100) / total as u64) as u32
    }
}

/// Pull the entire GPMF (GoPro Metadata Format) data stream from a
/// .360 file into memory. Equivalent to the Python pipeline's
/// `ffmpeg -i <path> -map 0:3 -c copy -f rawvideo -` subprocess.
///
/// Stream selection: we look specifically for the data stream whose
/// codec tag is `gpmd` (GoPro Metadata). A `.360` file typically
/// has two data streams — index 2 is `tmcd` (timecode, ~4 bytes total)
/// and index 3 is `gpmd` (GPMF telemetry, hundreds of KB). Picking
/// "best Data" returns the timecode, which is wrong.
pub fn extract_gpmf_stream(path: &Path) -> Result<Vec<u8>> {
    init();

    // Fast path: read ONLY the `gpmd` track's samples by parsing the MP4
    // sample table, instead of demuxing the whole file. GoPro `.360`
    // chapters are ~11 GB each but carry only tens of MB of telemetry.
    // Demuxing reads the ENTIRE file — the mov demuxer reads every video
    // sample's bytes even with AVDISCARD_ALL set, since the discard check
    // happens only after the packet is read. On load we do this once for
    // the info panel and once per segment for the stab build, so a
    // multi-segment clip was tens of seconds of pure I/O before the first
    // frame. The sample-table read touches ~moov + the gpmd samples (a few
    // tens of MB) — ~0.05 s. Fall back to the demuxer on any parse miss so
    // an unusual container still works (just slower).
    match extract_gpmf_via_sample_table(path) {
        Ok(blob) if !blob.is_empty() => return Ok(blob),
        Ok(_) => tracing::debug!("gpmf: sample-table read empty for {path:?}; demuxing"),
        Err(e) => tracing::debug!("gpmf: sample-table read failed for {path:?}: {e}; demuxing"),
    }
    extract_gpmf_via_demux(path)
}

/// Original full-demux GPMF extraction — reads every packet and keeps the
/// `gpmd` ones. Correct but reads the whole file; used only as a fallback
/// when [`extract_gpmf_via_sample_table`] can't parse the container.
fn extract_gpmf_via_demux(path: &Path) -> Result<Vec<u8>> {
    let mut ictx = ffmpeg_next::format::input(path)
        .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;

    let stream_idx = find_gpmd_stream(&ictx)
        .ok_or_else(|| Error::Ffmpeg(
            format!("no `gpmd` data stream in {path:?}")
        ))?;

    // Pre-size: GPMF telemetry is roughly 5-15 KB/s of footage. For a
    // 30-second clip that's ~300 KB; for an hour ~50 MB. Either way
    // it's fine to materialize in memory.
    let mut out = Vec::with_capacity(512 * 1024);
    for (stream, packet) in ictx.packets() {
        if stream.index() == stream_idx {
            if let Some(data) = packet.data() {
                out.extend_from_slice(data);
            }
        }
    }

    if out.is_empty() {
        return Err(Error::Ffmpeg(format!(
            "GPMF data stream {} of {path:?} was empty", stream_idx
        )));
    }
    Ok(out)
}

/// Read only the `gpmd` telemetry track by walking the ISO-BMFF sample
/// table: locate `moov` (cheap — seeks past `mdat`), find the `trak` whose
/// `stsd` sample-entry format is `gpmd`, then concatenate that track's
/// samples chunk-by-chunk via direct file reads. The concatenation of the
/// samples is byte-identical to demuxing the `gpmd` packets in order.
fn extract_gpmf_via_sample_table(path: &Path) -> Result<Vec<u8>> {
    extract_data_track_via_sample_table(path, b"gpmd", None)
}

/// Read ONLY a data track's samples (GoPro `gpmd` telemetry / DJI `djmd`
/// metadata) by parsing the MP4 sample table — locate `moov` (seeking past
/// `mdat`), find EVERY `trak` whose `stsd` sample-entry format is `tag`,
/// concat each one's samples chunk-by-chunk, and return the LARGEST blob.
/// (DJI writes two `djmd` tracks; the big one carries the per-frame
/// protobuf — `extract_dji_meta_stream` picks the largest the same way.)
/// The concatenation is byte-identical to demuxing that track's packets.
fn extract_data_track_via_sample_table(path: &Path, tag: &[u8; 4], progress: Option<&ReadProgress>) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};

    let mut f = std::fs::File::open(path)?;
    let fsize = f.metadata()?.len();

    // 1. Top-level scan for `moov` — reads box headers only, seeking past
    //    the multi-GB `mdat` without reading it.
    let mut moov_off: Option<u64> = None;
    let mut moov_sz: u64 = 0;
    let mut pos: u64 = 0;
    while pos + 8 <= fsize {
        let mut hdr = [0u8; 16];
        f.seek(SeekFrom::Start(pos))?;
        f.read_exact(&mut hdr[..8])?;
        let sz32 = u32::from_be_bytes(hdr[0..4].try_into().unwrap());
        let btag = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let sz: u64 = if sz32 == 1 {
            f.read_exact(&mut hdr[8..16])?;
            u64::from_be_bytes(hdr[8..16].try_into().unwrap())
        } else if sz32 == 0 {
            fsize - pos
        } else {
            sz32 as u64
        };
        if sz < 8 { break; }
        if &btag == b"moov" { moov_off = Some(pos); moov_sz = sz; break; }
        pos = pos.checked_add(sz).ok_or_else(|| Error::Ffmpeg("mp4: box overflow".into()))?;
    }
    let moov_off = moov_off.ok_or_else(|| Error::Ffmpeg("mp4: no moov".into()))?;
    if moov_sz < 8 || moov_off + moov_sz > fsize {
        return Err(Error::Ffmpeg("mp4: bad moov size".into()));
    }

    // 2. Read moov into memory (small relative to the file).
    let mut moov = vec![0u8; moov_sz as usize];
    f.seek(SeekFrom::Start(moov_off))?;
    f.read_exact(&mut moov)?;
    let (mv0, mvsz) = find_atom(&moov, 0, moov.len(), b"moov")
        .ok_or_else(|| Error::Ffmpeg("mp4: moov header".into()))?;

    // 3. Read every matching track; keep the largest concatenation.
    let stbls = find_data_track_stbls(&moov, mv0, mvsz, tag);
    if stbls.is_empty() {
        return Err(Error::Ffmpeg(format!(
            "mp4: no {} trak", std::str::from_utf8(tag).unwrap_or("?"))));
    }
    // Attach progress to the DOMINANT track only (the per-frame metadata one),
    // so the % climbs monotonically instead of dipping when a second, tiny
    // track's chunks get added to the total. (An OSV has two `djmd` tracks.)
    let big_idx = (0..stbls.len())
        .max_by_key(|&i| stbl_total_sample_bytes(&moov, stbls[i]));
    let mut best: Vec<u8> = Vec::new();
    for (i, stbl) in stbls.into_iter().enumerate() {
        let prog = if Some(i) == big_idx { progress } else { None };
        let blob = read_stbl_samples(&mut f, fsize, &moov, stbl, prog)?;
        if blob.len() > best.len() { best = blob; }
    }
    if best.is_empty() {
        return Err(Error::Ffmpeg("mp4: data track empty".into()));
    }
    Ok(best)
}

/// Concatenate ONE track's samples via direct file reads, using its
/// `stsz` (sizes) + `stsc` (sample→chunk) + `stco`/`co64` (chunk offsets).
/// Samples within a chunk are contiguous, so one read per chunk = the
/// concatenated samples.
fn read_stbl_samples(
    f: &mut std::fs::File,
    fsize: u64,
    moov: &[u8],
    stbl: (usize, usize),
    progress: Option<&ReadProgress>,
) -> Result<Vec<u8>> {
    let be32 = |b: &[u8], o: usize| -> Result<u32> {
        b.get(o..o + 4).map(|s| u32::from_be_bytes(s.try_into().unwrap()))
            .ok_or_else(|| Error::Ffmpeg("mp4: short read (u32)".into()))
    };
    let be64 = |b: &[u8], o: usize| -> Result<u64> {
        b.get(o..o + 8).map(|s| u64::from_be_bytes(s.try_into().unwrap()))
            .ok_or_else(|| Error::Ffmpeg("mp4: short read (u64)".into()))
    };
    let (sb0, sbsz) = stbl;

    // Sample sizes (stsz: constant or per-sample).
    let (zo, zsz) = find_atom(moov, sb0 + 8, sb0 + sbsz, b"stsz")
        .ok_or_else(|| Error::Ffmpeg("mp4: stsz".into()))?;
    let const_size = be32(moov, zo + 12)?;
    let sample_count = be32(moov, zo + 16)? as usize;
    let sizes: Vec<u32> = if const_size != 0 {
        vec![const_size; sample_count]
    } else {
        let base = zo + 20;
        if base + sample_count * 4 > zo + zsz {
            return Err(Error::Ffmpeg("mp4: stsz entries".into()));
        }
        (0..sample_count).map(|i| be32(moov, base + i * 4)).collect::<Result<_>>()?
    };

    // Chunk offsets (stco 32-bit or co64 64-bit).
    let chunk_offsets: Vec<u64> = if let Some((o, s)) = find_atom(moov, sb0 + 8, sb0 + sbsz, b"stco") {
        let n = be32(moov, o + 12)? as usize;
        if o + 16 + n * 4 > o + s { return Err(Error::Ffmpeg("mp4: stco entries".into())); }
        (0..n).map(|i| be32(moov, o + 16 + i * 4).map(|v| v as u64)).collect::<Result<_>>()?
    } else if let Some((o, s)) = find_atom(moov, sb0 + 8, sb0 + sbsz, b"co64") {
        let n = be32(moov, o + 12)? as usize;
        if o + 16 + n * 8 > o + s { return Err(Error::Ffmpeg("mp4: co64 entries".into())); }
        (0..n).map(|i| be64(moov, o + 16 + i * 8)).collect::<Result<_>>()?
    } else {
        return Err(Error::Ffmpeg("mp4: no stco/co64".into()));
    };

    // Sample-to-chunk runs (first_chunk 1-based, samples_per_chunk).
    let (co, csz) = find_atom(moov, sb0 + 8, sb0 + sbsz, b"stsc")
        .ok_or_else(|| Error::Ffmpeg("mp4: stsc".into()))?;
    let stsc_n = be32(moov, co + 12)? as usize;
    if co + 16 + stsc_n * 12 > co + csz {
        return Err(Error::Ffmpeg("mp4: stsc entries".into()));
    }
    let runs: Vec<(u32, u32)> = (0..stsc_n)
        .map(|i| Ok((be32(moov, co + 16 + i * 12)?, be32(moov, co + 16 + i * 12 + 4)?)))
        .collect::<Result<_>>()?;
    if runs.is_empty() {
        return Err(Error::Ffmpeg("mp4: empty stsc".into()));
    }

    let total: usize = sizes.iter().map(|&s| s as usize).sum();

    // First pass — pure arithmetic, no I/O: resolve every chunk's (offset, len).
    let mut ranges: Vec<(u64, usize)> = Vec::with_capacity(chunk_offsets.len());
    let mut sample_cursor = 0usize;
    for (c, &chunk_off) in chunk_offsets.iter().enumerate() {
        let chunk_1 = (c + 1) as u32;
        let mut spc = 0u32;
        for &(fc, s) in &runs {
            if fc <= chunk_1 { spc = s; } else { break; }
        }
        let mut chunk_len: u64 = 0;
        for k in 0..spc as usize {
            match sizes.get(sample_cursor + k) {
                Some(&s) => chunk_len += s as u64,
                None => break,
            }
        }
        if chunk_len > 0 {
            if chunk_off + chunk_len > fsize {
                return Err(Error::Ffmpeg("mp4: chunk past EOF".into()));
            }
            ranges.push((chunk_off, chunk_len as usize));
        }
        sample_cursor += spc as usize;
        if sample_cursor >= sizes.len() { break; }
    }

    // Second pass — read the chunks. A long OSV / `.360` interleaves ONE tiny
    // metadata sample per chunk, so this is thousands of small, SCATTERED reads.
    // Done sequentially it is latency-bound — tens of seconds on a high-latency
    // mount (SMB/NAS), where each read is a full request round-trip. Issue them
    // concurrently (positioned reads on the shared handle) so the latency
    // overlaps; the total bytes are only a few MB, so it's never bandwidth-bound.
    if let Some(p) = progress {
        p.total.fetch_add(ranges.len(), std::sync::atomic::Ordering::Relaxed);
    }
    let parts = read_ranges_concurrent(f, &ranges, progress)?;
    let mut out = Vec::with_capacity(total);
    for p in &parts { out.extend_from_slice(p); }
    Ok(out)
}

/// Read many `(offset, len)` byte ranges from `f` and return them in order.
/// On Unix this fans the reads out across worker threads using positioned reads
/// (`read_exact_at`, which doesn't touch the shared file cursor) so per-request
/// latency on a high-latency mount overlaps instead of summing — the difference
/// between a long OSV's metadata loading in ~1 s vs. ~minute over SMB. Other
/// platforms fall back to a sequential clone-and-seek read.
#[cfg(unix)]
fn read_ranges_concurrent(f: &std::fs::File, ranges: &[(u64, usize)], progress: Option<&ReadProgress>) -> Result<Vec<Vec<u8>>> {
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::Ordering::Relaxed;
    let n = ranges.len();
    let mut out: Vec<Vec<u8>> = ranges.iter().map(|&(_, l)| vec![0u8; l]).collect();
    if n <= 1 {
        if n == 1 {
            f.read_exact_at(&mut out[0], ranges[0].0)
                .map_err(|e| Error::Ffmpeg(format!("mp4: chunk read: {e}")))?;
            if let Some(p) = progress { p.done.fetch_add(1, Relaxed); }
        }
        return Ok(out);
    }
    // Enough concurrency to hide ~1-2 ms SMB request latency over thousands of
    // chunks, capped so we don't spawn absurd thread counts on short clips.
    let workers = n.min(64);
    let per = (n + workers - 1) / workers;
    let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    std::thread::scope(|scope| {
        let mut rest: &mut [Vec<u8>] = &mut out;
        let mut base = 0usize;
        while base < n {
            let take = per.min(n - base);
            let (head, tail) = rest.split_at_mut(take);
            let rs = &ranges[base..base + take];
            let errref = &err;
            scope.spawn(move || {
                for (buf, &(off, _)) in head.iter_mut().zip(rs) {
                    if let Some(p) = progress {
                        // Pause (sleep, keep state) until resumed or aborted.
                        while p.pause.load(Relaxed) && !p.abort.load(Relaxed) {
                            std::thread::sleep(std::time::Duration::from_millis(50));
                        }
                        if p.abort.load(Relaxed) { return; }
                    }
                    if let Err(e) = f.read_exact_at(buf, off) {
                        *errref.lock().unwrap() = Some(format!("{e}"));
                        return;
                    }
                    if let Some(p) = progress { p.done.fetch_add(1, Relaxed); }
                }
            });
            rest = tail;
            base += take;
        }
    });
    if progress.map_or(false, |p| p.abort.load(Relaxed)) {
        return Err(Error::Ffmpeg("mp4: chunk read aborted".into()));
    }
    if let Some(e) = err.into_inner().unwrap() {
        return Err(Error::Ffmpeg(format!("mp4: concurrent chunk read: {e}")));
    }
    Ok(out)
}

#[cfg(not(unix))]
fn read_ranges_concurrent(f: &std::fs::File, ranges: &[(u64, usize)], progress: Option<&ReadProgress>) -> Result<Vec<Vec<u8>>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut fh = f.try_clone().map_err(|e| Error::Ffmpeg(format!("mp4: clone handle: {e}")))?;
    let mut out = Vec::with_capacity(ranges.len());
    for &(off, len) in ranges {
        if let Some(p) = progress {
            use std::sync::atomic::Ordering::Relaxed;
            while p.pause.load(Relaxed) && !p.abort.load(Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if p.abort.load(Relaxed) {
                return Err(Error::Ffmpeg("mp4: chunk read aborted".into()));
            }
        }
        let mut buf = vec![0u8; len];
        fh.seek(SeekFrom::Start(off)).map_err(|e| Error::Ffmpeg(format!("mp4: seek: {e}")))?;
        fh.read_exact(&mut buf).map_err(|e| Error::Ffmpeg(format!("mp4: read: {e}")))?;
        out.push(buf);
        if let Some(p) = progress { p.done.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
    }
    Ok(out)
}

#[cfg(test)]
mod nominal_rate_tests {
    /// A clip that lost only a few frames still probes at its NOMINAL rate:
    /// the average of these reads 0.1 – 0.4 % low, inside the tolerance a
    /// constant-rate file is given, and an export at that rate drifts off
    /// its audio. Skipped when the samples are not mounted.
    #[test]
    fn a_few_dropped_frames_still_probe_nominal() {
        for (path, nominal) in [
            // 2 of 1893 frames missing — average 59.877
            ("/Volumes/Database/x6/1110/drop frame/VID_20261110_144829_00_004.insv", 60000.0_f32 / 1001.0),
            // 8 of 1835 missing — average 29.839
            ("/Volumes/Database/x6/1110/drop frame/VID_20261110_145620_00_009.insv", 30000.0 / 1001.0),
            // no holes
            ("/Volumes/Database/x6/1110/VID_20261110_144736_00_003.insv", 60000.0 / 1001.0),
        ] {
            let p = std::path::Path::new(path);
            if !p.exists() { eprintln!("skip: {path} not present"); continue; }
            let probe = super::probe_video(p).expect("probe");
            assert!((probe.fps - nominal).abs() < 1e-3, "{path}: probed {} fps, nominal {nominal}", probe.fps);
        }
    }

    /// The probe reports both eyes' stream bit rates of a dual-stream clip
    /// (sample bytes over the track's duration). Skipped when not mounted.
    #[test]
    fn dual_stream_bit_rates() {
        let p = std::path::Path::new("/Volumes/Database/x6/1110/VID_20261110_144736_00_003.insv");
        if !p.exists() { eprintln!("skip: sample not present"); return; }
        let probe = super::probe_video(p).expect("probe");
        // 126.64 and 126.01 Mbps per eye; the file is 1002 MB over 31.13 s
        // (video + a 6 MB trailer + audio), i.e. the two together.
        let [a, b] = probe.video_bitrates_bps;
        assert!((a as f64 / 126_637_340.0 - 1.0).abs() < 0.01, "stream 0: {a}");
        assert!((b as f64 / 126_014_114.0 - 1.0).abs() < 0.01, "stream 1: {b}");
        let file_bps = std::fs::metadata(p).unwrap().len() as f64 * 8.0 / probe.duration_sec;
        assert!(((a + b) as f64 / file_bps) > 0.95 && ((a + b) as f64 / file_bps) < 1.0, "{} vs {file_bps}", a + b);
    }
}

#[cfg(test)]
mod gpmf_fast_tests {
    use super::*;
    /// The sample-table read must be byte-identical to demuxing, and far
    /// faster. Skips when the reference clip isn't mounted.
    #[test]
    fn fast_matches_demux() {
        let p = std::path::Path::new("/Volumes/Silver/0407rider/GS010191.360");
        if !p.exists() { eprintln!("skip fast_matches_demux: {p:?} not present"); return; }
        super::init();
        let t0 = std::time::Instant::now();
        let fast = extract_gpmf_via_sample_table(p).expect("sample-table");
        let t_fast = t0.elapsed();
        let t1 = std::time::Instant::now();
        let slow = extract_gpmf_via_demux(p).expect("demux");
        let t_slow = t1.elapsed();
        eprintln!("gpmf fast={} bytes in {t_fast:?}  demux={} bytes in {t_slow:?}",
            fast.len(), slow.len());
        assert_eq!(fast.len(), slow.len(), "gpmf length differs");
        assert!(fast == slow, "gpmf bytes differ");
    }

    /// DJI `djmd` sample-table read must equal the demux (largest track),
    /// and be far faster. Skips when no reference `.osv` is mounted.
    #[test]
    fn djmd_fast_matches_demux() {
        let p = std::path::Path::new("/Volumes/Silver/060613GC/CAM_20260613172639_0038_D.OSV");
        if !p.exists() { eprintln!("skip djmd test: no reference .osv"); return; }
        super::init();
        let fast = extract_data_track_via_sample_table(p, b"djmd", None).expect("sample-table");
        let slow = extract_dji_meta_stream_demux(p).expect("demux");
        assert_eq!(fast.len(), slow.len(), "djmd length differs");
        assert!(fast == slow, "djmd bytes differ");
    }

    /// The fast calib-only read must be a byte-prefix of the full djmd blob
    /// (the first sample sits at the head), and must actually contain the
    /// `video_meta` calib container (protobuf field 2) — i.e. begin with a
    /// length-delimited field-2 tag (0x12). If this holds, the preview can
    /// dewarp from the first sample without reading the per-frame quats.
    #[test]
    fn djmd_calib_blob_is_prefix_with_field2() {
        let p = std::path::Path::new("/Volumes/Silver/060613GC/CAM_20260613172639_0038_D.OSV");
        if !p.exists() { eprintln!("skip djmd calib test: no reference .osv"); return; }
        super::init();
        let head = extract_dji_calib_blob(p).expect("calib blob");
        let full = extract_data_track_via_sample_table(p, b"djmd", None).expect("sample-table");
        eprintln!("calib head = {} bytes; full djmd = {} bytes", head.len(), full.len());
        assert!(!head.is_empty(), "calib head empty");
        assert!(head.len() <= full.len(), "head longer than full");
        assert_eq!(&full[..head.len()], &head[..], "calib head is not a prefix of full blob");
        // The top-level message must carry field 2 (video_meta/calib) somewhere
        // in the first sample. protobuf tag for field 2, length-delimited = 0x12.
        assert!(head.iter().any(|&b| b == 0x12),
            "first djmd sample has no field-2 (calib) tag — calib not in sample 0");
    }
}

/// `stbl` (off, size) of EVERY track whose `stsd` sample-entry format is
/// `tag`, by walking `trak` siblings inside `moov`. (Usually one for
/// `gpmd`; two for DJI `djmd` — the caller picks the largest.)
fn find_data_track_stbls(
    moov: &[u8], moov_off: usize, moov_sz: usize, tag: &[u8; 4],
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let end = moov_off + moov_sz;
    let mut pos = moov_off + 8;
    while pos + 8 <= end {
        let sz32 = match moov.get(pos..pos + 4) {
            Some(b) => u32::from_be_bytes(b.try_into().unwrap()),
            None => break,
        };
        let btag = &moov[pos + 4..pos + 8];
        let sz = if sz32 == 1 {
            match moov.get(pos + 8..pos + 16) {
                Some(b) => u64::from_be_bytes(b.try_into().unwrap()) as usize,
                None => break,
            }
        } else if sz32 == 0 {
            end - pos
        } else {
            sz32 as usize
        };
        if sz < 8 || pos + sz > end { break; }
        if btag == b"trak" {
            // trak → mdia → minf → stbl → stsd; check the first entry fourcc.
            if let Some(mdia) = find_atom(moov, pos + 8, pos + sz, b"mdia") {
                if let Some(minf) = find_atom(moov, mdia.0 + 8, mdia.0 + mdia.1, b"minf") {
                    if let Some(stbl) = find_atom(moov, minf.0 + 8, minf.0 + minf.1, b"stbl") {
                        if let Some(stsd) = find_atom(moov, stbl.0 + 8, stbl.0 + stbl.1, b"stsd") {
                            // stsd: 8 hdr + 4 ver/flags + 4 entry_count, then
                            // entry: 4 size + 4 format fourcc.
                            if moov.get(stsd.0 + 20..stsd.0 + 24) == Some(tag.as_slice()) {
                                out.push(stbl);
                            }
                        }
                    }
                }
            }
        }
        pos += sz;
    }
    out
}

/// Find the stream index whose codec tag is `gpmd`. Returns the first
/// match in stream-index order. Returns `None` if no such stream exists.
fn find_gpmd_stream(ictx: &ffmpeg_next::format::context::Input) -> Option<usize> {
    for stream in ictx.streams() {
        // SAFETY: `AVCodecParameters` is exposed as a raw pointer; we
        // only read POD fields (`codec_tag`).
        let tag = unsafe { (*stream.parameters().as_ptr()).codec_tag };
        if tag == GPMD_TAG {
            return Some(stream.index());
        }
    }
    None
}

/// FourCC `'djmd'` — the codec tag DJI uses for the protobuf
/// metadata stream in `.osv` files. Letters d, j, m, d.
const DJMD_TAG: u32 = u32::from_le_bytes(*b"djmd");

/// Pull the DJI Osmo metadata blob from an `.osv` file. Equivalent to
/// the Python pipeline's `ffmpeg -i <file> -map 0:3 -c copy -f data
/// pipe:1` at `vr180_gui.py:364-370`.
///
/// The container typically has two `djmd` tracks (per the Python
/// survey of the sample file): the "CAM meta" track at index 3
/// (~226 kb/s) carries the full per-frame protobuf, while a second
/// "Gyro" track at index 4 (~36 kb/s) carries something else we don't
/// use. We pick the **largest** `djmd` stream (in bytes-yielded
/// terms), not the first — this is robust against firmware variants
/// where the track order might differ.
pub fn extract_dji_meta_stream(path: &Path) -> Result<Vec<u8>> {
    init();
    // Fast path: read only the largest `djmd` track's samples (the per-frame
    // protobuf) via the MP4 sample table, instead of demuxing the WHOLE OSV
    // file — several GB on a long clip → tens of seconds, and it ran on the
    // UI thread inside `DetailCache::new` (the slow clip-switch). Falls back
    // to the demuxer on a parse miss. Same fix as `extract_gpmf_stream`.
    match extract_data_track_via_sample_table(path, b"djmd", None) {
        Ok(blob) if !blob.is_empty() => return Ok(blob),
        Ok(_) => tracing::debug!("djmd: sample-table read empty for {path:?}; demuxing"),
        Err(e) => tracing::debug!("djmd: sample-table read failed for {path:?}: {e}; demuxing"),
    }
    extract_dji_meta_stream_demux(path)
}

/// Like [`extract_dji_meta_stream`] but reports per-chunk read progress into
/// `progress` (chunk `done`/`total`), so the GUI can show a "% loaded" while
/// the scattered per-frame `djmd` track streams in over a slow mount. Same
/// result bytes as `extract_dji_meta_stream`; falls back to the demuxer (no
/// progress) on a sample-table miss.
pub fn extract_dji_meta_stream_with_progress(path: &Path, progress: &ReadProgress) -> Result<Vec<u8>> {
    init();
    match extract_data_track_via_sample_table(path, b"djmd", Some(progress)) {
        Ok(blob) if !blob.is_empty() => return Ok(blob),
        Ok(_) => tracing::debug!("djmd: sample-table read empty for {path:?}; demuxing"),
        Err(e) => tracing::debug!("djmd: sample-table read failed for {path:?}: {e}; demuxing"),
    }
    extract_dji_meta_stream_demux(path)
}

/// FAST read of ONLY the lens-calibration head of the DJI `djmd` track. The
/// `video_meta` calib container (protobuf field 2: lens_A/lens_B intrinsics)
/// sits at the START of the track, before the per-frame quaternion samples
/// (field 3, repeated ~once per frame). This reads just the FIRST `djmd` sample
/// via the MP4 sample table — one small read after the moov — so the preview can
/// dewarp correctly in ~1 s while the huge, scattered per-frame IMU loads in the
/// background. Returns the first sample's bytes; the caller runs
/// `DjiOsvImu::parse` and uses only `lens_a`/`lens_b`. Errs if the sample table
/// can't be read or the calib isn't in the first sample (caller then waits for
/// the full extract).
pub fn extract_dji_calib_blob(path: &Path) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    let fsize = f.metadata()?.len();

    // Top-level scan for `moov` (headers only; seeks past the multi-GB mdat).
    let mut moov_off: Option<u64> = None;
    let mut moov_sz: u64 = 0;
    let mut pos: u64 = 0;
    while pos + 8 <= fsize {
        let mut hdr = [0u8; 16];
        f.seek(SeekFrom::Start(pos))?;
        f.read_exact(&mut hdr[..8])?;
        let sz32 = u32::from_be_bytes(hdr[0..4].try_into().unwrap());
        let btag = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let sz: u64 = if sz32 == 1 {
            f.read_exact(&mut hdr[8..16])?;
            u64::from_be_bytes(hdr[8..16].try_into().unwrap())
        } else if sz32 == 0 { fsize - pos } else { sz32 as u64 };
        if sz < 8 { break; }
        if &btag == b"moov" { moov_off = Some(pos); moov_sz = sz; break; }
        pos = pos.checked_add(sz).ok_or_else(|| Error::Ffmpeg("mp4: box overflow".into()))?;
    }
    let moov_off = moov_off.ok_or_else(|| Error::Ffmpeg("mp4: no moov".into()))?;
    if moov_sz < 8 || moov_off + moov_sz > fsize {
        return Err(Error::Ffmpeg("mp4: bad moov size".into()));
    }
    let mut moov = vec![0u8; moov_sz as usize];
    f.seek(SeekFrom::Start(moov_off))?;
    f.read_exact(&mut moov)?;
    let (mv0, mvsz) = find_atom(&moov, 0, moov.len(), b"moov")
        .ok_or_else(|| Error::Ffmpeg("mp4: moov header".into()))?;

    // Pick the SAME track the full extract keeps — the largest by total sample
    // bytes (an OSV has two `djmd` tracks; the metadata/calib one is the larger).
    let stbls = find_data_track_stbls(&moov, mv0, mvsz, b"djmd");
    let stbl = stbls.into_iter()
        .max_by_key(|&s| stbl_total_sample_bytes(&moov, s))
        .ok_or_else(|| Error::Ffmpeg("mp4: no djmd trak".into()))?;

    let blob = read_stbl_first_sample(&mut f, fsize, &moov, stbl)?;
    if blob.is_empty() {
        return Err(Error::Ffmpeg("mp4: djmd first sample empty".into()));
    }
    Ok(blob)
}

/// Total bytes of all samples in a track (sum of `stsz`) — used to pick the
/// same `djmd` track the full extract keeps (largest by bytes).
fn stbl_total_sample_bytes(moov: &[u8], stbl: (usize, usize)) -> u64 {
    let (sb0, sbsz) = stbl;
    let Some((zo, _)) = find_atom(moov, sb0 + 8, sb0 + sbsz, b"stsz") else { return 0 };
    let g = |o: usize| moov.get(o..o + 4)
        .map(|b| u32::from_be_bytes(b.try_into().unwrap())).unwrap_or(0);
    let const_size = g(zo + 12);
    let count = g(zo + 16) as u64;
    if const_size != 0 { return const_size as u64 * count; }
    let base = zo + 20;
    (0..count as usize).map(|i| g(base + i * 4) as u64).sum()
}

/// Read ONLY the first sample of a track (chunk 0, sample 0) — the calib head.
fn read_stbl_first_sample(
    f: &mut std::fs::File, fsize: u64, moov: &[u8], stbl: (usize, usize),
) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let be32 = |b: &[u8], o: usize| -> Result<u32> {
        b.get(o..o + 4).map(|s| u32::from_be_bytes(s.try_into().unwrap()))
            .ok_or_else(|| Error::Ffmpeg("mp4: short read (u32)".into()))
    };
    let be64 = |b: &[u8], o: usize| -> Result<u64> {
        b.get(o..o + 8).map(|s| u64::from_be_bytes(s.try_into().unwrap()))
            .ok_or_else(|| Error::Ffmpeg("mp4: short read (u64)".into()))
    };
    let (sb0, sbsz) = stbl;
    let (zo, _) = find_atom(moov, sb0 + 8, sb0 + sbsz, b"stsz")
        .ok_or_else(|| Error::Ffmpeg("mp4: stsz".into()))?;
    let const_size = be32(moov, zo + 12)?;
    let first_size = if const_size != 0 { const_size } else { be32(moov, zo + 20)? };
    let chunk0: u64 = if let Some((o, _)) = find_atom(moov, sb0 + 8, sb0 + sbsz, b"stco") {
        be32(moov, o + 16)? as u64
    } else if let Some((o, _)) = find_atom(moov, sb0 + 8, sb0 + sbsz, b"co64") {
        be64(moov, o + 16)?
    } else {
        return Err(Error::Ffmpeg("mp4: no stco/co64".into()));
    };
    if first_size == 0 || chunk0 + first_size as u64 > fsize {
        return Err(Error::Ffmpeg("mp4: bad first sample".into()));
    }
    let mut buf = vec![0u8; first_size as usize];
    f.seek(SeekFrom::Start(chunk0))?;
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// Original full-demux DJI metadata extraction — reads the whole file and
/// keeps the largest `djmd` track. Fallback for `extract_dji_meta_stream`.
fn extract_dji_meta_stream_demux(path: &Path) -> Result<Vec<u8>> {
    init();

    let mut ictx = ffmpeg_next::format::input(path)
        .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;

    // Collect all djmd stream indices first.
    let djmd_indices: Vec<usize> = ictx
        .streams()
        .filter(|s| {
            // SAFETY: same POD-field read pattern as find_gpmd_stream.
            let tag = unsafe { (*s.parameters().as_ptr()).codec_tag };
            tag == DJMD_TAG
        })
        .map(|s| s.index())
        .collect();
    if djmd_indices.is_empty() {
        return Err(Error::Ffmpeg(format!(
            "no `djmd` data stream in {path:?}"
        )));
    }
    tracing::debug!(
        "djmd track indices in {}: {:?}",
        path.display(), djmd_indices
    );

    // Buffer one Vec<u8> per djmd stream — keeps the option open to
    // pick a different track later (e.g. by handler_name) without
    // re-walking the container.
    let mut buffers: std::collections::HashMap<usize, Vec<u8>> =
        djmd_indices.iter().map(|&i| (i, Vec::with_capacity(64 * 1024))).collect();

    for (stream, packet) in ictx.packets() {
        if let Some(buf) = buffers.get_mut(&stream.index()) {
            if let Some(data) = packet.data() {
                buf.extend_from_slice(data);
            }
        }
    }

    let (best_idx, best_buf) = buffers
        .into_iter()
        .max_by_key(|(_, buf)| buf.len())
        .ok_or_else(|| Error::Ffmpeg("no djmd packets read".into()))?;

    if best_buf.is_empty() {
        return Err(Error::Ffmpeg(format!(
            "djmd stream {best_idx} of {path:?} was empty"
        )));
    }
    tracing::info!(
        "djmd: picked stream {} ({} bytes) from {}",
        best_idx, best_buf.len(), path.display()
    );
    Ok(best_buf)
}

/// Inspect basic video info for a .360 (or any container): fps,
/// duration, and the dimensions of the largest video stream. Used by
/// `probe-gyro` to convert sample counts → seconds in the printout.
#[derive(Debug, Clone, Copy)]
pub struct VideoProbe {
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub duration_sec: f64,
    /// The stream's transfer characteristic is HLG (ARIB STD-B67) — the
    /// Kandao QooCam's HDR mode; the GUI then auto-applies the HLG → Rec.709
    /// LUT. `false` for every SDR / log-encoded camera file.
    pub hlg: bool,
    /// Bit rate (bits per second) of the recording's video streams — the
    /// first two of the largest frame size, in stream order (the two eyes of
    /// a dual-stream file) — as the container reports it (for MP4: the
    /// track's sample bytes over its duration). `0` = no such stream, or
    /// the container does not say (Blackmagic RAW, stills).
    pub video_bitrates_bps: [u64; 2],
}

/// FAST clip duration (seconds) via the MP4 `moov`/`mvhd`, WITHOUT ffmpeg's
/// `find_stream_info` (which reads scattered packets to identify codecs — ~10 s
/// per cold segment on SMB). Reads box headers to locate `moov` (seeking past
/// `mdat`), loads it, and reads `mvhd`'s timescale + duration. Used to sum a
/// multi-segment chain's total duration quickly; callers fall back to
/// [`probe_video`] on a parse miss.
pub fn probe_duration_via_moov(path: &Path) -> Result<f64> {
    use std::io::{Read, Seek, SeekFrom};
    if let Some(take) = crate::x6_pair::plan_for(path) {
        return Ok(take.timeline.duration_s());
    }
    if crate::x6_raw::is_take(path) {
        return Ok(crate::x6_raw::probe(path)?.duration_sec);
    }
    let mut f = std::fs::File::open(path)?;
    let fsize = f.metadata()?.len();
    // Locate `moov` reading box headers only (seeks past the multi-GB `mdat`).
    let mut moov_off: Option<u64> = None;
    let mut moov_sz: u64 = 0;
    let mut pos: u64 = 0;
    while pos + 8 <= fsize {
        let mut hdr = [0u8; 16];
        f.seek(SeekFrom::Start(pos))?;
        f.read_exact(&mut hdr[..8])?;
        let sz32 = u32::from_be_bytes(hdr[0..4].try_into().unwrap());
        let btag = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let sz: u64 = if sz32 == 1 {
            f.read_exact(&mut hdr[8..16])?;
            u64::from_be_bytes(hdr[8..16].try_into().unwrap())
        } else if sz32 == 0 { fsize - pos } else { sz32 as u64 };
        if sz < 8 { break; }
        if &btag == b"moov" { moov_off = Some(pos); moov_sz = sz; break; }
        pos = pos.checked_add(sz).ok_or_else(|| Error::Ffmpeg("mp4: box overflow".into()))?;
    }
    let moov_off = moov_off.ok_or_else(|| Error::Ffmpeg("mp4: no moov".into()))?;
    if moov_sz < 8 || moov_off + moov_sz > fsize {
        return Err(Error::Ffmpeg("mp4: bad moov size".into()));
    }
    let mut moov = vec![0u8; moov_sz as usize];
    f.seek(SeekFrom::Start(moov_off))?;
    f.read_exact(&mut moov)?;
    let (mv0, mvsz) = find_atom(&moov, 0, moov.len(), b"moov")
        .ok_or_else(|| Error::Ffmpeg("mp4: moov header".into()))?;
    let (mh0, _) = find_atom(&moov, mv0 + 8, mv0 + mvsz, b"mvhd")
        .ok_or_else(|| Error::Ffmpeg("mp4: no mvhd".into()))?;
    // mvhd content begins at mh0+8: version(1) + flags(3), then time fields.
    let c = mh0 + 8;
    let version = *moov.get(c).ok_or_else(|| Error::Ffmpeg("mp4: mvhd short".into()))?;
    let be32 = |o: usize| -> Result<u32> {
        moov.get(o..o + 4).map(|s| u32::from_be_bytes(s.try_into().unwrap()))
            .ok_or_else(|| Error::Ffmpeg("mp4: mvhd short".into()))
    };
    let be64 = |o: usize| -> Result<u64> {
        moov.get(o..o + 8).map(|s| u64::from_be_bytes(s.try_into().unwrap()))
            .ok_or_else(|| Error::Ffmpeg("mp4: mvhd short".into()))
    };
    // v0: creation(4) modification(4) timescale(4) duration(4)
    // v1: creation(8) modification(8) timescale(4) duration(8)
    let (timescale, duration) = if version == 1 {
        (be32(c + 20)? as u64, be64(c + 24)?)
    } else {
        (be32(c + 12)? as u64, be32(c + 16)? as u64)
    };
    if timescale == 0 {
        return Err(Error::Ffmpeg("mp4: mvhd timescale 0".into()));
    }
    Ok(duration as f64 / timescale as f64)
}

/// Duration of the VIDEO track (the trak whose `hdlr` subtype is `vide`),
/// read from that track's own `mdhd` — the frame-exact duration for
/// segment-chain pts rebasing and stabilization indexing.
///
/// [`probe_duration_via_moov`] reads `mvhd` = the MOVIE duration = the
/// LONGEST track, which on DJI OSV is the audio and overhangs the video
/// by a fraction of a frame (measured: +0.534 frames at 50 fps). Used as
/// a chain's segment boundary that overhang shifts every post-seam frame
/// onto the NEXT quat index — a one-frame stabilization lag past each
/// seam — and skews trim grids by a frame. mvhd stays the right answer
/// for DISPLAY duration; this is the right answer for MATH.
pub fn probe_video_duration_via_moov(path: &Path) -> Result<f64> {
    use std::io::{Read, Seek, SeekFrom};
    if let Some(take) = crate::x6_pair::plan_for(path) {
        return Ok(take.timeline.duration_s());
    }
    if crate::x6_raw::is_take(path) {
        return Ok(crate::x6_raw::probe(path)?.duration_sec);
    }
    let mut f = std::fs::File::open(path)?;
    let fsize = f.metadata()?.len();
    // Locate `moov` reading box headers only (seek past the huge mdat).
    let mut moov_off: Option<u64> = None;
    let mut moov_sz: u64 = 0;
    let mut pos: u64 = 0;
    while pos + 8 <= fsize {
        let mut hdr = [0u8; 16];
        f.seek(SeekFrom::Start(pos))?;
        f.read_exact(&mut hdr[..8])?;
        let sz32 = u32::from_be_bytes(hdr[0..4].try_into().unwrap());
        let btag = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let sz: u64 = if sz32 == 1 {
            f.read_exact(&mut hdr[8..16])?;
            u64::from_be_bytes(hdr[8..16].try_into().unwrap())
        } else if sz32 == 0 { fsize - pos } else { sz32 as u64 };
        if sz < 8 { break; }
        if &btag == b"moov" { moov_off = Some(pos); moov_sz = sz; break; }
        pos = pos.checked_add(sz).ok_or_else(|| Error::Ffmpeg("mp4: box overflow".into()))?;
    }
    let moov_off = moov_off.ok_or_else(|| Error::Ffmpeg("mp4: no moov".into()))?;
    if moov_sz < 8 || moov_off + moov_sz > fsize {
        return Err(Error::Ffmpeg("mp4: bad moov size".into()));
    }
    let mut moov = vec![0u8; moov_sz as usize];
    f.seek(SeekFrom::Start(moov_off))?;
    f.read_exact(&mut moov)?;
    let (mv0, mvsz) = find_atom(&moov, 0, moov.len(), b"moov")
        .ok_or_else(|| Error::Ffmpeg("mp4: moov header".into()))?;

    // Walk every trak; pick the LONGEST video track (an OSV carries a
    // tiny MJPEG thumbnail trak that is also `vide` — the real eyes'
    // track is the long one, mirroring probe_video's max-area rule).
    let mut best: Option<f64> = None;
    let mut tpos = mv0 + 8;
    let tend = mv0 + mvsz;
    while let Some((t0, tsz)) = find_atom(&moov, tpos, tend, b"trak") {
        if let Some((md0, mdsz)) = find_atom(&moov, t0 + 8, t0 + tsz, b"mdia") {
            // hdlr: size(4) tag(4) ver/flags(4) pre_defined(4) handler(4).
            let is_video = find_atom(&moov, md0 + 8, md0 + mdsz, b"hdlr")
                .and_then(|(h0, hsz)| if hsz >= 20 { moov.get(h0 + 16..h0 + 20) } else { None })
                .map(|h| h == b"vide")
                .unwrap_or(false);
            if is_video {
                if let Some((mh0, _)) = find_atom(&moov, md0 + 8, md0 + mdsz, b"mdhd") {
                    // mdhd content at mh0+8: version(1)+flags(3), then
                    // v0: creation(4) modification(4) timescale(4) duration(4)
                    // v1: creation(8) modification(8) timescale(4) duration(8)
                    let c = mh0 + 8;
                    let ver = moov.get(c).copied().unwrap_or(0);
                    let be32 = |o: usize| moov.get(o..o + 4)
                        .map(|s| u32::from_be_bytes(s.try_into().unwrap()));
                    let be64 = |o: usize| moov.get(o..o + 8)
                        .map(|s| u64::from_be_bytes(s.try_into().unwrap()));
                    let (ts, dur) = if ver == 1 {
                        (be32(c + 20).map(|v| v as u64), be64(c + 24))
                    } else {
                        (be32(c + 12).map(|v| v as u64), be32(c + 16).map(|v| v as u64))
                    };
                    if let (Some(ts), Some(dur)) = (ts, dur) {
                        if ts > 0 {
                            let d = dur as f64 / ts as f64;
                            if best.map(|b| d > b).unwrap_or(true) {
                                best = Some(d);
                            }
                        }
                    }
                }
            }
        }
        tpos = t0 + tsz;
    }
    best.ok_or_else(|| Error::Ffmpeg("mp4: no video trak mdhd".into()))
}

/// The frame rate every caller means by `fps`: the NOMINAL one — the frame
/// period the camera records at — from the video track's dominant sample
/// delta. libavformat's `avg_frame_rate` is `frames / duration`: identical
/// for a constant-rate file, LOWER for one with dropped frames (an Insta360
/// X6 clip with 52 holes in 28 s reads 48.16 fps for its 50 fps mode), where
/// it would mis-size the frame period, every frame-indexed table and the
/// export rate alike. ANY missing frame selects the nominal rate, however
/// few: the export fills each hole at the nominal period, so writing those
/// frames at the average rate would run the picture slow against its audio
/// (8 frames missing from a 61 s 29.97 fps clip is 0.44 % — 0.27 s by the
/// end). A track without holes keeps the average when the two agree within
/// 0.5 % (a constant-rate file — nothing changes for it), and so does a
/// container with no readable sample table (not MP4, fragmented).
fn nominal_or_average_fps(path: &Path, avg_fps: f32) -> f32 {
    match crate::frame_timeline::FrameTimeline::from_mp4(path) {
        Ok(tl) if tl.nominal_fps() > 0.0 => {
            let nominal = tl.nominal_fps() as f32;
            let dropped = tl.dropped_frames();
            if dropped == 0 && avg_fps > 0.0 && ((nominal - avg_fps) / nominal).abs() <= 0.005 {
                avg_fps
            } else {
                tracing::debug!(
                    "probe: {} — nominal {:.3} fps vs average {:.3} ({} frames missing from the track); using the nominal rate",
                    path.display(), nominal, avg_fps, dropped
                );
                nominal
            }
        }
        _ => avg_fps,
    }
}

pub fn probe_video(path: &Path) -> Result<VideoProbe> {
    if let Some(take) = crate::x6_pair::plan_for(path) {
        return Ok(take.probe);
    }
    probe_video_file(path)
}

pub fn probe_video_file(path: &Path) -> Result<VideoProbe> {
    // A raw take: a folder, not a container.
    if crate::x6_raw::is_take(path) {
        return crate::x6_raw::probe(path);
    }
    // Blackmagic RAW: not an ffmpeg format (ffprobe opens some files with
    // padded dimensions and fails on others) — the SDK helper's metadata is
    // the truth for size, rate and frame count, so every caller that sizes
    // a stab table or an eye by this probe agrees with the decoder.
    if path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("braw")).unwrap_or(false) {
        let info = vr180_braw::BrawInfo::probe(path)
            .map_err(|e| Error::Ffmpeg(format!("braw probe {path:?}: {e}")))?;
        let (w, h) = info.frame_dims();
        let fps = info.frame_rate as f32;
        return Ok(VideoProbe {
            width: w, height: h, fps,
            duration_sec: if fps > 0.0 { info.frame_count as f64 / fps as f64 } else { info.duration },
            hlg: false,
            video_bitrates_bps: [0; 2],
        });
    }
    init();
    let ictx = ffmpeg_next::format::input(path)
        .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;
    // Pick the LARGEST video stream by pixel area rather than ffmpeg's
    // `av_find_best_stream` (`.best()`). DJI OSV containers carry a
    // small MJPEG preview/thumbnail stream (e.g. 688×344) that `best()`
    // selects over the full-resolution HEVC fisheye eyes — it honours
    // the thumbnail's DEFAULT disposition — yielding a bogus 688×344 /
    // 0 fps probe that aborts the load. The real eyes are always the
    // biggest streams, so max-area selection is robust across cameras
    // and firmware revisions (and matches this fn's doc comment).
    let stream = ictx
        .streams()
        .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
        .max_by_key(|s| {
            // SAFETY: reading POD width/height from AVCodecParameters.
            let p = unsafe { &*s.parameters().as_ptr() };
            (p.width as i64) * (p.height as i64)
        })
        .ok_or_else(|| Error::Ffmpeg("no video stream".into()))?;
    let params = stream.parameters();
    let avg = stream.avg_frame_rate();
    let avg_fps = if avg.denominator() != 0 {
        avg.numerator() as f32 / avg.denominator() as f32
    } else {
        0.0
    };
    let fps = nominal_or_average_fps(path, avg_fps);
    let tb = stream.time_base();
    let duration_sec = if tb.denominator() != 0 && stream.duration() != ffmpeg_next::ffi::AV_NOPTS_VALUE {
        stream.duration() as f64 * tb.numerator() as f64 / tb.denominator() as f64
    } else {
        ictx.duration() as f64 / ffmpeg_next::ffi::AV_TIME_BASE as f64
    };
    // SAFETY: AVCodecParameters is exposed by ffmpeg-next via as_ptr;
    // we read width/height which are POD fields.
    let raw = unsafe { &*params.as_ptr() };
    let hlg = raw.color_trc == ffmpeg_next::ffi::AVColorTransferCharacteristic::AVCOL_TRC_ARIB_STD_B67;
    // Every video stream of the recording's own frame size: the second eye
    // of a dual-stream file counts, a thumbnail / preview stream does not.
    let mut video_bitrates_bps = [0u64; 2];
    for (slot, rate) in video_bitrates_bps.iter_mut().zip(
        ictx.streams()
            .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
            .filter_map(|s| {
                // SAFETY: reading POD fields from AVCodecParameters.
                let p = unsafe { &*s.parameters().as_ptr() };
                (p.width == raw.width && p.height == raw.height).then(|| p.bit_rate.max(0) as u64)
            }),
    ) {
        *slot = rate;
    }
    Ok(VideoProbe {
        width: raw.width as u32,
        height: raw.height as u32,
        fps,
        duration_sec,
        hlg,
        video_bitrates_bps,
    })
}

/// One decoded frame from each of the two HEVC streams in a .360 file,
/// converted to packed RGB8 host memory. The dimensions are probed from
/// the streams themselves — no hardcoded `5952×1920`.
#[derive(Debug)]
pub struct StreamPair {
    /// Packed RGB8 bytes, `stream_h × stream_w × 3`, from the first
    /// HEVC stream (`s0` in the Python code).
    pub s0: Vec<u8>,
    /// Same shape, from the second HEVC stream (`s4`).
    pub s4: Vec<u8>,
    /// Dimensions probed from the streams. Caller asserts the two
    /// streams agree on size — they always do on real GoPro footage.
    pub dims: vr180_core::eac::Dims,
    /// Which decode path actually produced this frame (after `Auto`
    /// resolution + any silent fallback).
    pub decode_path: DecodePath,
}

/// User-facing hwaccel selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwDecode {
    /// Pick the platform default: VideoToolbox on macOS, software
    /// elsewhere. Silently falls back to software if hwaccel setup fails.
    Auto,
    /// Force software decode (CPU only).
    Software,
    /// Force VideoToolbox (macOS only). Returns an error if hwaccel
    /// setup fails — use [`HwDecode::Auto`] for graceful fallback.
    VideoToolbox,
}

/// Which decode path actually ran (after fallback resolution).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodePath {
    Software,
    VideoToolbox,
    /// D3D11VA (NVDEC on NVIDIA) hardware decode — the Windows analogue of
    /// VideoToolbox. Frames decode on the GPU video engine and are
    /// downloaded to host memory before swscale.
    D3d11va,
}

impl std::fmt::Display for DecodePath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodePath::Software => f.write_str("software"),
            DecodePath::VideoToolbox => f.write_str("VideoToolbox"),
            DecodePath::D3d11va => f.write_str("D3D11VA"),
        }
    }
}

/// Extract the first decoded video frame from each of the two HEVC
/// streams. Defaults to platform-best hwaccel via [`HwDecode::Auto`].
pub fn extract_first_stream_pair(path: &Path) -> Result<StreamPair> {
    extract_first_stream_pair_with(path, HwDecode::Auto)
}

/// Same as [`extract_first_stream_pair`] but with explicit hwaccel
/// control. On macOS, `Auto` and `VideoToolbox` both wire VT decode
/// via `av_hwdevice_ctx_create` + a custom `get_format` callback that
/// returns `AV_PIX_FMT_VIDEOTOOLBOX`. Decoded hwframes are downloaded
/// to host memory via `av_hwframe_transfer_data` (typically NV12 for
/// 8-bit, P010 for 10-bit), then swscale converts to RGB24.
///
/// **Phase 0.6 scope:** decode path is hardware-accelerated end-to-end,
/// but frames still go through host memory before reaching the GPU
/// compositor. The zero-copy IOSurface↔Metal interop fast path
/// (skipping `av_hwframe_transfer_data` + the wgpu upload) is deferred
/// to Phase 0.6.5 — needs ~700 lines of objc/IOSurface bridging that's
/// its own focused work.
pub fn extract_first_stream_pair_with(path: &Path, hw: HwDecode) -> Result<StreamPair> {
    init();
    let mut ictx = ffmpeg_next::format::input(path)
        .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;

    // Find both HEVC video streams. GoPro .360 always has exactly two
    // (s0 + s4 in Python notation).
    let video_indices: Vec<usize> = ictx
        .streams()
        .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
        .map(|s| s.index())
        .collect();
    if video_indices.len() < 2 {
        return Err(Error::Ffmpeg(format!(
            "expected 2 video streams in .360 file, found {}",
            video_indices.len()
        )));
    }

    // Set up a decoder per stream + optionally attach the VT hwaccel.
    // We hold decoders as Vec<_> so borrow rules play nicely with the
    // packet-read loop below.
    let mut decoders: Vec<ffmpeg_next::codec::decoder::Video> = Vec::with_capacity(2);
    let mut hw_active_per_stream = [false, false];
    for (i, &idx) in video_indices.iter().take(2).enumerate() {
        let stream = ictx.stream(idx).unwrap();
        let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
            .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;

        // Attempt to attach VT hwaccel BEFORE turning the Context into a
        // decoder — once the decoder is built we'd need its raw codec
        // context pointer to install `hw_device_ctx` / `get_format`.
        #[cfg(target_os = "macos")]
        {
            let want_vt = matches!(hw, HwDecode::Auto | HwDecode::VideoToolbox);
            if want_vt {
                if try_enable_videotoolbox_decode(&mut codec_ctx) {
                    hw_active_per_stream[i] = true;
                } else if matches!(hw, HwDecode::VideoToolbox) {
                    return Err(Error::Ffmpeg(format!(
                        "stream {idx}: --hw-accel videotoolbox requested but \
                         av_hwdevice_ctx_create failed (no VT support on this system)"
                    )));
                }
                // else: Auto + setup failed → silently fall back to sw
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (i, hw); // mark used so cfg gating doesn't warn
            if matches!(hw, HwDecode::VideoToolbox) {
                return Err(Error::Ffmpeg(
                    "--hw-accel videotoolbox is macOS-only".into()
                ));
            }
        }

        let decoder = codec_ctx.decoder().video()
            .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?;
        decoders.push(decoder);
    }

    // Both streams must agree on dimensions on real GoPro footage.
    let (w0, h0) = (decoders[0].width(), decoders[0].height());
    let (w1, h1) = (decoders[1].width(), decoders[1].height());
    if (w0, h0) != (w1, h1) {
        return Err(Error::Ffmpeg(format!(
            "video streams disagree on dimensions: {w0}x{h0} vs {w1}x{h1}"
        )));
    }
    let dims = vr180_core::eac::Dims::new(w0, h0);
    if !dims.is_valid() {
        return Err(Error::Ffmpeg(format!(
            "stream width {w0} not a valid EAC layout (need (w-1920) % 4 == 0)"
        )));
    }

    // Lazy scaler per stream: built once we see the actual sw-frame
    // pixel format (which differs depending on hwaccel: NV12/P010 after
    // VT transfer, yuv420p/p010le from sw decode).
    let mut scalers: Vec<Option<crate::swscale::YuvToRgb>> = vec![None, None];
    let full_range = stream_full_range(&ictx.stream(video_indices[0]).unwrap());

    let mut frames: [Option<Vec<u8>>; 2] = [None, None];
    'outer: for (stream, packet) in ictx.packets() {
        let pos = match video_indices.iter().position(|&i| i == stream.index()) {
            Some(p) if frames[p].is_none() => p,
            _ => continue,
        };
        let dec = &mut decoders[pos];
        if dec.send_packet(&packet).is_err() { continue; }
        let mut decoded = ffmpeg_next::frame::Video::empty();
        while dec.receive_frame(&mut decoded).is_ok() {
            // Hardware frame? Download to host memory via av_hwframe_transfer_data.
            // sw_frame ends up NV12 (8-bit) or P010 (10-bit) — swscale handles both.
            let mut sw_storage = ffmpeg_next::frame::Video::empty();
            let frame_ref: &ffmpeg_next::frame::Video = if hw_active_per_stream[pos]
                && decoded.format() == ffmpeg_next::format::Pixel::VIDEOTOOLBOX
            {
                download_hw_frame(&decoded, &mut sw_storage)?;
                &sw_storage
            } else {
                &decoded
            };

            let scaler = match &mut scalers[pos] {
                Some(s) => s,
                None => {
                    scalers[pos] = Some(eac_rgb_converter(frame_ref, full_range)?);
                    scalers[pos].as_mut().unwrap()
                }
            };
            let mut rgb = ffmpeg_next::frame::Video::empty();
            scaler.run(frame_ref, &mut rgb)?;
            // swscale row stride may exceed width*3 (SIMD padding).
            let w = rgb.width() as usize;
            let h = rgb.height() as usize;
            let src = rgb.data(0);
            let src_stride = rgb.stride(0);
            let mut out = Vec::with_capacity(w * h * 3);
            for y in 0..h {
                let row = &src[y * src_stride..y * src_stride + w * 3];
                out.extend_from_slice(row);
            }
            frames[pos] = Some(out);
            if frames.iter().all(|f| f.is_some()) {
                break 'outer;
            }
            break;
        }
    }

    let (Some(s0), Some(s4)) = (frames[0].take(), frames[1].take()) else {
        return Err(Error::Ffmpeg(
            "EOF reached before both streams produced a decoded frame".into()
        ));
    };
    let decode_path = if hw_active_per_stream.iter().all(|&a| a) {
        DecodePath::VideoToolbox
    } else {
        DecodePath::Software
    };
    Ok(StreamPair { s0, s4, dims, decode_path })
}

/// Phase 0.6.6 streaming zero-copy decoder. Yields one
/// `(s0_iosurface, s4_iosurface)` tuple per frame from a `.360` file,
/// **without** crossing host memory at any point — every IOSurface is
/// wrapped as a `wgpu::Texture` ready for the `nv12_to_eac_cross`
/// kernel.
///
/// **macOS-only.** On Windows / Linux this struct can't be built;
/// callers should use [`StreamPairIter`] (CPU path) instead.
#[cfg(target_os = "macos")]
pub struct ZeroCopyStreamPairIter {
    ictx: ffmpeg_next::format::context::Input,
    video_indices: Vec<usize>,
    decoders: Vec<ffmpeg_next::codec::decoder::Video>,
    dims: vr180_core::eac::Dims,
    frame_limit: u32,
    frames_yielded: u32,
    /// s0 stream time_base as seconds-per-tick (for frame pts → seconds).
    tb0_s: f64,
    /// Nominal frame duration of s0 (1 / avg_frame_rate).
    dt_s: f64,
    /// Precise-seek state: after `seek(t)` the container lands on the
    /// keyframe ≤ t (GoPro HEVC GOP is 1-2 s ≈ 30-60 frames). `next_pair`
    /// decodes-and-discards until the pair's pts reaches this target, so
    /// the first pair RETURNED is the exact requested frame. Without
    /// this, the caller's frame indexing (stab/RS lookup by
    /// `time_offset/dt + n`) is off by up to a GOP after every scrub —
    /// the stabilization fights the content and the preview shakes.
    skip_until_s: Option<f64>,
    /// The expansion of the planes' codes: `yuv_range_constants` for ten
    /// bits and the streams' range tag ([`stream_full_range`]).
    /// VideoToolbox hands a full-range stream's codes back as they are.
    yuv_range: [f32; 4],
}

/// One zero-copy NV12 plane tuple — two `IOSurfacePlaneTexture`s
/// per stream (Y + UV). Hold onto the returned tuple while the kernel
/// dispatch is in flight; dropping it releases the IOSurface retains.
#[cfg(target_os = "macos")]
pub struct ZeroCopyStreamPair {
    pub s0_y:  crate::interop_macos::IOSurfacePlaneTexture,
    pub s0_uv: crate::interop_macos::IOSurfacePlaneTexture,
    pub s4_y:  crate::interop_macos::IOSurfacePlaneTexture,
    pub s4_uv: crate::interop_macos::IOSurfacePlaneTexture,
    pub dims:  vr180_core::eac::Dims,
    /// What turns the planes' codes into nominal luma and chroma
    /// (`gpu::yuv_range_constants`): the cross kernel takes it.
    pub yuv_range: [f32; 4],
}

#[cfg(target_os = "macos")]
impl ZeroCopyStreamPairIter {
    /// Open `path`, force VideoToolbox decode, validate two HEVC streams
    /// of matching dimensions, return an iterator that produces zero-
    /// copy `(s0, s4)` IOSurface texture pairs.
    pub fn new(path: &Path, frame_limit: u32) -> Result<Self> {
        init();
        let mut ictx = ffmpeg_next::format::input(path)
            .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;

        let video_indices: Vec<usize> = ictx
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
            .map(|s| s.index())
            .collect();
        if video_indices.len() < 2 {
            return Err(Error::Ffmpeg(format!(
                "expected 2 video streams in .360, found {}", video_indices.len()
            )));
        }

        let mut decoders = Vec::with_capacity(2);
        for &idx in video_indices.iter().take(2) {
            let stream = ictx.stream(idx).unwrap();
            let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
                .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
            if !try_enable_videotoolbox_decode(&mut codec_ctx) {
                return Err(Error::Ffmpeg(format!(
                    "zero-copy path requires VideoToolbox hwaccel — VT setup failed on stream {idx}"
                )));
            }
            decoders.push(codec_ctx.decoder().video()
                .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?);
        }
        let (w0, h0) = (decoders[0].width(), decoders[0].height());
        let (w1, h1) = (decoders[1].width(), decoders[1].height());
        if (w0, h0) != (w1, h1) {
            return Err(Error::Ffmpeg(format!(
                "streams disagree on dims: {w0}x{h0} vs {w1}x{h1}"
            )));
        }
        let dims = vr180_core::eac::Dims::new(w0, h0);
        if !dims.is_valid() {
            return Err(Error::Ffmpeg(format!("stream width {w0} not a valid EAC layout")));
        }
        let s0 = ictx.stream(video_indices[0]).unwrap();
        let tb = s0.time_base();
        let tb0_s = tb.numerator() as f64 / tb.denominator().max(1) as f64;
        let fr = s0.avg_frame_rate();
        let dt_s = if fr.numerator() > 0 {
            fr.denominator() as f64 / fr.numerator() as f64
        } else {
            1.0 / 30.0
        };
        let yuv_range = crate::gpu::yuv_range_constants(10, stream_full_range(&s0));
        Ok(Self {
            ictx, video_indices, decoders, dims, frame_limit,
            frames_yielded: 0, tb0_s, dt_s, skip_until_s: None, yuv_range,
        })
    }

    pub fn dims(&self) -> vr180_core::eac::Dims { self.dims }

    /// The expansion of this file's planes (see [`ZeroCopyStreamPair::yuv_range`]).
    pub fn yuv_range(&self) -> [f32; 4] { self.yuv_range }

    /// PRECISE seek: the next `next_pair` call returns the frame AT
    /// `target_s` (±½ frame). Internally:
    /// 1. `av_seek_frame` to the nearest keyframe ≤ target_s.
    /// 2. Flush both decoder contexts so old packets are dropped.
    /// 3. Arm `skip_until_s` — `next_pair` decodes-and-discards the
    ///    keyframe→target run-in (≤ 1 GOP, 1-2 s on GoPro HEVC) before
    ///    returning. Callers index stab/RS bundles by
    ///    `round(target/dt) + frames_since_seek`; without the run-in
    ///    discard that index is off by up to a GOP after every scrub
    ///    and the stabilization visibly fights the content.
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let target_s = target_s.max(0.0);
        let ts = (target_s * 1_000_000.0) as i64; // AV_TIME_BASE
        self.ictx.seek(ts, ..ts)
            .map_err(|e| Error::Ffmpeg(format!("seek to {target_s:.3}s: {e}")))?;
        // Flush both decoders so leftover packets / frames from the
        // previous position don't poison the next next_pair call.
        for d in &mut self.decoders {
            d.flush();
        }
        self.frames_yielded = 0;
        self.skip_until_s = Some(target_s);
        Ok(())
    }

    /// Pull the next zero-copy `(s0, s4)` IOSurface pair. Returns
    /// `Ok(None)` at EOF or frame limit. Each call may issue multiple
    /// packets to the decoder before both streams yield a frame.
    /// Decode the next (s0, s4) frame pair, honouring the precise-seek
    /// run-in discard. Shared by [`next_pair`](Self::next_pair) (texture
    /// wrapping) and [`next_p010_streams`](Self::next_p010_streams) (raw
    /// `CVPixelBuffer`s for the zero-copy EAC denoise path).
    fn decode_stream_frame_pair(
        &mut self,
    ) -> Result<Option<[ffmpeg_next::frame::Video; 2]>> {
        if self.frame_limit > 0 && self.frames_yielded >= self.frame_limit {
            return Ok(None);
        }
        let mut frames: [Option<ffmpeg_next::frame::Video>; 2] = [None, None];
        let mut decoded = ffmpeg_next::frame::Video::empty();

        // Fill-and-maybe-discard loop. Each iteration assembles one
        // (s0, s4) pair; if a precise seek is pending and the pair is
        // still in the keyframe→target run-in, both frames are dropped
        // (decode cost only — no IOSurface wrapping) and we assemble
        // the next pair.
        let (f0, f4) = 'fill: loop {
            // Drain any pre-buffered frames first.
            for pos in 0..2 {
                if frames[pos].is_some() { continue; }
                if self.decoders[pos].receive_frame(&mut decoded).is_ok() {
                    frames[pos] = Some(std::mem::replace(&mut decoded, ffmpeg_next::frame::Video::empty()));
                }
            }

            // Then pump packets.
            //
            // Invariant: every packet for a video stream we care about
            // gets forwarded to its decoder, even if we already have a
            // frame for that stream this iteration. Otherwise the dropped
            // packet's frame is lost forever, and that stream falls behind
            // the other one — pairing (s0_K, s4_K+1) etc. — which shows up
            // visually as EAC faces sourced from different temporal frames.
            //
            // We only need to `receive_frame` from streams we're still
            // missing; the dropped packets pile up in the decoder's queue
            // and feed the NEXT iteration's `drain pre-buffered` step.
            if frames.iter().any(|f| f.is_none()) {
                loop {
                    let (stream, packet) = match self.ictx.packets().next() {
                        Some(x) => x, None => break,
                    };
                    let pos = match self.video_indices.iter().position(|&i| i == stream.index()) {
                        Some(p) => p,
                        None => continue,  // not one of our video streams (audio/data/etc.)
                    };
                    // Always feed the packet to its decoder. Send errors
                    // are non-fatal — the decoder might be flushing.
                    if self.decoders[pos].send_packet(&packet).is_err() { continue; }
                    // Only consume a frame from this decoder if we still
                    // need it this iteration. Extras stay queued for next call.
                    if frames[pos].is_none()
                        && self.decoders[pos].receive_frame(&mut decoded).is_ok()
                    {
                        frames[pos] = Some(std::mem::replace(
                            &mut decoded, ffmpeg_next::frame::Video::empty()));
                    }
                    if frames.iter().all(|f| f.is_some()) { break; }
                }
            }

            let (Some(f0), Some(f4)) = (frames[0].take(), frames[1].take()) else {
                return Ok(None);
            };

            // Precise-seek run-in: discard pairs before the target.
            if let Some(target) = self.skip_until_s {
                let t = f0.pts().unwrap_or(0) as f64 * self.tb0_s;
                if t < target - 0.5 * self.dt_s {
                    // Not there yet — drop this pair and assemble the next.
                    continue 'fill;
                }
                self.skip_until_s = None;
            }
            break 'fill (f0, f4);
        };
        self.frames_yielded += 1;
        Ok(Some([f0, f4]))
    }

    /// Raw VT-decoded P010 `CVPixelBuffer`s for both streams (s0, s4),
    /// retained, for the zero-copy EAC denoise path. The caller transfers
    /// them into the denoiser and may drop them after.
    #[allow(clippy::type_complexity)]
    pub fn next_p010_streams(
        &mut self,
    ) -> Result<Option<(
        crate::interop_macos::RetainedCVPixelBuffer,
        crate::interop_macos::RetainedCVPixelBuffer,
    )>> {
        use crate::interop_macos::extract_cvpixelbuffer_from_vt_frame;
        let [f0, f4] = match self.decode_stream_frame_pair()? {
            Some(x) => x,
            None => return Ok(None),
        };
        Ok(Some((
            extract_cvpixelbuffer_from_vt_frame(&f0)?,
            extract_cvpixelbuffer_from_vt_frame(&f4)?,
        )))
    }

    pub fn next_pair(&mut self, wgpu_device: &wgpu::Device) -> Result<Option<ZeroCopyStreamPair>> {
        use crate::interop_macos::{
            extract_iosurface_from_vt_frame, wgpu_texture_from_iosurface_plane,
            IOSurfaceNv12Descriptor,
        };
        let [f0, f4] = match self.decode_stream_frame_pair()? {
            Some(x) => x,
            None => return Ok(None),
        };

        // Both frames are VT-format; extract IOSurfaces and wrap planes.
        let surf0 = extract_iosurface_from_vt_frame(&f0)?;
        let desc0 = IOSurfaceNv12Descriptor::new(surf0)?;
        let s0_y_surf  = unsafe { crate::interop_macos::RetainedIOSurface::retain(desc0.surface.as_raw()) };
        let s0_uv_surf = unsafe { crate::interop_macos::RetainedIOSurface::retain(desc0.surface.as_raw()) };
        // GoPro Max records 10-bit HEVC → VideoToolbox produces P010
        // IOSurfaces (16-bit per channel, 10 bits used). Wrap as
        // R16Unorm + Rg16Unorm. The nv12_to_eac_cross shader knows how
        // to expand 10-bits-in-upper-10 to BT.709 limited-range.
        // 8-bit (NV12) input would use R8Unorm + Rg8Unorm + a different
        // YUV→RGB scaler — not yet implemented (no 8-bit GoPro footage
        // in the test set).
        let s0_y = wgpu_texture_from_iosurface_plane(
            wgpu_device, s0_y_surf, 0,
            metal::MTLPixelFormat::R16Unorm,  wgpu::TextureFormat::R16Unorm,
            desc0.width, desc0.height, "s0_y",
        )?;
        let s0_uv = wgpu_texture_from_iosurface_plane(
            wgpu_device, s0_uv_surf, 1,
            metal::MTLPixelFormat::RG16Unorm, wgpu::TextureFormat::Rg16Unorm,
            desc0.width / 2, desc0.height / 2, "s0_uv",
        )?;
        // Drop the descriptor's retain explicitly so we don't leak — the
        // two plane textures each hold their own retain via `retain()` above.
        drop(desc0);

        let surf4 = extract_iosurface_from_vt_frame(&f4)?;
        let desc4 = IOSurfaceNv12Descriptor::new(surf4)?;
        let s4_y_surf  = unsafe { crate::interop_macos::RetainedIOSurface::retain(desc4.surface.as_raw()) };
        let s4_uv_surf = unsafe { crate::interop_macos::RetainedIOSurface::retain(desc4.surface.as_raw()) };
        let s4_y = wgpu_texture_from_iosurface_plane(
            wgpu_device, s4_y_surf, 0,
            metal::MTLPixelFormat::R16Unorm,  wgpu::TextureFormat::R16Unorm,
            desc4.width, desc4.height, "s4_y",
        )?;
        let s4_uv = wgpu_texture_from_iosurface_plane(
            wgpu_device, s4_uv_surf, 1,
            metal::MTLPixelFormat::RG16Unorm, wgpu::TextureFormat::Rg16Unorm,
            desc4.width / 2, desc4.height / 2, "s4_uv",
        )?;
        drop(desc4);

        Ok(Some(ZeroCopyStreamPair { s0_y, s0_uv, s4_y, s4_uv, dims: self.dims, yuv_range: self.yuv_range }))
    }
}

/// Plays an ordered list of GoPro `.360` segments (GS01…, GS02…, …) as
/// one continuous zero-copy stream. Transparent to the decode loop:
/// `next_pair` crosses segment boundaries without resetting, and `seek`
/// maps a global clip time to the right segment + local offset. A
/// single-element `segments` is a pure passthrough — behaviour is
/// byte-identical to using `ZeroCopyStreamPairIter` directly.
#[cfg(target_os = "macos")]
pub struct SegmentedZeroCopyPairIter {
    segments: Vec<std::path::PathBuf>,
    /// Cumulative clip-time start of each segment (seconds).
    seg_start_s: Vec<f64>,
    total_dur_s: f64,
    cur_idx: usize,
    cur: ZeroCopyStreamPairIter,
}

#[cfg(target_os = "macos")]
impl SegmentedZeroCopyPairIter {
    pub fn new(segments: &[std::path::PathBuf], frame_limit: u32) -> Result<Self> {
        assert!(!segments.is_empty(), "segments must be non-empty");
        let mut seg_start_s = Vec::with_capacity(segments.len());
        let mut acc = 0.0_f64;
        for seg in segments {
            seg_start_s.push(acc);
            // VIDEO-track duration (frame-exact): these seam boundaries
            // feed seek→(segment,local) mapping and the frame-indexed
            // stab/RS tables — the movie duration's audio overhang shifts
            // post-seam frames off their CORI/quat index by one.
            acc += probe_video_duration_via_moov(seg).ok()
                .or_else(|| probe_video(seg).ok().map(|p| p.duration_sec))
                .unwrap_or(0.0);
        }
        let cur = ZeroCopyStreamPairIter::new(&segments[0], frame_limit)?;
        Ok(Self {
            segments: segments.to_vec(),
            seg_start_s, total_dur_s: acc, cur_idx: 0, cur,
        })
    }

    pub fn dims(&self) -> vr180_core::eac::Dims { self.cur.dims() }

    /// The expansion of the planes of the segment being read.
    pub fn yuv_range(&self) -> [f32; 4] { self.cur.yuv_range() }

    /// Total clip duration across all segments (seconds).
    pub fn total_duration_s(&self) -> f64 { self.total_dur_s }

    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let t = target_s.clamp(0.0, self.total_dur_s);
        let idx = self.seg_start_s.iter().rposition(|&s| s <= t).unwrap_or(0);
        if idx != self.cur_idx {
            self.cur = ZeroCopyStreamPairIter::new(&self.segments[idx], 0)?;
            self.cur_idx = idx;
        }
        self.cur.seek(t - self.seg_start_s[idx])
    }

    pub fn next_pair(&mut self, device: &wgpu::Device) -> Result<Option<ZeroCopyStreamPair>> {
        loop {
            if let Some(p) = self.cur.next_pair(device)? {
                return Ok(Some(p));
            }
            // Current segment exhausted — advance to the next, if any.
            if self.cur_idx + 1 >= self.segments.len() {
                return Ok(None);
            }
            self.cur_idx += 1;
            self.cur = ZeroCopyStreamPairIter::new(&self.segments[self.cur_idx], 0)?;
        }
    }

    /// Segment-chaining counterpart of
    /// [`ZeroCopyStreamPairIter::next_p010_streams`] — raw s0/s4 P010
    /// buffers for the zero-copy EAC denoise path.
    #[allow(clippy::type_complexity)]
    pub fn next_p010_streams(
        &mut self,
    ) -> Result<Option<(
        crate::interop_macos::RetainedCVPixelBuffer,
        crate::interop_macos::RetainedCVPixelBuffer,
    )>> {
        loop {
            if let Some(p) = self.cur.next_p010_streams()? {
                return Ok(Some(p));
            }
            if self.cur_idx + 1 >= self.segments.len() {
                return Ok(None);
            }
            self.cur_idx += 1;
            self.cur = ZeroCopyStreamPairIter::new(&self.segments[self.cur_idx], 0)?;
        }
    }
}

/// Repackage two denoised stream [`EncodePixelBufferP010`]s as a
/// [`ZeroCopyStreamPair`] (s0 + s4, each split into Y + UV plane textures).
#[cfg(target_os = "macos")]
fn eac_epb_to_pair(
    s0: crate::interop_macos::EncodePixelBufferP010,
    s4: crate::interop_macos::EncodePixelBufferP010,
    dims: vr180_core::eac::Dims,
    yuv_range: [f32; 4],
) -> ZeroCopyStreamPair {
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
    let (s0_y, s0_uv) = split(s0);
    let (s4_y, s4_uv) = split(s4);
    ZeroCopyStreamPair { s0_y, s0_uv, s4_y, s4_uv, dims, yuv_range }
}

/// Wraps [`SegmentedZeroCopyPairIter`] and denoises the s0/s4 P010 streams on
/// the GPU (one [`P010Denoiser`](crate::vt_denoise::P010Denoiser) each) BEFORE
/// EAC cross assembly — the GoPro `.360` analogue of
/// [`DenoisingZeroCopyIter`](crate::fisheye_decode::DenoisingZeroCopyIter),
/// matching the Python app which denoises the source streams. No CPU readback.
/// Yields denoised [`ZeroCopyStreamPair`]s; count/order preserved 1:1.
#[cfg(target_os = "macos")]
pub struct DenoisingZeroCopyEacIter {
    inner: SegmentedZeroCopyPairIter,
    s0: crate::vt_denoise::P010Denoiser,
    s4: crate::vt_denoise::P010Denoiser,
    dims: vr180_core::eac::Dims,
    strength: f32,
    ready: std::collections::VecDeque<ZeroCopyStreamPair>,
    inner_done: bool,
}

#[cfg(target_os = "macos")]
impl DenoisingZeroCopyEacIter {
    pub fn new(inner: SegmentedZeroCopyPairIter, strength: f32) -> Result<Self> {
        let dims = inner.dims();
        let s0 = crate::vt_denoise::P010Denoiser::new(dims.stream_w, dims.stream_h, strength)?;
        let s4 = crate::vt_denoise::P010Denoiser::new(dims.stream_w, dims.stream_h, strength)?;
        Ok(Self {
            inner,
            s0,
            s4,
            dims,
            strength,
            ready: std::collections::VecDeque::new(),
            inner_done: false,
        })
    }

    pub fn dims(&self) -> vr180_core::eac::Dims {
        self.dims
    }

    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        self.inner.seek(target_s)?;
        // Temporal window meaningless across a seek — rebuild the denoisers.
        self.s0 = crate::vt_denoise::P010Denoiser::new(self.dims.stream_w, self.dims.stream_h, self.strength)?;
        self.s4 = crate::vt_denoise::P010Denoiser::new(self.dims.stream_w, self.dims.stream_h, self.strength)?;
        self.ready.clear();
        self.inner_done = false;
        Ok(())
    }

    pub fn next_pair(&mut self, device: &wgpu::Device) -> Result<Option<ZeroCopyStreamPair>> {
        loop {
            if let Some(p) = self.ready.pop_front() {
                return Ok(Some(p));
            }
            if self.inner_done {
                return Ok(None);
            }
            match self.inner.next_p010_streams()? {
                Some((s0_src, s4_src)) => {
                    let s0_outs = self.s0.push(device, s0_src.as_raw())?;
                    let s4_outs = self.s4.push(device, s4_src.as_raw())?;
                    drop(s0_src);
                    drop(s4_src);
                    // The noise filter writes the range it was given: its
                    // output buffers take the source's format.
                    let range = self.inner.yuv_range();
                    for (a, b) in s0_outs.into_iter().zip(s4_outs.into_iter()) {
                        self.ready.push_back(eac_epb_to_pair(a, b, self.dims, range));
                    }
                }
                None => {
                    self.inner_done = true;
                    let s0_outs = self.s0.finish(device)?;
                    let s4_outs = self.s4.finish(device)?;
                    // The noise filter writes the range it was given: its
                    // output buffers take the source's format.
                    let range = self.inner.yuv_range();
                    for (a, b) in s0_outs.into_iter().zip(s4_outs.into_iter()) {
                        self.ready.push_back(eac_epb_to_pair(a, b, self.dims, range));
                    }
                }
            }
        }
    }
}

/// Either the raw EAC zero-copy decoder or the denoising wrapper — lets
/// `export_eac_zerocopy_vt` call `next_pair`/`seek`/`dims` uniformly.
#[cfg(target_os = "macos")]
pub enum ZcEacDecoder {
    Raw(SegmentedZeroCopyPairIter),
    Denoising(DenoisingZeroCopyEacIter),
}

#[cfg(target_os = "macos")]
impl ZcEacDecoder {
    pub fn dims(&self) -> vr180_core::eac::Dims {
        match self {
            Self::Raw(d) => d.dims(),
            Self::Denoising(d) => d.dims(),
        }
    }
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        match self {
            Self::Raw(d) => d.seek(target_s),
            Self::Denoising(d) => d.seek(target_s),
        }
    }
    pub fn next_pair(&mut self, device: &wgpu::Device) -> Result<Option<ZeroCopyStreamPair>> {
        match self {
            Self::Raw(d) => d.next_pair(device),
            Self::Denoising(d) => d.next_pair(device),
        }
    }
}

/// Decode the first video frame using VideoToolbox hwaccel and return
/// it **without** running `av_hwframe_transfer_data`. The frame's
/// `format == AV_PIX_FMT_VIDEOTOOLBOX` and `data[3]` is the live
/// CVPixelBuffer the IOSurface lives inside.
///
/// Used by Phase 0.6.5's IOSurface demo (`probe-iosurface`) and is the
/// single-frame analogue of `ZeroCopyStreamPairIter::next_pair` above.
#[cfg(target_os = "macos")]
pub fn decode_first_vt_frame(path: &Path) -> Result<ffmpeg_next::frame::Video> {
    init();
    let mut ictx = ffmpeg_next::format::input(path)
        .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;

    let stream_idx = ictx
        .streams()
        .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
        .next()
        .ok_or_else(|| Error::Ffmpeg("no video stream".into()))?
        .index();

    let stream = ictx.stream(stream_idx).unwrap();
    let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
        .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;

    if !try_enable_videotoolbox_decode(&mut codec_ctx) {
        return Err(Error::Ffmpeg(
            "VideoToolbox hwaccel setup failed — IOSurface path needs VT".into()
        ));
    }
    let mut decoder = codec_ctx.decoder().video()
        .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?;

    for (stream, packet) in ictx.packets() {
        if stream.index() != stream_idx { continue; }
        if decoder.send_packet(&packet).is_err() { continue; }
        let mut decoded = ffmpeg_next::frame::Video::empty();
        if decoder.receive_frame(&mut decoded).is_ok() {
            if decoded.format() == ffmpeg_next::format::Pixel::VIDEOTOOLBOX {
                return Ok(decoded);
            } else {
                return Err(Error::Ffmpeg(format!(
                    "expected VIDEOTOOLBOX pixel format, decoder produced {:?}",
                    decoded.format()
                )));
            }
        }
    }
    Err(Error::Ffmpeg("EOF before first frame decoded".into()))
}

// ─── VideoToolbox hwaccel plumbing (macOS only) ────────────────────────

/// Wire VideoToolbox hardware decode onto a codec context.
///
/// Returns `true` if the hwaccel was successfully attached. The codec
/// context takes ownership of the `AVBufferRef` and will free it; we
/// deliberately don't hold an independent clone here since this
/// Phase 0.6 pipeline only decodes one frame per stream and exits.
#[cfg(target_os = "macos")]
/// Visibility-bumped to `pub(crate)` so the fisheye-source decoders
/// can opt into VT decode too. The function itself is no-op on
/// non-macOS.
#[cfg(target_os = "macos")]
pub(crate) fn try_enable_videotoolbox_decode(
    dec_ctx: &mut ffmpeg_next::codec::context::Context,
) -> bool {
    try_enable_videotoolbox_decode_inner(dec_ctx)
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn try_enable_videotoolbox_decode(
    _dec_ctx: &mut ffmpeg_next::codec::context::Context,
) -> bool {
    false
}

#[cfg(target_os = "macos")]
fn try_enable_videotoolbox_decode_inner(
    dec_ctx: &mut ffmpeg_next::codec::context::Context,
) -> bool {
    use ffmpeg_next::ffi::*;
    let mut hw_device: *mut AVBufferRef = std::ptr::null_mut();
    let ret = unsafe {
        av_hwdevice_ctx_create(
            &mut hw_device,
            AVHWDeviceType::AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
            std::ptr::null(),     // device name — VT picks the system device
            std::ptr::null_mut(), // options
            0,
        )
    };
    if ret < 0 || hw_device.is_null() {
        tracing::debug!("av_hwdevice_ctx_create VIDEOTOOLBOX returned {ret}");
        return false;
    }
    unsafe {
        let raw = dec_ctx.as_mut_ptr();
        (*raw).hw_device_ctx = hw_device;
        (*raw).get_format = Some(videotoolbox_get_format);
    }
    true
}

/// FFmpeg `get_format` callback: prefer `AV_PIX_FMT_VIDEOTOOLBOX` from
/// the offered list, fall through to the first software format otherwise
/// so a codec VT can't accelerate still decodes (just on the CPU).
#[cfg(target_os = "macos")]
unsafe extern "C" fn videotoolbox_get_format(
    _ctx: *mut ffmpeg_next::ffi::AVCodecContext,
    pix_fmts: *const ffmpeg_next::ffi::AVPixelFormat,
) -> ffmpeg_next::ffi::AVPixelFormat {
    use ffmpeg_next::ffi::AVPixelFormat::*;
    let mut p = pix_fmts;
    while unsafe { *p } != AV_PIX_FMT_NONE {
        if unsafe { *p } == AV_PIX_FMT_VIDEOTOOLBOX {
            return AV_PIX_FMT_VIDEOTOOLBOX;
        }
        p = unsafe { p.add(1) };
    }
    unsafe { *pix_fmts }
}

/// Download a hardware-resident frame (VideoToolbox CVPixelBuffer) to
/// host system memory via `av_hwframe_transfer_data`. The destination
/// frame's pixel format is determined by FFmpeg — typically `NV12` for
/// 8-bit HEVC/H.264 and `P010` for 10-bit Main10.
pub(crate) fn download_hw_frame(
    hw_frame: &ffmpeg_next::frame::Video,
    sw_frame: &mut ffmpeg_next::frame::Video,
) -> Result<()> {
    let ret = unsafe {
        ffmpeg_next::ffi::av_hwframe_transfer_data(
            sw_frame.as_mut_ptr(),
            hw_frame.as_ptr(),
            0,
        )
    };
    if ret < 0 {
        return Err(Error::Ffmpeg(format!("av_hwframe_transfer_data: {ret}")));
    }
    Ok(())
}

// ─── D3D11VA hwaccel plumbing (Windows only) ───────────────────────────

/// Wire D3D11VA hardware decode onto a codec context (Windows). Mirror
/// of [`try_enable_videotoolbox_decode`]: creates an FFmpeg-owned D3D11
/// device, installs it as `hw_device_ctx`, and points `get_format` at
/// [`d3d11va_get_format`] so the decoder emits `AV_PIX_FMT_D3D11`
/// surfaces. Returns `true` if the hwaccel attached.
///
/// This offloads HEVC decode to the GPU video engine (NVDEC on NVIDIA,
/// the equivalent block on Intel/AMD) — the single biggest win for
/// OSV's two 3840×3840 HEVC streams, which are ~an order of magnitude
/// too slow to decode in software. Decoded frames are GPU-resident;
/// callers download them to host memory with [`download_hw_frame`]
/// (NV12 for 8-bit, P010 for 10-bit Main10).
#[cfg(target_os = "windows")]
pub(crate) fn try_enable_d3d11va_decode(
    dec_ctx: &mut ffmpeg_next::codec::context::Context,
) -> bool {
    try_enable_d3d11va_decode_n(dec_ctx, 1)
}

/// [`try_enable_d3d11va_decode`] for a source that opens `concurrent_streams`
/// decoders at once (dual-stream cameras open two), so the VRAM check below
/// budgets for all of them rather than one at a time.
///
/// **The VRAM gate lives here on purpose.** Every hardware attach in the app
/// funnels through this function, and a d3d11va DPB is huge — ~240 MiB per
/// megapixel of video (see `interop_windows::decoder_vram_estimate_mib`), so
/// an 8K source wants ~8 GB. Worse, the pool commits LAZILY: `avcodec_open2`
/// succeeds and the allocation only fails on the first frame, by which point
/// FFmpeg has silently swapped to a software pixel format that the zero-copy
/// importers cannot consume — the user sees a frozen preview or a truncated
/// export, not a clean fallback. Declining up front converts that into the
/// behaviour we want: the zero-copy constructors return `Err` (they all
/// require this to succeed), their callers take the portable path, and the
/// portable path decodes in software. Slow, but correct on any card.
#[cfg(target_os = "windows")]
pub(crate) fn try_enable_d3d11va_decode_n(
    dec_ctx: &mut ffmpeg_next::codec::context::Context,
    concurrent_streams: u32,
) -> bool {
    use ffmpeg_next::ffi::*;
    // VRAM pre-flight — see the doc comment above.
    {
        let (w, h) = unsafe {
            let raw = dec_ctx.as_ptr();
            ((*raw).width.max(0) as u32, (*raw).height.max(0) as u32)
        };
        if w > 0 && h > 0 {
            let streams = vec![(w, h); concurrent_streams.max(1) as usize];
            if !crate::interop_windows::hw_decode_fits(&streams) {
                return false;
            }
        }
    }
    let mut hw_device: *mut AVBufferRef = std::ptr::null_mut();

    let ret = unsafe {
        av_hwdevice_ctx_create(
            &mut hw_device,
            AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
        )
    };
    if ret < 0 || hw_device.is_null() {
        tracing::debug!("av_hwdevice_ctx_create D3D11VA returned {ret}");
        return false;
    }
    // The GPU's decoder takes this stream (codec, depth, frame size): asked
    // now, because FFmpeg's own asking comes with the first frame, when a
    // "no" is a silent software decode inside the hardware context.
    // SAFETY: `hw_device` is the device made above, `dec_ctx` a live context.
    if unsafe { crate::interop_windows::decoder_takes_stream(hw_device, dec_ctx.as_ptr()) }.is_err() {
        unsafe { av_buffer_unref(&mut hw_device) };
        return false;
    }
    unsafe {
        let raw = dec_ctx.as_mut_ptr();
        (*raw).hw_device_ctx = hw_device;
        (*raw).get_format = Some(d3d11va_get_format);
    }
    true
}

/// Attach hardware decode to the exact Vulkan adapter used by the consumer.
/// A missing LUID or a different actual D3D11 device rejects zero-copy so the
/// caller can use the portable decode/download/upload path.
#[cfg(target_os = "windows")]
pub(crate) fn enable_d3d11va_decode_on_adapter(
    dec_ctx: &mut ffmpeg_next::codec::context::Context,
    luid: Option<[u8; 8]>,
    concurrent_streams: u32,
) -> Result<()> {
    use ffmpeg_next::ffi::*;
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D11::ID3D11Device;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIDevice, IDXGIFactory1};

    // No adapter to decode on (no import context was handed out): said
    // before anything is measured, so that the reason the context gave for
    // declining stands.
    let wanted = luid.ok_or_else(|| Error::Ffmpeg(
        "zero-copy requires a valid Vulkan adapter LUID".into()
    ))?;

    // VRAM pre-flight — the same budget check `try_enable_d3d11va_decode_n`
    // carries, and for the same reason: the d3d11va pool commits LAZILY, so
    // `avcodec_open2` succeeds and the allocation only fails on the FIRST
    // FRAME, by which point every caller has committed to zero-copy and no
    // fallback is left. Declining here is what lets the existing ladder work.
    {
        let (w, h) = unsafe {
            let raw = dec_ctx.as_ptr();
            ((*raw).width.max(0) as u32, (*raw).height.max(0) as u32)
        };
        if w > 0 && h > 0 {
            let streams = vec![(w, h); concurrent_streams.max(1) as usize];
            if !crate::interop_windows::hw_decode_fits(&streams) {
                return Err(Error::Ffmpeg(
                    crate::interop_windows::hw_decode_decline_reason()
                        .unwrap_or_else(|| "hardware decode does not fit in VRAM".into()),
                ));
            }
        }
    }

    let matches = |actual: windows::Win32::Foundation::LUID| {
        actual.LowPart.to_le_bytes() == wanted[..4]
            && actual.HighPart.to_le_bytes() == wanted[4..]
    };
    // Resolve the current DXGI index for FFmpeg, then verify its actual device
    // below. The verification also catches a topology change between the two
    // enumerations (FFmpeg can fall back to the default adapter in that case).
    let index = unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1()
            .map_err(|e| Error::Ffmpeg(format!("DXGI factory: {e}")))?;
        let mut index = 0;
        loop {
            let adapter = factory.EnumAdapters(index)
                .map_err(|e| Error::Ffmpeg(format!("DXGI adapter LUID {wanted:02x?} not found: {e}")))?;
            let desc = adapter.GetDesc()
                .map_err(|e| Error::Ffmpeg(format!("DXGI adapter description: {e}")))?;
            if matches(desc.AdapterLuid) { break index; }
            index += 1;
        }
    };
    let name = std::ffi::CString::new(index.to_string()).unwrap();
    let mut hw_device = std::ptr::null_mut();
    // SAFETY: FFmpeg owns the returned reference. On any failure below we
    // release it; on success ownership transfers to AVCodecContext.
    unsafe {
        let ret = av_hwdevice_ctx_create(
            &mut hw_device, AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA,
            name.as_ptr(), std::ptr::null_mut(), 0,
        );
        if ret < 0 || hw_device.is_null() {
            av_buffer_unref(&mut hw_device);
            return Err(Error::Ffmpeg(format!("D3D11VA adapter {index}: {ret}")));
        }
        let verified = (|| -> Result<()> {
            let ctx = (*hw_device).data as *const AVHWDeviceContext;
            if ctx.is_null() || (*ctx).hwctx.is_null() {
                return Err(Error::Ffmpeg("missing D3D11VA device context".into()));
            }
            // Public FFmpeg AVD3D11VADeviceContext starts with ID3D11Device*.
            // ffmpeg-sys does not bind that platform-specific header. Borrow
            // the first member only; the owning AVBufferRef stays live here.
            let raw = *((*ctx).hwctx as *const *mut std::ffi::c_void);
            let device = ID3D11Device::from_raw_borrowed(&raw)
                .ok_or_else(|| Error::Ffmpeg("missing D3D11 device".into()))?;
            let dxgi: IDXGIDevice = device.cast()
                .map_err(|e| Error::Ffmpeg(format!("D3D11 DXGI device: {e}")))?;
            let desc = dxgi.GetAdapter().and_then(|a| a.GetDesc())
                .map_err(|e| Error::Ffmpeg(format!("D3D11 adapter description: {e}")))?;
            if !matches(desc.AdapterLuid) {
                return Err(Error::Ffmpeg("D3D11/Vulkan adapter LUID mismatch; refusing zero-copy".into()));
            }
            let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
            tracing::info!(
                adapter = %String::from_utf16_lossy(&desc.Description[..end]),
                luid = ?wanted,
                "D3D11VA actual adapter verified against Vulkan"
            );
            Ok(())
        })();
        if let Err(e) = verified {
            av_buffer_unref(&mut hw_device);
            return Err(e);
        }
        // The adapter's decoder takes this stream: as in
        // `try_enable_d3d11va_decode_n`, and here a "no" at the first frame
        // would leave the zero-copy reader with no path at all.
        if let Err(why) = crate::interop_windows::decoder_takes_stream(hw_device, dec_ctx.as_ptr()) {
            av_buffer_unref(&mut hw_device);
            return Err(Error::Ffmpeg(why));
        }
        let raw = dec_ctx.as_mut_ptr();
        (*raw).hw_device_ctx = hw_device;
        (*raw).get_format = Some(d3d11va_get_format);
    }
    Ok(())
}

/// FFmpeg `get_format` callback: prefer `AV_PIX_FMT_D3D11` from the
/// offered list (keeps decode on the GPU), else fall through to the
/// first software format so an unsupported profile still decodes on
/// the CPU rather than failing.
#[cfg(target_os = "windows")]
unsafe extern "C" fn d3d11va_get_format(
    _ctx: *mut ffmpeg_next::ffi::AVCodecContext,
    pix_fmts: *const ffmpeg_next::ffi::AVPixelFormat,
) -> ffmpeg_next::ffi::AVPixelFormat {
    use ffmpeg_next::ffi::AVPixelFormat::*;
    let mut p = pix_fmts;
    while unsafe { *p } != AV_PIX_FMT_NONE {
        if unsafe { *p } == AV_PIX_FMT_D3D11 {
            return AV_PIX_FMT_D3D11;
        }
        p = unsafe { p.add(1) };
    }
    unsafe { *pix_fmts }
}

/// Decode the first GPU-resident (`AV_PIX_FMT_D3D11`) frame from the largest
/// video stream of `path`. For interop testing of the zero-copy path —
/// returns the frame still on the GPU (not downloaded). Windows-only.
#[cfg(target_os = "windows")]
pub fn decode_first_d3d11_frame(path: &Path) -> Result<ffmpeg_next::frame::Video> {
    init();
    let mut ictx = ffmpeg_next::format::input(path)
        .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;
    let (idx, params) = {
        let s = ictx
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
            .max_by_key(|s| {
                let p = unsafe { &*s.parameters().as_ptr() };
                (p.width as i64) * (p.height as i64)
            })
            .ok_or_else(|| Error::Ffmpeg("no video stream".into()))?;
        (s.index(), s.parameters())
    };
    let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(params)
        .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
    if !try_enable_d3d11va_decode(&mut codec_ctx) {
        return Err(Error::Ffmpeg("d3d11va setup failed".into()));
    }
    let mut dec = codec_ctx
        .decoder()
        .video()
        .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?;
    let mut frame = ffmpeg_next::frame::Video::empty();
    for (s, packet) in ictx.packets() {
        if s.index() != idx {
            continue;
        }
        if dec.send_packet(&packet).is_err() {
            continue;
        }
        if dec.receive_frame(&mut frame).is_ok() {
            return Ok(frame);
        }
    }
    Err(Error::Ffmpeg("no d3d11 frame decoded".into()))
}

/// Per-stream decode timing for a multi-frame benchmark run.
#[derive(Debug, Clone, Copy)]
pub struct BenchResult {
    pub frames: u32,
    pub total: std::time::Duration,
    pub decode_path: DecodePath,
}

impl BenchResult {
    pub fn fps(&self) -> f32 {
        if self.total.is_zero() { 0.0 }
        else { self.frames as f32 / self.total.as_secs_f32() }
    }
}

/// Open a `.360`, return a streaming iterator that yields one
/// [`StreamPair`] per video-time-step (one frame from each of the two
/// HEVC streams, packed RGB8). Used by Phase 0.8's multi-frame `export`.
///
/// All the codec / hwaccel setup lives in [`StreamPairIter::new`]; the
/// iterator itself is just decoder.send_packet → receive_frame → swscale
/// → repack RGB8. Stops at EOF or after `n_frames` if non-zero.
pub fn iter_stream_pairs(path: &Path, hw: HwDecode, n_frames: u32) -> Result<StreamPairIter> {
    StreamPairIter::new(path, hw, n_frames)
}

pub struct StreamPairIter {
    ictx: ffmpeg_next::format::context::Input,
    video_indices: Vec<usize>,
    decoders: Vec<ffmpeg_next::codec::decoder::Video>,
    scalers: Vec<Option<crate::swscale::YuvToRgb>>,
    hw_active: [bool; 2],
    dims: vr180_core::eac::Dims,
    decode_path: DecodePath,
    frame_limit: u32,
    frames_yielded: u32,
    /// Per-stream time_base (seconds per pts tick), for precise seek.
    tbs: [f64; 2],
    /// Nominal frame duration of s0 (1 / avg_frame_rate).
    dt_s: f64,
    /// Precise-seek state — see `ZeroCopyStreamPairIter::skip_until_s`.
    skip_until_s: Option<f64>,
    /// The streams' range tag ([`stream_full_range`]).
    full_range: bool,
}

impl StreamPairIter {
    pub fn new(path: &Path, hw: HwDecode, frame_limit: u32) -> Result<Self> {
        init();
        let mut ictx = ffmpeg_next::format::input(path)
            .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;

        let video_indices: Vec<usize> = ictx
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
            .map(|s| s.index())
            .collect();
        if video_indices.len() < 2 {
            return Err(Error::Ffmpeg(format!(
                "expected 2 video streams in .360 file, found {}",
                video_indices.len()
            )));
        }
        let mut decoders = Vec::with_capacity(2);
        let mut hw_active = [false, false];
        for (i, &idx) in video_indices.iter().take(2).enumerate() {
            let stream = ictx.stream(idx).unwrap();
            let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
                .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;
            #[cfg(target_os = "macos")]
            {
                let want_vt = matches!(hw, HwDecode::Auto | HwDecode::VideoToolbox);
                if want_vt {
                    if try_enable_videotoolbox_decode(&mut codec_ctx) {
                        hw_active[i] = true;
                    } else if matches!(hw, HwDecode::VideoToolbox) {
                        return Err(Error::Ffmpeg("VT requested but unavailable".into()));
                    }
                }
            }
            // Windows: offload the two GoPro HEVC streams to the GPU video
            // engine via D3D11VA (NVDEC), the same accelerator the OSV
            // dual-stream path uses. Decoded surfaces arrive as
            // AV_PIX_FMT_D3D11 and are downloaded in `repack_to_rgb8`. This
            // is the Windows analogue of the macOS VideoToolbox branch above
            // — without it GoPro .360 decode is CPU-only (the hw-accel gap).
            #[cfg(target_os = "windows")]
            {
                if matches!(hw, HwDecode::Auto)
                    && try_enable_d3d11va_decode_n(&mut codec_ctx, 2)
                {
                    hw_active[i] = true;
                    tracing::info!("StreamPairIter: D3D11VA hw decode active on stream {i}");
                } else if matches!(hw, HwDecode::VideoToolbox) {
                    return Err(Error::Ffmpeg("VT is macOS-only".into()));
                }
            }
            #[cfg(not(any(target_os = "macos", target_os = "windows")))]
            {
                let _ = (i, hw);
                if matches!(hw, HwDecode::VideoToolbox) {
                    return Err(Error::Ffmpeg("VT is macOS-only".into()));
                }
            }
            decoders.push(codec_ctx.decoder().video()
                .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?);
        }

        let (w0, h0) = (decoders[0].width(), decoders[0].height());
        let (w1, h1) = (decoders[1].width(), decoders[1].height());
        if (w0, h0) != (w1, h1) {
            return Err(Error::Ffmpeg(format!(
                "video streams disagree on dimensions: {w0}x{h0} vs {w1}x{h1}"
            )));
        }
        let dims = vr180_core::eac::Dims::new(w0, h0);
        if !dims.is_valid() {
            return Err(Error::Ffmpeg(format!(
                "stream width {w0} not a valid EAC layout"
            )));
        }
        let decode_path = if hw_active.iter().all(|&a| a) {
            #[cfg(target_os = "windows")] { DecodePath::D3d11va }
            #[cfg(not(target_os = "windows"))] { DecodePath::VideoToolbox }
        } else {
            DecodePath::Software
        };
        let mut tbs = [0.0_f64; 2];
        for (i, &idx) in video_indices.iter().take(2).enumerate() {
            let tb = ictx.stream(idx).unwrap().time_base();
            tbs[i] = tb.numerator() as f64 / tb.denominator().max(1) as f64;
        }
        let fr = ictx.stream(video_indices[0]).unwrap().avg_frame_rate();
        let dt_s = if fr.numerator() > 0 {
            fr.denominator() as f64 / fr.numerator() as f64
        } else {
            1.0 / 30.0
        };
        let full_range = stream_full_range(&ictx.stream(video_indices[0]).unwrap());
        Ok(Self {
            ictx, video_indices, decoders,
            scalers: vec![None, None],
            hw_active, dims, decode_path,
            frame_limit,
            frames_yielded: 0,
            tbs, dt_s, skip_until_s: None,
            full_range,
        })
    }

    pub fn dims(&self) -> vr180_core::eac::Dims { self.dims }
    pub fn decode_path(&self) -> DecodePath { self.decode_path }

    /// CPU-path counterpart to `ZeroCopyStreamPairIter::seek` — same
    /// PRECISE semantics: the next `next_pair` returns the frame at
    /// `target_s` (±½ frame), decoding-and-discarding the keyframe
    /// run-in internally (repack to RGB is skipped for discarded
    /// frames, so the run-in costs decode only).
    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let target_s = target_s.max(0.0);
        let ts = (target_s * 1_000_000.0) as i64;
        self.ictx.seek(ts, ..ts)
            .map_err(|e| Error::Ffmpeg(format!("seek to {target_s:.3}s: {e}")))?;
        for d in &mut self.decoders {
            d.flush();
        }
        self.frames_yielded = 0;
        self.skip_until_s = Some(target_s);
        Ok(())
    }

    /// Pull the next `StreamPair` (one frame from each video stream).
    /// Returns `Ok(None)` at EOF or after the frame limit is hit.
    pub fn next_pair(&mut self) -> Result<Option<StreamPair>> {
        if self.frame_limit > 0 && self.frames_yielded >= self.frame_limit {
            return Ok(None);
        }
        let mut frames: [Option<Vec<u8>>; 2] = [None, None];
        let mut decoded = ffmpeg_next::frame::Video::empty();
        let mut sw_storage = ffmpeg_next::frame::Video::empty();

        // Fill-and-maybe-discard loop (precise seek): pairs in the
        // keyframe→target run-in are decoded but NOT repacked to RGB
        // (empty placeholder) and dropped; the first pair at/after the
        // target is repacked and returned. A frame is in the run-in iff
        // its OWN pts is below target − ½dt, so the target pair itself
        // always gets the real repack (both streams cross the threshold
        // on the same pair — the pairing invariant keeps them lockstep).
        let in_run_in = |skip: Option<f64>, pts: Option<i64>, tb: f64, dt: f64| -> bool {
            match skip {
                Some(target) => (pts.unwrap_or(0) as f64 * tb) < target - 0.5 * dt,
                None => false,
            }
        };
        let (s0, s4) = 'fill: loop {
            // Try receiving leftover-buffered frames first (the HEVC decoder
            // often has prepared frames from previous packets).
            for pos in 0..2 {
                if frames[pos].is_some() { continue; }
                let dec = &mut self.decoders[pos];
                if dec.receive_frame(&mut decoded).is_ok() {
                    frames[pos] = Some(
                        if in_run_in(self.skip_until_s, decoded.pts(), self.tbs[pos], self.dt_s) {
                            Vec::new()
                        } else {
                            repack_to_rgb8(
                                &mut decoded, &mut sw_storage,
                                self.hw_active[pos], &mut self.scalers[pos], self.full_range,
                            )?
                        });
                }
            }

            // Then drive the packet loop until both slots are filled or EOF.
            //
            // Same invariant as ZeroCopyStreamPairIter::next_pair: every
            // packet for a video stream we care about must be forwarded to
            // its decoder, even if we already have a frame for that stream
            // this iteration. Dropping packets causes that stream to fall
            // behind the other → pairing s0_K with s4_K+1 → EAC faces from
            // different temporal frames in the same output.
            if frames.iter().any(|f| f.is_none()) {
                loop {
                    let res = self.ictx.packets().next();
                    let (stream, packet) = match res {
                        Some(x) => x,
                        None => break,
                    };
                    let pos = match self.video_indices.iter().position(|&i| i == stream.index()) {
                        Some(p) => p,
                        None => continue,
                    };
                    let dec = &mut self.decoders[pos];
                    if dec.send_packet(&packet).is_err() { continue; }
                    // Only repack a frame from this decoder if we still
                    // need it this iteration. Extras stay in the decoder's
                    // queue and feed the next next_pair call.
                    if frames[pos].is_none()
                        && dec.receive_frame(&mut decoded).is_ok()
                    {
                        frames[pos] = Some(
                            if in_run_in(self.skip_until_s, decoded.pts(), self.tbs[pos], self.dt_s) {
                                Vec::new()
                            } else {
                                repack_to_rgb8(
                                    &mut decoded, &mut sw_storage,
                                    self.hw_active[pos], &mut self.scalers[pos], self.full_range,
                                )?
                            });
                    }
                    if frames.iter().all(|f| f.is_some()) { break; }
                }
            }

            let (Some(s0), Some(s4)) = (frames[0].take(), frames[1].take()) else {
                return Ok(None);  // EOF before both streams had a frame
            };
            if self.skip_until_s.is_some() {
                if s0.is_empty() || s4.is_empty() {
                    // Run-in pair — discard and assemble the next one.
                    frames = [None, None];
                    continue 'fill;
                }
                self.skip_until_s = None;
            }
            break 'fill (s0, s4);
        };
        self.frames_yielded += 1;
        Ok(Some(StreamPair { s0, s4, dims: self.dims, decode_path: self.decode_path }))
    }
}

/// CPU-path counterpart to [`SegmentedZeroCopyPairIter`] — chains GoPro
/// `.360` segments through `StreamPairIter`. Single-element passthrough.
pub struct SegmentedStreamPairIter {
    segments: Vec<std::path::PathBuf>,
    seg_start_s: Vec<f64>,
    total_dur_s: f64,
    hw: HwDecode,
    cur_idx: usize,
    cur: StreamPairIter,
}

impl SegmentedStreamPairIter {
    pub fn new(segments: &[std::path::PathBuf], hw: HwDecode, frame_limit: u32) -> Result<Self> {
        assert!(!segments.is_empty(), "segments must be non-empty");
        let mut seg_start_s = Vec::with_capacity(segments.len());
        let mut acc = 0.0_f64;
        for seg in segments {
            seg_start_s.push(acc);
            // VIDEO-track duration (frame-exact): these seam boundaries
            // feed seek→(segment,local) mapping and the frame-indexed
            // stab/RS tables — the movie duration's audio overhang shifts
            // post-seam frames off their CORI/quat index by one.
            acc += probe_video_duration_via_moov(seg).ok()
                .or_else(|| probe_video(seg).ok().map(|p| p.duration_sec))
                .unwrap_or(0.0);
        }
        let cur = StreamPairIter::new(&segments[0], hw, frame_limit)?;
        Ok(Self {
            segments: segments.to_vec(),
            seg_start_s, total_dur_s: acc, hw, cur_idx: 0, cur,
        })
    }

    pub fn dims(&self) -> vr180_core::eac::Dims { self.cur.dims() }
    pub fn decode_path(&self) -> DecodePath { self.cur.decode_path() }
    pub fn total_duration_s(&self) -> f64 { self.total_dur_s }

    pub fn seek(&mut self, target_s: f64) -> Result<()> {
        let t = target_s.clamp(0.0, self.total_dur_s);
        let idx = self.seg_start_s.iter().rposition(|&s| s <= t).unwrap_or(0);
        if idx != self.cur_idx {
            self.cur = StreamPairIter::new(&self.segments[idx], self.hw, 0)?;
            self.cur_idx = idx;
        }
        self.cur.seek(t - self.seg_start_s[idx])
    }

    pub fn next_pair(&mut self) -> Result<Option<StreamPair>> {
        loop {
            if let Some(p) = self.cur.next_pair()? {
                return Ok(Some(p));
            }
            if self.cur_idx + 1 >= self.segments.len() {
                return Ok(None);
            }
            self.cur_idx += 1;
            self.cur = StreamPairIter::new(&self.segments[self.cur_idx], self.hw, 0)?;
        }
    }
}

/// The `.360` software decode's conversion to packed RGB8: Rec.709, the
/// matrix the GPU kernels of the same source convert with, and exact
/// (`swscale::YuvToRgb` at the frame's own size). A context left alone
/// converts with swscale's default, the BT.601 matrix: every saturated
/// colour comes out off, and whatever grades the picture after that works
/// on the wrong RGB.
///
/// The RANGE is the one the stream is tagged with ([`stream_full_range`]),
/// as on every other path of a `.360`: the GPU arms of both platforms take
/// the same tag. (swscale by itself reads the range off the pixel format,
/// not the tag, and so expands a full-range stream as video range.)
fn eac_rgb_converter(frame: &ffmpeg_next::frame::Video, full_range: bool) -> Result<crate::swscale::YuvToRgb> {
    crate::swscale::YuvToRgb::new(
        frame.format(), frame.width(), frame.height(),
        ffmpeg_next::format::Pixel::RGB24, frame.width(), frame.height(),
        ffmpeg_next::software::scaling::Flags::BILINEAR,
        full_range, false,
    )
}

/// Whether a stream says its codes are full range (`color_range` = JPEG, the
/// `pc` of ffprobe). A GoPro `.360` says so on both of its EAC tracks, and
/// the tag is true: a MAX2 clip's luma runs from code 0 to code 1023 (on
/// eight GP-Log clips up to 30 % of a dark frame lies under code 64 and up to
/// 12 % of a bright one above 940). Until 2026-12-02 no path of the app
/// honoured it: every `.360` was expanded as video range, its shadows under
/// 64 black and its highlights above 940 white. Every path of a `.360` asks
/// here, on both platforms, so that none can move alone.
pub(crate) fn stream_full_range(stream: &ffmpeg_next::format::stream::Stream) -> bool {
    // SAFETY: read-only access to a POD field of AVCodecParameters.
    let range = unsafe { (*stream.parameters().as_ptr()).color_range };
    range == ffmpeg_next::ffi::AVColorRange::AVCOL_RANGE_JPEG
}

/// Shared frame → packed-RGB8 conversion used by both single-frame and
/// streaming code paths.
fn repack_to_rgb8(
    decoded: &mut ffmpeg_next::frame::Video,
    sw_storage: &mut ffmpeg_next::frame::Video,
    hw_active: bool,
    scaler: &mut Option<crate::swscale::YuvToRgb>,
    full_range: bool,
) -> Result<Vec<u8>> {
    // HW-decoded surfaces (VideoToolbox on macOS, D3D11/NVDEC on Windows)
    // live in GPU memory — download to host before swscale. The downloaded
    // sw frame is NV12 (8-bit) / P010 (10-bit), which swscale handles.
    let frame_ref: &ffmpeg_next::frame::Video = if hw_active
        && matches!(
            decoded.format(),
            ffmpeg_next::format::Pixel::VIDEOTOOLBOX | ffmpeg_next::format::Pixel::D3D11
        )
    {
        download_hw_frame(decoded, sw_storage)?;
        sw_storage
    } else {
        decoded
    };
    let s = match scaler {
        Some(s) => s,
        None => {
            *scaler = Some(eac_rgb_converter(frame_ref, full_range)?);
            scaler.as_mut().unwrap()
        }
    };
    let mut rgb = ffmpeg_next::frame::Video::empty();
    s.run(frame_ref, &mut rgb)?;
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let src = rgb.data(0);
    let src_stride = rgb.stride(0);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let row = &src[y * src_stride..y * src_stride + w * 3];
        out.extend_from_slice(row);
    }
    Ok(out)
}

/// Multi-frame decode benchmark: decode `n_frames` from the FIRST video
/// stream as fast as possible, **no swscale RGB conversion**, returning
/// per-stream timing. This measures the steady-state decode throughput
/// where the single-frame cold-start cost has been amortized away —
/// which is where any hwaccel speedup actually shows up.
///
/// Doesn't assemble crosses; doesn't run the GPU pipeline. Pure decode
/// throughput test. Useful for the Phase 0.6 sw-vs-VT comparison.
pub fn bench_decode_throughput(
    path: &Path,
    n_frames: u32,
    hw: HwDecode,
) -> Result<BenchResult> {
    init();
    let mut ictx = ffmpeg_next::format::input(path)
        .map_err(|e| Error::Ffmpeg(format!("open {path:?}: {e}")))?;

    let stream_idx = ictx
        .streams()
        .filter(|s| s.parameters().medium() == ffmpeg_next::media::Type::Video)
        .next()
        .ok_or_else(|| Error::Ffmpeg("no video stream".into()))?
        .index();

    let stream = ictx.stream(stream_idx).unwrap();
    let mut codec_ctx = ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
        .map_err(|e| Error::Ffmpeg(format!("codec ctx: {e}")))?;

    let mut hw_active = false;
    #[cfg(target_os = "macos")]
    {
        let want_vt = matches!(hw, HwDecode::Auto | HwDecode::VideoToolbox);
        if want_vt {
            if try_enable_videotoolbox_decode(&mut codec_ctx) {
                hw_active = true;
            } else if matches!(hw, HwDecode::VideoToolbox) {
                return Err(Error::Ffmpeg(
                    "VT hwaccel requested but unavailable on this system".into()
                ));
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = hw;
        if matches!(hw, HwDecode::VideoToolbox) {
            return Err(Error::Ffmpeg("VT is macOS-only".into()));
        }
    }

    let mut decoder = codec_ctx.decoder().video()
        .map_err(|e| Error::Ffmpeg(format!("video decoder: {e}")))?;

    let mut decoded = ffmpeg_next::frame::Video::empty();
    let mut sw_storage = ffmpeg_next::frame::Video::empty();
    let mut count: u32 = 0;
    let t_start = std::time::Instant::now();

    'outer: for (stream, packet) in ictx.packets() {
        if stream.index() != stream_idx { continue; }
        if decoder.send_packet(&packet).is_err() { continue; }
        while decoder.receive_frame(&mut decoded).is_ok() {
            // For hwframes, do the transfer so we measure the full
            // "frames usable in host memory" throughput (matching real
            // pipeline usage). Skip if you want raw decode throughput.
            if hw_active
                && decoded.format() == ffmpeg_next::format::Pixel::VIDEOTOOLBOX
            {
                download_hw_frame(&decoded, &mut sw_storage)?;
            }
            count += 1;
            if count >= n_frames { break 'outer; }
        }
    }
    let total = t_start.elapsed();
    let decode_path = if hw_active { DecodePath::VideoToolbox } else { DecodePath::Software };
    Ok(BenchResult { frames: count, total, decode_path })
}

#[cfg(test)]
mod source_matrix_tests {
    use super::*;
    use ffmpeg_next::format::Pixel;

    /// A flat 16 × 16 Y'CbCr 4:2:0 frame of one colour (8-bit planar, or
    /// 10-bit planar with `wide`), tagged as given.
    fn flat(wide: bool, y: u16, cb: u16, cr: u16, space: ffmpeg_next::ffi::AVColorSpace, range: ffmpeg_next::ffi::AVColorRange) -> ffmpeg_next::frame::Video {
        let mut f = ffmpeg_next::frame::Video::new(if wide { Pixel::YUV420P10LE } else { Pixel::YUV420P }, 16, 16);
        for (plane, v) in [(0usize, y), (1, cb), (2, cr)] {
            let d = f.data_mut(plane);
            if wide {
                for px in d.chunks_exact_mut(2) { px.copy_from_slice(&v.to_le_bytes()); }
            } else {
                d.fill(v as u8);
            }
        }
        unsafe {
            (*f.as_mut_ptr()).colorspace = space;
            (*f.as_mut_ptr()).color_range = range;
        }
        f
    }

    /// R'G'B' (0..1) of a Y'CbCr triple under the luma weights `kr`, `kb`,
    /// its codes read as video range or as full range; `wide` = 10-bit
    /// codes.
    fn rgb_of(y: f64, cb: f64, cr: f64, wide: bool, full: bool, kr: f64, kb: f64) -> [f64; 3] {
        let k = if wide { 4.0 } else { 1.0 };
        let (yn, pb, pr) = if full {
            let top = if wide { 1023.0 } else { 255.0 };
            (y / top, (cb - 128.0 * k) / top, (cr - 128.0 * k) / top)
        } else {
            ((y - 16.0 * k) / (219.0 * k), (cb - 128.0 * k) / (224.0 * k), (cr - 128.0 * k) / (224.0 * k))
        };
        let r = yn + 2.0 * (1.0 - kr) * pr;
        let b = yn + 2.0 * (1.0 - kb) * pb;
        [r, (yn - kr * r - kb * b) / (1.0 - kr - kb), b]
    }

    /// The `.360` software decode is Rec.709 at the range it is told (the
    /// stream's tag, `stream_full_range`), whatever the frame itself is
    /// tagged: not swscale's BT.601 default, and not the video range
    /// swscale reads off the pixel format.
    #[test]
    fn the_software_decode_is_rec709_at_the_range_it_is_told() {
        init();
        use ffmpeg_next::ffi::{AVColorRange::*, AVColorSpace::*};
        // (Y, Cb, Cr) in 8-bit codes: a red, a green, a grey, a sky blue,
        // a shadow under video black, a highlight above video white.
        let colours = [(90u16, 100u16, 200u16), (150, 70, 60), (126, 128, 128), (200, 150, 110), (6, 128, 128), (245, 128, 128)];
        for full in [false, true] {
            for (space, range) in [(AVCOL_SPC_BT709, AVCOL_RANGE_MPEG), (AVCOL_SPC_UNSPECIFIED, AVCOL_RANGE_UNSPECIFIED), (AVCOL_SPC_BT709, AVCOL_RANGE_JPEG)] {
                for wide in [false, true] {
                    let k = if wide { 4 } else { 1 };
                    let mut worst = 0.0f64;
                    for (y, cb, cr) in colours {
                        let mut frame = flat(wide, y * k, cb * k, cr * k, space, range);
                        let mut storage = ffmpeg_next::frame::Video::empty();
                        let rgb = repack_to_rgb8(&mut frame, &mut storage, false, &mut None, full).expect("convert");
                        let want = rgb_of((y * k) as f64, (cb * k) as f64, (cr * k) as f64, wide, full, 0.2126, 0.0722);
                        // The middle pixel.
                        let o = (8 * 16 + 8) * 3;
                        for ch in 0..3 {
                            worst = worst.max((rgb[o + ch] as f64 - want[ch].clamp(0.0, 1.0) * 255.0).abs());
                        }
                    }
                    eprintln!("read as {} range; frame tagged {space:?} {range:?}, {} bit: worst {worst:.2} of an 8-bit code",
                        if full { "full" } else { "video" }, if wide { 10 } else { 8 });
                    // The rounding to a whole code. (The wrong matrix is 10 to 20
                    // codes off on these colours, the other range 16 at black, and
                    // swscale's fast converters 2 dark everywhere.)
                    assert!(worst <= 0.6, "full {full}, {space:?} {range:?}: {worst:.2} codes from Rec.709");
                }
            }
        }
    }

}
