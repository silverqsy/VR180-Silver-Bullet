use super::{join_mismatch_text, tr_zh, App, BatchItem, BatchStatus, ExportCodec, ExportOptions, X6ClipInfo};
use crate::decoder::{hdr_possible, AudioFormat, FisheyeOutputMode, Settings};
use vr180_pipeline::fisheye_export::{AudioTrack, FisheyeExportProjection, LensFrameOut};
use vr180_pipeline::hdr_out::{HdrOut, HdrTarget};
use vr180_pipeline::SourceKind;

fn item(source_kind: SourceKind, settings: Settings) -> BatchItem {
    BatchItem {
        path: "/nonexistent/in.insv".into(),
        fps: 29.97, duration_sec: 10.0, source_kind,
        fisheye_eye_w: 3840, fisheye_eye_h: 3840, width: 3840, height: 3840,
        settings,
        status: BatchStatus::Idle, selected: false, x6: None, raw_one_lens: false, raw_frame: None, four_channel_sound: false, take: None, upside_down: None, offline: None, before_take: None, copy: None, take_failed: None, stand_in: None,
    }
}

fn hdr(white: f32) -> Settings {
    Settings { hdr: true, hdr_white_nits: white, ..Default::default() }
}

fn export(it: &BatchItem, opts: &ExportOptions) -> vr180_pipeline::fisheye_export::FisheyeExportConfig {
    App::build_export_cfg(
        &it.path, std::path::Path::new("/nonexistent/out.mp4"),
        it.fps, it.source_kind, it.fisheye_eye_w, it.fisheye_eye_h, it.width, it.height, None,
        &it.export_settings(), opts, Vec::new(),
    )
}

/// The switch and its white level are saved with the clip; whether the
/// clip can be the file is told to the copy a renderer works from, and the
/// settings as kept never say so. A file from before the switch reads as
/// off, at the level where the headset shows an SDR file's white.
#[test]
fn the_stored_settings_carry_the_switch_and_not_the_clip_fact() {
    let s = Settings { hdr_source: true, ..hdr(48.0) };
    let json = serde_json::to_string(&s).unwrap();
    assert!(!json.contains("hdr_source"), "the clip fact is not saved");
    let back: Settings = serde_json::from_str(&json).unwrap();
    assert_eq!((back.hdr, back.hdr_white_nits, back.hdr_source), (true, 48.0, false));
    let old: Settings = serde_json::from_str("{}").unwrap();
    assert_eq!((old.hdr, old.hdr_white_nits, old.hdr_source), (false, 64.0, false));
}

/// An HDR picture reaches the headset in an Apple Immersive Video file: two
/// eyes through a lens, written on a Mac. The switch does nothing for a
/// clip that cannot be one.
#[test]
fn the_switch_acts_on_a_clip_that_can_be_the_file() {
    let s = Settings::default();
    let on_a_mac = cfg!(target_os = "macos");
    for kind in [SourceKind::DjiOsv, SourceKind::Insta360Insv, SourceKind::GoProEac, SourceKind::X6Raw] {
        assert_eq!(hdr_possible(kind, &s, false), on_a_mac, "{kind:?}");
        assert!(!hdr_possible(kind, &s, true), "{kind:?} holding one eye");
    }
    assert!(!hdr_possible(SourceKind::Insta360Dng, &s, false), "a still");
    // A side-by-side file that is already VR180 has no lens to draw it through.
    assert!(!hdr_possible(SourceKind::SbsFisheye, &Settings { sbs_dewarp_fisheye: false, ..s.clone() }, false));
    assert_eq!(hdr_possible(SourceKind::SbsFisheye, &Settings { sbs_dewarp_fisheye: true, ..s.clone() }, false), on_a_mac);

    // The preview's plan: a soft proof at the clip's white level, the last stage of the grade.
    let clip = item(SourceKind::Insta360Insv, hdr(52.0));
    let plan = clip.export_settings().build_color_stack();
    assert_eq!(plan.hdr, on_a_mac.then_some(HdrOut { white_nits: 52.0, target: HdrTarget::Proof }));
    assert_eq!(plan.any_active(), on_a_mac);
    assert!(!plan.writes_hdr(), "a proof is no HDR file's picture");
    // The settings as kept do not know the clip: no stage.
    assert!(hdr(52.0).build_color_stack().hdr.is_none());
    // Off, and on a clip that holds one eye: no stage.
    assert!(item(SourceKind::Insta360Insv, Settings::default()).export_settings().build_color_stack().hdr.is_none());
    let one = BatchItem { x6: Some(X6ClipInfo { window: None, ilog: Some(true), paraxial_native: 2086.97, single_lens: false, single_eye: true }), ..item(SourceKind::Insta360Insv, hdr(64.0)) };
    assert!(one.export_settings().build_color_stack().hdr.is_none());
    // A still bound for a linear DNG carries no such stage either.
    assert!(Settings { hdr_source: true, still_dng_mode: true, ..hdr(64.0) }.build_color_stack().hdr.is_none());
}

/// An HDR clip is exported as its lens frame, whatever view it is looked at
/// in, as 10-bit H.265 whatever the options name, its picture PQ codes in
/// P3 primaries; a sound field goes as Apple Positional Audio.
#[test]
fn an_hdr_clip_is_exported_as_its_lens_frame_in_pq() {
    if !cfg!(target_os = "macos") {
        return;
    }
    let opts = ExportOptions { codec: ExportCodec::ProRes, h265_bit_depth: 8, ..Default::default() };
    for view in [FisheyeOutputMode::HalfEquirect, FisheyeOutputMode::Fisheye, FisheyeOutputMode::Reframe] {
        let clip = item(SourceKind::Insta360Insv, Settings { fisheye_output_mode: view, audio_format: AudioFormat::Ambisonic, ..hdr(64.0) });
        let cfg = export(&clip, &opts);
        assert_eq!((cfg.projection, cfg.lens_frame), (FisheyeExportProjection::Fisheye, LensFrameOut::FromSource), "{view:?}");
        assert_eq!((cfg.encoder, cfg.bit_depth), (vr180_pipeline::encode::EncoderBackend::VideoToolbox, 10), "{view:?}");
        assert!(cfg.spatial.is_none());
        assert_eq!(cfg.color_stack.hdr, Some(HdrOut { white_nits: 64.0, target: HdrTarget::Pq }));
        assert_eq!(cfg.video_colour(), vr180_pipeline::encode::VideoColour::P3Pq);
        assert_eq!(cfg.audio_track, AudioTrack::Apac);
        // The frame is the lens frame's, as the clip's own Lens Space export would have it.
        let lens = export(&item(SourceKind::Insta360Insv, Settings { hdr: false, ..clip.settings.as_lens_frame() }), &ExportOptions { codec: ExportCodec::H265, ..opts });
        assert_eq!((cfg.eye_w, cfg.eye_h), (lens.eye_w, lens.eye_h), "{view:?}");
        assert_eq!(lens.video_colour(), vr180_pipeline::encode::VideoColour::Rec709);
    }
    // With the switch off the clip is exported as ever.
    let off = export(&item(SourceKind::Insta360Insv, Settings::default()), &opts);
    assert_eq!((off.projection, off.lens_frame), (FisheyeExportProjection::HalfEquirect, LensFrameOut::Off));
    assert!(off.color_stack.hdr.is_none() && off.encoder.is_prores());
    // A raw clip's DNG frames are not a video: no HDR picture in them.
    let frames = ExportOptions { raw_dng_sequence: true, ..Default::default() };
    let raw = item(SourceKind::X6Raw, hdr(64.0));
    assert!(!App::exports_hdr(&raw.export_settings(), raw.source_kind, &frames));
    assert!(export(&raw, &frames).color_stack.hdr.is_none());
    assert!(App::exports_hdr(&raw.export_settings(), raw.source_kind, &ExportOptions::default()));
}

/// The file an HDR clip is written as, and the part that is written first.
#[test]
fn an_hdr_clips_file_is_an_apple_immersive_video_file() {
    let out = App::hdr_output_for(std::path::Path::new("/clips/VID_0001.insv"));
    assert_eq!(out, std::path::PathBuf::from("/clips/VID_0001_Lens_HDR.aivu"));
    assert_eq!(App::hdr_part_for(&out), std::path::PathBuf::from("/clips/VID_0001_Lens_HDR.part.mp4"));
    // A take is a folder: the file goes next to it.
    assert_eq!(App::hdr_output_for(std::path::Path::new("/takes/TAKE-1")), std::path::PathBuf::from("/takes/TAKE-1_Lens_HDR.aivu"));
}

/// A joined file states its picture's coding once: its clips are all HDR
/// or none, and a run of both is refused with that reason.
#[test]
fn a_joined_file_is_all_hdr_or_not_at_all() {
    if !cfg!(target_os = "macos") {
        return;
    }
    use vr180_pipeline::join::{mismatch, planned_part_where, Mismatch};
    let opts = ExportOptions::default();
    let (a, b) = (item(SourceKind::Insta360Insv, hdr(64.0)), item(SourceKind::Insta360Insv, hdr(48.0)));
    let lens = item(SourceKind::Insta360Insv, Settings::default().as_lens_frame());
    let part = |it: &BatchItem| planned_part_where(&export(it, &opts), it.part_source(false), true).expect("a part");
    // Two HDR clips, each at its own white level: one file, an Apple Immersive Video one.
    assert_eq!(mismatch(&part(&a), &part(&b)), None);
    assert!(part(&a).immersive());
    // An HDR clip and the same clip's plain lens frame: not one file.
    assert_eq!(mismatch(&part(&a), &part(&lens)), Some(Mismatch::Hdr));
    // ...and one in another view is refused for the switch, not for its frame.
    assert_eq!(mismatch(&part(&a), &part(&item(SourceKind::Insta360Insv, Settings::default()))), Some(Mismatch::Hdr));
    let (en, zh) = (join_mismatch_text("a.insv", "b.insv", Mismatch::Hdr, false), join_mismatch_text("a.insv", "b.insv", Mismatch::Hdr, true));
    assert!(en.contains("HDR") && en.contains("a.insv") && en.contains("b.insv") && zh.contains("HDR") && zh.contains("b.insv"));
    assert_ne!(en, zh);
}

#[test]
fn what_the_switch_says_is_said_in_both_languages() {
    for text in [
        "HDR (Apple Vision Pro)", super::HDR_LABEL, super::HDR_HOVER, super::HDR_WHITE_HOVER, super::HDR_NOTE, super::HDR_NOT_THIS_CLIP,
        super::HDR_NEEDS_SYSTEM, super::HDR_FORMAT_NOTE, "White level (nits)", "Room above white:", "Reset white level",
    ] {
        assert_ne!(tr_zh(text), text, "{text}");
    }
}
