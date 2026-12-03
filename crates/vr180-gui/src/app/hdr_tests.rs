use super::{join_mismatch_text, tr_zh, App, BatchItem, BatchStatus, ExportCodec, ExportOptions, X6ClipInfo};
use crate::decoder::{hdr_possible, AudioFormat, FisheyeOutputMode, Settings};
use vr180_pipeline::fisheye_export::{AudioTrack, FisheyeExportProjection, LensFrameOut};
use vr180_pipeline::hdr_out::{HdrOut, HdrTarget};
use vr180_pipeline::log_display::{LogDisplay, SceneCoding};
use vr180_pipeline::raw_color::Primaries;
use vr180_pipeline::SourceKind;

fn item(source_kind: SourceKind, settings: Settings) -> BatchItem {
    BatchItem {
        path: "/nonexistent/in.insv".into(),
        fps: 29.97, duration_sec: 10.0, source_kind,
        fisheye_eye_w: 3840, fisheye_eye_h: 3840, width: 3840, height: 3840,
        settings,
        status: BatchStatus::Idle, selected: false, x6: None, raw_one_lens: false, raw_frame: None, four_channel_sound: false, hlg: false, take: None, upside_down: None, offline: None, before_take: None, copy: None, take_failed: None, stand_in: None,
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

    // The preview's plan: a soft proof at the clip's white level, the last stage of the grade
    // (of an I-Log clip here, whose picture is rendered in P3: see the test below).
    let clip = item(SourceKind::Insta360Insv, hdr(52.0));
    let plan = clip.export_settings().build_color_stack();
    assert_eq!(plan.hdr, on_a_mac.then_some(HdrOut { white_nits: 52.0, target: HdrTarget::Proof, source: Primaries::P3, window: Primaries::Rec709 }));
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
        assert_eq!(cfg.color_stack.hdr, Some(HdrOut { white_nits: 64.0, target: HdrTarget::Pq, source: Primaries::P3, window: Primaries::Rec709 }));
        assert_eq!(cfg.color_stack.log_display, Some(LogDisplay::ilog(Primaries::P3)));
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

/// A clip rendered as HDR is written in P3, and its picture is made in P3
/// where its source holds colours beyond Rec.709: a raw clip's development
/// ends in P3, and a clip whose camera's coding is published (I-Log, a
/// QooCam's HLG, Blackmagic RAW in a log gamma) is rendered by that curve
/// and those primaries in its LUT's place. Every other clip's picture is
/// Rec.709's, and so is any clip's with the switch off or in an export that
/// is not the HDR file.
#[test]
fn an_hdr_clips_picture_is_in_p3_where_its_source_holds_more() {
    if !cfg!(target_os = "macos") {
        return;
    }
    let plan = |it: &BatchItem| it.export_settings().build_color_stack();
    let source = |p: &vr180_pipeline::gpu::ColorStackPlan| p.hdr.map(|stage| stage.source);

    // A raw clip: developed into P3, no stage in a LUT's place.
    let raw = plan(&item(SourceKind::X6Raw, hdr(64.0)));
    assert_eq!(raw.raw_develop.map(|d| d.output), Some(Primaries::P3));
    assert_eq!((source(&raw), raw.log_display), (Some(Primaries::P3), None));
    let raw_off = plan(&item(SourceKind::X6Raw, Settings::default()));
    assert_eq!((raw_off.raw_develop.map(|d| d.output), raw_off.hdr), (Some(Primaries::Rec709), None));

    // An I-Log clip: its curve and BT.2020 primaries, into P3. The LUT stays in the plan
    // for its neutral curve.
    let lut = "<builtin:insta360-x6-ilog-rec709>";
    let ilog = plan(&item(SourceKind::Insta360Insv, Settings { lut_path: lut.into(), ..hdr(64.0) }));
    assert_eq!((source(&ilog), ilog.log_display), (Some(Primaries::P3), Some(LogDisplay::ilog(Primaries::P3))));
    assert!(ilog.lut.is_some(), "the LUT's neutral curve is the picture's tone");
    let ilog_off = plan(&item(SourceKind::Insta360Insv, Settings { lut_path: lut.into(), ..Default::default() }));
    assert!(ilog_off.log_display.is_none() && ilog_off.hdr.is_none() && ilog_off.lut.is_some());
    // A clip of the same camera that says it is not I-Log is rendered as it is.
    let plain = BatchItem { x6: Some(X6ClipInfo { window: None, ilog: Some(false), paraxial_native: 2086.97, single_lens: false, single_eye: false }), ..item(SourceKind::Insta360Insv, hdr(64.0)) };
    assert_eq!((source(&plan(&plain)), plan(&plain).log_display), (Some(Primaries::Rec709), None));

    // A QooCam clip recorded as HLG: that curve and BT.2020 primaries, into P3, with its LUT's
    // neutral curve. Its other mode is a Rec.709 picture as it is.
    let hlg_lut = "<builtin:hlg-bt2020-rec709>";
    let hlg = plan(&BatchItem { hlg: true, ..item(SourceKind::KandaoQoocam, Settings { lut_path: hlg_lut.into(), ..hdr(64.0) }) });
    assert_eq!((source(&hlg), hlg.log_display), (Some(Primaries::P3), Some(SceneCoding::HLG_BT2020.display(Primaries::P3))));
    assert!(hlg.lut.is_some());
    let hlg_off = plan(&BatchItem { hlg: true, ..item(SourceKind::KandaoQoocam, Settings { lut_path: hlg_lut.into(), ..Default::default() }) });
    assert!(hlg_off.log_display.is_none() && hlg_off.hdr.is_none() && hlg_off.lut.is_some());
    let sdr = plan(&item(SourceKind::KandaoQoocam, hdr(64.0)));
    assert_eq!((source(&sdr), sdr.log_display), (Some(Primaries::Rec709), None));

    // Other cameras: the picture their LUT or their file gives, Rec.709's. (A Blackmagic RAW
    // clip or a GoPro clip whose file is not there to say how it was recorded is one of them:
    // see the next two tests.)
    for kind in [SourceKind::DjiOsv, SourceKind::GoProEac, SourceKind::BlackmagicRaw] {
        let p = plan(&item(kind, hdr(64.0)));
        assert_eq!((source(&p), p.log_display), (Some(Primaries::Rec709), None), "{kind:?}");
    }

    // The proof is for the window it is drawn in: sRGB unless the worker is told the window is Display P3.
    let told = Settings { hdr_window_p3: true, ..item(SourceKind::X6Raw, hdr(64.0)).export_settings() }.build_color_stack();
    assert_eq!(told.hdr.map(|s| (s.target, s.window)), Some((HdrTarget::Proof, Primaries::P3)));
    assert_eq!(raw.hdr.map(|s| s.window), Some(Primaries::Rec709));

    // The HDR file: PQ from the P3 picture. A raw clip's DNG frames, which are no HDR file:
    // the Rec.709 development, nothing in a LUT's place.
    let file = export(&item(SourceKind::X6Raw, hdr(64.0)), &ExportOptions::default());
    assert_eq!(file.color_stack.hdr, Some(HdrOut { white_nits: 64.0, target: HdrTarget::Pq, source: Primaries::P3, window: Primaries::Rec709 }));
    assert_eq!(file.color_stack.raw_develop.map(|d| d.output), Some(Primaries::P3));
    let frames = export(&item(SourceKind::X6Raw, hdr(64.0)), &ExportOptions { raw_dng_sequence: true, ..Default::default() });
    assert_eq!((frames.color_stack.raw_develop.map(|d| d.output), frames.color_stack.hdr, frames.color_stack.log_display), (Some(Primaries::Rec709), None, None));
}

/// A Blackmagic RAW clip is decoded by the SDK as the Color panel's own
/// section says: its picture is made in P3 while that is a log gamma in a
/// gamut whose curve and primaries Blackmagic has published (the clip as it
/// was shot, in generation 5: Film in the camera's gamut), and not under a
/// gamma that is a rendering for a display, where the clip's own LUT is off
/// too.
#[test]
fn a_blackmagic_clip_is_in_p3_under_a_log_gamma() {
    use vr180_braw::{BrawColorInfo, BrawColorParams, CUSTOM_GAMMA};
    let offer = |gamma: &str, gamut: &str, gammas: &str, gamuts: &str| {
        format!(r#"{{"gamma": "{gamma}", "gamma_list": [{gammas}], "gamut": "{gamut}", "gamut_list": [{gamuts}], "tone_presets": {{}}}}"#)
    };
    let blackmagic = r#""Blackmagic Design Film", "Blackmagic Design Extended Video", "Blackmagic Design Custom", "Rec.709", "DaVinci Intermediate""#;
    let gamuts = r#""Blackmagic Design", "Rec.709", "Rec.2020", "DCI-P3 D65", "DaVinci Wide Gamut""#;
    let info: BrawColorInfo = serde_json::from_str(&format!(
        r#"{{"color_science_gen": 5, "color_science_gen_list": [4, 5, 6],
            "gamma": "Blackmagic Design Film", "gamma_list": [{blackmagic}], "gamut": "Blackmagic Design", "gamut_list": [{gamuts}],
            "contrast": [1, 0.002, 1.998], "saturation": [1, 0, 4], "midpoint": [0.5, 0, 1], "highlights": [1, 0, 1.998],
            "shadows": [1, 0.002, 2], "black_level": [0, -1, 1], "white_level": [1, 0, 2],
            "video_black_level": 0, "highlight_recovery": 0, "gamut_compression": 0,
            "wb_kelvin": [5600, 2000, 50000], "wb_tint": [10, -150, 150], "exposure": [0, -5, 5], "iso": 800,
            "gens": {{"4": {four}, "5": {five}, "6": {six}}}}}"#,
        four = offer("Blackmagic Design Film", "Blackmagic Design", blackmagic, gamuts),
        five = offer("Blackmagic Design Film", "Blackmagic Design", blackmagic, gamuts),
        six = offer("DaVinci Intermediate", "DaVinci Wide Gamut", r#""Rec.709", "DaVinci Intermediate""#, r#""Rec.709", "Rec.2020", "DCI-P3 D65", "DaVinci Wide Gamut""#),
    )).expect("the probe's colour block");
    let coding = |chosen: &BrawColorParams| super::scene_coding(SourceKind::BlackmagicRaw, None, false, Some((&info, chosen)), None);

    // As shot.
    assert_eq!(coding(&BrawColorParams::default()), Some(SceneCoding::BLACKMAGIC_FILM_GEN5));
    // Film decoded into a gamut of standard primaries: the same curve over those.
    let in_2020 = coding(&BrawColorParams { gamut: Some("Rec.2020".into()), ..Default::default() }).expect("Film in Rec.2020");
    assert_eq!((in_2020.curve, in_2020.primaries), (SceneCoding::BLACKMAGIC_FILM_GEN5.curve, SceneCoding::HLG_BT2020.primaries));
    // A gamma that is a rendering for a display (a tone control moved makes it the editable one).
    for gamma in ["Blackmagic Design Extended Video", CUSTOM_GAMMA, "Rec.709"] {
        assert_eq!(coding(&BrawColorParams { gamma: Some(gamma.into()), ..Default::default() }), None, "{gamma}");
    }
    // Generation 6 decodes the clip to DaVinci Intermediate in DaVinci Wide Gamut, whatever gamma was chosen before...
    assert_eq!(coding(&BrawColorParams { color_science_gen: Some(6), ..Default::default() }), Some(SceneCoding::DAVINCI_INTERMEDIATE));
    assert_eq!(coding(&BrawColorParams { color_science_gen: Some(6), gamma: Some("Blackmagic Design Film".into()), ..Default::default() }), Some(SceneCoding::DAVINCI_INTERMEDIATE));
    // ...and generation 4's Film and gamut are another curve and other primaries: not known here.
    assert_eq!(coding(&BrawColorParams { color_science_gen: Some(4), ..Default::default() }), None);
    // The SDK's word is needed: without the probe's colour block the clip is rendered as it comes.
    assert_eq!(super::scene_coding(SourceKind::BlackmagicRaw, None, false, None, None), None);

    // The plan of such a clip: the stage in the LUT's place, into P3.
    if cfg!(target_os = "macos") {
        let s = Settings { hdr_source: true, scene_coding: coding(&BrawColorParams::default()), ..hdr(64.0) };
        let plan = s.build_color_stack();
        assert_eq!(plan.log_display, Some(SceneCoding::BLACKMAGIC_FILM_GEN5.display(Primaries::P3)));
        assert_eq!(plan.hdr.map(|stage| stage.source), Some(Primaries::P3));
    }
}

/// A GoPro clip says in its settings block which camera recorded it and in
/// which colour profile: GP-Log of a MAX2 has its picture made in P3 by
/// GoPro's own rendering of it, and any other GoPro clip keeps its Rec.709
/// picture.
#[test]
fn a_gopro_clip_is_in_p3_when_it_is_gp_log_of_a_max2() {
    // A settings record of characters: the key, 'c', one byte each, the count, the text padded with zeros.
    fn record(key: &[u8; 4], text: &str, len: usize) -> Vec<u8> {
        let mut r = key.to_vec();
        r.extend_from_slice(&[b'c', 1, 0, len as u8]);
        r.extend_from_slice(text.as_bytes());
        r.resize(8 + len, 0);
        r
    }
    let dir = std::env::temp_dir().join(format!("vr180-gopro-coding-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let file = |name: &str, camera: &str, profile: &str| {
        let path = dir.join(name);
        let mut bytes = vec![0u8; 4096];
        bytes.extend(record(b"MINF", camera, 30));
        bytes.extend(record(b"PTCL", profile, 8));
        bytes.extend_from_slice(&[0u8; 512]);
        std::fs::write(&path, bytes).expect("a file");
        path
    };
    let coding = |path: &std::path::Path| super::scene_coding(SourceKind::GoProEac, None, false, None, Some(path));
    let log = file("log.360", "MAX2", "LOG");
    assert_eq!(coding(&log), Some(SceneCoding::GOPRO_MAX2_GP_LOG));
    assert_eq!(coding(&file("flat.360", "MAX2", "FLAT")), None);
    assert_eq!(coding(&file("other.360", "HERO13 Black", "LOG")), None);
    assert_eq!(coding(&dir.join("not there.360")), None);
    assert_eq!(super::scene_coding(SourceKind::GoProEac, None, false, None, None), None);
    // The file's word belongs to GoPro's files: another kind of clip is not asked.
    assert_eq!(super::scene_coding(SourceKind::DjiOsv, None, false, None, Some(&log)), None);
    std::fs::remove_dir_all(&dir).expect("the folder removed");

    // The plan of such a clip: the stage in the LUT's place, into P3, with GoPro's matrix.
    if cfg!(target_os = "macos") {
        let s = Settings { hdr_source: true, scene_coding: Some(SceneCoding::GOPRO_MAX2_GP_LOG), ..hdr(64.0) };
        let plan = s.build_color_stack();
        assert_eq!(plan.log_display, Some(SceneCoding::GOPRO_MAX2_GP_LOG.display(Primaries::P3)));
        assert_eq!(plan.log_display.and_then(|stage| stage.coded), Some(vr180_pipeline::log_display::GOPRO_MAX2_TECHNICAL));
        assert_eq!(plan.hdr.map(|stage| stage.source), Some(Primaries::P3));
    }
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
        super::HDR_COLOUR_WIDE, super::HDR_COLOUR_REC709,
        super::HDR_NEEDS_SYSTEM, super::HDR_FORMAT_NOTE, "White level (nits)", "Room above white:", "Reset white level",
    ] {
        assert_ne!(tr_zh(text), text, "{text}");
    }
}
