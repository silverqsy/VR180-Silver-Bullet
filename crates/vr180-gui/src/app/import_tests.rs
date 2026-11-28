use super::*;

/// What is opened is read without the app: a folder with no take in it is
/// named in the note, a file that is no source comes to no clip, and every
/// file that may join the list has its answer.
#[test]
fn what_is_opened_is_read_into_clips_and_a_note() {
    let dir = std::env::temp_dir().join(format!("vr180-import-read-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (folder, file) = (dir.join("empty"), dir.join("notes.txt"));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(&file, b"not a clip").unwrap();
    let read = App::read_import(vec![folder.clone(), file.clone()]);
    assert!(read.notice.as_deref().is_some_and(|note| note.starts_with("empty: ")), "{:?}", read.notice);
    assert_eq!(read.first, Some(file.clone()));
    assert!(read.groups.is_empty() && read.facts.is_empty());
    // Nothing opened: nothing to take in.
    let none = App::read_import(Vec::new());
    assert!(none.first.is_none() && none.notice.is_none() && none.groups.is_empty());
    // Every path asked for is answered, a folder and a file alike.
    let facts = ClipFacts::read_all(&[folder.clone(), file.clone()]);
    assert_eq!(facts.len(), 2);
    assert!(facts[&folder].is_none() && facts[&file].is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A raw take's row says how far its frame index has come, or that it
/// waits for one, and nothing once the index is there.
#[test]
fn a_takes_row_says_where_its_frame_index_is() {
    let (being_made, waits, there) = (PathBuf::from("/takes/a"), PathBuf::from("/takes/b"), PathBuf::from("/takes/c"));
    let waiting = vec![waits.clone()];
    let listing = vec![(being_made.clone(), 0.416f32), (PathBuf::from("/takes/other"), 0.9)];
    let made = listing_label(&being_made, &waiting, &listing).unwrap();
    assert!(made.ends_with(" 42%"), "{made}");
    let waits = listing_label(&waits, &waiting, &listing).unwrap();
    assert!(!waits.contains('%') && waits != made, "{waits}");
    assert_eq!(listing_label(&there, &waiting, &listing), None);
    // A listing that has just begun, and one that is all but done.
    assert!(listing_label(&being_made, &[], &[(being_made.clone(), 0.0)]).unwrap().ends_with(" 0%"));
    assert!(listing_label(&being_made, &[], &[(being_made.clone(), 1.7)]).unwrap().ends_with(" 100%"));
    for text in ["indexing", "to be indexed", "Reading what was opened…", TAKE_INDEX_HOVER, TAKE_INDEX_NOTE] {
        assert_ne!(tr_zh(text), text, "no Chinese text for: {text}");
    }
}

/// Takes handed over to be listed ahead are all gone through, also ones
/// that do not open, and the threads that did it are gone afterwards: the
/// next that are handed over start their own.
#[test]
fn takes_are_listed_ahead_until_none_waits() {
    let ctx = egui::Context::default();
    let settled = || {
        for _ in 0..400 {
            let queue = takes_to_list();
            if queue.waiting.is_empty() && queue.workers == 0 {
                return true;
            }
            drop(queue);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        false
    };
    let no_takes = |tag: &str| -> Vec<PathBuf> { (0..5).map(|i| PathBuf::from(format!("/no-such-folder/{tag}-{i}"))).collect() };
    list_takes_ahead(no_takes("first"), &ctx);
    assert!(takes_to_list().workers <= TAKES_LISTED_AT_ONCE);
    assert!(settled());
    list_takes_ahead(no_takes("second"), &ctx);
    assert!(settled());
    assert!(takes_being_listed().0.is_empty());
}
