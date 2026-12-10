use super::msl::{GAP_PROBE, assemble};
use crate::spirv::{reflect, short_names};

#[test]
fn short_name_is_the_last_path_segment() {
    let entries = ["engine::io::copy_words", "blend"];

    let names = short_names(&entries).unwrap();

    assert_eq!(names, vec!["copy_words", "blend"]);
}

#[test]
fn duplicate_short_names_are_rejected() {
    let entries = ["engine::io::copy_words", "denoise::copy_words"];

    let result = short_names(&entries);

    let error = result.unwrap_err().to_string();
    assert!(error.contains("copy_words"), "{error}");
}

#[test]
fn reflect_keeps_binding_gaps() {
    let words = assemble(GAP_PROBE);

    let layout = reflect(&words).unwrap();

    assert_eq!(layout.bindings, vec![0, 2]);
}

#[test]
fn reflect_rejects_shared_binding_numbers() {
    let shared = GAP_PROBE.replace("Binding 2", "Binding 0");
    let words = assemble(&shared);

    let result = reflect(&words);

    let error = result.unwrap_err().to_string();
    assert!(error.contains("share a binding number"), "{error}");
}
