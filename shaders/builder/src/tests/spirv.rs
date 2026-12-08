use crate::spirv::short_names;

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
