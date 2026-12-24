use super::msl::{GAP_PROBE, assemble};
use crate::spirv::{group_of, merge_batches, reflect, short_names, strip_unused_f16};

/// The capability and extension lines a module built with f16 support starts with.
const F16_DECLARATIONS: &str = "OpCapability Shader
OpCapability Float16
OpCapability StorageBuffer16BitAccess
OpExtension \"SPV_KHR_16bit_storage\"";

/// [GAP_PROBE] declaring the f16 capabilities it never uses.
fn unused_f16_probe() -> String {
    GAP_PROBE.replacen("OpCapability Shader", F16_DECLARATIONS, 1)
}

/// [GAP_PROBE] declaring the f16 capabilities and an f16 type.
fn f16_probe() -> String {
    let declared = unused_f16_probe();
    declared.replacen(
        "%void = OpTypeVoid",
        "%void = OpTypeVoid\n%half = OpTypeFloat 16",
        1,
    )
}

#[test]
fn strip_removes_f16_capabilities_a_module_never_uses() {
    let words = assemble(&unused_f16_probe());

    let stripped = strip_unused_f16(&words).unwrap();

    let expected = assemble(GAP_PROBE);
    assert!(!stripped.needs_f16);
    assert_eq!(stripped.words, expected);
}

#[test]
fn strip_keeps_f16_capabilities_of_an_f16_module() {
    let words = assemble(&f16_probe());

    let stripped = strip_unused_f16(&words).unwrap();

    assert!(stripped.needs_f16);
    assert_eq!(stripped.words, words);
}

#[test]
fn strip_rejects_a_truncated_module() {
    let words = assemble(GAP_PROBE);
    let first_capability_word = &words[..6];

    let result = strip_unused_f16(first_capability_word);

    let error = result.unwrap_err().to_string();
    assert!(error.contains("runs past the end"), "{error}");
}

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

#[test]
fn reflect_marks_undecorated_storage_buffers_writable() {
    let words = assemble(GAP_PROBE);

    let layout = reflect(&words).unwrap();

    assert_eq!(layout.writable_bindings, (1 << 0) | (1 << 2));
}

#[test]
fn reflect_clears_writable_bit_for_non_writable_storage_buffer() {
    let readonly_input = GAP_PROBE.replacen(
        "OpDecorate %inputs Binding 0",
        "OpDecorate %inputs Binding 0\nOpDecorate %inputs NonWritable",
        1,
    );
    let words = assemble(&readonly_input);

    let layout = reflect(&words).unwrap();

    assert_eq!(layout.writable_bindings, 1 << 2);
}

#[test]
fn reflect_clears_writable_bit_for_non_writable_block_member() {
    let readonly_member = GAP_PROBE.replacen(
        "OpMemberDecorate %block 0 Offset 0",
        "OpMemberDecorate %block 0 Offset 0\nOpMemberDecorate %block 0 NonWritable",
        1,
    );
    let words = assemble(&readonly_member);

    let layout = reflect(&words).unwrap();

    assert_eq!(layout.writable_bindings, 0);
}

#[test]
fn reflect_rejects_binding_number_above_31() {
    let high_binding = GAP_PROBE.replace("Binding 2", "Binding 32");
    let words = assemble(&high_binding);

    let result = reflect(&words);

    let error = result.unwrap_err().to_string();
    assert!(error.contains("exceeds 31"), "{error}");
}

#[test]
fn merge_batches_sorts_entries_deterministically() {
    let merged = merge_batches([
        (
            "nlmeans-window-pair",
            vec![("nlmeans::window::pair::b".to_string(), 2u32)],
        ),
        (
            "core-noise",
            vec![
                ("noise::stats::z".to_string(), 3u32),
                ("collab::aggregate::a".to_string(), 1u32),
            ],
        ),
    ])
    .unwrap();

    let keys: Vec<&str> = merged.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        vec![
            "collab::aggregate::a",
            "nlmeans::window::pair::b",
            "noise::stats::z",
        ]
    );
}

#[test]
fn merge_batches_rejects_duplicate_entry_across_slices() {
    let result = merge_batches([
        ("core-misc", vec![("engine::io::copy_words".to_string(), 1u32)]),
        (
            "nlmeans-window-single",
            vec![("engine::io::copy_words".to_string(), 2u32)],
        ),
    ]);

    let error = result.unwrap_err().to_string();
    assert!(error.contains("engine::io::copy_words"), "{error}");
    assert!(error.contains("core-misc"), "{error}");
    assert!(error.contains("nlmeans-window-single"), "{error}");
}

#[test]
fn merge_batches_rejects_empty_slice() {
    let result = merge_batches::<u32>([("empty-slice", vec![])]);

    let error = result.unwrap_err().to_string();
    assert!(error.contains("empty-slice"), "{error}");
}

#[test]
fn group_of_returns_top_level_module_for_nested_and_two_segment_paths() {
    assert_eq!(
        group_of("motion::pass::search::pass_quick_search_w32").expect("nested path"),
        "motion"
    );
    assert_eq!(
        group_of("engine::copy_words").expect("two-segment path"),
        "engine"
    );
    assert_eq!(group_of("nl4d::filter").expect("alphanumeric group"), "nl4d");
    assert_eq!(
        group_of("my_group_2::kernel").expect("underscore group"),
        "my_group_2"
    );
}

#[test]
fn group_of_rejects_root_level_entry_without_module_prefix() {
    let error = group_of("copy_words")
        .expect_err("root-level entry must be rejected")
        .to_string();
    assert!(error.contains("copy_words"), "{error}");
    assert!(error.contains("no top-level module prefix"), "{error}");
}

#[test]
fn group_of_rejects_invalid_group_identifiers_and_path_segments() {
    for invalid in [
        "::copy_words",
        "Motion::pyramid",
        "1motion::pyramid",
        "_hidden::kernel",
        "../escape::kernel",
        "a/b::kernel",
        "my-group::kernel",
    ] {
        group_of(invalid).expect_err(&format!("must reject `{invalid}`"));
    }
}
