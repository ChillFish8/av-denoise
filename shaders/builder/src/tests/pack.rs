use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::pack::{
    GroupDictionaries,
    GroupOutputs,
    MSL_DICTIONARY_FILE,
    MslUnpacker,
    Output,
    SPIRV_DICTIONARY_FILE,
    dictionary_bytes,
    dump_msl,
    write,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("avd-pack-test-{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Generates a varied, deterministic payload of at least `min_bytes` so zstd dictionary training
/// always has rich, non-uniform samples.
fn synthetic_msl(name: &str, seed: u32, min_bytes: usize, spec_suffix: &str) -> Vec<u8> {
    let mut source = format!(
        "#include <metal_stdlib>\nusing namespace metal;\n// kernel {name} seed={seed}\n{spec_suffix}\n\
         kernel void {name}(device float* dst [[buffer(0)]], uint gid [[thread_position_in_grid]]) {{\n"
    );
    let mut step = seed.wrapping_mul(2654435761).wrapping_add(17);
    let mut idx = 0_u32;
    while source.len() < min_bytes {
        step = step.wrapping_mul(1664525).wrapping_add(1013904223);
        let line = format!(
            "    dst[(gid + {idx}u) & 255u] += float({}u) * 0.0001f + float({seed}u);\n",
            step & 0xffff
        );
        source.push_str(&line);
        idx += 1;
    }
    source.push_str("}\n");
    source.into_bytes()
}

fn synthetic_spirv(seed: u32, min_bytes: usize) -> Vec<u8> {
    let words = min_bytes.div_ceil(4).max(8);
    let mut bytes = Vec::with_capacity(words * 4);
    let mut state = seed.wrapping_mul(0x9e37_79b9).wrapping_add(0x0723_0203);
    for idx in 0..words {
        let word = if idx == 0 {
            0x0723_0203_u32
        } else {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state & 0x00ff_ffff) ^ ((idx as u32 & 0x3f) << 16)
        };
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn make_group(prefix: &str, count: usize, min_bytes_per_sample: usize, seed_base: u32) -> GroupOutputs {
    let mut spirv = Vec::with_capacity(count);
    let mut msl = Vec::with_capacity(count);
    for i in 0..count {
        let name = format!("{prefix}_{i:02}");
        let seed = seed_base + i as u32;
        spirv.push(Output {
            file_name: format!("{name}.spv"),
            bytes: synthetic_spirv(seed, min_bytes_per_sample),
        });
        msl.push(Output {
            file_name: format!("{name}.msl"),
            bytes: synthetic_msl(&name, seed, min_bytes_per_sample, ""),
        });
    }
    GroupOutputs { spirv, msl }
}

fn snapshot_dir(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(dir).expect("read dir") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name().to_string_lossy().into_owned();
        let bytes = fs::read(entry.path()).expect("read file");
        files.insert(name, bytes);
    }
    files
}

#[test]
fn dictionary_bytes_tiers() {
    assert_eq!(dictionary_bytes(0, 0), None);
    assert_eq!(dictionary_bytes(6, 10 * 1024 * 1024), None);
    assert_eq!(dictionary_bytes(7, 256 * 1024 - 1), None);
    assert_eq!(dictionary_bytes(7, 256 * 1024), Some(4 * 1024));
    assert_eq!(dictionary_bytes(128, 1024 * 1024 - 1), Some(4 * 1024));
    assert_eq!(dictionary_bytes(127, 1024 * 1024), Some(8 * 1024));
    assert_eq!(dictionary_bytes(127, 4 * 1024 * 1024 - 1), Some(8 * 1024));
    assert_eq!(dictionary_bytes(127, 4 * 1024 * 1024), Some(64 * 1024));
    assert_eq!(dictionary_bytes(128, 1024 * 1024), Some(112 * 1024));
    assert_eq!(dictionary_bytes(237, 4 * 1024 * 1024), Some(112 * 1024));
}

#[test]
fn editing_one_group_does_not_change_other_groups() {
    let dir = TempDir::new("isolation");
    let mut groups = BTreeMap::new();
    groups.insert("alpha".to_string(), make_group("alpha", 8, 40 * 1024, 1));
    groups.insert(
        "beta_dict".to_string(),
        make_group("beta_dict", 8, 40 * 1024, 100),
    );
    groups.insert("beta_small".to_string(), make_group("beta_small", 2, 1024, 200));

    let first_dicts = write(dir.path(), &groups).expect("initial pack");
    assert_eq!(
        first_dicts["alpha"],
        GroupDictionaries {
            spirv: true,
            msl: true,
        }
    );
    assert_eq!(
        first_dicts["beta_dict"],
        GroupDictionaries {
            spirv: true,
            msl: true,
        }
    );
    assert_eq!(
        first_dicts["beta_small"],
        GroupDictionaries {
            spirv: false,
            msl: false,
        }
    );

    let alpha_before = snapshot_dir(&dir.path().join("alpha"));
    let beta_dict_before = snapshot_dir(&dir.path().join("beta_dict"));
    let beta_small_before = snapshot_dir(&dir.path().join("beta_small"));

    let alpha = groups.get_mut("alpha").expect("alpha group");
    alpha.spirv[0].bytes = synthetic_spirv(999, 40 * 1024);
    alpha.msl[0].bytes = synthetic_msl("alpha_00", 999, 40 * 1024, "// mutated");

    let second_dicts = write(dir.path(), &groups).expect("second pack");
    assert_eq!(second_dicts, first_dicts);

    let alpha_after = snapshot_dir(&dir.path().join("alpha"));
    let beta_dict_after = snapshot_dir(&dir.path().join("beta_dict"));
    let beta_small_after = snapshot_dir(&dir.path().join("beta_small"));

    assert_ne!(alpha_before, alpha_after, "mutated alpha group must change");
    assert_eq!(
        beta_dict_before, beta_dict_after,
        "dictionary-bearing sibling group must remain byte-for-byte identical"
    );
    assert_eq!(
        beta_small_before, beta_small_after,
        "dictionary-less sibling group must remain byte-for-byte identical"
    );
}

#[test]
fn packing_is_independent_of_input_order() {
    let dir_a = TempDir::new("order-a");
    let dir_b = TempDir::new("order-b");

    let mut groups_a = BTreeMap::new();
    groups_a.insert("motion".to_string(), make_group("motion", 8, 40 * 1024, 10));

    let mut reversed = make_group("motion", 8, 40 * 1024, 10);
    reversed.spirv.reverse();
    reversed.msl.reverse();
    let mut groups_b = BTreeMap::new();
    groups_b.insert("motion".to_string(), reversed);

    write(dir_a.path(), &groups_a).expect("pack ordered");
    write(dir_b.path(), &groups_b).expect("pack reversed");

    assert_eq!(
        snapshot_dir(&dir_a.path().join("motion")),
        snapshot_dir(&dir_b.path().join("motion")),
        "packed dictionaries and blobs must not depend on input slice order"
    );
}

#[test]
fn stale_files_dicts_groups_and_legacy_flat_files_are_removed() {
    let dir = TempDir::new("cleanup");
    for legacy in [
        SPIRV_DICTIONARY_FILE,
        MSL_DICTIONARY_FILE,
        "legacy.spv.zst",
        "legacy.msl.zst",
    ] {
        fs::write(dir.path().join(legacy), b"legacy").expect("seed legacy root file");
    }
    let obsolete = dir.path().join("obsolete_group");
    fs::create_dir_all(&obsolete).expect("create obsolete group");
    fs::write(obsolete.join("old.spv.zst"), b"old").expect("seed obsolete file");

    let mut groups = BTreeMap::new();
    groups.insert("alpha".to_string(), make_group("alpha", 8, 40 * 1024, 1));
    groups.insert("beta".to_string(), make_group("beta", 2, 1024, 50));

    write(dir.path(), &groups).expect("first pack");
    assert!(!dir.path().join(SPIRV_DICTIONARY_FILE).exists());
    assert!(!dir.path().join(MSL_DICTIONARY_FILE).exists());
    assert!(!dir.path().join("legacy.spv.zst").exists());
    assert!(!dir.path().join("legacy.msl.zst").exists());
    assert!(!obsolete.exists());
    assert!(dir.path().join("alpha").join(SPIRV_DICTIONARY_FILE).is_file());
    assert!(dir.path().join("alpha").join(MSL_DICTIONARY_FILE).is_file());

    let mut shrunk = BTreeMap::new();
    shrunk.insert("alpha".to_string(), make_group("alpha", 2, 1024, 1));
    let dicts = write(dir.path(), &shrunk).expect("second pack after shrink");
    assert_eq!(
        dicts["alpha"],
        GroupDictionaries {
            spirv: false,
            msl: false,
        }
    );

    assert!(
        !dir.path().join("beta").exists(),
        "removed group dir must be deleted"
    );
    assert!(
        !dir.path().join("alpha").join(SPIRV_DICTIONARY_FILE).exists(),
        "demoted spirv.dict must be deleted"
    );
    assert!(
        !dir.path().join("alpha").join(MSL_DICTIONARY_FILE).exists(),
        "demoted msl.dict must be deleted"
    );
    assert!(
        !dir.path().join("alpha").join("alpha_07.spv.zst").exists(),
        "deleted entry blob must be removed"
    );
    assert!(dir.path().join("alpha").join("alpha_00.spv.zst").is_file());
}

#[cfg(unix)]
#[test]
fn cleanup_unlinks_directory_symlinks_without_deleting_target() {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new("symlinks");
    let packed = dir.path().join("packed");
    let outside = dir.path().join("outside");
    fs::create_dir_all(packed.join("alpha")).expect("create packed/alpha");
    fs::create_dir_all(&outside).expect("create outside");
    let sentinel = outside.join("keep.txt");
    fs::write(&sentinel, b"do not delete").expect("write sentinel");

    let root_link = packed.join("stray_link");
    let inner_link = packed.join("alpha").join("inner_link");
    symlink(&outside, &root_link).expect("create root symlink");
    symlink(&outside, &inner_link).expect("create inner symlink");

    let mut groups = BTreeMap::new();
    groups.insert("alpha".to_string(), make_group("alpha", 2, 1024, 1));
    write(&packed, &groups).expect("pack with stray symlinks");

    assert!(
        fs::symlink_metadata(&root_link).is_err(),
        "root symlink must be unlinked"
    );
    assert!(
        fs::symlink_metadata(&inner_link).is_err(),
        "inner symlink must be unlinked"
    );
    assert!(sentinel.is_file(), "external symlink target must remain intact");
}

#[test]
fn write_rejects_invalid_groups_without_mutating_directory() {
    let dir = TempDir::new("invalid-groups");
    let sentinel = dir.path().join("sentinel.txt");
    fs::write(&sentinel, b"untouched").expect("seed sentinel");

    let empty_error = write(dir.path(), &BTreeMap::new())
        .expect_err("empty group map must be rejected")
        .to_string();
    assert!(empty_error.contains("no shader groups"), "{empty_error}");

    for invalid_name in ["../escape", "Motion"] {
        let mut groups = BTreeMap::new();
        groups.insert(invalid_name.to_string(), make_group("ok", 1, 512, 1));
        write(dir.path(), &groups).expect_err(&format!("must reject group `{invalid_name}`"));
    }

    let mut empty_spirv = BTreeMap::new();
    empty_spirv.insert(
        "engine".to_string(),
        GroupOutputs {
            spirv: vec![],
            msl: vec![Output {
                file_name: "a.msl".to_string(),
                bytes: b"msl".to_vec(),
            }],
        },
    );
    write(dir.path(), &empty_spirv).expect_err("must reject group with empty spirv");

    let mut empty_msl = BTreeMap::new();
    empty_msl.insert(
        "engine".to_string(),
        GroupOutputs {
            spirv: vec![Output {
                file_name: "a.spv".to_string(),
                bytes: synthetic_spirv(1, 32),
            }],
            msl: vec![],
        },
    );
    write(dir.path(), &empty_msl).expect_err("must reject group with empty msl");

    assert_eq!(
        fs::read(&sentinel).expect("sentinel must still exist"),
        b"untouched",
        "failed write calls must not mutate directory"
    );
}

#[test]
fn msl_unpacker_and_dump_msl_handle_dict_and_dictless_groups() {
    let dir = TempDir::new("unpack-dump");
    let packed = dir.path().join("packed");
    let dump_dir = dir.path().join("dump");

    let mut expected_sources: BTreeMap<String, String> = BTreeMap::new();
    let mut alpha_spirv = Vec::new();
    let mut alpha_msl = Vec::new();
    for i in 0..8 {
        let name = format!("alpha_{i:02}");
        let msl_bytes = synthetic_msl(
            &name,
            i as u32 + 1,
            40 * 1024,
            "constant uint A = AVD_SPEC_2 + AVD_SPEC_0;",
        );
        expected_sources.insert(name.clone(), String::from_utf8(msl_bytes.clone()).unwrap());
        alpha_spirv.push(Output {
            file_name: format!("{name}.spv"),
            bytes: synthetic_spirv(i as u32 + 1, 40 * 1024),
        });
        alpha_msl.push(Output {
            file_name: format!("{name}.msl"),
            bytes: msl_bytes,
        });
    }

    let mut small_spirv = Vec::new();
    let mut small_msl = Vec::new();
    for i in 0..2 {
        let name = format!("small_{i:02}");
        let msl_bytes = synthetic_msl(&name, i as u32 + 50, 1024, "constant uint B = AVD_SPEC_3;");
        expected_sources.insert(name.clone(), String::from_utf8(msl_bytes.clone()).unwrap());
        small_spirv.push(Output {
            file_name: format!("{name}.spv"),
            bytes: synthetic_spirv(i as u32 + 50, 1024),
        });
        small_msl.push(Output {
            file_name: format!("{name}.msl"),
            bytes: msl_bytes,
        });
    }

    let mut groups = BTreeMap::new();
    groups.insert(
        "alpha".to_string(),
        GroupOutputs {
            spirv: alpha_spirv,
            msl: alpha_msl,
        },
    );
    groups.insert(
        "small".to_string(),
        GroupOutputs {
            spirv: small_spirv,
            msl: small_msl,
        },
    );
    write(&packed, &groups).expect("pack groups");

    let mut unpacker = MslUnpacker::open(&packed).expect("open unpacker");
    let names: Vec<String> = unpacker.names().map(str::to_owned).collect();
    let expected_names: Vec<String> = expected_sources.keys().cloned().collect();
    assert_eq!(names, expected_names);

    for (name, expected) in &expected_sources {
        let unpacked = unpacker.source(name).expect("unpack source");
        assert_eq!(&unpacked, expected, "mismatch for {name}");
    }

    dump_msl(&packed, &dump_dir).expect("dump msl");
    let mut dumped_files = Vec::new();
    for entry in fs::read_dir(&dump_dir).expect("read dump dir") {
        let entry = entry.expect("dump entry");
        assert!(
            entry.file_type().expect("file type").is_file(),
            "dump_msl must write flat files"
        );
        dumped_files.push(entry.file_name().to_string_lossy().into_owned());
    }
    dumped_files.sort();
    assert_eq!(dumped_files.len(), 10);

    for (name, expected_body) in &expected_sources {
        let dumped = fs::read_to_string(dump_dir.join(format!("{name}.metal"))).expect("read dumped metal");
        let expected_prefix = if name.starts_with("alpha_") {
            "#define AVD_SPEC_0 1\n#define AVD_SPEC_2 1\n"
        } else {
            "#define AVD_SPEC_3 1\n"
        };
        assert_eq!(dumped, format!("{expected_prefix}{expected_body}"));
    }

    fs::copy(
        packed.join("small").join("small_00.msl.zst"),
        packed.join("alpha").join("small_00.msl.zst"),
    )
    .expect("create duplicate entry");
    let dup_error = MslUnpacker::open(&packed)
        .err()
        .expect("duplicate packed MSL entry must fail")
        .to_string();
    assert!(dup_error.contains("duplicate packed MSL entry"), "{dup_error}");
}

#[test]
fn dump_msl_rejects_empty_or_legacy_flat_directory() {
    let dir = TempDir::new("legacy-flat");
    let packed = dir.path().join("packed");
    let dump_dir = dir.path().join("dump");
    fs::create_dir_all(&packed).expect("create packed");
    fs::write(packed.join("legacy.msl.zst"), b"not unpacked").expect("seed flat msl");

    let error = dump_msl(&packed, &dump_dir)
        .expect_err("legacy flat directory must be rejected")
        .to_string();
    assert!(error.contains("no packed MSL files found"), "{error}");
}

#[test]
fn msl_unpacker_rejects_unknown_entry() {
    let dir = TempDir::new("unknown-entry");
    let mut groups = BTreeMap::new();
    groups.insert("small".to_string(), make_group("small", 1, 512, 1));
    write(dir.path(), &groups).expect("pack small");

    let mut unpacker = MslUnpacker::open(dir.path()).expect("open unpacker");
    let error = unpacker
        .source("does_not_exist")
        .expect_err("unknown entry must fail")
        .to_string();
    assert!(error.contains("unknown packed MSL entry"), "{error}");
}
