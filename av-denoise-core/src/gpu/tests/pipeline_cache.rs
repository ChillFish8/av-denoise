use std::fs;
use std::path::{Path, PathBuf};

use crate::gpu::launch::check_push_size;
use crate::gpu::shader_index::COPY_WORDS;
use crate::gpu::vulkan::{CacheIdentity, ENVELOPE_BYTES, cache_file, is_stale_sibling, seal, unseal};
use crate::gpu::{GpuClient, GpuError, Launch, OpenOptions};
use crate::testing::test_gpu_client_with;

const IDENTITY: CacheIdentity = CacheIdentity {
    vendor_id: 0x1002,
    device_id: 0x7551,
    uuid: [7; 16],
};

fn client_caching_in(dir: &Path) -> GpuClient {
    let options = OpenOptions {
        pipeline_cache_dir: Some(dir.to_path_buf()),
        ..OpenOptions::default()
    };
    test_gpu_client_with(options)
}

/// Copies 1000 words through `copy_words` and checks the copy.
fn assert_copy_words_runs(client: &GpuClient) {
    let words: Vec<u32> = (0..1000).collect();
    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    let push = [1000_u32, 256];
    let launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[source.whole(), target.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();
    let copied = client.read::<u32>(&target).unwrap();

    assert_eq!(copied, words);
}

/// Builds `copy_words` in a client caching in `dir`, drops it, and returns the saved file and its bytes.
fn saved_cache(dir: &Path) -> (PathBuf, Vec<u8>) {
    let path = {
        let client = client_caching_in(dir);
        assert_copy_words_runs(&client);
        cache_file(dir, client.properties())
    };

    let saved = fs::read(&path).unwrap();
    assert!(unseal(&saved).is_some());

    (path, saved)
}

/// A version one pipeline cache header for `identity`, followed by `body_bytes` zero bytes.
fn header_for(identity: &CacheIdentity, body_bytes: usize) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(&32_u32.to_ne_bytes());
    data.extend_from_slice(&1_u32.to_ne_bytes());
    data.extend_from_slice(&identity.vendor_id.to_ne_bytes());
    data.extend_from_slice(&identity.device_id.to_ne_bytes());
    data.extend_from_slice(&identity.uuid);
    data.resize(data.len() + body_bytes, 0);
    data
}

fn read_u32(data: &[u8], offset: usize) -> u32 {
    let mut bytes = [0; 4];
    bytes.copy_from_slice(&data[offset..offset + 4]);
    u32::from_ne_bytes(bytes)
}

#[test]
fn corrupt_cache_file_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let path = {
        let client = client_caching_in(dir.path());
        cache_file(dir.path(), client.properties())
    };

    let corrupt: Vec<u8> = (0..64_u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    fs::write(&path, &corrupt).unwrap();

    {
        let client = client_caching_in(dir.path());
        assert_copy_words_runs(&client);
    }

    let rewritten = fs::read(&path).unwrap();
    assert_ne!(rewritten, corrupt);
}

#[test]
fn cache_file_is_written_after_drop() {
    let dir = tempfile::tempdir().unwrap();
    let client = client_caching_in(dir.path());
    let properties = client.properties().clone();
    let path = cache_file(dir.path(), &properties);

    assert_copy_words_runs(&client);
    drop(client);

    let file = fs::read(&path).unwrap();
    let data = unseal(&file).unwrap();
    assert!(data.len() >= 32, "{} bytes", data.len());
    assert_eq!(read_u32(data, 8), properties.vendor_id);
    assert_eq!(read_u32(data, 12), properties.device_id);
}

#[test]
fn truncated_cache_file_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let (path, saved) = saved_cache(dir.path());

    let cuts = [saved.len() / 2, ENVELOPE_BYTES + 33];
    for cut in cuts {
        fs::write(&path, &saved[..cut]).unwrap();

        let client = client_caching_in(dir.path());
        assert_copy_words_runs(&client);
    }
}

#[test]
fn cache_file_with_a_flipped_body_byte_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let (path, mut saved) = saved_cache(dir.path());

    let last = saved.len() - 1;
    saved[last] ^= 0xff;
    fs::write(&path, &saved).unwrap();

    let client = client_caching_in(dir.path());
    assert_copy_words_runs(&client);
}

#[test]
fn saving_removes_other_driver_files_for_the_device() {
    let dir = tempfile::tempdir().unwrap();
    let client = client_caching_in(dir.path());
    let properties = client.properties().clone();
    let current = cache_file(dir.path(), &properties);

    let device_prefix = format!("{:04x}-{:04x}-", properties.vendor_id, properties.device_id);
    let other_driver = if properties.driver_version == 0 {
        "ffffffff"
    } else {
        "00000000"
    };
    let stale = dir.path().join(format!("{device_prefix}{other_driver}.bin"));
    let kept_names = [
        "ffff-ffff-00000000.bin".to_string(),
        "notes.bin".to_string(),
        format!("{device_prefix}{other_driver}.bin.1-0.tmp"),
        format!("{device_prefix}0000.bin"),
    ];
    fs::write(&stale, b"stale").unwrap();
    for name in &kept_names {
        fs::write(dir.path().join(name), b"keep").unwrap();
    }

    assert_copy_words_runs(&client);
    drop(client);

    assert!(current.exists());
    assert!(!stale.exists());
    for name in &kept_names {
        assert!(dir.path().join(name).exists(), "{name}");
    }
}

#[test]
fn stale_sibling_matches_only_other_drivers_of_the_device() {
    let current = "1002-7551-06803001.bin";

    assert!(is_stale_sibling("1002-7551-06802000.bin", current));
    assert!(!is_stale_sibling(current, current));
    assert!(!is_stale_sibling("1002-7552-06802000.bin", current));
    assert!(!is_stale_sibling("1002-7551-0680200.bin", current));
    assert!(!is_stale_sibling("1002-7551-0680200g.bin", current));
    assert!(!is_stale_sibling("1002-7551-06802000.bin.tmp", current));
}

#[test]
fn unseal_returns_the_sealed_data() {
    let data = header_for(&IDENTITY, 64);
    let sealed = seal(&data);

    assert_eq!(unseal(&sealed), Some(&data[..]));
}

#[test]
fn unseal_rejects_damaged_files() {
    let data = header_for(&IDENTITY, 64);
    let sealed = seal(&data);

    let mut flipped = sealed.clone();
    flipped[ENVELOPE_BYTES + 40] ^= 1;
    let mut wrong_magic = sealed.clone();
    wrong_magic[0] ^= 1;

    assert_eq!(unseal(&sealed[..sealed.len() - 1]), None);
    assert_eq!(unseal(&sealed[..ENVELOPE_BYTES - 1]), None);
    assert_eq!(unseal(&flipped), None);
    assert_eq!(unseal(&wrong_magic), None);
    assert_eq!(unseal(&data), None);
}

#[test]
fn push_constants_past_the_device_limit_are_rejected() {
    let error = check_push_size("copy_words", 256, 128).unwrap_err();

    assert!(matches!(
        error,
        GpuError::PushTooLarge {
            bytes: 256,
            limit: 128,
            ..
        }
    ));
    assert!(check_push_size("copy_words", 128, 128).is_ok());
}

#[test]
fn cache_written_by_one_client_loads_in_the_next() {
    let dir = tempfile::tempdir().unwrap();

    {
        let client = client_caching_in(dir.path());
        assert_copy_words_runs(&client);
    }

    let client = client_caching_in(dir.path());
    assert_copy_words_runs(&client);
    assert_eq!(client.pipeline_builds(), 1);
}

#[test]
fn cache_identity_matches_its_own_header() {
    let data = header_for(&IDENTITY, 64);

    assert!(IDENTITY.matches(&data));
}

#[test]
fn cache_identity_rejects_another_device() {
    let other = CacheIdentity {
        device_id: 0x744c,
        ..IDENTITY
    };
    let data = header_for(&other, 64);

    assert!(!IDENTITY.matches(&data));
}

#[test]
fn cache_identity_rejects_another_uuid() {
    let other = CacheIdentity {
        uuid: [8; 16],
        ..IDENTITY
    };
    let data = header_for(&other, 64);

    assert!(!IDENTITY.matches(&data));
}

#[test]
fn cache_identity_rejects_a_short_header() {
    let data = header_for(&IDENTITY, 0);
    let short = &data[..31];

    assert!(!IDENTITY.matches(short));
}

#[test]
fn cache_identity_rejects_a_header_size_past_the_data() {
    let mut data = header_for(&IDENTITY, 0);
    data[0..4].copy_from_slice(&64_u32.to_ne_bytes());

    assert!(!IDENTITY.matches(&data));
}
