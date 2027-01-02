use std::path::{Path, PathBuf};
use std::time::Duration;
use std::{fs, thread};

use super::kernels::{dispatch_copy_words, hashed_words};
use crate::gpu::metal::{cache_file, is_stale_sibling};
use crate::gpu::{GpuApi, GpuClient, OpenOptions};
use crate::testing::test_gpu_client_with;

fn metal_client_caching_in(dir: &Path) -> GpuClient {
    let options = OpenOptions {
        api: Some(GpuApi::Metal),
        pipeline_cache_dir: Some(dir.to_path_buf()),
        ..OpenOptions::default()
    };
    test_gpu_client_with(options)
}

fn assert_copy_words_runs(client: &GpuClient) {
    let words = hashed_words(1024);
    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    dispatch_copy_words(client, &source, &target, 4).unwrap();
    let copied = client.read::<u32>(&target).unwrap();

    assert_eq!(copied, words);
}

fn active_cache_path(client: &GpuClient) -> PathBuf {
    client
        .metal_backend()
        .expect("metal backend")
        .pipeline_cache_path()
        .expect("pipeline cache path enabled")
}

#[test]
fn metal_cache_file_is_written_on_miss_and_not_rewritten_on_warm_hit() {
    let dir = tempfile::tempdir().unwrap();
    let path = {
        let client = metal_client_caching_in(dir.path());
        assert_copy_words_runs(&client);
        active_cache_path(&client)
    };

    let initial_meta = fs::metadata(&path).expect("binary archive written on first miss");
    let initial_mtime = initial_meta.modified().expect("initial mtime");
    let initial_bytes = fs::read(&path).expect("read saved archive");
    assert!(!initial_bytes.is_empty(), "binary archive must be non-empty");

    // Sleep briefly so any accidental rewrite would advance the filesystem timestamp.
    thread::sleep(Duration::from_millis(20));

    {
        let client = metal_client_caching_in(dir.path());
        assert_copy_words_runs(&client);
    }

    let warm_mtime = fs::metadata(&path)
        .expect("archive still exists")
        .modified()
        .expect("warm mtime");
    assert_eq!(
        warm_mtime, initial_mtime,
        "warm binary archive hit must not rewrite the archive file on drop"
    );
}

#[test]
fn metal_corrupt_and_truncated_cache_file_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let path = {
        let client = metal_client_caching_in(dir.path());
        assert_copy_words_runs(&client);
        active_cache_path(&client)
    };
    let saved = fs::read(&path).expect("saved valid archive");

    // Corrupt garbage bytes.
    let corrupt: Vec<u8> = (0..64_u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    fs::write(&path, &corrupt).unwrap();
    {
        let client = metal_client_caching_in(dir.path());
        assert_copy_words_runs(&client);
    }
    let after_corrupt = fs::read(&path).expect("rewritten after corrupt");
    assert_ne!(after_corrupt, corrupt);

    // Half-truncated valid archive.
    let truncated = &saved[..saved.len() / 2];
    fs::write(&path, truncated).unwrap();
    {
        let client = metal_client_caching_in(dir.path());
        assert_copy_words_runs(&client);
    }
    let after_truncated = fs::read(&path).expect("rewritten after truncation");
    assert_ne!(after_truncated.as_slice(), truncated);
}

#[test]
fn metal_saving_removes_stale_siblings_only() {
    let dir = tempfile::tempdir().unwrap();
    let path = {
        let client = metal_client_caching_in(dir.path());
        active_cache_path(&client)
    };
    let current_name = path.file_name().unwrap().to_str().unwrap();
    let env_dash = current_name.rfind('-').unwrap();
    let device_prefix = &current_name[..=env_dash];

    let stale = dir.path().join(format!("{device_prefix}00000000.bin"));
    let other_device = dir.path().join("metal-0000000000000000-11111111.bin");
    let notes = dir.path().join("notes.bin");
    let temp_file = dir.path().join(format!("{current_name}.123-0.tmp"));

    for file in [&stale, &other_device, &notes, &temp_file] {
        fs::write(file, b"placeholder").unwrap();
    }

    {
        let client = metal_client_caching_in(dir.path());
        assert_copy_words_runs(&client);
    }

    assert!(path.exists(), "active cache file must exist");
    assert!(!stale.exists(), "stale sibling must be removed");
    assert!(other_device.exists(), "other device cache must be kept");
    assert!(notes.exists(), "unrelated .bin file must be kept");
    assert!(temp_file.exists(), "temporary file must be kept");
}

#[test]
fn metal_is_stale_sibling_matches_only_same_device_other_env() {
    let current = cache_file(Path::new("/tmp"), "Apple M6", 0x1234_5678, 32, "fast");
    let current_name = current.file_name().unwrap().to_str().unwrap();
    let env_dash = current_name.rfind('-').unwrap();
    let prefix = &current_name[..=env_dash];

    assert!(!is_stale_sibling(current_name, current_name));
    assert!(is_stale_sibling(&format!("{prefix}deadbeef.bin"), current_name));
    assert!(!is_stale_sibling(&format!("{prefix}DEADBEEF.bin"), current_name));
    assert!(!is_stale_sibling(&format!("{prefix}deadbee.bin"), current_name));
    assert!(!is_stale_sibling(
        "metal-0000000000000000-deadbeef.bin",
        current_name
    ));
    assert!(!is_stale_sibling("notes.bin", current_name));
    assert!(!is_stale_sibling(
        &format!("{current_name}.1-0.tmp"),
        current_name
    ));
}
