use crate::gpu::shader_index::{COPY_WORDS, INGEST_F32};
use crate::gpu::{GpuClient, GpuError, Launch};
use crate::testing::test_gpu_client;

/// Threads in one workgroup of every 1D kernel.
const BLOCK_1D: u32 = 256;

const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

fn hashed_words(count: usize) -> Vec<u32> {
    (0..count as u32)
        .map(|i| i.wrapping_mul(GOLDEN_RATIO_HASH))
        .collect()
}

/// Copies `words` hashed words with `copy_words` on `groups` workgroups and returns the copy.
fn run_copy_words(client: &GpuClient, words: u32, groups: u32) -> Vec<u32> {
    let source_words = hashed_words(words as usize);
    let source = client.upload(&source_words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    let push = [words, groups * BLOCK_1D];
    let launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[&source, &target],
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<u32>(&target).unwrap()
}

/// Runs `ingest_f32` on `channels` planes of `pixels` samples and returns the ring and the
/// expected ring.
///
/// Two planes are always bound, and the ring holds exactly `channels` samples per pixel.
fn run_ingest_f32(client: &GpuClient, pixels: u32, channels: u32) -> (Vec<f32>, Vec<f32>) {
    let offset = 3;
    let bias = 0.5_f32;

    let plane_0: Vec<f32> = (0..pixels).map(|pixel| pixel as f32 * 0.25).collect();
    let plane_1: Vec<f32> = (0..pixels).map(|pixel| -1.0 - pixel as f32).collect();
    let ring_len = (offset + pixels * channels) as usize;

    let mut expected = vec![0.0_f32; ring_len];
    for pixel in 0..pixels as usize {
        let base = offset as usize + pixel * channels as usize;
        expected[base] = plane_0[pixel] + bias;
        if channels > 1 {
            expected[base + 1] = plane_1[pixel] + bias;
        }
    }

    let plane_0_buffer = client.upload(&plane_0).unwrap();
    let plane_1_buffer = client.upload(&plane_1).unwrap();
    let zeros = vec![0.0_f32; ring_len];
    let ring = client.upload(&zeros).unwrap();

    let groups = pixels.div_ceil(BLOCK_1D);
    let spec = [pixels, channels, groups * BLOCK_1D];
    let mut push = Vec::new();
    push.extend_from_slice(&offset.to_ne_bytes());
    push.extend_from_slice(&bias.to_ne_bytes());
    let launch = Launch {
        kernel: &INGEST_F32,
        spec: &spec,
        push: &push,
        bindings: &[&plane_0_buffer, &plane_1_buffer, &ring],
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    let actual = client.read::<f32>(&ring).unwrap();
    (actual, expected)
}

#[test]
fn copy_words_copies_every_word() {
    let client = test_gpu_client();
    let words = 1 << 20;

    let copied = run_copy_words(&client, words, 1);

    assert_eq!(copied, hashed_words(words as usize));
}

#[test]
fn same_kernel_two_spec_sets_builds_two_pipelines() {
    let client = test_gpu_client();

    let (first, first_expected) = run_ingest_f32(&client, 1000, 2);
    let (second, second_expected) = run_ingest_f32(&client, 2000, 2);
    assert_eq!(client.pipeline_builds(), 2);

    let (third, third_expected) = run_ingest_f32(&client, 1000, 2);
    assert_eq!(client.pipeline_builds(), 2);

    assert_eq!(first, first_expected);
    assert_eq!(second, second_expected);
    assert_eq!(third, third_expected);
}

#[test]
fn ingest_f32_with_one_channel_reads_only_the_first_plane() {
    let client = test_gpu_client();

    let (two_channels, two_expected) = run_ingest_f32(&client, 1000, 2);
    let (one_channel, one_expected) = run_ingest_f32(&client, 1000, 1);

    assert_eq!(client.pipeline_builds(), 2);
    assert_eq!(two_channels, two_expected);
    assert_eq!(one_channel, one_expected);
}

#[test]
fn push_only_changes_reuse_the_pipeline() {
    let client = test_gpu_client();

    let first = run_copy_words(&client, 100, 1);
    let second = run_copy_words(&client, 200, 1);

    assert_eq!(client.pipeline_builds(), 1);
    assert_eq!(first, hashed_words(100));
    assert_eq!(second, hashed_words(200));
}

#[test]
fn dispatch_rejects_wrong_binding_count() {
    let client = test_gpu_client();
    let source = client.alloc(64).unwrap();
    let push = [16_u32, BLOCK_1D];

    let launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[&source],
        groups: [1, 1, 1],
    };
    let error = client.dispatch(&launch).unwrap_err();

    assert!(matches!(
        error,
        GpuError::LaunchMismatch {
            what: "bindings",
            expected: 2,
            got: 1,
            ..
        }
    ));
    assert_eq!(client.pipeline_builds(), 0);
}

#[test]
fn dispatch_rejects_wrong_push_size() {
    let client = test_gpu_client();
    let source = client.alloc(64).unwrap();
    let target = client.alloc(64).unwrap();

    let launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: &[0; 4],
        bindings: &[&source, &target],
        groups: [1, 1, 1],
    };
    let error = client.dispatch(&launch).unwrap_err();

    assert!(matches!(
        error,
        GpuError::LaunchMismatch {
            what: "push constant bytes",
            expected: 8,
            got: 4,
            ..
        }
    ));
}

#[test]
fn dispatch_rejects_wrong_spec_count() {
    let client = test_gpu_client();
    let plane = client.alloc(64).unwrap();
    let ring = client.alloc(64).unwrap();

    let launch = Launch {
        kernel: &INGEST_F32,
        spec: &[16, 1],
        push: &[0; 8],
        bindings: &[&plane, &plane, &ring],
        groups: [1, 1, 1],
    };
    let error = client.dispatch(&launch).unwrap_err();

    assert!(matches!(
        error,
        GpuError::SpecMismatch {
            expected: 3,
            got: 2,
            ..
        }
    ));
}

#[test]
fn dispatch_rejects_groups_past_the_device_limit() {
    let client = test_gpu_client();
    let source = client.alloc(64).unwrap();
    let target = client.alloc(64).unwrap();
    let push = [16_u32, BLOCK_1D];
    let max_workgroups = client.properties().max_workgroups;
    let limited_axis = max_workgroups.iter().position(|max| *max < u32::MAX);
    let Some(axis) = limited_axis else {
        eprintln!("skipped, the device has no workgroup limit below u32::MAX");
        return;
    };

    let mut groups = [1, 1, 1];
    groups[axis] = max_workgroups[axis] + 1;
    let launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[&source, &target],
        groups,
    };
    let dispatched = client.dispatch(&launch);

    assert!(matches!(dispatched, Err(GpuError::Backend(_))));
}

#[test]
fn dispatch_output_feeds_a_later_dispatch() {
    let client = test_gpu_client();
    let words = 4096;
    let source_words = hashed_words(words as usize);
    let source = client.upload(&source_words).unwrap();
    let middle = client.alloc(source.bytes()).unwrap();
    let target = client.alloc(source.bytes()).unwrap();
    let push = [words, BLOCK_1D];

    for (from, to) in [(&source, &middle), (&middle, &target)] {
        let launch = Launch {
            kernel: &COPY_WORDS,
            spec: &[],
            push: bytemuck::cast_slice(&push),
            bindings: &[from, to],
            groups: [1, 1, 1],
        };
        client.dispatch(&launch).unwrap();
    }

    let copied = client.read::<u32>(&target).unwrap();

    assert_eq!(copied, source_words);
}
