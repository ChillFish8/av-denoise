use super::kernels::{BLOCK_1D, dispatch_copy_words, hashed_words};
use crate::gpu::shader_index::{COPY_WORDS, INGEST_F32};
use crate::gpu::{GpuClient, GpuError, IndirectLaunch, Launch};
use crate::testing::test_gpu_client;

/// Copies `words` hashed words with `copy_words` on `groups` workgroups and returns the copy.
fn run_copy_words(client: &GpuClient, words: u32, groups: u32) -> Vec<u32> {
    let source_words = hashed_words(words as usize);
    let source = client.upload(&source_words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    dispatch_copy_words(client, &source, &target, groups).unwrap();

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
        bindings: &[plane_0_buffer.whole(), plane_1_buffer.whole(), ring.whole()],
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
        bindings: &[source.whole()],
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
        bindings: &[source.whole(), target.whole()],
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
        bindings: &[plane.whole(), plane.whole(), ring.whole()],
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
        bindings: &[source.whole(), target.whole()],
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

    for (from, to) in [(&source, &middle), (&middle, &target)] {
        dispatch_copy_words(&client, from, to, 1).unwrap();
    }

    let copied = client.read::<u32>(&target).unwrap();

    assert_eq!(copied, source_words);
}

#[test]
fn independent_dispatches_skip_redundant_barriers() {
    let client = test_gpu_client();
    let words = 2048;
    let patterns: Vec<Vec<u32>> = (0..4)
        .map(|lane| {
            hashed_words(words)
                .into_iter()
                .map(|word| word.wrapping_add(lane * 17))
                .collect()
        })
        .collect();
    let sources: Vec<_> = patterns
        .iter()
        .map(|pattern| client.upload(pattern).unwrap())
        .collect();
    let targets: Vec<_> = sources
        .iter()
        .map(|source| client.alloc(source.bytes()).unwrap())
        .collect();
    client.sync().unwrap();

    let barriers_before = client.barriers_emitted();
    for (source, target) in sources.iter().zip(&targets) {
        dispatch_copy_words(&client, source, target, 4).unwrap();
    }
    let barriers_added = client.barriers_emitted() - barriers_before;

    assert!(
        barriers_added <= 1,
        "four independent dispatches emitted {barriers_added} barriers"
    );

    for (target, expected) in targets.iter().zip(&patterns) {
        let actual = client.read::<u32>(target).unwrap();
        assert_eq!(&actual, expected);
    }
}

#[test]
fn waw_overwrite_preserves_later_write() {
    let client = test_gpu_client();
    let words = 4096;
    let first_words = hashed_words(words);
    let second_words: Vec<u32> = first_words.iter().map(|word| !word).collect();
    let first = client.upload(&first_words).unwrap();
    let second = client.upload(&second_words).unwrap();
    let target = client.alloc(first.bytes()).unwrap();
    client.sync().unwrap();

    dispatch_copy_words(&client, &first, &target, 8).unwrap();
    dispatch_copy_words(&client, &second, &target, 8).unwrap();

    let actual = client.read::<u32>(&target).unwrap();
    assert_eq!(actual, second_words);
}

#[test]
fn pure_war_preserves_unrelated_pending_write() {
    let client = test_gpu_client();
    let words = 4096;
    let data_a = hashed_words(words);
    let data_b: Vec<u32> = data_a.iter().map(|word| word ^ 0x55aa_55aa).collect();
    let data_d: Vec<u32> = data_a.iter().map(|word| word.wrapping_add(0x1234_5678)).collect();

    let buf_a = client.upload(&data_a).unwrap();
    let buf_b = client.upload(&data_b).unwrap();
    let src_d = client.upload(&data_d).unwrap();
    let dst_a = client.alloc(buf_a.bytes()).unwrap();
    let dst_d = client.alloc(src_d.bytes()).unwrap();
    let dst_d2 = client.alloc(src_d.bytes()).unwrap();
    client.sync().unwrap();

    dispatch_copy_words(&client, &src_d, &dst_d, 8).unwrap();
    dispatch_copy_words(&client, &buf_a, &dst_a, 8).unwrap();
    dispatch_copy_words(&client, &buf_b, &buf_a, 8).unwrap();
    dispatch_copy_words(&client, &dst_d, &dst_d2, 8).unwrap();

    let actual_dst_a = client.read::<u32>(&dst_a).unwrap();
    let actual_buf_a = client.read::<u32>(&buf_a).unwrap();
    let actual_dst_d2 = client.read::<u32>(&dst_d2).unwrap();
    assert_eq!(actual_dst_a, data_a);
    assert_eq!(actual_buf_a, data_b);
    assert_eq!(actual_dst_d2, data_d);
}

#[test]
fn cross_stage_compute_transfer_compute_is_visible() {
    let client = test_gpu_client();
    let words = 2048;
    let source_words = hashed_words(words);
    let small_words = hashed_words(64);
    let small_bytes = (small_words.len() * 4) as u64;

    let source = client.upload(&source_words).unwrap();
    let mid_a = client.alloc(source.bytes()).unwrap();
    let mid_b = client.alloc(source.bytes()).unwrap();
    let target = client.alloc(source.bytes()).unwrap();
    let small_src = client.alloc(small_bytes).unwrap();
    let small_dst = client.alloc(small_bytes).unwrap();

    dispatch_copy_words(&client, &source, &mid_a, 4).unwrap();
    client.copy_range(mid_a.whole(), mid_b.whole()).unwrap();
    client.write_small(&small_src, &small_words).unwrap();
    dispatch_copy_words(&client, &mid_b, &target, 4).unwrap();
    dispatch_copy_words(&client, &small_src, &small_dst, 1).unwrap();

    let actual_target = client.read::<u32>(&target).unwrap();
    let actual_small = client.read::<u32>(&small_dst).unwrap();
    assert_eq!(actual_target, source_words);
    assert_eq!(actual_small, small_words);
}

#[test]
fn aliased_sub_range_hazard_on_same_buffer() {
    let client = test_gpu_client();
    let alignment = client.properties().storage_offset_alignment.max(4);
    let slice_bytes = (1024_u64 * 4).next_multiple_of(alignment);
    let words = (slice_bytes / 4) as usize;
    let source_words = hashed_words(words);

    let source = client.upload(&source_words).unwrap();
    let arena = client.alloc(slice_bytes * 2).unwrap();
    let target = client.alloc(slice_bytes).unwrap();

    let first_half = arena.range(0, slice_bytes);
    let second_half = arena.range(slice_bytes, slice_bytes);
    client.copy_range(source.whole(), first_half).unwrap();

    let push = [words as u32, 4 * BLOCK_1D];
    let first_launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[first_half, second_half],
        groups: [4, 1, 1],
    };
    client.dispatch(&first_launch).unwrap();

    let second_launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[second_half, target.whole()],
        groups: [4, 1, 1],
    };
    client.dispatch(&second_launch).unwrap();

    let actual = client.read::<u32>(&target).unwrap();
    assert_eq!(actual, source_words);
}

#[test]
fn dispatch_indirect_runs_with_gpu_written_args() {
    let client = test_gpu_client();
    let words = 4096_u32;
    let source_words = hashed_words(words as usize);
    let source = client.upload(&source_words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    // Place `[4, 1, 1]` at byte offset 12 (word 3) after three dummy words, written by a compute shader.
    let args_seed = [0_u32, 0, 0, 4, 1, 1];
    let args_src = client.upload(&args_seed).unwrap();
    let indirect = client.alloc(args_src.bytes()).unwrap();
    dispatch_copy_words(&client, &args_src, &indirect, 1).unwrap();

    let push = [words, 4 * BLOCK_1D];
    let launch = IndirectLaunch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[source.whole(), target.whole()],
        indirect: &indirect,
        indirect_offset: 12,
    };
    client.dispatch_indirect(&launch).unwrap();

    let actual = client.read::<u32>(&target).unwrap();
    assert_eq!(actual, source_words);
}

#[test]
fn dispatch_indirect_orders_war_when_args_buffer_is_rewritten() {
    let client = test_gpu_client();
    let words = 4096_u32;
    let source_words = hashed_words(words as usize);
    let source = client.upload(&source_words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    let args_initial = [4_u32, 1, 1];
    let args_zero = [0_u32, 0, 0];
    let indirect = client.upload(&args_initial).unwrap();

    let push = [words, 4 * BLOCK_1D];
    let launch = IndirectLaunch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[source.whole(), target.whole()],
        indirect: &indirect,
        indirect_offset: 0,
    };
    client.dispatch_indirect(&launch).unwrap();
    client.write_small(&indirect, &args_zero).unwrap();

    let actual = client.read::<u32>(&target).unwrap();
    assert_eq!(actual, source_words);
}

#[test]
fn dispatch_indirect_rejects_misaligned_or_out_of_bounds_offset() {
    let client = test_gpu_client();
    let source = client.alloc(64).unwrap();
    let target = client.alloc(64).unwrap();
    let indirect = client.alloc(16).unwrap();
    let push = [16_u32, BLOCK_1D];

    let unaligned = IndirectLaunch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[source.whole(), target.whole()],
        indirect: &indirect,
        indirect_offset: 2,
    };
    let error = client.dispatch_indirect(&unaligned).unwrap_err();
    assert!(matches!(error, GpuError::BindingRange { .. }), "{error}");

    let out_of_bounds = IndirectLaunch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[source.whole(), target.whole()],
        indirect: &indirect,
        indirect_offset: 8,
    };
    let error = client.dispatch_indirect(&out_of_bounds).unwrap_err();
    assert!(matches!(error, GpuError::BindingRange { .. }), "{error}");
}
