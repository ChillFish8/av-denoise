use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

use av_gpu_client::tune::{DeviceLimits, Legality, legal_candidates, supports_exact_subgroup};
use half::f16;

use super::kernels::{BLOCK_1D, dispatch_copy_words, hashed_words};
use crate::collab::constants::Centre;
use crate::gpu::shader_index::{COPY_WORDS, INGEST_F32};
use crate::gpu::{GpuApi, GpuBuffer, GpuClient, GpuError, Launch, OpenOptions, Placement};
use crate::testing::test_gpu_client_with;
use crate::tune::sites::{
    CollabInputs,
    CollabSearchSite,
    CollabShape,
    CollabValues,
    FlowIcSubpixelCandidate,
    FlowL0RefineCandidate,
    SearchOutputs,
};

/// How long a test waits on another thread before calling it stuck.
const STUCK_AFTER: Duration = Duration::from_secs(30);

/// The largest relative error a float output may have against the Vulkan reference.
const RELATIVE_TOLERANCE: f32 = 1e-6;

/// The ring `ingest_f32` writes for 12 pixels on two channels on Vulkan.
const INGEST_TWO_CHANNELS: [f32; 27] = [
    0.0, 0.0, 0.0, 0.5, -0.5, 0.75, -1.5, 1.0, -2.5, 1.25, -3.5, 1.5, -4.5, 1.75, -5.5, 2.0, -6.5, 2.25,
    -7.5, 2.5, -8.5, 2.75, -9.5, 3.0, -10.5, 3.25, -11.5,
];

/// The ring `ingest_f32` writes for 12 pixels on one channel on Vulkan.
const INGEST_ONE_CHANNEL: [f32; 15] = [
    0.0, 0.0, 0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25,
];

fn metal_client() -> GpuClient {
    let options = OpenOptions {
        api: Some(GpuApi::Metal),
        ..OpenOptions::default()
    };
    test_gpu_client_with(options)
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());

    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        let error = (got - want).abs();
        let allowed = RELATIVE_TOLERANCE * want.abs();
        assert!(error <= allowed, "value {index} is {got}, expected {want}");
    }
}

/// Copies `words` hashed words with `copy_words` on `groups` workgroups and returns the copy.
fn run_copy_words(client: &GpuClient, words: u32, groups: u32) -> Vec<u32> {
    let source_words = hashed_words(words as usize);
    let source = client.upload(&source_words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    dispatch_copy_words(client, &source, &target, groups).unwrap();

    client.read::<u32>(&target).unwrap()
}

/// Runs `ingest_f32` with the inputs the Vulkan reference rings came from.
fn run_ingest_f32(client: &GpuClient, pixels: u32, channels: u32) -> Vec<f32> {
    let offset = 3_u32;
    let bias = 0.5_f32;

    let plane_0: Vec<f32> = (0..pixels).map(|pixel| pixel as f32 * 0.25).collect();
    let plane_1: Vec<f32> = (0..pixels).map(|pixel| -1.0 - pixel as f32).collect();
    let ring_len = (offset + pixels * channels) as usize;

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

    client.read::<f32>(&ring).unwrap()
}

/// Times one `copy_words` over `words` words.
fn profile_copy(client: &GpuClient, words: usize) -> Duration {
    let source_words = vec![7_u32; words];
    let source = client.upload(&source_words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();
    let max_groups = client.properties().max_workgroups[0];
    let needed = (words as u32).div_ceil(BLOCK_1D);
    let groups = needed.min(max_groups);

    let profiled = client.profile(|client| dispatch_copy_words(client, &source, &target, groups));
    let ((), elapsed) = profiled.unwrap();
    elapsed
}

#[test]
fn buffer_placement_matches_shared_vs_private_storage() {
    let client = metal_client();

    let uploaded = client.upload(&[1_u32, 2, 3]).unwrap();
    let uploaded_ro = client.upload_read_only(&[4_u32, 5, 6]).unwrap();
    let host_writable = client.alloc_host_writable(64).unwrap();
    let allocated = client.alloc(64).unwrap();

    assert_eq!(uploaded.placement(), Placement::HostMappedDevice);
    assert!(uploaded.is_host_visible());
    assert_eq!(uploaded_ro.placement(), Placement::HostMappedDevice);
    assert!(uploaded_ro.is_host_visible());
    assert_eq!(host_writable.placement(), Placement::HostMappedDevice);
    assert!(host_writable.is_host_visible());
    assert_eq!(allocated.placement(), Placement::Device);
    assert!(!allocated.is_host_visible());
}

#[test]
fn upload_then_read_round_trips_u32() {
    let client = metal_client();

    for count in [1, 1000, 1 << 22] {
        let words = hashed_words(count);
        let buffer = client.upload(&words).unwrap();
        let read = client.read::<u32>(&buffer).unwrap();

        assert_eq!(read, words, "{count} words");
    }
}

#[test]
fn upload_then_read_round_trips_f16() {
    let client = metal_client();
    let values: Vec<f16> = (0..4096)
        .map(|i| f16::from_f32(i as f32 * 0.25 - 512.0))
        .collect();

    let buffer = client.upload(&values).unwrap();
    let read = client.read::<f16>(&buffer).unwrap();

    assert_eq!(read, values);
}

#[test]
fn read_with_sees_the_same_bytes_as_read() {
    let client = metal_client();
    let words = hashed_words(4096);
    let buffer = client.upload(&words).unwrap();

    let bytes = client.read_with(&buffer, |bytes| bytes.to_vec()).unwrap();
    let read = client.read::<u32>(&buffer).unwrap();

    assert_eq!(bytes, bytemuck::cast_slice::<u32, u8>(&read));
}

#[test]
fn read_waits_for_queued_writes() {
    let client = metal_client();
    let words = hashed_words(1 << 20);
    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    client.copy(&source, &target).unwrap();
    let read = client.read::<u32>(&target).unwrap();

    assert_eq!(read, words);
}

#[test]
fn copy_rejects_mismatched_sizes() {
    let client = metal_client();
    let source = client.alloc(64).unwrap();
    let target = client.alloc(128).unwrap();

    let copied = client.copy(&source, &target);

    let error = copied.unwrap_err();
    assert!(matches!(error, GpuError::BindingRange { .. }), "{error}");
}

#[test]
fn copy_rejects_the_same_buffer_on_both_sides() {
    let client = metal_client();
    let buffer = client.alloc(64).unwrap();

    let copied = client.copy(&buffer, &buffer);

    let error = copied.unwrap_err();
    assert!(
        matches!(&error, GpuError::Backend(message) if message == "overlapping copy ranges"),
        "{error}"
    );
}

#[test]
fn read_finishes_while_another_reader_is_held() {
    let client = metal_client();
    let words = hashed_words(4096);
    let uploaded = client.upload(&words).unwrap();
    let buffer: Arc<GpuBuffer> = Arc::new(uploaded);

    let (entered_sender, entered) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let held_client = client.clone();
    let held_buffer = Arc::clone(&buffer);
    let held = thread::spawn(move || {
        let read = held_client.read_with(&held_buffer, |bytes| {
            entered_sender.send(()).unwrap();
            let waited = released.recv_timeout(STUCK_AFTER);
            waited.map(|_| bytes.len())
        });
        read.unwrap()
    });
    entered.recv_timeout(STUCK_AFTER).unwrap();

    let (done_sender, done) = mpsc::channel();
    let reader_client = client.clone();
    let reader_buffer = Arc::clone(&buffer);
    thread::spawn(move || {
        let read = reader_client.read::<u32>(&reader_buffer).unwrap();
        done_sender.send(read).unwrap();
    });
    let read = done.recv_timeout(STUCK_AFTER);
    release.send(()).unwrap();
    let held_bytes = held.join().unwrap();

    assert_eq!(read.unwrap(), words);
    assert_eq!(held_bytes, Ok(words.len() * 4));
}

#[test]
fn copies_past_one_submission_stay_in_order() {
    let client = metal_client();
    let words = hashed_words(4096);
    let zeros = vec![0u32; 4096];
    let first = client.upload(&words).unwrap();
    let second = client.upload(&zeros).unwrap();

    for _ in 0..150 {
        client.copy(&first, &second).unwrap();
        client.copy(&second, &first).unwrap();
    }
    let read = client.read::<u32>(&first).unwrap();

    assert_eq!(read, words);
}

#[test]
fn dispatches_and_copies_past_one_submission_stay_in_order() {
    let client = metal_client();
    let words = hashed_words(4096);
    let zeros = vec![0u32; 4096];
    let first = client.upload(&words).unwrap();
    let second = client.upload(&zeros).unwrap();

    for _ in 0..150 {
        dispatch_copy_words(&client, &first, &second, 1).unwrap();
        client.copy(&second, &first).unwrap();
        dispatch_copy_words(&client, &first, &second, 1).unwrap();
    }
    let read = client.read::<u32>(&second).unwrap();

    assert_eq!(read, words);
}

#[test]
fn threads_share_one_client() {
    let client = metal_client();

    thread::scope(|scope| {
        for thread in 0..4u32 {
            let client = &client;
            scope.spawn(move || {
                for round in 0..8u32 {
                    let words: Vec<u32> = (0..4096).map(|i| i ^ (thread << 24) ^ (round << 16)).collect();
                    let buffer = client.upload(&words).unwrap();
                    let read = client.read::<u32>(&buffer).unwrap();

                    assert_eq!(read, words);
                }
            });
        }
    });
}

#[test]
fn copy_words_copies_every_word() {
    let client = metal_client();
    let words = 1 << 20;

    let copied = run_copy_words(&client, words, 1);

    assert_eq!(copied, hashed_words(words as usize));
}

#[test]
fn ingest_f32_matches_vulkan_on_two_channels() {
    let client = metal_client();

    let ring = run_ingest_f32(&client, 12, 2);

    assert_close(&ring, &INGEST_TWO_CHANNELS);
}

#[test]
fn ingest_f32_matches_vulkan_on_one_channel() {
    let client = metal_client();

    let ring = run_ingest_f32(&client, 12, 1);

    assert_close(&ring, &INGEST_ONE_CHANNEL);
}

#[test]
fn same_kernel_two_spec_sets_builds_two_pipelines() {
    let client = metal_client();

    let first = run_ingest_f32(&client, 12, 2);
    let second = run_ingest_f32(&client, 12, 1);
    assert_eq!(client.pipeline_builds(), 2);

    let third = run_ingest_f32(&client, 12, 2);
    assert_eq!(client.pipeline_builds(), 2);

    assert_close(&first, &INGEST_TWO_CHANNELS);
    assert_close(&second, &INGEST_ONE_CHANNEL);
    assert_close(&third, &INGEST_TWO_CHANNELS);
}

#[test]
fn push_only_changes_reuse_the_pipeline() {
    let client = metal_client();

    let first = run_copy_words(&client, 100, 1);
    let second = run_copy_words(&client, 200, 1);

    assert_eq!(client.pipeline_builds(), 1);
    assert_eq!(first, hashed_words(100));
    assert_eq!(second, hashed_words(200));
}

#[test]
fn dispatch_rejects_wrong_binding_count() {
    let client = metal_client();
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
    let client = metal_client();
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
    let client = metal_client();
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
    let client = metal_client();
    let source = client.alloc(64).unwrap();
    let target = client.alloc(64).unwrap();
    let push = [16_u32, BLOCK_1D];
    let max_workgroups = client.properties().max_workgroups;

    let mut groups = [1, 1, 1];
    groups[0] = max_workgroups[0] + 1;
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

/// The budget counts the whole process's Metal allocations, so this relies on nextest running each
/// test in its own process.
#[test]
fn alloc_past_the_working_set_budget_is_out_of_memory() {
    let budget = 64 << 20;
    let options = OpenOptions {
        api: Some(GpuApi::Metal),
        heap_budget_override: Some(budget),
        ..OpenOptions::default()
    };
    let client = test_gpu_client_with(options);

    let fits = client.alloc(1 << 20);
    let too_large = client.alloc(budget * 2);

    assert!(fits.is_ok());
    assert!(matches!(too_large, Err(GpuError::OutOfMemory { bytes }) if bytes == budget * 2));
}

/// Each round holds 32 MiB, so the 64 MiB budget only lasts if dropped buffers are freed.
///
/// The budget counts the whole process's Metal allocations, so this relies on nextest running each
/// test in its own process.
#[test]
fn dropped_buffers_give_back_their_budget() {
    let budget = 64 << 20;
    let options = OpenOptions {
        api: Some(GpuApi::Metal),
        heap_budget_override: Some(budget),
        ..OpenOptions::default()
    };
    let client = test_gpu_client_with(options);
    let words = hashed_words(1 << 22);

    for _ in 0..16 {
        let source = client.upload(&words).unwrap();
        let target = client.alloc(source.bytes()).unwrap();
        dispatch_copy_words(&client, &source, &target, 4).unwrap();
        drop(source);
        drop(target);
        client.sync().unwrap();
    }
    let source = client.upload(&words).unwrap();
    let read = client.read::<u32>(&source).unwrap();

    assert_eq!(read, words);
}

#[test]
fn buffers_dropped_in_flight_wait_for_their_batch() {
    let client = metal_client();
    let backend = client.metal_backend().unwrap();
    let words = hashed_words(1 << 20);
    let target = client.alloc((words.len() * 4) as u64).unwrap();

    {
        let source = client.upload(&words).unwrap();
        let middle = client.alloc(source.bytes()).unwrap();
        dispatch_copy_words(&client, &source, &middle, 4).unwrap();
        client.copy(&middle, &target).unwrap();
    }

    let pending = backend.pending_frees();
    let read = client.read::<u32>(&target).unwrap();

    assert_eq!(pending, 2);
    assert_eq!(read, words);
    assert_eq!(backend.pending_frees(), 0);
}

/// The copies keep the GPU busy for far longer than the sleep, so the read is still waiting when
/// the main thread records.
#[test]
fn recording_does_not_wait_on_another_threads_read() {
    let client = metal_client();
    let words = hashed_words(16 << 20);
    let first = client.upload(&words).unwrap();
    let second = client.alloc(first.bytes()).unwrap();
    let small = client.upload(&[1_u32; 16]).unwrap();
    let small_copy = client.alloc(small.bytes()).unwrap();

    for _ in 0..50 {
        client.copy(&first, &second).unwrap();
        client.copy(&second, &first).unwrap();
    }

    let read_done = AtomicBool::new(false);
    let recorded_during_read = thread::scope(|scope| {
        let (started_sender, started) = mpsc::channel();
        let (client, first, read_done) = (&client, &first, &read_done);
        let reader = scope.spawn(move || {
            started_sender.send(()).unwrap();
            let read = client.read::<u32>(first).unwrap();
            read_done.store(true, Ordering::SeqCst);
            read
        });

        started.recv_timeout(STUCK_AFTER).unwrap();
        let settle = Duration::from_millis(5);
        thread::sleep(settle);
        client.copy(&small, &small_copy).unwrap();
        let recorded_during_read = !read_done.load(Ordering::SeqCst);

        let read = reader.join().unwrap();
        assert_eq!(read, words);
        recorded_during_read
    });

    assert!(recorded_during_read);
}

#[test]
fn large_reads_do_not_stay_in_the_readback_ring() {
    let client = metal_client();
    let small_words = hashed_words(1024);
    let small = client.upload(&small_words).unwrap();
    let large = client.alloc(80 << 20).unwrap();

    client.read::<u32>(&small).unwrap();
    let after_small = client.transfer_bytes();
    client.read::<u32>(&large).unwrap();
    let after_large = client.transfer_bytes();

    assert_eq!(after_small, small.bytes());
    assert!(after_large <= after_small, "{after_large} > {after_small}");
}

#[test]
fn read_with_hands_out_a_snapshot() {
    let client = metal_client();
    let words = hashed_words(4096);
    let zeros = vec![0_u32; words.len()];
    let buffer = client.upload(&words).unwrap();
    let zeroed = client.upload(&zeros).unwrap();

    let read = client.read_with(&buffer, |bytes| {
        client.copy(&zeroed, &buffer).unwrap();
        client.sync().unwrap();
        bytes.to_vec()
    });
    let after = client.read::<u32>(&buffer).unwrap();

    assert_eq!(read.unwrap(), bytemuck::cast_slice::<u32, u8>(&words));
    assert_eq!(after, zeros);
}

#[test]
fn dispatch_output_feeds_a_later_dispatch() {
    let client = metal_client();
    let source_words = hashed_words(4096);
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
fn profile_measures_more_for_more_work() {
    let client = metal_client();

    let small = profile_copy(&client, 1 << 16);
    let large = profile_copy(&client, 1 << 24);

    assert!(small > Duration::ZERO, "{small:?}");
    assert!(large > small, "{large:?} <= {small:?}");
}

#[test]
fn profiles_use_gpu_stamps_when_the_device_has_them() {
    let client = metal_client();
    let backend = client.metal_backend().unwrap();

    profile_copy(&client, 1 << 20);
    let expected = u64::from(backend.has_timestamps());

    assert_eq!(backend.gpu_profiles(), expected);
}

#[test]
fn profile_returns_the_work_result() {
    let client = metal_client();
    let words: Vec<u32> = (0..4096).collect();
    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    let profiled = client.profile(|client| {
        dispatch_copy_words(client, &source, &target, 16)?;
        client.read::<u32>(&target)
    });
    let (read, _) = profiled.unwrap();

    assert_eq!(read, words);
}

#[test]
fn profile_passes_on_the_work_error() {
    let client = metal_client();

    let profiled = client.profile(|_| -> Result<(), GpuError> { Err(GpuError::OutOfMemory { bytes: 7 }) });

    assert!(matches!(profiled, Err(GpuError::OutOfMemory { bytes: 7 })));
}

#[test]
fn profile_inside_a_profile_fails() {
    let client = metal_client();

    let profiled = client.profile(|client| {
        let inner = client.profile(|_| Ok(()));
        Ok(inner)
    });
    let (inner, _) = profiled.unwrap();

    assert!(matches!(inner, Err(GpuError::NestedProfile)));
}

#[test]
fn profile_works_again_after_a_nested_failure() {
    let client = metal_client();

    let outer = client.profile(|client| Ok(client.profile(|_| Ok(()))));
    let again = client.profile(|_| Ok(5));

    assert!(outer.is_ok());
    assert!(matches!(again, Ok((5, _))));
}

#[test]
fn profiles_on_two_threads_take_turns() {
    let client = metal_client();

    let results: Vec<Duration> = thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let client = &client;
                scope.spawn(move || profile_copy(client, 1 << 20))
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().unwrap()).collect()
    });

    for elapsed in results {
        assert!(elapsed > Duration::ZERO, "{elapsed:?}");
    }
}

#[test]
fn apple_silicon_reports_exact_wave32_subgroup_and_enables_wave32_candidates() {
    let client = metal_client();
    let props = client.properties();

    assert!(
        props.subgroup_size >= 8 && props.subgroup_size.is_power_of_two(),
        "unexpected Metal subgroup_size {}",
        props.subgroup_size,
    );
    assert_eq!(props.pinnable_subgroup_sizes, None);

    if props.name.starts_with("Apple") {
        assert_eq!(props.subgroup_size, 32, "Apple Silicon must report Wave32");

        let limits = DeviceLimits::from_gpu_client(&client);
        let legality = Legality::default();

        assert!(
            supports_exact_subgroup(&limits, 32),
            "Apple Silicon must support exact Wave32"
        );
        assert!(
            !supports_exact_subgroup(&limits, 64),
            "Apple Silicon must reject Wave64"
        );

        assert!(FlowL0RefineCandidate::Sub32B4.fits_device(&limits, &legality));
        assert!(FlowL0RefineCandidate::Sub32B8.fits_device(&limits, &legality));
        assert!(!FlowL0RefineCandidate::Sub64B4.fits_device(&limits, &legality));

        assert!(FlowIcSubpixelCandidate::Sub32B4.fits_device(&limits, &legality));
        assert!(FlowIcSubpixelCandidate::Sub32B8.fits_device(&limits, &legality));

        let dummy = client.alloc(64).expect("dummy buffer for legality check");
        let inputs = CollabInputs {
            ring: dummy.clone(),
            search_ring: Some(dummy.clone()),
            mv_field: dummy.clone(),
            confidence: dummy.clone(),
            neighbour_slots: dummy.clone(),
            noise: dummy.clone(),
            noise_map: None,
            dct_profile: dummy.clone(),
            kaiser: dummy.clone(),
            grain_autocov: None,
        };
        let values = CollabValues {
            centre_slot: 0,
            c_min: 0.25,
            lambda_ht: 2.7,
            accum_scale: 1.0,
            pool_ratio: 0.0,
        };
        let shape = CollabShape {
            f16_search: limits.supports_f16_search(),
            radius: 1,
            grid_frames: 3,
            mv_stride: 1,
            conf_stride: 1,
            blk_step: 8,
            blksize: 8,
            blocks_x: 8,
            blocks_y: 6,
            width: 64,
            height: 48,
            channels: 1,
            spatial_radius: 9,
            refs_x: 16,
            refs_y: 12,
            pooled: false,
            grain_matching: false,
            uniform_walk_only: false,
            write_group_weight: true,
        };
        let outputs = SearchOutputs {
            members: dummy,
            refs: 192,
        };
        let search_site =
            CollabSearchSite::new(client.clone(), inputs, values, shape, outputs).expect("valid search site");
        let search_legal =
            legal_candidates(&search_site, &limits, &legality).expect("legal search candidates");

        assert!(
            search_legal
                .iter()
                .any(|variant| variant.0.centre == Centre::SlidingBoxWideW32),
            "Apple Silicon collab_search must include SlidingBoxWideW32",
        );
        assert!(
            search_legal
                .iter()
                .all(|variant| variant.0.centre != Centre::SlidingBoxWideW64),
            "Apple Silicon collab_search must exclude SlidingBoxWideW64",
        );
    }
}

#[test]
fn private_buffer_reuse_across_compute_and_blit_in_one_batch_stays_coherent() {
    let client = metal_client();
    let first_words = hashed_words(1024);
    let override_words = hashed_words(1024)
        .into_iter()
        .map(|word| word ^ 0xA5A5_5A5A)
        .collect::<Vec<_>>();
    let source = client.upload(&first_words).unwrap();
    let private_a = client.alloc(source.bytes()).unwrap();
    let private_b = client.alloc(source.bytes()).unwrap();
    let private_out = client.alloc(source.bytes()).unwrap();

    assert_eq!(private_a.placement(), Placement::Device);
    assert_eq!(private_b.placement(), Placement::Device);
    assert_eq!(private_out.placement(), Placement::Device);

    dispatch_copy_words(&client, &source, &private_a, 4).unwrap();
    client.copy(&private_a, &private_b).unwrap();
    dispatch_copy_words(&client, &private_b, &private_a, 4).unwrap();
    client.write_small(&private_a, &override_words).unwrap();
    dispatch_copy_words(&client, &private_a, &private_out, 4).unwrap();

    let read = client.read::<u32>(&private_out).unwrap();
    assert_eq!(read, override_words);
}

#[test]
fn discarded_uncommitted_command_buffer_does_not_deadlock_next_fence() {
    let client = metal_client();
    let backend = client.metal_backend().unwrap();
    backend
        .simulate_discarded_command_buffer_after_fence()
        .expect("simulate discarded uncommitted command buffer");

    let expected = hashed_words(1024);
    let worker_client = client.clone();
    let worker_words = expected.clone();
    let (done_tx, done_rx) = mpsc::channel();
    thread::spawn(move || {
        let source = worker_client.upload(&worker_words).unwrap();
        let target = worker_client.alloc(source.bytes()).unwrap();
        dispatch_copy_words(&worker_client, &source, &target, 4).unwrap();
        let copied = worker_client.read::<u32>(&target).unwrap();
        let _ = done_tx.send(copied);
    });

    let copied = done_rx
        .recv_timeout(STUCK_AFTER)
        .expect("next command buffer deadlocked on discarded uncommitted fence");
    assert_eq!(copied, expected);
}
