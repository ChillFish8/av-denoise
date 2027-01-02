use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

use half::f16;

use super::kernels::{dispatch_copy_words, hashed_words};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, MAX_WRITE_SMALL_BYTES};
use crate::testing::test_gpu_client;

/// Concurrent reader slots exercised by ring-exhaustion and batch tests.
#[cfg(feature = "vulkan")]
const RING_SLOTS: usize = crate::gpu::vulkan::RING_SLOTS;
/// Concurrent reader slots exercised by ring-exhaustion and batch tests.
#[cfg(all(not(feature = "vulkan"), feature = "metal"))]
const RING_SLOTS: usize = 16;

/// How long a test waits on another thread before calling it stuck.
const STUCK_AFTER: Duration = Duration::from_secs(30);

#[test]
fn upload_then_read_round_trips_u32() {
    let client = test_gpu_client();

    for count in [1, 1000, 1 << 22] {
        let words = hashed_words(count);
        let buffer = client.upload(&words).unwrap();
        let read = client.read::<u32>(&buffer).unwrap();

        assert_eq!(read, words, "{count} words");
    }
}

#[test]
fn upload_then_read_round_trips_f16() {
    let client = test_gpu_client();
    let values: Vec<f16> = (0..4096)
        .map(|i| f16::from_f32(i as f32 * 0.25 - 512.0))
        .collect();

    let buffer = client.upload(&values).unwrap();
    let read = client.read::<f16>(&buffer).unwrap();

    assert_eq!(read, values);
}

#[test]
fn read_with_sees_the_same_bytes_as_read() {
    let client = test_gpu_client();
    let words = hashed_words(4096);
    let buffer = client.upload(&words).unwrap();

    let bytes = client.read_with(&buffer, |bytes| bytes.to_vec()).unwrap();
    let read = client.read::<u32>(&buffer).unwrap();

    assert_eq!(bytes, bytemuck::cast_slice::<u32, u8>(&read));
}

#[test]
fn read_waits_for_queued_writes() {
    let client = test_gpu_client();
    let words = hashed_words(1 << 20);
    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    client.copy(&source, &target).unwrap();
    let read = client.read::<u32>(&target).unwrap();

    assert_eq!(read, words);
}

#[test]
fn copy_rejects_mismatched_sizes() {
    let client = test_gpu_client();
    let source = client.alloc(64).unwrap();
    let target = client.alloc(128).unwrap();

    let copied = client.copy(&source, &target);

    let error = copied.unwrap_err();
    assert!(matches!(error, GpuError::BindingRange { .. }), "{error}");
}

#[test]
fn copy_rejects_the_same_buffer_on_both_sides() {
    let client = test_gpu_client();
    let buffer = client.alloc(64).unwrap();

    let copied = client.copy(&buffer, &buffer);

    let error = copied.unwrap_err();
    assert!(
        matches!(&error, GpuError::Backend(message) if message == "overlapping copy ranges"),
        "{error}"
    );
}

/// Reads held open on other threads until released.
struct HeldReaders {
    releases: Vec<mpsc::Sender<()>>,
    handles: Vec<thread::JoinHandle<Result<usize, mpsc::RecvTimeoutError>>>,
}

impl HeldReaders {
    /// Opens `holders` reads of `buffer` and waits until every one is inside its reader.
    fn open(client: &GpuClient, buffer: &Arc<GpuBuffer>, holders: usize) -> HeldReaders {
        let (entered_sender, entered) = mpsc::channel();

        let mut releases = Vec::new();
        let mut handles = Vec::new();
        for _ in 0..holders {
            let (release, released) = mpsc::channel::<()>();
            releases.push(release);

            let entered_sender = entered_sender.clone();
            let client = client.clone();
            let buffer = Arc::clone(buffer);
            let handle = thread::spawn(move || {
                let read = client.read_with(&buffer, |bytes| {
                    entered_sender.send(()).unwrap();
                    let waited = released.recv_timeout(STUCK_AFTER);
                    waited.map(|_| bytes.len())
                });
                read.unwrap()
            });
            handles.push(handle);
        }

        for _ in 0..holders {
            entered.recv_timeout(STUCK_AFTER).unwrap();
        }

        HeldReaders { releases, handles }
    }

    /// Lets every read return, and returns the byte count each one saw.
    fn release(self) -> Vec<Result<usize, mpsc::RecvTimeoutError>> {
        for release in self.releases {
            release.send(()).unwrap();
        }

        self.handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    }
}

/// Holds `holders` readers open at once, then checks a plain read still finishes.
fn read_finishes_while_readers_are_held(holders: usize) {
    let client = test_gpu_client();
    let words = hashed_words(4096);
    let uploaded = client.upload(&words).unwrap();
    let buffer = Arc::new(uploaded);
    let held = HeldReaders::open(&client, &buffer, holders);

    let (done_sender, done) = mpsc::channel();
    let reader_client = client.clone();
    let reader_buffer = Arc::clone(&buffer);
    thread::spawn(move || {
        let read = reader_client.read::<u32>(&reader_buffer).unwrap();
        done_sender.send(read).unwrap();
    });
    let read = done.recv_timeout(STUCK_AFTER);
    let held_bytes = held.release();

    assert_eq!(read.unwrap(), words);
    for bytes in held_bytes {
        assert_eq!(bytes, Ok(words.len() * 4));
    }
}

#[test]
fn read_finishes_while_two_readers_are_held() {
    read_finishes_while_readers_are_held(2);
}

#[test]
fn read_finishes_while_every_ring_slot_is_held() {
    read_finishes_while_readers_are_held(RING_SLOTS);
}

#[test]
fn panicking_reader_frees_its_one_off_slot() {
    let client = test_gpu_client();
    let words = hashed_words(4096);
    let uploaded = client.upload(&words).unwrap();
    let buffer = Arc::new(uploaded);
    let held = HeldReaders::open(&client, &buffer, RING_SLOTS);

    let before = client.transfer_bytes();
    let reading = AssertUnwindSafe(|| client.read_with(&buffer, |_| panic!("the reader failed")));
    let panicked = panic::catch_unwind(reading);
    let after = client.transfer_bytes();
    held.release();
    let read = client.read::<u32>(&buffer).unwrap();

    assert!(panicked.is_err());
    assert_eq!(after, before);
    assert_eq!(read, words);
}

#[test]
fn more_reads_than_ring_slots_stay_correct() {
    let client = test_gpu_client();
    let uploads: Vec<Vec<u32>> = (1..=9).map(|count| hashed_words(count * 1000)).collect();
    let buffers: Vec<_> = uploads
        .iter()
        .map(|words| client.upload(words).unwrap())
        .collect();

    for (words, buffer) in uploads.iter().zip(&buffers) {
        let read = client.read::<u32>(buffer).unwrap();

        assert_eq!(&read, words);
    }
}

#[test]
fn copies_past_one_submission_stay_in_order() {
    let client = test_gpu_client();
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
fn threads_share_one_client() {
    let client = test_gpu_client();

    std::thread::scope(|scope| {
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
fn write_small_updates_buffer_in_place() {
    let client = test_gpu_client();
    let initial = vec![0xDEAD_BEEFu32; 32];
    let buffer = client.upload(&initial).unwrap();

    let prefix = hashed_words(12);
    client.write_small(&buffer, &prefix).unwrap();
    let read = client.read::<u32>(&buffer).unwrap();

    assert_eq!(&read[..12], &prefix[..]);
    assert_eq!(&read[12..], &initial[12..]);
}

#[test]
fn write_small_accepts_empty_slice() {
    let client = test_gpu_client();
    let words = hashed_words(16);
    let buffer = client.upload(&words).unwrap();

    client.write_small::<u32>(&buffer, &[]).unwrap();
    let read = client.read::<u32>(&buffer).unwrap();

    assert_eq!(read, words);
}

#[test]
fn write_small_rejects_unaligned_length() {
    let client = test_gpu_client();
    let buffer = client.alloc(16).unwrap();

    let updated = client.write_small::<u8>(&buffer, &[1, 2, 3]);

    let error = updated.unwrap_err();
    assert!(matches!(error, GpuError::BindingRange { .. }), "{error}");
}

#[test]
fn write_small_enforces_size_limits() {
    let client = test_gpu_client();
    let max_words = MAX_WRITE_SMALL_BYTES / 4;
    let exact = hashed_words(max_words);
    let max_buffer = client.alloc(MAX_WRITE_SMALL_BYTES as u64).unwrap();
    client.write_small(&max_buffer, &exact).unwrap();
    let read = client.read::<u32>(&max_buffer).unwrap();
    assert_eq!(read, exact);

    let oversized = vec![0u32; max_words + 1];
    let big_buffer = client.alloc((MAX_WRITE_SMALL_BYTES + 4) as u64).unwrap();
    let over_limit = client.write_small(&big_buffer, &oversized);
    let limit_error = over_limit.unwrap_err();
    assert!(matches!(limit_error, GpuError::Backend(_)), "{limit_error}");

    let small_buffer = client.alloc(16).unwrap();
    let over_target = client.write_small(&small_buffer, &[0u32; 5]);
    let range_error = over_target.unwrap_err();
    assert!(
        matches!(range_error, GpuError::BindingRange { .. }),
        "{range_error}"
    );
}

#[test]
fn write_small_orders_pipelined_war_and_raw() {
    let client = test_gpu_client();
    let word_count = 256;
    let bytes = (word_count * 4) as u64;
    let shared = client.alloc(bytes).unwrap();
    let out_a = client.alloc(bytes).unwrap();
    let out_b = client.alloc(bytes).unwrap();
    let out_c = client.alloc(bytes).unwrap();

    let pattern_a: Vec<u32> = (0..word_count as u32).map(|i| i ^ 0x1111_1111).collect();
    let pattern_b: Vec<u32> = (0..word_count as u32).map(|i| i ^ 0x2222_2222).collect();
    let pattern_c: Vec<u32> = (0..word_count as u32).map(|i| i ^ 0x3333_3333).collect();

    client.write_small(&shared, &pattern_a).unwrap();
    dispatch_copy_words(&client, &shared, &out_a, 1).unwrap();
    client.write_small(&shared, &pattern_b).unwrap();
    dispatch_copy_words(&client, &shared, &out_b, 1).unwrap();
    client.write_small(&shared, &pattern_c).unwrap();
    dispatch_copy_words(&client, &shared, &out_c, 1).unwrap();

    let read_a = client.read::<u32>(&out_a).unwrap();
    let read_b = client.read::<u32>(&out_b).unwrap();
    let read_c = client.read::<u32>(&out_c).unwrap();

    assert_eq!(read_a, pattern_a);
    assert_eq!(read_b, pattern_b);
    assert_eq!(read_c, pattern_c);
}

#[test]
fn read_async_and_batch_match_read_across_concurrent_batches() {
    let client = test_gpu_client();
    let batch_count = RING_SLOTS * 2;
    let mut expected_batches = Vec::with_capacity(batch_count);
    let mut gpu_batches = Vec::with_capacity(batch_count);

    for batch_index in 0..batch_count {
        let shift = (batch_index as u32 + 1) * 97;
        let first_words: Vec<u32> = hashed_words(13 + batch_index)
            .into_iter()
            .map(|word| word ^ shift)
            .collect();
        let second_words: Vec<u32> = hashed_words(257 + batch_index * 7)
            .into_iter()
            .map(|word| word.wrapping_add(shift))
            .collect();
        let third_words: Vec<u32> = hashed_words(4096)
            .into_iter()
            .map(|word| word.rotate_left(batch_index as u32))
            .collect();

        let first_buf = client.upload(&first_words).unwrap();
        let second_buf = client.upload(&second_words).unwrap();
        let third_buf = client.upload(&third_words).unwrap();

        expected_batches.push((first_words, second_words, third_words));
        gpu_batches.push((first_buf, second_buf, third_buf));
    }

    let mut pending_batches = Vec::with_capacity(batch_count);
    for (first_buf, second_buf, third_buf) in &gpu_batches {
        let ranges = [first_buf.whole(), second_buf.whole(), third_buf.whole()];
        let pending = client.read_async_batch(&ranges).unwrap();
        pending_batches.push(pending);
    }

    let single_words = hashed_words(513);
    let single_buf = client.upload(&single_words).unwrap();
    let pending_single = client.read_async(&single_buf).unwrap();

    for (pending, (first_expected, second_expected, third_expected)) in
        pending_batches.into_iter().zip(&expected_batches)
    {
        let slices = pending.finish_bytes().unwrap();
        assert_eq!(slices.len(), 3);
        assert_eq!(slices[0], bytemuck::cast_slice::<u32, u8>(first_expected));
        assert_eq!(slices[1], bytemuck::cast_slice::<u32, u8>(second_expected));
        assert_eq!(slices[2], bytemuck::cast_slice::<u32, u8>(third_expected));
    }

    let single_actual = pending_single.finish::<u32>().unwrap();
    assert_eq!(single_actual, single_words);
}

#[test]
fn dropping_unfinished_batch_read_does_not_corrupt_subsequent_reads() {
    let client = test_gpu_client();
    let word_count = 1 << 16;

    for round in 0..(RING_SLOTS * 2) {
        let source_words: Vec<u32> = hashed_words(word_count)
            .into_iter()
            .map(|word| word ^ (round as u32 * 0x0101_0101))
            .collect();
        let source = client.upload(&source_words).unwrap();
        let target = client.alloc(source.bytes()).unwrap();
        dispatch_copy_words(&client, &source, &target, 8).unwrap();

        let pending = client.read_async_batch(&[target.whole()]).unwrap();
        drop(pending);
    }

    let verify_words = hashed_words(word_count);
    let verify_buf = client.upload(&verify_words).unwrap();
    let pending = client.read_async_batch(&[verify_buf.whole()]).unwrap();
    let read_back = pending
        .finish_with(|slices| bytemuck::pod_collect_to_vec::<u8, u32>(slices[0]))
        .unwrap();

    assert_eq!(read_back, verify_words);
}

#[test]
fn read_async_batch_handles_empty_and_zero_length_ranges() {
    let client = test_gpu_client();

    let empty = client.read_async_batch(&[]).unwrap();
    let empty_slices = empty.finish_bytes().unwrap();
    assert!(empty_slices.is_empty());

    let words = hashed_words(64);
    let buffer = client.upload(&words).unwrap();
    let ranges = [buffer.range(0, 0), buffer.whole(), buffer.range(16, 0)];
    let pending = client.read_async_batch(&ranges).unwrap();
    let slices = pending.finish_bytes().unwrap();

    assert_eq!(slices.len(), 3);
    assert!(slices[0].is_empty());
    assert_eq!(slices[1], bytemuck::cast_slice::<u32, u8>(&words));
    assert!(slices[2].is_empty());
}

#[test]
fn pending_batch_is_ready_tracks_completion() {
    let client = test_gpu_client();

    let empty = client.read_async_batch(&[]).unwrap();
    assert!(empty.is_ready().unwrap());
    let empty_slices = empty.finish_bytes().unwrap();
    assert!(empty_slices.is_empty());

    let words = hashed_words(1 << 16);
    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();
    dispatch_copy_words(&client, &source, &target, 16).unwrap();

    let pending = client.read_async_batch(&[target.whole()]).unwrap();
    let _initial_ready = pending.is_ready().unwrap();

    client.sync().unwrap();
    assert!(pending.is_ready().unwrap());

    let slices = pending.finish_bytes().unwrap();
    assert_eq!(slices.len(), 1);
    assert_eq!(slices[0], bytemuck::cast_slice::<u32, u8>(&words));
}

#[test]
fn upload_into_reuses_device_buffer_across_four_three_plane_frames() {
    let client = test_gpu_client();
    let plane_byte_lengths = [1024_usize, 513_usize, 255_usize];
    let device_bytes: Vec<usize> = plane_byte_lengths
        .iter()
        .map(|&length| length.next_multiple_of(4))
        .collect();

    let input_sets: Vec<Vec<GpuBuffer>> = (0..4)
        .map(|_| {
            device_bytes
                .iter()
                .map(|&bytes| client.alloc(bytes as u64).unwrap())
                .collect()
        })
        .collect();

    let mut expected_frames: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut output_frames: Vec<Vec<GpuBuffer>> = Vec::new();

    for frame_index in 0..8_usize {
        let slot = frame_index % input_sets.len();
        let mut frame_expected = Vec::with_capacity(3);
        let mut frame_outputs = Vec::with_capacity(3);

        for plane_index in 0..3_usize {
            let raw_len = plane_byte_lengths[plane_index];
            let padded_len = device_bytes[plane_index];
            let mut payload: Vec<u8> = (0..raw_len)
                .map(|i| ((i + frame_index * 31 + plane_index * 17) & 0xFF) as u8)
                .collect();
            payload.resize(padded_len, 0);

            let target = &input_sets[slot][plane_index];
            client.upload_into(target, &payload).unwrap();

            let output = client.alloc(padded_len as u64).unwrap();
            let groups = (padded_len as u32 / 4).div_ceil(super::kernels::BLOCK_1D);
            dispatch_copy_words(&client, target, &output, groups).unwrap();

            frame_expected.push(payload);
            frame_outputs.push(output);
        }

        expected_frames.push(frame_expected);
        output_frames.push(frame_outputs);
    }

    for (frame_outputs, frame_expected) in output_frames.iter().zip(&expected_frames) {
        for (output, expected) in frame_outputs.iter().zip(frame_expected) {
            let actual = client.read::<u8>(output).unwrap();
            assert_eq!(&actual, expected);
        }
    }

    let small = client.alloc(16).unwrap();
    client.upload_into::<u8>(&small, &[]).unwrap();
    let oversized = client.upload_into(&small, &[0_u8; 20]);
    let error = oversized.unwrap_err();
    assert!(matches!(error, GpuError::BindingRange { .. }), "{error}");
}

#[test]
fn async_timestamp_spans_measure_without_mid_stream_sync_and_survive_concurrent_overlapping_spans() {
    let client = test_gpu_client();
    if !client.has_timestamps() {
        eprintln!("skipped, the device has no timestamps");
        return;
    }

    let words = hashed_words(1 << 18);
    let source = client.upload(&words).unwrap();
    let target_a = client.alloc(source.bytes()).unwrap();
    let target_b = client.alloc(source.bytes()).unwrap();
    let groups = ((source.bytes() / 4) as u32).div_ceil(super::kernels::BLOCK_1D);

    // Two overlapping async spans without touching recorder.start_stamp or flushing mid-stream.
    let span_a = client.begin_async_span().unwrap().expect("slot for span_a");
    assert!(!client.has_pending_start_stamp());
    dispatch_copy_words(&client, &source, &target_a, groups).unwrap();

    let span_b = client.begin_async_span().unwrap().expect("slot for span_b");
    assert!(!client.has_pending_start_stamp());
    dispatch_copy_words(&client, &source, &target_b, groups).unwrap();

    let pending_a = span_a.end().unwrap();
    dispatch_copy_words(&client, &source, &target_b, groups).unwrap();
    let pending_b = span_b.end().unwrap();

    // Neither span flushed explicitly; finish() must flush the unsubmitted CB and never hang.
    let elapsed_a = pending_a.finish().unwrap();
    let elapsed_b = pending_b.finish().unwrap();
    assert!(elapsed_a > Duration::ZERO, "elapsed_a={elapsed_a:?}");
    assert!(elapsed_b > Duration::ZERO, "elapsed_b={elapsed_b:?}");

    // Unwind/Drop must return slots cleanly so >64 dropped spans never exhaust the ring.
    for round in 0..70 {
        let dropped = panic::catch_unwind(AssertUnwindSafe(|| {
            let _guard = client.begin_async_span().unwrap();
            if round % 2 == 0 {
                panic!("simulated unwind before end");
            }
        }));
        if round % 2 == 0 {
            assert!(dropped.is_err());
        }

        if round == 63 {
            client.sync().unwrap();
        }
    }

    client.sync().unwrap();
    let after_unwind = client
        .begin_async_span()
        .unwrap()
        .expect("slot reclaimed after unwind");
    dispatch_copy_words(&client, &source, &target_a, groups).unwrap();
    let pending_after = after_unwind.end().unwrap();
    let elapsed_after = pending_after.finish().unwrap();
    assert!(elapsed_after > Duration::ZERO, "elapsed_after={elapsed_after:?}");

    // DeviceTimer::settle() must flush an unsubmitted CB and collect async spans.
    struct TimerHarness {
        timer: crate::engine::timing::DeviceTimer,
    }

    impl crate::engine::timing::DeviceTimed for TimerHarness {
        fn device_timer(&mut self) -> &mut crate::engine::timing::DeviceTimer {
            &mut self.timer
        }
    }

    let mut harness = TimerHarness {
        timer: crate::engine::timing::DeviceTimer::for_client(&client),
    };
    harness.timer.set_every(1);
    harness.timer.begin_frame();
    crate::engine::timing::timed(&client, &mut harness, |_| {
        dispatch_copy_words(&client, &source, &target_a, groups).unwrap();
    });

    let (total, samples) = harness.timer.settle();
    assert_eq!(samples, 1);
    assert!(total > Duration::ZERO, "total={total:?}");
}

#[test]
fn large_one_off_upload_does_not_ratchet_staging_pool() {
    let client = test_gpu_client();
    let large_bytes = 68 * 1024 * 1024;
    let large_data = vec![0x5A_u8; large_bytes];

    let large_buffer = client.upload(&large_data).unwrap();
    client.sync().unwrap();
    let after_large_sync = client.transfer_bytes();
    assert_eq!(
        after_large_sync, 0,
        "one-off upload slot was not freed after sync: {after_large_sync} bytes"
    );

    let small_data = vec![0x3C_u8; 4096];
    for _ in 0..16 {
        let _small = client.upload(&small_data).unwrap();
    }
    client.sync().unwrap();

    let after_small_uploads = client.transfer_bytes();
    assert!(
        after_small_uploads < 4 * 1024 * 1024,
        "staging pool ratcheted after one-off large upload: {after_small_uploads} bytes"
    );

    let read_len = client
        .read_with(&large_buffer, |bytes| {
            assert_eq!(bytes[0], 0x5A);
            assert_eq!(bytes[bytes.len() - 1], 0x5A);
            bytes.len()
        })
        .unwrap();
    assert_eq!(read_len, large_bytes);

    client.sync().unwrap();
    let after_large_read = client.transfer_bytes();
    assert_eq!(
        after_large_read, after_small_uploads,
        "oversized readback stayed in readback pool: {after_large_read} vs {after_small_uploads}"
    );
}

#[test]
fn pooled_upload_grows_only_its_own_slot() {
    let client = test_gpu_client();
    let medium_data = vec![0xA5_u8; 4 * 1024 * 1024];
    let _medium = client.upload(&medium_data).unwrap();

    let small_data = vec![0x11_u8; 4096];
    for _ in 0..15 {
        let _small = client.upload(&small_data).unwrap();
    }
    client.sync().unwrap();

    let transfer_bytes = client.transfer_bytes();
    assert!(
        transfer_bytes < 8 * 1024 * 1024,
        "pooled slots ratcheted to global largest upload: {transfer_bytes} bytes"
    );
}

#[test]
fn deferred_readbacks_batch_into_single_submit_on_flush() {
    let client = test_gpu_client();

    let words_a = hashed_words(2048);
    let words_b = hashed_words(2048)
        .into_iter()
        .map(|w| w.wrapping_add(1))
        .collect::<Vec<_>>();
    let words_c = hashed_words(2048)
        .into_iter()
        .map(|w| w.wrapping_add(2))
        .collect::<Vec<_>>();

    let src_a = client.upload(&words_a).unwrap();
    let src_b = client.upload(&words_b).unwrap();
    let src_c = client.upload(&words_c).unwrap();
    let dst_a = client.alloc(src_a.bytes()).unwrap();
    let dst_b = client.alloc(src_b.bytes()).unwrap();
    let dst_c = client.alloc(src_c.bytes()).unwrap();
    client.sync().unwrap();

    client.copy(&src_a, &dst_a).unwrap();
    let pending_a = client.read_async_batch_deferred(&[dst_a.whole()]).unwrap();
    client.copy(&src_b, &dst_b).unwrap();
    let pending_b = client.read_async_batch_deferred(&[dst_b.whole()]).unwrap();
    client.copy(&src_c, &dst_c).unwrap();
    let pending_c = client.read_async_batch_deferred(&[dst_c.whole()]).unwrap();

    assert!(
        !pending_a.is_ready().unwrap(),
        "deferred readback A must not flush during is_ready()"
    );
    assert!(
        !pending_b.is_ready().unwrap(),
        "deferred readback B must not flush during is_ready()"
    );
    assert!(
        !pending_c.is_ready().unwrap(),
        "deferred readback C must not flush during is_ready()"
    );

    client.flush().unwrap();

    let read_a = pending_a
        .finish_with(|slices| bytemuck::cast_slice::<u8, u32>(slices[0]).to_vec())
        .unwrap();
    let read_b = pending_b
        .finish_with(|slices| bytemuck::cast_slice::<u8, u32>(slices[0]).to_vec())
        .unwrap();
    let read_c = pending_c
        .finish_with(|slices| bytemuck::cast_slice::<u8, u32>(slices[0]).to_vec())
        .unwrap();

    assert_eq!(read_a, words_a);
    assert_eq!(read_b, words_b);
    assert_eq!(read_c, words_c);
}

#[test]
fn upload_into_auto_routes_small_aligned_writes_and_stages_unaligned() {
    let client = test_gpu_client();

    let aligned_payload: Vec<u8> = (0..608_usize)
        .map(|i| (i.wrapping_mul(37) & 0xff) as u8)
        .collect();
    let aligned_target = client.alloc(1024).expect("alloc aligned target");

    client
        .upload_into(&aligned_target, &aligned_payload)
        .expect("upload small aligned payload");
    assert_eq!(
        client.transfer_bytes(),
        0,
        "small 4-byte-aligned upload_into must bypass the staging ring"
    );

    let aligned_readback: Vec<u8> = client.read(&aligned_target).expect("read aligned target");
    assert_eq!(
        &aligned_readback[..aligned_payload.len()],
        aligned_payload.as_slice(),
        "small aligned upload_into round-trip mismatch"
    );

    let unaligned_payload: Vec<u8> = (0..513_usize)
        .map(|i| (i.wrapping_mul(53) & 0xff) as u8)
        .collect();
    let unaligned_target = client.alloc(513).expect("alloc unaligned target");

    client
        .upload_into(&unaligned_target, &unaligned_payload)
        .expect("upload unaligned payload");

    let unaligned_readback: Vec<u8> = client.read(&unaligned_target).expect("read unaligned target");
    assert_eq!(
        unaligned_readback, unaligned_payload,
        "unaligned upload_into round-trip mismatch"
    );
}

#[test]
fn host_writable_upload_into_waits_for_in_flight_gpu_read_without_corruption() {
    use crate::gpu::Placement;

    let client = test_gpu_client();
    let input_sets = 5_usize;
    let iterations = 16_usize;
    let bytes = 128 * 1024_usize;

    let inputs: Vec<GpuBuffer> = (0..input_sets)
        .map(|_| {
            client
                .alloc_host_writable(bytes as u64)
                .expect("alloc host writable input")
        })
        .collect();
    let all_host_mapped = inputs
        .iter()
        .all(|buf| buf.placement() == Placement::HostMappedDevice);

    let transfer_before = client.transfer_bytes();
    let mut expected_payloads = Vec::with_capacity(iterations);
    let mut outputs = Vec::with_capacity(iterations);

    for iter in 0..iterations {
        let tag = (iter as u8).wrapping_mul(17).wrapping_add(3);
        let payload: Vec<u8> = (0..bytes)
            .map(|idx| tag.wrapping_add((idx as u8).wrapping_mul(7)))
            .collect();
        let input = &inputs[iter % input_sets];
        let output = client.alloc(bytes as u64).expect("alloc output");

        client
            .upload_into(input, &payload)
            .expect("upload into host writable input");
        client.copy(input, &output).expect("copy input to output");
        client.flush().expect("flush iteration");

        expected_payloads.push(payload);
        outputs.push(output);
    }

    if all_host_mapped {
        assert_eq!(
            client.staging_waits(),
            0,
            "host-mapped inputs must incur 0 staging waits"
        );
        assert_eq!(
            client.transfer_bytes(),
            transfer_before,
            "host-mapped inputs must consume 0 staging transfer bytes"
        );
    }

    for (iter, (output, expected)) in outputs.iter().zip(&expected_payloads).enumerate() {
        let actual: Vec<u8> = client.read(output).expect("read output");
        assert_eq!(
            actual, *expected,
            "iteration {iter} output corrupted during wrap-around host-mapped upload"
        );
    }
}
