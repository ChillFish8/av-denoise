use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

use half::f16;

use super::kernels::{dispatch_copy_words, hashed_words};
use crate::gpu::client::MAX_WRITE_SMALL_BYTES;
use crate::gpu::vulkan::RING_SLOTS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::testing::test_gpu_client;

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
