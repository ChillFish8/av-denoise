use super::kernels::{dispatch_copy_words, hashed_words};
use crate::gpu::{GpuError, WORD_BYTES};
use crate::testing::test_gpu_client;

/// Words in one slot of the test rings.
const SLOT_WORDS: usize = 1000;

/// Bytes in one slot of the test rings.
const SLOT_BYTES: u64 = SLOT_WORDS as u64 * WORD_BYTES;

/// Words past the strided grid of a 1D kernel, which loops more than once over them.
const PAST_GRID_WORDS: usize = 65535 * 256 + 1003;

#[test]
fn copy_range_moves_a_slot_within_one_buffer() {
    let client = test_gpu_client();
    let words = hashed_words(3 * SLOT_WORDS);
    let ring = client.upload(&words).unwrap();

    let source = ring.range(2 * SLOT_BYTES, SLOT_BYTES);
    let target = ring.range(0, SLOT_BYTES);
    client.copy_range(source, target).unwrap();
    let read = client.read::<u32>(&ring).unwrap();

    let mut expected = words;
    expected.copy_within(2 * SLOT_WORDS.., 0);
    assert_eq!(read, expected);
}

#[test]
fn copy_range_moves_into_the_adjacent_slot() {
    let client = test_gpu_client();
    let words = hashed_words(3 * SLOT_WORDS);

    for source_slot in [0, 2] {
        let ring = client.upload(&words).unwrap();
        let source_offset = source_slot as u64 * SLOT_BYTES;

        let source = ring.range(source_offset, SLOT_BYTES);
        let target = ring.range(SLOT_BYTES, SLOT_BYTES);
        client.copy_range(source, target).unwrap();
        let read = client.read::<u32>(&ring).unwrap();

        let source_start = source_slot * SLOT_WORDS;
        let source_words = source_start..source_start + SLOT_WORDS;
        let mut expected = words.clone();
        expected.copy_within(source_words, SLOT_WORDS);
        assert_eq!(read, expected, "slot {source_slot} into slot 1");
    }
}

#[test]
fn copy_range_between_buffers_at_offsets() {
    let client = test_gpu_client();
    let source_words = hashed_words(2 * SLOT_WORDS);
    let target_words = vec![u32::MAX; 2 * SLOT_WORDS];
    let source = client.upload(&source_words).unwrap();
    let target = client.upload(&target_words).unwrap();

    let source_range = source.range(7 * WORD_BYTES, SLOT_BYTES);
    let target_range = target.range(13 * WORD_BYTES, SLOT_BYTES);
    client.copy_range(source_range, target_range).unwrap();
    let read = client.read::<u32>(&target).unwrap();

    let mut expected = target_words;
    expected[13..13 + SLOT_WORDS].copy_from_slice(&source_words[7..7 + SLOT_WORDS]);
    assert_eq!(read, expected);
}

#[test]
fn copy_range_rejects_overlap() {
    let client = test_gpu_client();
    let ring = client.alloc(3 * SLOT_BYTES).unwrap();
    let half_slot = SLOT_BYTES / 2;
    let last_word = SLOT_BYTES - WORD_BYTES;

    let cases = [
        OverlapCase {
            label: "source before target",
            source_offset: 0,
            target_offset: half_slot,
        },
        OverlapCase {
            label: "target before source",
            source_offset: half_slot,
            target_offset: 0,
        },
        OverlapCase {
            label: "identical windows",
            source_offset: SLOT_BYTES,
            target_offset: SLOT_BYTES,
        },
        OverlapCase {
            label: "one word at the target's end",
            source_offset: last_word,
            target_offset: 0,
        },
        OverlapCase {
            label: "one word at the target's start",
            source_offset: 0,
            target_offset: last_word,
        },
    ];
    for case in cases {
        let source = ring.range(case.source_offset, SLOT_BYTES);
        let target = ring.range(case.target_offset, SLOT_BYTES);
        let copied = client.copy_range(source, target);

        let error = copied.unwrap_err();
        let label = case.label;
        assert!(
            matches!(&error, GpuError::Backend(message) if message == "overlapping copy ranges"),
            "{label}: {error}"
        );
    }
}

/// One pair of overlapping slot-sized windows in the same buffer.
struct OverlapCase {
    /// The name a failure is reported under.
    label: &'static str,
    /// Where the source window starts, in bytes.
    source_offset: u64,
    /// Where the target window starts, in bytes.
    target_offset: u64,
}

#[test]
fn copy_range_rejects_partial_words() {
    let client = test_gpu_client();
    let source = client.alloc(SLOT_BYTES).unwrap();
    let target = client.alloc(SLOT_BYTES).unwrap();

    let cases = [
        (source.range(2, 8), target.range(0, 8)),
        (source.range(0, 8), target.range(6, 8)),
        (source.range(0, 6), target.range(0, 6)),
    ];
    for (source_range, target_range) in cases {
        let copied = client.copy_range(source_range, target_range);

        let error = copied.unwrap_err();
        assert!(matches!(error, GpuError::BindingRange { .. }), "{error}");
    }
}

#[test]
fn copy_range_rejects_out_of_bounds() {
    let client = test_gpu_client();
    let source = client.alloc(SLOT_BYTES).unwrap();
    let target = client.alloc(SLOT_BYTES).unwrap();

    let cases = [
        (source.range(4, SLOT_BYTES), target.range(0, SLOT_BYTES)),
        (source.range(0, SLOT_BYTES), target.range(4, SLOT_BYTES)),
        (source.range(u64::MAX - 3, 8), target.range(0, 8)),
    ];
    for (source_range, target_range) in cases {
        let copied = client.copy_range(source_range, target_range);

        let error = copied.unwrap_err();
        assert!(matches!(error, GpuError::BindingRange { .. }), "{error}");
    }
}

#[test]
fn copy_range_rejects_mismatched_bytes() {
    let client = test_gpu_client();
    let source = client.alloc(SLOT_BYTES).unwrap();
    let target = client.alloc(SLOT_BYTES).unwrap();

    let source_range = source.range(0, 8);
    let target_range = target.range(0, 16);
    let copied = client.copy_range(source_range, target_range);

    let error = copied.unwrap_err();
    let GpuError::BindingRange { bytes, size, .. } = &error else {
        panic!("expected a binding range error, got {error}");
    };
    assert_eq!(*bytes, 8);
    assert_eq!(*size, 16);
}

#[test]
fn copy_range_of_zero_bytes_does_nothing() {
    let client = test_gpu_client();
    let words = hashed_words(SLOT_WORDS);
    let ring = client.upload(&words).unwrap();

    let source = ring.range(4, 0);
    let target = ring.range(4, 0);
    client.copy_range(source, target).unwrap();
    let read = client.read::<u32>(&ring).unwrap();

    assert_eq!(read, words);
}

#[test]
fn copy_range_is_visible_to_the_next_dispatch() {
    let client = test_gpu_client();
    let words = hashed_words(1 << 20);
    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();
    let copied = client.alloc(source.bytes()).unwrap();

    let source_range = source.whole();
    let target_range = target.whole();
    client.copy_range(source_range, target_range).unwrap();
    dispatch_copy_words(&client, &target, &copied, 64).unwrap();
    let read = client.read::<u32>(&copied).unwrap();

    assert_eq!(read, words);
}

#[test]
fn copy_range_sees_the_previous_dispatch() {
    let client = test_gpu_client();
    let words = hashed_words(1 << 20);
    let source = client.upload(&words).unwrap();
    let dispatched = client.alloc(source.bytes()).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    dispatch_copy_words(&client, &source, &dispatched, 64).unwrap();
    let dispatched_range = dispatched.whole();
    let target_range = target.whole();
    client.copy_range(dispatched_range, target_range).unwrap();
    let read = client.read::<u32>(&target).unwrap();

    assert_eq!(read, words);
}

#[test]
fn copy_range_moves_past_the_strided_grid() {
    let client = test_gpu_client();
    let words = hashed_words(PAST_GRID_WORDS + 1);
    let source = client.upload(&words).unwrap();
    let target = client.alloc(PAST_GRID_WORDS as u64 * WORD_BYTES).unwrap();

    let source_range = source.range(WORD_BYTES, target.bytes());
    let target_range = target.whole();
    client.copy_range(source_range, target_range).unwrap();
    let read = client.read::<u32>(&target).unwrap();

    assert_eq!(read, words[1..]);
}
