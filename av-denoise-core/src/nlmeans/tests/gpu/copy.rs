use cubecl::prelude::*;

use crate::engine::{BLOCK_1D, MAX_GRID_1D};
use crate::gpu::parity::{assert_same_bits, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, WORD_BYTES};
use crate::nl4d::grain::consts::CHUNK_FRAMES;
use crate::nl4d::grain::snapshot::colour_frame_len;
use crate::nlmeans::kernels::gpu_copy;
use crate::noise::colour::{COLOUR_CELLS, COLOUR_FIT_PLANE_WORDS};
use crate::noise::{READING_AVDS_WORDS, READING_SIGMA, READING_SIGMA_LOW, READING_WORDS};
use crate::testing::test_gpu_client;

/// Width and height of each frame-sized copy case.
const COPY_SIZES: [(u32, u32); 2] = [(1920, 1080), (641, 359)];

/// Slots in the frame ring, as a temporal radius of 2 sizes it.
const RING_FRAMES: usize = 5;

/// Slots the look-ahead holds in the test cases.
const HELD_FRAMES: usize = 3;

/// Records in the noise reading history the snapshot keeps from.
const HISTORY_SLOTS: usize = 8;

/// The history record the snapshot keeps.
const KEEP_HISTORY_SLOT: usize = 5;

/// The ring slot the snapshot keeps into.
const KEEP_RING_SLOT: usize = 3;

const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// Where a copy writes.
#[derive(Debug, Clone, Copy)]
enum CopyTarget {
    /// Into the source buffer itself, which CubeCL binds twice.
    InPlace,
    /// Into a separate buffer.
    Separate {
        /// Values in the target buffer.
        len: usize,
    },
}

/// A copy of one slot of a ring into one slot of another ring with the same slot size.
struct RingCopy {
    /// Values in one slot of either ring.
    slot_len: usize,
    /// Slots in the source ring.
    source_slots: usize,
    /// The source slot copied.
    source_slot: usize,
    /// Slots in the target ring.
    target_slots: usize,
    /// The target slot written.
    target_slot: usize,
}

/// One production `gpu_copy` call, counted in values.
#[derive(Debug, Clone, Copy)]
struct CopyShape {
    /// Values in the source buffer.
    source_len: usize,
    /// The buffer the copy writes.
    target: CopyTarget,
    /// The first source value copied.
    source_offset: usize,
    /// The first target value written.
    target_offset: usize,
    /// The values copied.
    length: usize,
}

impl RingCopy {
    fn shape(&self) -> CopyShape {
        CopyShape {
            source_len: self.source_slots * self.slot_len,
            target: CopyTarget::Separate {
                len: self.target_slots * self.slot_len,
            },
            source_offset: self.source_slot * self.slot_len,
            target_offset: self.target_slot * self.slot_len,
            length: self.slot_len,
        }
    }
}

/// A copy from slot `source_slot` into slot `target_slot` within one ring of `slot_len` values
/// per slot.
fn in_place_copy(slot_len: usize, source_slot: usize, target_slot: usize) -> CopyShape {
    CopyShape {
        source_len: RING_FRAMES * slot_len,
        target: CopyTarget::InPlace,
        source_offset: source_slot * slot_len,
        target_offset: target_slot * slot_len,
        length: slot_len,
    }
}

/// One frame shape a copy case runs.
struct FrameCase {
    /// Names the size and channel count in failure messages.
    label: String,
    /// Pixels in one frame.
    pixels: usize,
    /// The number of interleaved channels, 1 for luma or 2 for chroma.
    channels: usize,
}

impl FrameCase {
    /// Every size of [COPY_SIZES] at one and at two channels.
    fn all() -> Vec<FrameCase> {
        let mut cases = Vec::with_capacity(COPY_SIZES.len() * 2);

        for (width, height) in COPY_SIZES {
            for channels in [1, 2] {
                cases.push(FrameCase {
                    label: format!("{width}x{height}_c{channels}"),
                    pixels: (width * height) as usize,
                    channels,
                });
            }
        }

        cases
    }

    /// Values in one interleaved frame.
    fn frame_len(&self) -> usize {
        self.pixels * self.channels
    }
}

/// `count` hashed values between 0 and 1.
fn hashed_values(count: usize, seed: u32) -> Vec<f32> {
    (0..count as u32)
        .map(|index| {
            let hash = (index ^ seed).wrapping_mul(GOLDEN_RATIO_HASH);
            let top_bits = hash >> 8;
            top_bits as f32 / (1 << 24) as f32
        })
        .collect()
}

/// Runs `shape` through CubeCL's `gpu_copy` on the production grid and reads the written buffer.
fn run_cubecl(shape: CopyShape, source_values: &[f32], target_values: &[f32]) -> Vec<f32> {
    let client = cubecl_client();
    let length = shape.length as u32;
    let grid = length.div_ceil(BLOCK_1D).min(MAX_GRID_1D);
    let total_threads = grid * BLOCK_1D;
    let cube_count = CubeCount::new_1d(grid);
    let cube_dim = CubeDim::new_1d(BLOCK_1D);

    let source_bytes = f32::as_bytes(source_values);
    let source = client.create_from_slice(source_bytes);
    let (target, target_len) = match shape.target {
        CopyTarget::InPlace => (source.clone(), shape.source_len),
        CopyTarget::Separate { len } => {
            let target_bytes = f32::as_bytes(target_values);
            let target = client.create_from_slice(target_bytes);
            (target, len)
        },
    };

    unsafe {
        let source_arg = BufferArg::from_raw_parts(source.clone(), shape.source_len);
        let target_arg = BufferArg::from_raw_parts(target.clone(), target_len);

        gpu_copy::launch_unchecked(
            &client,
            cube_count,
            cube_dim,
            source_arg,
            target_arg,
            shape.source_offset as u32,
            shape.target_offset as u32,
            length,
            total_threads,
        );
    }

    read_cubecl(&client, target)
}

/// Runs `shape` through [GpuClient::copy_range] and reads the written buffer.
fn run_rust_gpu(
    client: &GpuClient,
    shape: CopyShape,
    source_values: &[f32],
    target_values: &[f32],
) -> Vec<f32> {
    let source = client.upload(source_values).unwrap();
    let target = match shape.target {
        CopyTarget::InPlace => source.clone(),
        CopyTarget::Separate { .. } => client.upload(target_values).unwrap(),
    };

    let bytes = shape.length as u64 * WORD_BYTES;
    let source_offset = shape.source_offset as u64 * WORD_BYTES;
    let target_offset = shape.target_offset as u64 * WORD_BYTES;
    let source_range = source.range(source_offset, bytes);
    let target_range = target.range(target_offset, bytes);
    client.copy_range(source_range, target_range).unwrap();

    client.read::<f32>(&target).unwrap()
}

/// Checks `shape` writes the same bits on both backends, untouched values included.
fn check_copy_parity(client: &GpuClient, label: &str, shape: CopyShape) {
    let source_values = hashed_values(shape.source_len, 1);
    let target_values = match shape.target {
        CopyTarget::InPlace => Vec::new(),
        CopyTarget::Separate { len } => hashed_values(len, 2),
    };

    let expected = run_cubecl(shape, &source_values, &target_values);
    let got = run_rust_gpu(client, shape, &source_values, &target_values);

    assert_same_bits(label, &expected, &got);
}

#[test]
fn ring_slot_copy_matches_cubecl() {
    let client = test_gpu_client();

    for case in FrameCase::all() {
        let copy = RingCopy {
            slot_len: case.frame_len(),
            source_slots: HELD_FRAMES,
            source_slot: 1,
            target_slots: RING_FRAMES,
            target_slot: 3,
        };
        let shape = copy.shape();
        check_copy_parity(&client, &case.label, shape);
    }
}

#[test]
fn copy_last_frame_matches_cubecl() {
    let client = test_gpu_client();

    for case in FrameCase::all() {
        let frame_len = case.frame_len();

        let adjacent = in_place_copy(frame_len, 1, 2);
        let adjacent_label = format!("{} slot 1 into 2", case.label);
        check_copy_parity(&client, &adjacent_label, adjacent);

        let wrapped = in_place_copy(frame_len, RING_FRAMES - 1, 0);
        let wrapped_label = format!("{} last slot into 0", case.label);
        check_copy_parity(&client, &wrapped_label, wrapped);
    }
}

#[test]
fn motion_centre_copy_matches_cubecl() {
    let client = test_gpu_client();

    for case in FrameCase::all() {
        let copy = RingCopy {
            slot_len: case.frame_len(),
            source_slots: RING_FRAMES,
            source_slot: 2,
            target_slots: RING_FRAMES,
            target_slot: 2,
        };
        let shape = copy.shape();
        check_copy_parity(&client, &case.label, shape);
    }
}

#[test]
fn scene_store_plane_matches_cubecl() {
    let client = test_gpu_client();

    for case in FrameCase::all() {
        let frame_len = case.frame_len();
        let shape = CopyShape {
            source_len: HELD_FRAMES * frame_len,
            target: CopyTarget::Separate { len: case.pixels },
            source_offset: 2 * frame_len,
            target_offset: 0,
            length: case.pixels,
        };
        check_copy_parity(&client, &case.label, shape);
    }
}

#[test]
fn nl4d_snapshot_copy_matches_cubecl() {
    let client = test_gpu_client();
    let chunk_frames = CHUNK_FRAMES as usize;
    let slot_lengths = [
        ("noise", READING_AVDS_WORDS as usize),
        ("colour_luma", colour_frame_len(1)),
        ("colour_chroma", colour_frame_len(2)),
    ];

    for (label, slot_len) in slot_lengths {
        let copy = RingCopy {
            slot_len,
            source_slots: RING_FRAMES,
            source_slot: 3,
            target_slots: chunk_frames,
            target_slot: 7,
        };
        let shape = copy.shape();
        check_copy_parity(&client, label, shape);
    }
}

#[test]
fn nl4d_snapshot_keep_matches_cubecl() {
    let client = test_gpu_client();
    let reading_words = READING_WORDS as usize;
    let avds_words = READING_AVDS_WORDS as usize;
    let noise_ring_len = RING_FRAMES * avds_words;
    let noise_slot_start = KEEP_RING_SLOT * avds_words;

    let noise = CopyShape {
        source_len: HISTORY_SLOTS * reading_words,
        target: CopyTarget::Separate { len: noise_ring_len },
        source_offset: KEEP_HISTORY_SLOT * reading_words,
        target_offset: noise_slot_start,
        length: avds_words,
    };
    let sigma = CopyShape {
        source_len: 1,
        target: CopyTarget::Separate { len: noise_ring_len },
        source_offset: 0,
        target_offset: noise_slot_start + READING_SIGMA as usize,
        length: 1,
    };
    let sigma_low = CopyShape {
        target_offset: noise_slot_start + READING_SIGMA_LOW as usize,
        ..sigma
    };

    let cells = COLOUR_CELLS as usize;
    let header_len = COLOUR_FIT_PLANE_WORDS as usize;
    let planes = 2;
    let plane = 1;
    let frame_len = colour_frame_len(planes as u32);
    let plane_len = 2 * cells + header_len;
    let plane_start = KEEP_RING_SLOT * frame_len + plane * plane_len;
    let colour_ring_len = RING_FRAMES * frame_len;

    let table = CopyShape {
        source_len: planes * cells,
        target: CopyTarget::Separate { len: colour_ring_len },
        source_offset: plane * cells,
        target_offset: plane_start,
        length: cells,
    };
    let gains = CopyShape {
        target_offset: plane_start + cells,
        ..table
    };
    let header = CopyShape {
        source_len: planes * header_len,
        target: CopyTarget::Separate { len: colour_ring_len },
        source_offset: plane * header_len,
        target_offset: plane_start + 2 * cells,
        length: header_len,
    };

    let shapes = [
        ("noise", noise),
        ("sigma", sigma),
        ("sigma_low", sigma_low),
        ("colour_table", table),
        ("colour_gains", gains),
        ("colour_header", header),
    ];
    for (label, shape) in shapes {
        check_copy_parity(&client, label, shape);
    }
}
