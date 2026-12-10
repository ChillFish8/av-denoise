use cubecl::prelude::*;

use super::{
    NoiseParityCase,
    assert_field_parity,
    assert_same_bits,
    cubecl_client,
    device_align,
    read_cubecl,
};
use crate::engine::align::StorageAlign;
use crate::gpu::parity::{FieldBound, assert_fma_field_parity};
use crate::gpu::{BufferRange, GpuApi, GpuBuffer, GpuClient, GpuError};
use crate::noise::gpu::FrameGeometry;
use crate::noise::gpu::temporal::{MotionFieldShape, StatsSlots, run_temporal_noise_stats};
use crate::noise::temporal::{
    BLOCK_MOVED_LANE,
    StatsMotion,
    TEMPORAL_NOISE_BLOCK,
    TemporalStatsCtx,
    run_temporal_noise_stats as run_cubecl_temporal_noise_stats,
    temporal_stats_buf_bytes,
    temporal_stats_record_len,
    temporal_stats_slot_len,
    temporal_stats_slot_stride_bytes,
    texture_lane,
};
use crate::noise::tests::reference::host_temporal_noise_stats;
use crate::noise::tests::stats::{
    DECOY_VECTOR,
    DecoyField,
    MotionGrid,
    StatsFrames,
    check_a_zero_field_reads_the_plain_frame_difference,
    check_compensated_stats_cancel_a_known_pan,
    check_covering_block_rule_picks_the_origin_block,
    check_each_channel_texture_lane_reads_its_own_cell_energy,
    check_gain_limit_splits_blocks_either_side_of_it,
    check_moved_lane_flags_non_zero_vectors,
    check_noise_fitted_vector_keeps_the_zero_vector_residual,
    check_off_frame_displacement_zeroes_the_record,
    check_texture_lane_reads_mean_cell_energy,
};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::hashed_unit;

/// Frames in each test ring.
const RING_FRAMES: u32 = 4;

/// The slot pairs each parity case measures, including a wrapped pair and the last slot.
const PARITY_SLOTS: [StatsSlots; 3] = [
    StatsSlots { new: 1, prev: 0 },
    StatsSlots { new: 0, prev: 3 },
    StatsSlots {
        new: RING_FRAMES - 1,
        prev: RING_FRAMES - 2,
    },
];

/// How far the texture of [panning_ring] moves between neighbouring slots.
const PAN: [u32; 2] = [2, 1];

/// The peak to peak amplitude of the noise over the texture of [panning_ring].
const NOISE_AMPLITUDE: f32 = 0.05;

/// The motion grid step of the compensated parity field.
const FIELD_STEP: u32 = 8;

/// The vectors the compensated parity field picks from.
///
/// They hold the zero vector, the pans between the parity slot pairs, a vector the gain check
/// rejects, one that leaves the frame at the edges and one with no match in the frame.
const FIELD_VECTORS: [[i32; 2]; 6] = [[0, 0], [2, 1], [-6, -3], [1, 0], [37, -5], [5000, 0]];

/// The vectors ahead of the compensated grid in its field, so a launch that ignores the offset
/// reads them.
const FIELD_DECOYS: usize = 3;

/// The value every stats word holds before a dispatch.
const STATS_FILL: f32 = -7.0;

/// The bound on a texture lane against the host reference, 2^-21 relative.
///
/// It is the smallest power of two at least four times the largest gap between the kernel and the
/// host, 1.19e-7.
const TEXTURE_RECIPROCAL_BOUND: FieldBound = FieldBound::relative(4.768_371_6e-7);

/// A motion field and the shape the stats kernel reads it with.
struct TestField {
    /// The vector pairs, behind any decoys.
    vectors: Vec<i32>,
    /// Where the grid starts in `vectors` and how its blocks span the frame.
    shape: MotionFieldShape,
    /// Whether the field is a grid of vectors rather than the still field.
    compensated: bool,
}

impl TestField {
    fn still() -> TestField {
        TestField {
            vectors: vec![0, 0],
            shape: MotionFieldShape::STILL,
            compensated: false,
        }
    }

    /// A [FIELD_STEP] grid over `case` mixing every vector of [FIELD_VECTORS], behind decoys.
    fn compensated(case: NoiseParityCase) -> TestField {
        let blocks_x = case.width.div_ceil(FIELD_STEP);
        let blocks_y = case.height.div_ceil(FIELD_STEP);
        let mut vectors = DECOY_VECTOR.repeat(FIELD_DECOYS);
        let offset = vectors.len() as u32;

        for row in 0..blocks_y {
            for col in 0..blocks_x {
                // A noise block reads every second motion block, so the pick halves first.
                let pick = (col / 2 * 7 + row / 2 * 13) as usize % FIELD_VECTORS.len();
                vectors.extend_from_slice(&FIELD_VECTORS[pick]);
            }
        }

        let shape = MotionFieldShape {
            offset,
            step: FIELD_STEP,
            blocks_x,
            blocks_y,
        };
        TestField {
            vectors,
            shape,
            compensated: true,
        }
    }

    fn cases(case: NoiseParityCase) -> [(&'static str, TestField); 2] {
        let still = TestField::still();
        let compensated = TestField::compensated(case);
        [("still", still), ("compensated", compensated)]
    }
}

/// A ring whose slot `s` shows one hashed texture panned by `s` times [PAN], plus hashed noise.
fn panning_ring(case: NoiseParityCase) -> Vec<f32> {
    let channels = case.channels;
    let field_width = case.width + PAN[0] * RING_FRAMES;
    let samples = case.pixels() * (RING_FRAMES * channels) as usize;
    let mut ring = Vec::with_capacity(samples);

    for slot in 0..RING_FRAMES {
        for y in 0..case.height {
            for x in 0..case.width {
                let field_x = x + PAN[0] * slot;
                let field_y = y + PAN[1] * slot;
                let texel = field_y * field_width + field_x;

                for channel in 0..channels {
                    let texture = hashed_unit(texel * channels + channel, 11);
                    let sample = ring.len() as u32;
                    let noise = (hashed_unit(sample, 29) - 0.5) * NOISE_AMPLITUDE;
                    ring.push(texture + noise);
                }
            }
        }
    }

    ring
}

/// The bytes of one ring slot's stats, without padding.
fn slot_bytes(case: NoiseParityCase) -> u64 {
    let slot_len = temporal_stats_slot_len(case.width, case.height, case.channels);
    (slot_len * size_of::<f32>()) as u64
}

/// The view of `slot` in a stats ring of `case` on the rust-gpu client.
fn slot_range<'a>(
    stats: &'a GpuBuffer,
    case: NoiseParityCase,
    slot: u32,
    align: StorageAlign,
) -> BufferRange<'a> {
    let stride = temporal_stats_slot_stride_bytes(case.width, case.height, case.channels, align);
    let slot_offset = u64::from(slot) * stride;
    let bytes = slot_bytes(case);

    stats.range(slot_offset, bytes)
}

fn stats_fill(case: NoiseParityCase, align: StorageAlign) -> Vec<f32> {
    let bytes = temporal_stats_buf_bytes(case.width, case.height, case.channels, RING_FRAMES, align);
    vec![STATS_FILL; bytes / size_of::<f32>()]
}

fn cubecl_stats(
    client: &Client,
    case: NoiseParityCase,
    ring: &[f32],
    field: &TestField,
    slots: StatsSlots,
    align: StorageAlign,
) -> Vec<f32> {
    let ring_bytes = f32::as_bytes(ring);
    let input = client.create_from_slice(ring_bytes);
    let fill = stats_fill(case, align);
    let fill_bytes = f32::as_bytes(&fill);
    let stats = client.create_from_slice(fill_bytes);
    let field_bytes = i32::as_bytes(&field.vectors);
    let mv_field = client.create_from_slice(field_bytes);

    let motion = StatsMotion {
        mv_field: &mv_field,
        mv_len: field.vectors.len(),
        mv_offset: field.shape.offset,
        step: field.shape.step,
        blocks_x: field.shape.blocks_x,
        blocks_y: field.shape.blocks_y,
    };
    let ctx = TemporalStatsCtx {
        width: case.width,
        height: case.height,
        channels: case.channels,
        frame_count: RING_FRAMES,
        slot_new: slots.new,
        slot_prev: slots.prev,
        input_buf: &input,
        stats_buf: &stats,
        align,
        motion,
    };
    run_cubecl_temporal_noise_stats(client, &ctx).expect("the stats queue");

    read_cubecl(client, stats)
}

fn rust_gpu_stats(
    client: &GpuClient,
    case: NoiseParityCase,
    ring: &[f32],
    field: &TestField,
    slots: StatsSlots,
    align: StorageAlign,
) -> Vec<f32> {
    let input = client.upload(ring).expect("upload the ring");
    let fill = stats_fill(case, align);
    let stats = client.upload(&fill).expect("upload the stats");
    let mv_field = client.upload(&field.vectors).expect("upload the field");
    let slot = slot_range(&stats, case, slots.new, align);
    let geometry = case.geometry();

    let queued = run_temporal_noise_stats(
        client,
        &input,
        &mv_field,
        slot,
        geometry,
        case.channels,
        field.shape,
        slots,
    );
    queued.expect("the stats queue");

    client.read(&stats).expect("read the stats")
}

/// Compares slot `slot` of two stats rings record by record, and every word around it exactly.
fn assert_ring_parity(
    api: GpuApi,
    label: &str,
    case: NoiseParityCase,
    rings: (&[f32], &[f32]),
    slot: u32,
    align: StorageAlign,
) {
    let (expected, got) = rings;
    assert_eq!(expected.len(), got.len(), "{label}: the ring lengths differ");

    let stride = temporal_stats_slot_stride_bytes(case.width, case.height, case.channels, align);
    let start = slot as usize * stride as usize / size_of::<f32>();
    let end = start + temporal_stats_slot_len(case.width, case.height, case.channels);
    let record_len = temporal_stats_record_len(case.channels);

    let before_label = format!("{label} before the slot");
    let after_label = format!("{label} after the slot");
    assert_same_bits(&before_label, &expected[..start], &got[..start]);
    assert_same_bits(&after_label, &expected[end..], &got[end..]);
    assert_field_parity(api, label, &expected[start..end], &got[start..end], record_len);
}

/// Panics unless slot `slot` of a stats ring holds a followed, a kept and a zeroed record.
fn assert_every_path(label: &str, case: NoiseParityCase, stats: &[f32], slot: u32, align: StorageAlign) {
    let stride = temporal_stats_slot_stride_bytes(case.width, case.height, case.channels, align);
    let start = slot as usize * stride as usize / size_of::<f32>();
    let end = start + temporal_stats_slot_len(case.width, case.height, case.channels);
    let record_len = temporal_stats_record_len(case.channels) as usize;
    let moved_lane = (2 * case.channels + BLOCK_MOVED_LANE) as usize;

    let mut followed = 0;
    let mut kept = 0;
    let mut zeroed = 0;
    for record in stats[start..end].chunks(record_len) {
        if record.iter().all(|&value| value == 0.0) {
            zeroed += 1;
        } else if record[moved_lane] == 1.0 {
            followed += 1;
        } else {
            kept += 1;
        }
    }

    let counts = format!("{followed} followed, {kept} kept, {zeroed} zeroed");
    assert!(
        followed > 0 && kept > 0 && zeroed > 0,
        "{label} misses a path: {counts}"
    );
}

/// Runs the rust-gpu kernel on `frames` and reads slot 1's records back.
fn run_stats_on_rust_gpu(frames: &StatsFrames, motion: Option<&MotionGrid>) -> Vec<f32> {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: frames.width,
        height: frames.height,
        channels: frames.channels,
    };
    let align = device_align(&gpu);
    let stride = temporal_stats_slot_stride_bytes(case.width, case.height, case.channels, align);

    let mut ring = frames.previous.clone();
    ring.extend_from_slice(&frames.new);
    let input = gpu.upload(&ring).expect("upload the ring");
    let fill = vec![STATS_FILL; 2 * stride as usize / size_of::<f32>()];
    let stats = gpu.upload(&fill).expect("upload the stats");

    let field = DecoyField::new(frames, motion);
    let mv_field = gpu.upload(&field.vectors).expect("upload the field");
    let shape = MotionFieldShape {
        offset: field.offset,
        step: field.step,
        blocks_x: field.blocks_x,
        blocks_y: field.blocks_y,
    };
    let slots = StatsSlots { new: 1, prev: 0 };
    let slot = slot_range(&stats, case, 1, align);
    let geometry = case.geometry();

    let queued = run_temporal_noise_stats(
        &gpu,
        &input,
        &mv_field,
        slot,
        geometry,
        case.channels,
        shape,
        slots,
    );
    queued.expect("the stats queue");

    let words: Vec<f32> = gpu.read(&stats).expect("read the stats");
    let start = stride as usize / size_of::<f32>();
    let end = start + temporal_stats_slot_len(case.width, case.height, case.channels);
    words[start..end].to_vec()
}

/// Queues the stats of a 64x64 luma ring of two frames into `stats` and returns the result.
fn queue_small(
    gpu: &GpuClient,
    stats: BufferRange<'_>,
    channels: u32,
    field: &TestField,
    slots: StatsSlots,
) -> Result<(), GpuError> {
    let case = NoiseParityCase {
        width: 64,
        height: 64,
        channels: 1,
    };
    let ring = case.noisy_ring(2, 3);
    let input = gpu.upload(&ring).expect("upload the ring");
    let mv_field = gpu.upload(&field.vectors).expect("upload the field");
    let geometry = case.geometry();

    run_temporal_noise_stats(
        gpu,
        &input,
        &mv_field,
        stats,
        geometry,
        channels,
        field.shape,
        slots,
    )
}

#[test]
fn temporal_noise_stats_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();
    let align = StorageAlign::from_client(&cubecl);

    for case in NoiseParityCase::all() {
        let ring = panning_ring(case);

        for (field_name, field) in TestField::cases(case) {
            for slots in PARITY_SLOTS {
                let expected = cubecl_stats(&cubecl, case, &ring, &field, slots, align);
                let got = rust_gpu_stats(&gpu, case, &ring, &field, slots, align);

                let label = format!("{case:?} {field_name} field, {slots:?}");
                let rings = (expected.as_slice(), got.as_slice());
                assert_ring_parity(api, &label, case, rings, slots.new, align);

                let many_blocks = case.width > TEMPORAL_NOISE_BLOCK;
                if many_blocks & field.compensated {
                    assert_every_path(&label, case, &expected, slots.new, align);
                }
            }
        }
    }
}

/// The texture lanes are bounded by [TEXTURE_RECIPROCAL_BOUND] since the driver's reciprocal in the
/// kernel's divide is not exact. Every other lane matches bit for bit.
#[test]
fn temporal_noise_stats_matches_the_host_reference_on_rust_gpu() {
    let gpu = test_gpu_client();
    let api = gpu.api();
    let still = TestField::still();
    let slots = StatsSlots { new: 1, prev: 0 };

    for case in NoiseParityCase::all() {
        let ring = case.noisy_ring(2, case.channels + 5);
        let expected = host_temporal_noise_stats(
            &ring,
            case.width,
            case.height,
            case.channels,
            slots.new,
            slots.prev,
        );

        let input = gpu.upload(&ring).expect("upload the ring");
        let fill = vec![STATS_FILL; expected.len()];
        let stats = gpu.upload(&fill).expect("upload the stats");
        let mv_field = gpu.upload(&still.vectors).expect("upload the field");
        let stats_range = stats.whole();
        let geometry = case.geometry();
        let queued = run_temporal_noise_stats(
            &gpu,
            &input,
            &mv_field,
            stats_range,
            geometry,
            case.channels,
            still.shape,
            slots,
        );
        queued.expect("the stats queue");

        let got: Vec<f32> = gpu.read(&stats).expect("read the stats");
        let label = format!("{case:?}");
        let bounds = host_reference_bounds(case.channels);
        assert_fma_field_parity(api, &label, &expected, &got, &bounds);
    }
}

/// The bound on each lane of a record when the host reference stands in for the kernel.
///
/// The kernel divides each texture by its pair count through the driver's reciprocal, which sits an
/// ULP off the host's exact divide. The texture lanes take a bound, and every other lane is exact.
fn host_reference_bounds(channels: u32) -> Vec<FieldBound> {
    let record_len = temporal_stats_record_len(channels) as usize;
    let mut bounds = vec![FieldBound::EXACT; record_len];

    for channel in 0..channels {
        let lane = texture_lane(channels, channel);
        bounds[lane as usize] = TEXTURE_RECIPROCAL_BOUND;
    }

    bounds
}

#[test]
fn the_last_slot_of_an_unpadded_ring_ends_at_the_buffer_end_on_rust_gpu() {
    let gpu = test_gpu_client();
    let align = device_align(&gpu);
    // 40 by 23 blocks of 32-byte records fill whole 256-byte steps, so every storage alignment up to
    // 256 leaves the slots unpadded.
    let case = NoiseParityCase {
        width: 625,
        height: 359,
        channels: 2,
    };
    let slots = PARITY_SLOTS[2];
    let ring = panning_ring(case);
    let field = TestField::compensated(case);
    let slot_len = temporal_stats_slot_len(case.width, case.height, case.channels);
    let stride = temporal_stats_slot_stride_bytes(case.width, case.height, case.channels, align);
    let slot_start = slots.new as usize * stride as usize / size_of::<f32>();

    let in_ring = rust_gpu_stats(&gpu, case, &ring, &field, slots, align);
    assert_eq!(
        slot_start + slot_len,
        in_ring.len(),
        "the last slot ends at the buffer end"
    );

    let input = gpu.upload(&ring).expect("upload the ring");
    let fill = vec![STATS_FILL; slot_len];
    let alone = gpu.upload(&fill).expect("upload the stats");
    let mv_field = gpu.upload(&field.vectors).expect("upload the field");
    let alone_range = alone.whole();
    let geometry = case.geometry();
    let queued = run_temporal_noise_stats(
        &gpu,
        &input,
        &mv_field,
        alone_range,
        geometry,
        case.channels,
        field.shape,
        slots,
    );
    queued.expect("the stats queue");

    let expected: Vec<f32> = gpu.read(&alone).expect("read the stats");
    let before_slot = in_ring[..slot_start].iter().all(|&value| value == STATS_FILL);
    assert!(before_slot, "a word before the last slot changed");
    assert_eq!(in_ring[slot_start..], expected[..]);
}

#[test]
fn compensated_stats_cancel_a_known_pan_on_rust_gpu() {
    check_compensated_stats_cancel_a_known_pan(run_stats_on_rust_gpu);
}

#[test]
fn a_zero_field_reads_the_plain_frame_difference_on_rust_gpu() {
    check_a_zero_field_reads_the_plain_frame_difference(run_stats_on_rust_gpu);
}

#[test]
fn off_frame_displacement_zeroes_the_record_on_rust_gpu() {
    check_off_frame_displacement_zeroes_the_record(run_stats_on_rust_gpu);
}

#[test]
fn texture_lane_reads_mean_cell_energy_on_rust_gpu() {
    check_texture_lane_reads_mean_cell_energy(run_stats_on_rust_gpu);
}

#[test]
fn each_channel_texture_lane_reads_its_own_cell_energy_on_rust_gpu() {
    check_each_channel_texture_lane_reads_its_own_cell_energy(run_stats_on_rust_gpu);
}

#[test]
fn moved_lane_flags_non_zero_vectors_on_rust_gpu() {
    check_moved_lane_flags_non_zero_vectors(run_stats_on_rust_gpu);
}

#[test]
fn covering_block_rule_picks_the_origin_block_on_rust_gpu() {
    check_covering_block_rule_picks_the_origin_block(run_stats_on_rust_gpu);
}

#[test]
fn noise_fitted_vector_keeps_the_zero_vector_residual_on_rust_gpu() {
    check_noise_fitted_vector_keeps_the_zero_vector_residual(run_stats_on_rust_gpu);
}

#[test]
fn gain_limit_splits_blocks_either_side_of_it_on_rust_gpu() {
    check_gain_limit_splits_blocks_either_side_of_it(run_stats_on_rust_gpu);
}

#[test]
fn a_zero_motion_step_or_block_count_is_refused() {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: 64,
        height: 64,
        channels: 1,
    };
    let bytes = slot_bytes(case);
    let stats = gpu.alloc(bytes).expect("allocate the stats");
    let slots = StatsSlots { new: 1, prev: 0 };
    let stats_range = stats.whole();
    let still = MotionFieldShape::STILL;
    let shapes = [
        MotionFieldShape { step: 0, ..still },
        MotionFieldShape { blocks_x: 0, ..still },
        MotionFieldShape { blocks_y: 0, ..still },
    ];

    for shape in shapes {
        let mut field = TestField::still();
        field.shape = shape;

        let refused = queue_small(&gpu, stats_range, case.channels, &field, slots);
        assert!(
            matches!(refused, Err(GpuError::LaunchMismatch { .. })),
            "{shape:?} gave {refused:?}"
        );
    }
}

#[test]
fn an_empty_frame_writes_no_stats() {
    let gpu = test_gpu_client();
    let input = gpu.upload(&[0.5_f32; 16]).expect("upload the ring");
    let fill = [STATS_FILL; 16];
    let stats = gpu.upload(&fill).expect("upload the stats");
    let still = TestField::still();
    let mv_field = gpu.upload(&still.vectors).expect("upload the field");
    let slots = StatsSlots { new: 1, prev: 0 };
    let stats_range = stats.whole();

    for geometry in [
        FrameGeometry { width: 0, height: 8 },
        FrameGeometry { width: 8, height: 0 },
    ] {
        let queued = run_temporal_noise_stats(
            &gpu,
            &input,
            &mv_field,
            stats_range,
            geometry,
            1,
            still.shape,
            slots,
        );
        queued.expect("an empty frame queues");
    }

    let kept: Vec<f32> = gpu.read(&stats).expect("read the stats");
    assert_eq!(kept, fill);
}

#[test]
fn a_channel_count_past_two_is_refused() {
    let gpu = test_gpu_client();
    let stats = gpu.alloc(4096).expect("allocate the stats");
    let still = TestField::still();
    let slots = StatsSlots { new: 1, prev: 0 };

    let stats_range = stats.whole();

    let refused = queue_small(&gpu, stats_range, 3, &still, slots);
    assert!(
        matches!(refused, Err(GpuError::ChannelCount { channels: 3, .. })),
        "three channels gave {refused:?}"
    );
}

#[test]
fn stats_short_of_one_record_per_block_are_refused() {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: 64,
        height: 64,
        channels: 1,
    };
    let full_bytes = slot_bytes(case);
    let short_bytes = full_bytes - size_of::<f32>() as u64;
    let stats = gpu.alloc(short_bytes).expect("allocate the stats");
    let still = TestField::still();
    let slots = StatsSlots { new: 1, prev: 0 };
    let stats_range = stats.whole();

    let refused = queue_small(&gpu, stats_range, case.channels, &still, slots);
    assert!(
        matches!(refused, Err(GpuError::LaunchMismatch { .. })),
        "short stats gave {refused:?}"
    );
}

#[test]
fn a_field_short_of_its_grid_is_refused() {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: 64,
        height: 64,
        channels: 1,
    };
    let bytes = slot_bytes(case);
    let stats = gpu.alloc(bytes).expect("allocate the stats");
    let mut field = TestField::compensated(case);
    field.shape.offset += 2;
    let slots = StatsSlots { new: 1, prev: 0 };
    let stats_range = stats.whole();

    let refused = queue_small(&gpu, stats_range, case.channels, &field, slots);
    assert!(
        matches!(refused, Err(GpuError::BindingRange { .. })),
        "a field past its end gave {refused:?}"
    );
}

#[test]
fn a_slot_past_the_input_ring_is_refused() {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: 64,
        height: 64,
        channels: 1,
    };
    let bytes = slot_bytes(case);
    let stats = gpu.alloc(bytes).expect("allocate the stats");
    let still = TestField::still();
    let stats_range = stats.whole();

    for slots in [StatsSlots { new: 2, prev: 0 }, StatsSlots { new: 1, prev: 2 }] {
        let refused = queue_small(&gpu, stats_range, case.channels, &still, slots);
        assert!(
            matches!(refused, Err(GpuError::BindingRange { .. })),
            "{slots:?} past a two frame ring gave {refused:?}"
        );
    }
}
