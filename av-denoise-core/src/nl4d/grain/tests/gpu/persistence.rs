use cubecl::prelude::*;

use super::{GRAIN_PARITY_SIZES, sizes_with_four_k};
use crate::gpu::parity::{
    FieldBound,
    assert_field_parity,
    assert_fma_field_parity,
    cubecl_client,
    read_cubecl,
};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::nl4d::gpu::persistence::{
    GpuPersistChannel,
    GpuPersistPlan,
    GpuPersistTarget,
    GpuProjectFrame,
    persist_blocks,
    run_grain_persist,
    run_grain_persist_reduce,
    run_grain_persistence,
    run_grain_project,
};
use crate::nl4d::grain::GrainGeometry;
use crate::nl4d::grain::consts::{
    CELL,
    FRAME_RECORD_LEN,
    HISTORY_ENTRY_LEN,
    HISTORY_FRAMES,
    LAG_RECORD_LEN,
    PERSISTENCE_LAGS,
    PROJECTIONS,
    REDUCE_THREADS,
};
use crate::nl4d::grain::persistence::{pattern_words, persistence_partials_len};
use crate::nl4d::grain::tests::cases::{PersistCase, PersistOutput, Plane, ProjectCase, ProjectFrame};
use crate::nl4d::grain::tests::persistence::{
    GRAIN,
    check_projections_and_flags_match_the_mirror,
    check_sums_match_the_mirror_at_every_lag,
    check_the_luma_gate_reads_the_denoised_output,
    edged_output_on,
    frame_of,
    persist_on_cubecl,
    project_on_cubecl,
    unit_grain_on,
};
use crate::nl4d::kernels::grain_persist_reduce;
use crate::testing::test_gpu_client;

/// The history slot every parity projection and persist uses as the newest.
const PARITY_SLOT: u32 = 4;

/// How many of every eight parity history entries are flagged flat.
const FLAT_SHARE: u64 = 7;

/// The persist's auto sums.
///
/// CubeCL leaves its pair-of-squares Fma to the driver, so a driver may round it an ulp apart.
const AUTO_BOUND: FieldBound = FieldBound::with_floor(5.0e-7, 1.0e-9);

/// The bounds of one lag's sums, the cell count then the auto and cross sums.
const LAG_BOUNDS: [FieldBound; LAG_RECORD_LEN] = [FieldBound::EXACT, AUTO_BOUND, FieldBound::EXACT];

fn upload_read_only<T: bytemuck::Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client
        .upload_read_only(values)
        .expect("upload a read-only buffer")
}

fn upload<T: bytemuck::Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client.upload(values).expect("upload a buffer")
}

fn project_on_rust_gpu(case: &ProjectCase) -> Vec<f32> {
    let client = test_gpu_client();
    let plane = case.plane;
    let geometry = GrainGeometry {
        width: plane.width,
        height: plane.height,
        channels: case.channels,
        blocks_x: 1,
        blocks_y: 1,
        step: CELL,
        ring_frames: 1,
    };
    let plan = GpuPersistPlan {
        channel: case.channel,
        lags: PERSISTENCE_LAGS as u32,
        luma_band: case.luma_band,
        record_offset: 0,
    };
    let words = pattern_words();
    let patterns = upload_read_only(&client, &words);
    let zeros = vec![0.0f32; plane.history_len()];
    let history = upload(&client, &zeros);

    for frame in &case.frames {
        let input = upload_read_only(&client, &frame.source);
        let output = upload_read_only(&client, &frame.denoised);
        let project_frame = GpuProjectFrame {
            input: &input,
            output: &output,
            frame_slot: 0,
        };

        let queued = run_grain_project(
            &client,
            &geometry,
            &project_frame,
            &plan,
            &patterns,
            &history,
            frame.slot,
        );
        queued.expect("the projection queues");
    }

    client.read(&history).expect("read the history")
}

fn persist_on_rust_gpu(case: &PersistCase) -> PersistOutput {
    let client = test_gpu_client();
    let plane = case.plane;
    let cells = plane.cells() as u32;
    let blocks = persist_blocks(plane.width, plane.height);
    let partials_len = persistence_partials_len(plane.width, plane.height, case.lags as usize);
    let partials_fill = vec![f32::NAN; partials_len as usize];
    let zeros = vec![0.0f32; case.record_len];
    let history = upload_read_only(&client, &case.history);
    let partials = upload(&client, &partials_fill);
    let record = upload(&client, &zeros);

    let history_range = history.whole();
    let partials_range = partials.whole();
    let record_range = record.whole();
    let persisted = run_grain_persist(
        &client,
        history_range,
        partials_range,
        case.now_slot,
        cells,
        case.lags,
    );
    persisted.expect("the persist queues");

    let reduced = run_grain_persist_reduce(
        &client,
        partials_range,
        record_range,
        case.record_offset,
        blocks,
        case.lags,
    );
    reduced.expect("the persist reduce queues");

    let partials = client.read(&partials).expect("read the partials");
    let record = client.read(&record).expect("read the record");

    PersistOutput { partials, record }
}

#[test]
fn projections_and_flags_match_the_mirror_on_rust_gpu() {
    check_projections_and_flags_match_the_mirror(project_on_rust_gpu);
}

#[test]
fn the_luma_gate_reads_the_denoised_output_on_rust_gpu() {
    check_the_luma_gate_reads_the_denoised_output(project_on_rust_gpu);
}

#[test]
fn sums_match_the_mirror_at_every_lag_on_rust_gpu() {
    check_sums_match_the_mirror_at_every_lag(project_on_rust_gpu, persist_on_rust_gpu);
}

/// Places `first` on channel 0 and `second` on channel 1 of each pixel.
fn interleaved(first: &[f32], second: &[f32]) -> Vec<f32> {
    let pairs = first.iter().zip(second);

    pairs.flat_map(|(&first, &second)| [first, second]).collect()
}

/// One grainy frame over `plane` with a few edged denoised cells, on channel 1 of two when
/// `chroma`.
fn parity_project_case(plane: Plane, chroma: bool) -> ProjectCase {
    let grain = unit_grain_on(plane, 31);
    let source = frame_of(&[(&grain, GRAIN)]);
    let edged_cells = [(0, 0), (1, 1), (plane.cells_x() / 2, 0)];
    let denoised = edged_output_on(plane, &edged_cells);
    if !chroma {
        let frame = ProjectFrame {
            source,
            denoised,
            slot: PARITY_SLOT,
        };

        return ProjectCase {
            plane,
            channels: 1,
            channel: 0,
            luma_band: true,
            frames: vec![frame],
        };
    }

    let other_grain = unit_grain_on(plane, 37);
    let other = frame_of(&[(&other_grain, GRAIN)]);
    let flat = vec![0.5f32; plane.pixels()];
    let frame = ProjectFrame {
        source: interleaved(&other, &source),
        denoised: interleaved(&flat, &denoised),
        slot: PARITY_SLOT,
    };

    ProjectCase {
        plane,
        channels: 2,
        channel: 1,
        luma_band: false,
        frames: vec![frame],
    }
}

fn check_project_matches_cubecl(chroma: bool) {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in sizes_with_four_k() {
        let plane = Plane { width, height };
        let case = parity_project_case(plane, chroma);

        let expected = project_on_cubecl(&case);
        let got = project_on_rust_gpu(&case);

        let label = format!("{width}x{height} chroma {chroma}");
        assert_field_parity(api, &label, &expected, &got, HISTORY_ENTRY_LEN as u32);
    }
}

#[test]
fn project_matches_cubecl() {
    check_project_matches_cubecl(false);
}

#[test]
fn chroma_project_matches_cubecl() {
    check_project_matches_cubecl(true);
}

/// The next value of a 64-bit linear congruential sequence.
fn next_state(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6_364_136_223_846_793_005);
    *state = state.wrapping_add(1_442_695_040_888_963_407);

    *state >> 33
}

/// A uniform value between -0.1 and 0.1 from the sequence.
fn next_projection(state: &mut u64) -> f32 {
    let bits = next_state(state);
    let unit = bits as f32 / (1u64 << 31) as f32;

    (unit - 0.5) * 0.2
}

/// Every history slot of `plane` filled with spread projections, most cells flagged flat.
fn parity_history(plane: Plane) -> Vec<f32> {
    let entries = plane.cells() * HISTORY_FRAMES as usize;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut history = Vec::with_capacity(entries * HISTORY_ENTRY_LEN);

    for _ in 0..entries {
        for _ in 0..PROJECTIONS {
            let projection = next_projection(&mut state);
            history.push(projection);
        }

        let draw = next_state(&mut state) % 8;
        let flag = if draw < FLAT_SHARE { 1.0 } else { 0.0 };
        history.push(flag);
    }

    history
}

#[test]
fn persist_matches_cubecl() {
    let gpu = test_gpu_client();
    let api = gpu.api();
    let lags = PERSISTENCE_LAGS as u32;

    for (width, height) in GRAIN_PARITY_SIZES {
        let plane = Plane { width, height };
        let case = PersistCase {
            plane,
            history: parity_history(plane),
            now_slot: PARITY_SLOT,
            lags,
            record_offset: LAG_RECORD_LEN as u32,
            record_len: (lags as usize + 1) * LAG_RECORD_LEN,
        };

        let expected = persist_on_cubecl(&case);
        let got = persist_on_rust_gpu(&case);

        let label = format!("{width}x{height}");
        let partials_label = format!("{label} partials");
        let record_label = format!("{label} record");
        let expected_partials = &expected.partials;
        let got_partials = &got.partials;
        assert_fma_field_parity(api, &partials_label, expected_partials, got_partials, &LAG_BOUNDS);
        assert_fma_field_parity(api, &record_label, &expected.record, &got.record, &LAG_BOUNDS);
    }
}

/// Grainy frames over `plane`, the first half of each frame's grain held from frame to frame.
fn stream_frames(plane: Plane, count: u32) -> Vec<ProjectFrame> {
    let held = unit_grain_on(plane, 41);
    let flat = vec![0.5f32; plane.pixels()];

    (0..count)
        .map(|index| {
            let fresh = unit_grain_on(plane, 43 + u64::from(index));
            let source = frame_of(&[(&held, GRAIN), (&fresh, GRAIN)]);
            let slot = (PARITY_SLOT + index) % HISTORY_FRAMES;

            ProjectFrame {
                source,
                denoised: flat.clone(),
                slot,
            }
        })
        .collect()
}

/// Runs `frames` as one stream through the persistence wrapper, each frame into its own record.
fn persistence_stream_on_rust_gpu(plane: Plane, frames: &[ProjectFrame]) -> Vec<f32> {
    let client = test_gpu_client();
    let geometry = GrainGeometry {
        width: plane.width,
        height: plane.height,
        channels: 1,
        blocks_x: 1,
        blocks_y: 1,
        step: CELL,
        ring_frames: 1,
    };
    let lags = PERSISTENCE_LAGS as u32;
    let words = pattern_words();
    let history_zeros = vec![0.0f32; plane.history_len()];
    let partials_len = persistence_partials_len(plane.width, plane.height, PERSISTENCE_LAGS);
    let partials_fill = vec![f32::NAN; partials_len as usize];
    let record_zeros = vec![0.0f32; frames.len() * FRAME_RECORD_LEN];
    let patterns = upload_read_only(&client, &words);
    let history = upload(&client, &history_zeros);
    let partials = upload(&client, &partials_fill);
    let record = upload(&client, &record_zeros);
    let channel = GpuPersistChannel {
        plan: GpuPersistPlan {
            channel: 0,
            lags,
            luma_band: true,
            record_offset: 0,
        },
        history: &history,
        partials: &partials,
    };

    for (index, frame) in frames.iter().enumerate() {
        let input = upload_read_only(&client, &frame.source);
        let output = upload_read_only(&client, &frame.denoised);
        let project_frame = GpuProjectFrame {
            input: &input,
            output: &output,
            frame_slot: 0,
        };
        let target = GpuPersistTarget {
            frame_record: record.whole(),
            record_offset: (index * FRAME_RECORD_LEN) as u32,
            history_slot: frame.slot,
            frames_in_stream: index as u32,
        };

        let queued = run_grain_persistence(&client, &geometry, &project_frame, &channel, &patterns, &target);
        queued.expect("the persistence queues");
    }

    client.read(&record).expect("read the records")
}

#[test]
fn persistence_matches_cubecl_over_a_stream() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in GRAIN_PARITY_SIZES {
        let plane = Plane { width, height };
        let frames = stream_frames(plane, HISTORY_FRAMES);
        let newest = frames.len() - 1;
        let now_slot = frames[newest].slot;
        let project_case = ProjectCase {
            plane,
            channels: 1,
            channel: 0,
            luma_band: true,
            frames,
        };
        let history = project_on_cubecl(&project_case);
        let persist_case = PersistCase {
            plane,
            history,
            now_slot,
            lags: PERSISTENCE_LAGS as u32,
            record_offset: 0,
            record_len: FRAME_RECORD_LEN,
        };

        let expected = persist_on_cubecl(&persist_case);
        let records = persistence_stream_on_rust_gpu(plane, &project_case.frames);

        let (first, _) = records.split_at(FRAME_RECORD_LEN);
        let newest_record = &records[newest * FRAME_RECORD_LEN..];
        let label = format!("{width}x{height} newest record");
        assert!(first.iter().all(|&value| value == 0.0));
        assert_fma_field_parity(api, &label, &expected.record, newest_record, &LAG_BOUNDS);
    }
}

/// Block partials of every lag and the record they add into.
struct ReduceRecordCase {
    /// Each lag's sums per block of cells.
    partials: Vec<f32>,
    /// The record before the add.
    record_start: Vec<f32>,
    /// The frame's first value in the record.
    record_offset: u32,
    /// The blocks of cells each lag covers.
    blocks: u32,
    /// The lags added.
    lags: u32,
}

impl ReduceRecordCase {
    /// Spread partials over the persist blocks of a `width` by `height` plane, added into a
    /// counting record.
    fn spread(width: u32, height: u32) -> ReduceRecordCase {
        let blocks = persist_blocks(width, height);
        let lags = PERSISTENCE_LAGS as u32;
        let words = (blocks * lags) as usize * LAG_RECORD_LEN;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let partials = (0..words).map(|_| next_projection(&mut state)).collect();
        let record_len = (lags as usize + 1) * LAG_RECORD_LEN;
        let record_start = (0..record_len).map(|word| word as f32 * 0.5).collect();

        ReduceRecordCase {
            partials,
            record_start,
            record_offset: LAG_RECORD_LEN as u32,
            blocks,
            lags,
        }
    }
}

fn persist_reduce_on_cubecl(case: &ReduceRecordCase) -> Vec<f32> {
    let client = cubecl_client();
    let partials_bytes = f32::as_bytes(&case.partials);
    let record_bytes = f32::as_bytes(&case.record_start);
    let partials = client.create_from_slice(partials_bytes);
    let record = client.create_from_slice(record_bytes);

    unsafe {
        grain_persist_reduce::launch_unchecked(
            &client,
            CubeCount::new_1d(case.lags),
            CubeDim::new_1d(REDUCE_THREADS),
            BufferArg::from_raw_parts(partials, case.partials.len()),
            BufferArg::from_raw_parts(record.clone(), case.record_start.len()),
            case.record_offset,
            case.blocks,
        );
    }

    read_cubecl(&client, record)
}

fn persist_reduce_on_rust_gpu(case: &ReduceRecordCase) -> Vec<f32> {
    let client = test_gpu_client();
    let partials = upload_read_only(&client, &case.partials);
    let record = upload(&client, &case.record_start);

    let partials_range = partials.whole();
    let record_range = record.whole();
    let reduced = run_grain_persist_reduce(
        &client,
        partials_range,
        record_range,
        case.record_offset,
        case.blocks,
        case.lags,
    );
    reduced.expect("the persist reduce queues");

    client.read(&record).expect("read the record")
}

#[test]
fn persist_reduce_matches_cubecl() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in sizes_with_four_k() {
        let case = ReduceRecordCase::spread(width, height);

        let expected = persist_reduce_on_cubecl(&case);
        let got = persist_reduce_on_rust_gpu(&case);

        let label = format!("{width}x{height}");
        assert_field_parity(api, &label, &expected, &got, LAG_RECORD_LEN as u32);
    }
}
