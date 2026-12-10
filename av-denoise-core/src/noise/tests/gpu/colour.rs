use std::cell::Cell;

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::noise_stream::{GpuNoiseStream, STREAM_THREADS};
use super::{assert_field_parity, cubecl_client, read_cubecl, read_cubecl_u32};
use crate::engine::{ChromaLayout, ChromaSiting, Geometry, SampleFormat};
use crate::gpu::parity::{assert_bits_eq, is_bit_exact};
use crate::gpu::{GpuApi, GpuBuffer, GpuClient, GpuError};
use crate::noise::colour::{
    COLOUR_CELL_COUNT,
    COLOUR_CELL_WORDS,
    COLOUR_CELLS,
    COLOUR_HISTOGRAM_LOG_MAX,
    COLOUR_HISTOGRAM_LOG_MIN,
    COLOUR_LEVEL_FIELDS,
    COLOUR_MEAN_FIELDS,
    CellFrame,
    ColourCells,
    ColourGrid,
    queue_colour_levels as cubecl_queue_colour_levels,
};
use crate::noise::fold::NoiseSettings;
use crate::noise::gpu::colour::{GpuCellFrame, GpuColourBlocks, GpuColourCells, queue_colour_levels};
use crate::noise::history::{WindowBounds, history_capacity};
use crate::noise::temporal::temporal_stats_blocks;
use crate::noise::tests::colour::{
    CellPool,
    CellShape,
    ColourBlock,
    check_blocks_at_the_gate_and_level_edges,
    check_blocks_bin_into_the_expected_cells,
    check_each_chroma_channel_gates_on_its_own_residual,
    check_extreme_chroma_values_index_inside_the_table,
    check_heavy_colour_grain_is_kept_and_motion_residual_dropped,
    check_high_bit_depth_maps_to_the_same_cells,
    check_letterbox_bars_join_no_cell,
    colour_planes,
    frame_inputs,
    measured_means,
    noisy_ring_samples,
    pack,
    total_count,
};
use crate::noise::tests::frames::Plane;
use crate::noise::tests::records::hashed_unit;
use crate::testing::test_gpu_client;

/// Width and height of each colour parity case, the last a lone block whose sizes are not powers
/// of two.
const COLOUR_PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (7, 6)];

/// The chroma layouts of each block means parity case.
const PARITY_LAYOUTS: [ChromaLayout; 2] = [ChromaLayout::Yuv420, ChromaLayout::Yuv444];

/// The sample formats of each block means parity case.
const PARITY_FORMATS: [SampleFormat; 3] = [
    SampleFormat::U8,
    SampleFormat::U16 { depth: 10 },
    SampleFormat::F32,
];

/// The factor from a normalised 8-bit residual to codes.
const EIGHT_BIT: f32 = 255.0;

/// The temporal radius every cell ring here is sized for.
const RING_RADIUS: u32 = 1;

/// A frame geometry of `width` by `height` with `chroma` planes in `format`.
fn geometry(width: u32, height: u32, chroma: ChromaLayout, format: SampleFormat) -> Geometry {
    Geometry {
        width,
        height,
        chroma,
        input: format,
        output: format,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

/// Uploads 8-bit `codes` in the geometry's format and reads both grids' block means back.
fn rust_gpu_means(gpu: &GpuClient, geometry: Geometry, codes: &[Vec<u32>; 3]) -> [Vec<f32>; 2] {
    let built = GpuColourBlocks::new(gpu, geometry, 0).expect("the block means allocate");
    let blocks = built.expect("a colour frame has block means");

    let mut planes = Vec::with_capacity(codes.len());
    for (plane_index, plane) in codes.iter().enumerate() {
        let is_chroma = plane_index > 0;
        let bytes = pack(plane, geometry.input, is_chroma);
        let buffer = gpu.upload(&bytes).expect("upload the plane");
        planes.push(buffer);
    }

    let queued = blocks.queue(gpu, [&planes[0], &planes[1], &planes[2]], 0);
    queued.expect("the block means queue");

    [ColourGrid::Luma, ColourGrid::Chroma].map(|grid| {
        let means = blocks.read(grid, 0).expect("frame 0's means are held");
        gpu.read(means).expect("the means read back")
    })
}

/// The rust-gpu [MeansRunner](crate::noise::tests::colour::MeansRunner).
fn measured_means_on_rust_gpu(geometry: Geometry, codes: &[Vec<u32>; 3]) -> [Vec<f32>; 2] {
    let gpu = test_gpu_client();
    rust_gpu_means(&gpu, geometry, codes)
}

/// Pools frames of blocks into fresh rust-gpu cells as stream frames 0 onwards and reads their
/// window's sums back.
struct GpuCellRun {
    /// The client every frame queues on.
    gpu: GpuClient,
    /// The frame and pass the blocks belong to.
    shape: CellShape,
    /// The cells the frames pool into.
    cells: GpuColourCells,
    /// The frames pooled so far.
    pooled: Cell<u32>,
}

impl CellPool for GpuCellRun {
    fn pool(&self, blocks: &[ColourBlock]) {
        let frame = self.pooled.get();
        self.pooled.set(frame + 1);

        let shape = self.shape;
        let (records, means) = frame_inputs(shape.width, shape.height, shape.channels, blocks);
        let records = self.gpu.upload(&records).expect("upload the records");
        let means = self.gpu.upload(&means).expect("upload the means");

        let input = GpuCellFrame {
            records: records.whole(),
            means: &means,
            width: shape.width,
            height: shape.height,
            grain_scale: EIGHT_BIT,
        };
        let queued = self.cells.queue_frame(&self.gpu, &input, frame);
        queued.expect("the frame pools");
    }

    fn scene(&self) -> Vec<f32> {
        let newest = self.pooled.get() - 1;
        let bounds = WindowBounds::around(0, newest);
        let queued = self.cells.queue_window(&self.gpu, bounds);
        queued.expect("the window queues");

        let window = self.cells.window();
        self.gpu.read(window).expect("the window's sums read back")
    }

    fn levels(&self, ceilings: &[f32], mean_level: bool) -> Vec<f32> {
        let cells = self.shape.channels * COLOUR_CELLS;
        let ceilings = self.gpu.upload(ceilings).expect("upload the ceilings");
        let levels_bytes = u64::from(cells * COLOUR_LEVEL_FIELDS) * size_of::<f32>() as u64;
        let levels = self.gpu.alloc(levels_bytes).expect("allocate the levels");

        let window = self.cells.window();
        let queued = queue_colour_levels(&self.gpu, window, &ceilings, &levels, cells, mean_level);
        queued.expect("the levels queue");

        self.gpu.read(&levels).expect("the levels read back")
    }
}

/// The rust-gpu [CellRunner](crate::noise::tests::colour::CellRunner).
fn run_cells_on_rust_gpu(shape: CellShape) -> Box<dyn CellPool> {
    let gpu = test_gpu_client();
    let capacity = history_capacity(RING_RADIUS);
    let built = GpuColourCells::new(&gpu, shape.channels, shape.luma, capacity);
    let cells = built.expect("the cells allocate");

    let run = GpuCellRun {
        gpu,
        shape,
        cells,
        pooled: Cell::new(0),
    };
    Box::new(run)
}

#[test]
fn blocks_bin_into_the_expected_cells_on_rust_gpu() {
    check_blocks_bin_into_the_expected_cells(run_cells_on_rust_gpu);
}

#[test]
fn blocks_at_the_gate_and_level_edges_on_rust_gpu() {
    check_blocks_at_the_gate_and_level_edges(run_cells_on_rust_gpu);
}

#[test]
fn each_chroma_channel_gates_on_its_own_residual_on_rust_gpu() {
    check_each_chroma_channel_gates_on_its_own_residual(run_cells_on_rust_gpu);
}

#[test]
fn heavy_colour_grain_is_kept_and_motion_residual_dropped_on_rust_gpu() {
    check_heavy_colour_grain_is_kept_and_motion_residual_dropped(run_cells_on_rust_gpu);
}

#[test]
fn extreme_chroma_values_index_inside_the_table_on_rust_gpu() {
    check_extreme_chroma_values_index_inside_the_table(run_cells_on_rust_gpu);
}

#[test]
fn high_bit_depth_maps_to_the_same_cells_on_rust_gpu() {
    check_high_bit_depth_maps_to_the_same_cells(measured_means_on_rust_gpu);
}

#[test]
fn letterbox_bars_join_no_cell_on_rust_gpu() {
    check_letterbox_bars_join_no_cell(run_cells_on_rust_gpu);
}

/// The planes of a parity frame, as 8-bit codes widened to the format's depth with hashed low bits.
fn parity_codes(geometry: Geometry) -> [Vec<u32>; 3] {
    let (chroma_width, chroma_height) = geometry.plane_dims(1);
    let codes = colour_planes(geometry.width, geometry.height, chroma_width, chroma_height);

    let SampleFormat::U16 { depth } = geometry.input else {
        return codes;
    };

    let shift = u32::from(depth) - 8;
    let low_mask = (1 << shift) - 1;
    let mut seed = 0;
    codes.map(|plane| {
        seed += 1;
        plane
            .iter()
            .enumerate()
            .map(|(index, &code)| {
                let unit = hashed_unit(seed, index as u32);
                let low_bits = (unit * 256.0) as u32 & low_mask;
                (code << shift) | low_bits
            })
            .collect()
    })
}

#[test]
fn block_means_match_cubecl() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in COLOUR_PARITY_SIZES {
        for chroma in PARITY_LAYOUTS {
            for format in PARITY_FORMATS {
                let geometry = geometry(width, height, chroma, format);
                let codes = parity_codes(geometry);

                let expected = measured_means(geometry, &codes);
                let got = rust_gpu_means(&gpu, geometry, &codes);

                for (grid, (expected, got)) in expected.iter().zip(&got).enumerate() {
                    let label = format!("{width}x{height} {chroma:?} {format:?} grid {grid}");
                    assert_field_parity(api, &label, expected, got, COLOUR_MEAN_FIELDS);
                }
            }
        }
    }
}

/// `count` blocks of hashed colour and grain from `seed`.
///
/// About one block in six moves on channel 0 and one in six on channel 1 only, and the grain runs
/// from below both floors to past the histogram's top. The first block always joins every channel.
fn hashed_blocks(count: usize, seed: u32) -> Vec<ColourBlock> {
    (0..count as u32)
        .map(|index| {
            if index == 0 {
                return ColourBlock {
                    mean: 0.5,
                    ..ColourBlock::coloured(100.0, 20.0, seed % 12, 2.0)
                };
            }

            let unit = |lane: u32| hashed_unit(seed * 8 + lane, index);
            let luma = 255.0 * unit(0);
            let cb = 140.0 * unit(1) - 70.0;
            let cr = 140.0 * unit(2) - 70.0;
            let grain = 0.01 + 120.0 * unit(3) * unit(3) * unit(3);
            let motion = unit(4);
            let mean = if motion < 1.0 / 6.0 {
                3.0 * unit(5) - 1.5
            } else {
                0.0
            };
            let second_mean = (motion > 5.0 / 6.0).then_some(3.0);

            ColourBlock {
                mean,
                second_mean,
                ..ColourBlock::new(luma, cb, cr, grain)
            }
        })
        .collect()
}

/// `count` static blocks of one colour and grain, which all land in one cell.
fn crowded_blocks(count: usize) -> Vec<ColourBlock> {
    let block = ColourBlock::coloured(120.0, 25.0, 4, 2.0);
    vec![block; count]
}

/// The blocks of a `width` by `height` plane.
fn plane_blocks(width: u32, height: u32) -> usize {
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    (blocks_x * blocks_y) as usize
}

/// Hashed ceilings for `cells` cells, some past every bin and the rest inside the histogram.
fn hashed_ceilings(cells: u32, seed: u32) -> Vec<f32> {
    let span = COLOUR_HISTOGRAM_LOG_MAX - COLOUR_HISTOGRAM_LOG_MIN;

    (0..cells)
        .map(|cell| {
            let unit = hashed_unit(seed, cell);
            if unit < 0.25 {
                return f32::MAX;
            }

            COLOUR_HISTOGRAM_LOG_MIN + span * unit
        })
        .collect()
}

/// One plane pooled on both backends, and its pass.
struct PoolCase {
    /// The plane and pass every frame pools into.
    shape: CellShape,
    /// Each pooled frame's blocks and its stream frame.
    frames: Vec<(Vec<ColourBlock>, u32)>,
    /// The window's centre and newest frame.
    window: (u32, u32),
}

/// The ring, window and levels of one [PoolCase] on one backend.
struct PoolOutput {
    /// Every ring slot's fixed-point words, as bits.
    ring: Vec<u32>,
    /// The window's decoded sums.
    window: Vec<f32>,
    /// The mean levels then the median levels, both against the same ceilings.
    levels: [Vec<f32>; 2],
}

fn cubecl_pool(client: &Client, case: &PoolCase, ceilings: &[f32]) -> PoolOutput {
    let shape = case.shape;
    let capacity = history_capacity(RING_RADIUS);
    let cells = ColourCells::new(client, shape.channels, shape.luma, capacity);

    for (blocks, frame) in &case.frames {
        let (records, means) = frame_inputs(shape.width, shape.height, shape.channels, blocks);
        let records_bytes = f32::as_bytes(&records);
        let records_handle = client.create_from_slice(records_bytes);
        let means_bytes = f32::as_bytes(&means);
        let means_handle = client.create_from_slice(means_bytes);
        let input = CellFrame {
            records: &records_handle,
            records_len: records.len(),
            means: &means_handle,
            width: shape.width,
            height: shape.height,
            grain_scale: EIGHT_BIT,
        };
        cells.queue_frame(client, &input, *frame);
    }

    let (centre, newest) = case.window;
    let bounds = WindowBounds::around(centre, newest);
    cells.queue_window(client, bounds);

    let cell_count = shape.channels * COLOUR_CELLS;
    let ceilings_bytes = f32::as_bytes(ceilings);
    let ceilings_handle = client.create_from_slice(ceilings_bytes);
    let levels = [true, false].map(|mean_level| {
        let levels_bytes = (cell_count * COLOUR_LEVEL_FIELDS) as usize * size_of::<f32>();
        let levels_handle: Handle = client.empty(levels_bytes);
        let window = cells.window();
        cubecl_queue_colour_levels(
            client,
            window,
            &ceilings_handle,
            &levels_handle,
            cell_count,
            mean_level,
        );
        read_cubecl(client, levels_handle)
    });

    let ring = read_cubecl_u32(client, cells.frames());
    let window_handle = cells.window().clone();
    let window = read_cubecl(client, window_handle);

    PoolOutput { ring, window, levels }
}

fn rust_gpu_pool(gpu: &GpuClient, case: &PoolCase, ceilings: &[f32]) -> PoolOutput {
    let shape = case.shape;
    let capacity = history_capacity(RING_RADIUS);
    let built = GpuColourCells::new(gpu, shape.channels, shape.luma, capacity);
    let cells = built.expect("the cells allocate");

    for (blocks, frame) in &case.frames {
        let (records, means) = frame_inputs(shape.width, shape.height, shape.channels, blocks);
        let records = gpu.upload(&records).expect("upload the records");
        let means = gpu.upload(&means).expect("upload the means");
        let input = GpuCellFrame {
            records: records.whole(),
            means: &means,
            width: shape.width,
            height: shape.height,
            grain_scale: EIGHT_BIT,
        };
        let queued = cells.queue_frame(gpu, &input, *frame);
        queued.expect("the frame pools");
    }

    let (centre, newest) = case.window;
    let bounds = WindowBounds::around(centre, newest);
    let queued = cells.queue_window(gpu, bounds);
    queued.expect("the window queues");

    let cell_count = shape.channels * COLOUR_CELLS;
    let ceilings = gpu.upload(ceilings).expect("upload the ceilings");
    let levels = [true, false].map(|mean_level| {
        let levels_bytes = u64::from(cell_count * COLOUR_LEVEL_FIELDS) * size_of::<f32>() as u64;
        let levels = gpu.alloc(levels_bytes).expect("allocate the levels");
        let window = cells.window();
        let queued = queue_colour_levels(gpu, window, &ceilings, &levels, cell_count, mean_level);
        queued.expect("the levels queue");
        gpu.read(&levels).expect("the levels read back")
    });

    let ring = gpu.read(cells.frames()).expect("the ring reads back");
    let window = gpu.read(cells.window()).expect("the window reads back");

    PoolOutput { ring, window, levels }
}

/// Pools `case` on both backends and checks the ring, window and levels match.
///
/// The ring holds whole cells, so it is only compared where the backends are bit-exact. Returns the
/// rust-gpu output.
fn check_pool_parity(
    api: GpuApi,
    cubecl: &Client,
    gpu: &GpuClient,
    case: &PoolCase,
    label: &str,
) -> PoolOutput {
    let cell_count = case.shape.channels * COLOUR_CELLS;
    let ceilings = hashed_ceilings(cell_count, 41);

    let expected = cubecl_pool(cubecl, case, &ceilings);
    let got = rust_gpu_pool(gpu, case, &ceilings);

    let pooled = expected.ring.iter().any(|&word| word != 0);
    assert!(pooled, "{label}: some block joins a cell");

    if is_bit_exact(api) {
        let ring_label = format!("{label} ring");
        assert_bits_eq(&ring_label, &expected.ring, &got.ring);
    }

    let window_label = format!("{label} window");
    assert_field_parity(
        api,
        &window_label,
        &expected.window,
        &got.window,
        COLOUR_CELL_WORDS,
    );

    for (index, (expected, got)) in expected.levels.iter().zip(&got.levels).enumerate() {
        let levels_label = format!("{label} levels {index}");
        assert_field_parity(api, &levels_label, expected, got, COLOUR_LEVEL_FIELDS);
    }

    got
}

/// The plane shapes of every pooling parity case, luma then chroma.
fn pool_shapes(width: u32, height: u32) -> [CellShape; 2] {
    let luma = CellShape::new(width, height, 1, true);
    let chroma = CellShape::new(width, height, 2, false);

    [luma, chroma]
}

#[test]
fn pooled_cells_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();
    let capacity = history_capacity(RING_RADIUS);

    for (width, height) in COLOUR_PARITY_SIZES {
        for shape in pool_shapes(width, height) {
            let count = plane_blocks(width, height);
            let frames = (0..3)
                .map(|offset| {
                    let blocks = hashed_blocks(count, offset + 1);
                    (blocks, capacity - 1 + offset)
                })
                .collect();
            let case = PoolCase {
                shape,
                frames,
                window: (capacity, capacity + 1),
            };

            let label = format!("{width}x{height} {} channels", shape.channels);
            check_pool_parity(api, &cubecl, &gpu, &case, &label);
        }
    }
}

#[test]
fn crowded_cells_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();
    let (width, height) = COLOUR_PARITY_SIZES[0];
    let count = plane_blocks(width, height);

    for shape in pool_shapes(width, height) {
        let blocks = crowded_blocks(count);
        let case = PoolCase {
            shape,
            frames: vec![(blocks, 0)],
            window: (0, 0),
        };

        let label = format!("crowded {} channels", shape.channels);
        let pooled = check_pool_parity(api, &cubecl, &gpu, &case, &label);
        let cells = COLOUR_CELLS as usize;
        let pooled_blocks = total_count(&pooled.window, 0..cells);
        assert_eq!(pooled_blocks, count as f32, "every block lands in one cell");
    }
}

/// Fresh luma cells on `gpu` with `frames` pooled in order, read back as ring words.
fn pooled_ring(gpu: &GpuClient, frames: &[(Vec<ColourBlock>, u32)]) -> Vec<u32> {
    let case = PoolCase {
        shape: pool_shapes(64, 48)[0],
        frames: frames.to_vec(),
        window: (0, 0),
    };
    let ceilings = vec![f32::MAX; COLOUR_CELLS as usize];
    let pooled = rust_gpu_pool(gpu, &case, &ceilings);

    pooled.ring
}

#[test]
fn a_frame_pooled_again_replaces_its_cells_on_rust_gpu() {
    let gpu = test_gpu_client();
    let count = plane_blocks(64, 48);
    let first_read = hashed_blocks(count, 11);
    let second_read = hashed_blocks(count, 12);

    let frames = [(first_read, 0), (second_read.clone(), 0)];
    let read_twice = pooled_ring(&gpu, &frames);
    let fresh = pooled_ring(&gpu, &[(second_read, 0)]);

    assert_eq!(read_twice, fresh, "the second read replaces the first");
}

#[test]
fn an_empty_frame_only_clears_its_slot_on_rust_gpu() {
    let gpu = test_gpu_client();
    let capacity = history_capacity(RING_RADIUS);
    let cells = GpuColourCells::new(&gpu, 1, true, capacity).expect("the cells allocate");
    let count = plane_blocks(64, 48);
    let blocks = hashed_blocks(count, 5);
    let (records, means) = frame_inputs(64, 48, 1, &blocks);
    let records = gpu.upload(&records).expect("upload the records");
    let means = gpu.upload(&means).expect("upload the means");

    let full = GpuCellFrame {
        records: records.whole(),
        means: &means,
        width: 64,
        height: 48,
        grain_scale: EIGHT_BIT,
    };
    cells.queue_frame(&gpu, &full, 0).expect("the frame pools");
    let pooled: Vec<i32> = gpu.read(cells.frames()).expect("the ring reads back");
    assert!(pooled.iter().any(|&word| word != 0), "the frame adds to its slot");

    let dummy = gpu.dummy_buffer();
    let empty = GpuCellFrame {
        records: dummy.whole(),
        means: dummy,
        width: 0,
        height: 0,
        grain_scale: EIGHT_BIT,
    };
    cells
        .queue_frame(&gpu, &empty, 0)
        .expect("the empty frame queues");
    let cleared: Vec<i32> = gpu.read(cells.frames()).expect("the ring reads back");
    assert!(
        cleared.iter().all(|&word| word == 0),
        "the empty frame clears its slot"
    );
}

#[test]
fn an_empty_frame_queues_its_block_means_on_rust_gpu() {
    let gpu = test_gpu_client();
    let empty = geometry(0, 0, ChromaLayout::Yuv420, SampleFormat::U8);
    let built = GpuColourBlocks::new(&gpu, empty, 0).expect("the block means allocate");
    let blocks = built.expect("a colour frame has block means");
    let dummy = gpu.dummy_buffer();

    let queued = blocks.queue(&gpu, [dummy, dummy, dummy], 0);
    queued.expect("the empty frame queues");

    let held = blocks.read(ColourGrid::Luma, 0);
    assert!(held.is_some(), "the empty frame's slot is tagged");
}

#[test]
fn a_frame_without_held_means_reads_none_on_rust_gpu() {
    let gpu = test_gpu_client();
    let frame = geometry(64, 48, ChromaLayout::Yuv444, SampleFormat::U8);
    let codes = parity_codes(frame);
    let built = GpuColourBlocks::new(&gpu, frame, 0).expect("the block means allocate");
    let blocks = built.expect("a colour frame has block means");

    let mut planes = Vec::with_capacity(codes.len());
    for plane in &codes {
        let bytes = pack(plane, frame.input, false);
        let buffer = gpu.upload(&bytes).expect("upload the plane");
        planes.push(buffer);
    }

    let queued = blocks.queue(&gpu, [&planes[0], &planes[1], &planes[2]], 0);
    queued.expect("the block means queue");

    assert!(blocks.read(ColourGrid::Luma, 0).is_some(), "frame 0 is held");
    assert!(
        blocks.read(ColourGrid::Chroma, 2).is_none(),
        "frame 2 was never measured"
    );
}

#[test]
fn greyscale_has_no_block_means_on_rust_gpu() {
    let gpu = test_gpu_client();
    let gray = geometry(64, 48, ChromaLayout::Gray, SampleFormat::U8);

    let built = GpuColourBlocks::new(&gpu, gray, 0).expect("nothing allocates");
    assert!(built.is_none(), "a gray frame has no block means");
}

#[test]
fn three_planes_are_refused() {
    let gpu = test_gpu_client();
    let capacity = history_capacity(RING_RADIUS);

    let refused = GpuColourCells::new(&gpu, 3, false, capacity);
    assert!(
        matches!(refused, Err(GpuError::ChannelCount { channels: 3, .. })),
        "three planes gave {:?}",
        refused.err()
    );
}

/// Fails unless `result` is a launch mismatch on `what`.
fn assert_mismatch(result: Result<(), GpuError>, what: &str) {
    let refused = matches!(&result, Err(GpuError::LaunchMismatch { what: got, .. }) if *got == what);
    assert!(refused, "a short {what} gave {result:?}");
}

/// One word of zeroes, shorter than any input a frame reads.
fn short_buffer(gpu: &GpuClient) -> GpuBuffer {
    gpu.upload(&[0_u32]).expect("upload the short buffer")
}

#[test]
fn short_cell_inputs_are_refused() {
    let gpu = test_gpu_client();
    let capacity = history_capacity(RING_RADIUS);
    let cells = GpuColourCells::new(&gpu, 1, true, capacity).expect("the cells allocate");
    let count = plane_blocks(64, 48);
    let blocks = hashed_blocks(count, 3);
    let (records, means) = frame_inputs(64, 48, 1, &blocks);
    let records = gpu.upload(&records).expect("upload the records");
    let means = gpu.upload(&means).expect("upload the means");
    let short = short_buffer(&gpu);

    let short_records = GpuCellFrame {
        records: short.whole(),
        means: &means,
        width: 64,
        height: 48,
        grain_scale: EIGHT_BIT,
    };
    let refused = cells.queue_frame(&gpu, &short_records, 0);
    assert_mismatch(refused, "records bytes");

    let short_means = GpuCellFrame {
        records: records.whole(),
        means: &short,
        width: 64,
        height: 48,
        grain_scale: EIGHT_BIT,
    };
    let refused = cells.queue_frame(&gpu, &short_means, 0);
    assert_mismatch(refused, "means bytes");
}

#[test]
fn short_planes_are_refused() {
    let gpu = test_gpu_client();
    let frame = geometry(64, 48, ChromaLayout::Yuv420, SampleFormat::U8);
    let built = GpuColourBlocks::new(&gpu, frame, 0).expect("the block means allocate");
    let blocks = built.expect("a colour frame has block means");
    let luma_bytes = vec![0_u8; 64 * 48];
    let luma = gpu.upload(&luma_bytes).expect("upload the luma");
    let chroma_bytes = vec![0_u8; 32 * 24];
    let chroma = gpu.upload(&chroma_bytes).expect("upload the chroma");
    let short = short_buffer(&gpu);

    let refused = blocks.queue(&gpu, [&short, &chroma, &chroma], 0);
    assert_mismatch(refused, "luma plane bytes");
    let refused = blocks.queue(&gpu, [&luma, &short, &chroma], 0);
    assert_mismatch(refused, "cb plane bytes");
    let refused = blocks.queue(&gpu, [&luma, &chroma, &short], 0);
    assert_mismatch(refused, "cr plane bytes");
    assert!(
        blocks.read(ColourGrid::Luma, 0).is_none(),
        "a refused frame is not held"
    );
}

#[test]
fn short_level_buffers_are_refused() {
    let gpu = test_gpu_client();
    let cells = COLOUR_CELLS;
    let window_words = vec![0.0_f32; (cells * COLOUR_CELL_WORDS) as usize];
    let window = gpu.upload(&window_words).expect("upload the window");
    let ceiling_words = vec![f32::MAX; cells as usize];
    let ceilings = gpu.upload(&ceiling_words).expect("upload the ceilings");
    let level_words = vec![0.0_f32; (cells * COLOUR_LEVEL_FIELDS) as usize];
    let levels = gpu.upload(&level_words).expect("upload the levels");
    let short = short_buffer(&gpu);

    let refused = queue_colour_levels(&gpu, &short, &ceilings, &levels, cells, true);
    assert_mismatch(refused, "window bytes");
    let refused = queue_colour_levels(&gpu, &window, &short, &levels, cells, true);
    assert_mismatch(refused, "ceilings bytes");
    let refused = queue_colour_levels(&gpu, &window, &ceilings, &short, cells, true);
    assert_mismatch(refused, "levels bytes");

    let queued = queue_colour_levels(&gpu, &window, &ceilings, &levels, cells, true);
    queued.expect("full buffers queue");
    let levels: Vec<f32> = gpu.read(&levels).expect("the levels read back");
    let kept = levels[COLOUR_CELL_COUNT as usize];
    assert_eq!(kept, 0.0, "an empty window keeps no blocks");
}

/// A two-frame luma stream pooling colour cells from `geometry`'s block means, on rust-gpu.
fn colour_stream(gpu: &GpuClient, geometry: Geometry) -> GpuNoiseStream {
    let plane = Plane::luma(geometry.width, geometry.height);
    let settings = NoiseSettings::default();
    let stream = GpuNoiseStream::new(gpu, plane, 2, settings, STREAM_THREADS);
    let mut stream = stream.expect("the stream builds");
    stream
        .measure_colour(geometry, ColourGrid::Luma)
        .expect("a colour frame has block means");

    stream
}

/// Pools one frame of flat `codes` with noise from `seed` into `stream` as stream frame `frame`.
fn pool_stream_frame(gpu: &GpuClient, stream: &mut GpuNoiseStream, codes: [u8; 3], seed: u32, frame: u32) {
    let plane = stream.plane();
    let pixels = (plane.width * plane.height) as usize;
    let luma = f32::from(codes[0]);
    let ring = noisy_ring_samples(plane.width, plane.height, luma, seed);
    stream.upload_input(&ring).expect("the ring uploads");

    let buffers: Vec<GpuBuffer> = codes
        .iter()
        .map(|&code| {
            let samples = vec![code; pixels];
            gpu.upload(&samples).expect("upload the plane")
        })
        .collect();
    let planes = [&buffers[0], &buffers[1], &buffers[2]];
    stream
        .queue_colour_means(planes, frame)
        .expect("the block means queue");

    stream.queue_still_stats(1, 0).expect("the stats queue");
    stream
        .queue_colour_cells(1, frame)
        .expect("the frame's means are held");
    stream.record_reading(1, frame).expect("the reading records");
}

/// Folds the window around stream frame 0 of the frames `stream` recorded, and reads its colour
/// sums back.
fn stream_window(gpu: &GpuClient, stream: &GpuNoiseStream) -> Vec<f32> {
    let recorded = stream.stream_frame_count();
    let bounds = WindowBounds::around(0, recorded - 1);
    stream.queue_window_fold(bounds).expect("the window folds");

    let window = stream.colour_window().expect("the stream pools colour cells");
    gpu.read(window).expect("the window's sums read back")
}

#[test]
fn a_stream_reset_windows_only_the_new_stream_on_rust_gpu() {
    let gpu = test_gpu_client();
    let width = 64;
    let height = 48;
    let geometry = geometry(width, height, ChromaLayout::Yuv444, SampleFormat::U8);
    let scene_a = [120, 128, 128];
    let scene_b = [70, 160, 100];

    let mut stream = colour_stream(&gpu, geometry);
    pool_stream_frame(&gpu, &mut stream, scene_a, 11, 0);
    pool_stream_frame(&gpu, &mut stream, scene_a, 12, 1);
    let first_scene = stream_window(&gpu, &stream);
    stream.reset_stream();
    pool_stream_frame(&gpu, &mut stream, scene_b, 13, 0);
    let after_reset = stream_window(&gpu, &stream);

    let mut fresh = colour_stream(&gpu, geometry);
    pool_stream_frame(&gpu, &mut fresh, scene_b, 13, 0);
    let expected = stream_window(&gpu, &fresh);

    let blocks_per_frame = {
        let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
        (blocks_x * blocks_y) as f32
    };
    let pooled = total_count(&first_scene, 0..COLOUR_CELLS as usize);
    assert_eq!(
        pooled,
        2.0 * blocks_per_frame,
        "both frames of the first scene pool"
    );
    assert_eq!(
        after_reset, expected,
        "the new stream's window holds only its own frames"
    );
}
