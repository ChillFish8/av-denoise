use cubecl::prelude::*;

use super::{
    NOISE_PARITY_SIZES,
    NoiseParityCase,
    assert_field_parity,
    cubecl_client,
    read_cubecl,
    read_cubecl_u32,
};
use crate::collab::kernels::transforms::dct8_basis;
use crate::gpu::parity::{assert_bits_eq, is_bit_exact};
use crate::gpu::shader_index::DCT8_BASIS_PROBE;
use crate::gpu::{GpuClient, GpuError, Launch};
use crate::noise::gpu::FrameGeometry;
use crate::noise::gpu::select::GpuSelectBatch;
use crate::noise::gpu::spectrum::{
    BatchShape,
    check_batch_shape,
    queue_spectrum,
    spectrum_batch,
    spectrum_cells_bytes,
};
use crate::noise::kernels::{
    SPECTRUM_CELL_WORDS,
    SPECTRUM_CUBE_CELLS,
    SPECTRUM_CUBE_THREADS,
    noise_spectrum_cells,
    noise_spectrum_finish,
    spectrum_cells,
};
use crate::noise::reading::{READING_BANDS, READING_FLAT_CUT, READING_WORDS, SPECTRUM_QUERY, SPECTRUM_TAGS};
use crate::noise::select::{RankRule, SelectBatch, SelectQuery, batch_args};
use crate::noise::state::frame_spectrum_lanes;
use crate::noise::tests::spectrum::{
    Plane,
    SpectrumReading,
    check_a_frame_smaller_than_one_cell_writes_a_zero_flat_cut,
    check_a_frame_smaller_than_one_cell_writes_zero_bands,
    check_a_frame_whose_size_is_not_a_multiple_of_eight_ignores_partial_cells,
    check_fine_grain_reads_higher_in_the_high_bands,
    check_texture_outside_the_flattest_quarter_is_ignored,
    check_the_flat_cut_is_the_lower_quartile_cell_ac_energy,
    check_white_noise_reads_the_same_rms_in_every_band,
};
use crate::testing::test_gpu_client;
use crate::tune::gpu::bind;

/// The entries of the 8-point DCT basis.
const BASIS_ENTRIES: u32 = 64;

/// Frames in each parity ring, so the transformed frame sits past the first.
const RING_FRAMES: u32 = 2;

/// The ring slot each parity case transforms.
const PARITY_SLOT: u32 = 1;

/// The workgroup sizes the finish runs on.
const FINISH_THREADS: [u32; 2] = [256, 1024];

/// The workgroup size of the finish the twins run on.
const TWIN_THREADS: u32 = 1024;

/// A frame with no whole cell, on top of [NOISE_PARITY_SIZES].
const EMPTY_SIZE: (u32, u32) = (6, 5);

/// A frame of two whole cells.
const SMALL_PLANE: Plane = Plane { width: 16, height: 8 };

/// The frame of [SMALL_PLANE].
const SMALL_FRAME: FrameGeometry = FrameGeometry {
    width: SMALL_PLANE.width,
    height: SMALL_PLANE.height,
};

/// The launches one spectrum queue takes.
const SPECTRUM_LAUNCHES: u32 = 5;

/// The starting value of every cell word, below any energy a cell writes.
const CELLS_FILL: f32 = -1.0;

/// The starting value of every reading word, so a word the finish writes in error shows.
const READING_FILL: f32 = -3.0;

/// Every buffer one spectrum chain writes.
struct ChainOutput {
    /// Each cell's AC energy and band energies.
    cells: Vec<f32>,
    /// The batch's order keys.
    keys: Vec<u32>,
    /// The batch's tags.
    tags: Vec<u32>,
    /// The histogram counts as raw words.
    histogram: Vec<u32>,
    /// The slots the passes published.
    state: Vec<u32>,
    /// Every slot's reading.
    readings: Vec<f32>,
}

fn spectrum_lanes(plane: Plane) -> u32 {
    frame_spectrum_lanes(plane.width, plane.height)
}

fn geometry(plane: Plane) -> FrameGeometry {
    FrameGeometry {
        width: plane.width,
        height: plane.height,
    }
}

fn reading_slot(readings: &[f32], slot: u32) -> SpectrumReading {
    let start = (slot * READING_WORDS) as usize;
    let bands_start = start + READING_BANDS as usize;
    let flat_cut = start + READING_FLAT_CUT as usize;

    SpectrumReading {
        bands: readings[bands_start..flat_cut].to_vec(),
        flat_cut: readings[flat_cut],
    }
}

fn rust_gpu_chain(client: &GpuClient, plane: Plane, ring: &[f32], slot: u32, threads: u32) -> ChainOutput {
    let frames = ring.len() as u32 / (plane.width * plane.height);
    let frame = geometry(plane);
    let cells_bytes = spectrum_cells_bytes(frame);
    let cells_words = cells_bytes as usize / size_of::<f32>();
    let cells_fill = vec![CELLS_FILL; cells_words];
    let readings_fill = vec![READING_FILL; (frames * READING_WORDS) as usize];

    let input = client.upload(ring).expect("upload the ring");
    let cells = client.upload(&cells_fill).expect("upload the cells");
    let readings = client.upload(&readings_fill).expect("upload the readings");
    let batch = spectrum_batch(client, geometry(plane)).expect("build the batch");

    let queued = queue_spectrum(
        client,
        &input,
        cells.whole(),
        readings.whole(),
        &batch,
        geometry(plane),
        slot,
        threads,
    );
    let launches = queued.expect("the spectrum queues");
    assert_eq!(launches, SPECTRUM_LAUNCHES);

    let cells = client.read(&cells);
    let keys = client.read(batch.keys());
    let tags = client.read(batch.tags());
    let histogram = client.read::<u32>(batch.histogram());
    let state = client.read(batch.state());
    let readings = client.read(&readings);

    ChainOutput {
        cells: cells.expect("read the cells"),
        keys: keys.expect("read the keys"),
        tags: tags.expect("read the tags"),
        histogram: histogram.expect("read the histogram"),
        state: state.expect("read the state"),
        readings: readings.expect("read the readings"),
    }
}

/// The CubeCL chain of `NoiseState::queue_spectrum`, with the finish on `threads` threads.
fn cubecl_chain(client: &Client, plane: Plane, ring: &[f32], slot: u32, threads: u32) -> ChainOutput {
    let cell_count = spectrum_cells(plane.width, plane.height);
    let lanes = spectrum_lanes(plane);
    let grid = lanes.div_ceil(SPECTRUM_CUBE_CELLS);
    let frames = ring.len() as u32 / (plane.width * plane.height);
    let cells_len = (lanes * SPECTRUM_CELL_WORDS) as usize;
    let readings_len = (frames * READING_WORDS) as usize;
    let cells_fill = vec![CELLS_FILL; cells_len];
    let readings_fill = vec![READING_FILL; readings_len];
    let min_counts = [0_u32; SPECTRUM_TAGS as usize];

    let ring_bytes = f32::as_bytes(ring);
    let input = client.create_from_slice(ring_bytes);
    let cells_bytes = f32::as_bytes(&cells_fill);
    let cells = client.create_from_slice(cells_bytes);
    let readings_bytes = f32::as_bytes(&readings_fill);
    let readings = client.create_from_slice(readings_bytes);
    let batch = SelectBatch::new(client, lanes, &min_counts, &[SPECTRUM_QUERY]);
    let histogram_len = batch.histogram_len() as usize;
    let state_len = batch.state_len() as usize;

    unsafe {
        noise_spectrum_cells::launch_unchecked(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(SPECTRUM_CUBE_THREADS),
            BufferArg::from_raw_parts(input.clone(), ring.len()),
            bind(&cells, cells_len),
            bind(batch.keys(), lanes as usize),
            bind(batch.tags(), lanes as usize),
            bind(batch.histogram(), histogram_len),
            bind(batch.state(), state_len),
            slot,
            plane.width,
            plane.height,
            1,
        );
    }

    batch.queue(client);
    let args = batch_args(&batch);

    unsafe {
        noise_spectrum_finish::launch_unchecked(
            client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(threads),
            bind(&cells, cells_len),
            args.histogram,
            args.state,
            args.queries,
            args.tag_ranges,
            bind(&readings, readings_len),
            slot,
            cell_count,
            threads,
        );
    }

    ChainOutput {
        cells: read_cubecl(client, cells),
        keys: read_cubecl_u32(client, batch.keys()),
        tags: read_cubecl_u32(client, batch.tags()),
        histogram: read_cubecl_u32(client, batch.histogram()),
        state: read_cubecl_u32(client, batch.state()),
        readings: read_cubecl(client, readings),
    }
}

/// Compares the float buffers with [assert_field_parity], and the integer buffers bit for bit on a
/// bit-exact API.
fn assert_chains_match(client: &GpuClient, label: &str, expected: &ChainOutput, got: &ChainOutput) {
    let api = client.api();
    let cells_label = format!("{label} cells");
    let readings_label = format!("{label} readings");
    assert_field_parity(
        api,
        &cells_label,
        &expected.cells,
        &got.cells,
        SPECTRUM_CELL_WORDS,
    );
    assert_field_parity(
        api,
        &readings_label,
        &expected.readings,
        &got.readings,
        READING_WORDS,
    );

    if !is_bit_exact(api) {
        return;
    }

    let keys_label = format!("{label} keys");
    let tags_label = format!("{label} tags");
    let histogram_label = format!("{label} histogram");
    let state_label = format!("{label} state");
    assert_bits_eq(&keys_label, &expected.keys, &got.keys);
    assert_bits_eq(&tags_label, &expected.tags, &got.tags);
    assert_bits_eq(&histogram_label, &expected.histogram, &got.histogram);
    assert_bits_eq(&state_label, &expected.state, &got.state);
}

fn parity_planes() -> Vec<Plane> {
    let (empty_width, empty_height) = EMPTY_SIZE;
    let mut planes: Vec<Plane> = NOISE_PARITY_SIZES
        .iter()
        .map(|&(width, height)| Plane { width, height })
        .collect();
    planes.push(Plane {
        width: empty_width,
        height: empty_height,
    });

    planes
}

fn parity_ring(plane: Plane) -> Vec<f32> {
    let case = NoiseParityCase {
        width: plane.width,
        height: plane.height,
        channels: 1,
    };

    case.noisy_ring(RING_FRAMES, 0x5eed)
}

fn run_spectrum_on_rust_gpu(plane: Plane, frame: &[f32]) -> SpectrumReading {
    let client = test_gpu_client();
    let output = rust_gpu_chain(&client, plane, frame, 0, TWIN_THREADS);

    reading_slot(&output.readings, 0)
}

#[test]
fn dct8_basis_literal_matches_the_cubecl_comptime_table() {
    let client = test_gpu_client();
    let zeros = vec![0_u32; BASIS_ENTRIES as usize];
    let outputs = client.upload(&zeros).unwrap();

    let launch = Launch {
        kernel: &DCT8_BASIS_PROBE,
        spec: &[],
        push: &[],
        bindings: &[outputs.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();
    let got = client.read::<u32>(&outputs).unwrap();

    let expected: Vec<u32> = (0..BASIS_ENTRIES)
        .map(|entry| {
            let basis = dct8_basis(entry / 8, entry % 8) as f32;
            basis.to_bits()
        })
        .collect();
    assert_bits_eq("the dct8 basis", &expected, &got);
}

#[test]
fn spectrum_chain_matches_cubecl() {
    let cubecl = cubecl_client();
    let client = test_gpu_client();

    for plane in parity_planes() {
        let ring = parity_ring(plane);

        for threads in FINISH_THREADS {
            let label = format!("{}x{} on {threads} threads", plane.width, plane.height);
            let expected = cubecl_chain(&cubecl, plane, &ring, PARITY_SLOT, threads);
            let got = rust_gpu_chain(&client, plane, &ring, PARITY_SLOT, threads);

            assert_chains_match(&client, &label, &expected, &got);
        }
    }
}

#[test]
fn the_reading_of_another_slot_stays_untouched() {
    let client = test_gpu_client();
    let plane = Plane {
        width: 641,
        height: 359,
    };
    let ring = parity_ring(plane);
    let output = rust_gpu_chain(&client, plane, &ring, PARITY_SLOT, TWIN_THREADS);
    let other = &output.readings[..READING_WORDS as usize];

    assert!(
        other.iter().all(|&word| word == READING_FILL),
        "slot 0 reads {other:?}"
    );
}

/// Queues the spectrum of a two-cell frame through `batch` on `threads` threads.
fn queue_small_frame(client: &GpuClient, batch: &GpuSelectBatch, threads: u32) -> Result<u32, GpuError> {
    let ring = vec![0.5_f32; (SMALL_PLANE.width * SMALL_PLANE.height) as usize];
    let cells_words = spectrum_cells_bytes(SMALL_FRAME) as usize / size_of::<f32>();
    let cells_fill = vec![CELLS_FILL; cells_words];
    let readings_fill = vec![READING_FILL; READING_WORDS as usize];

    let input = client.upload(&ring).unwrap();
    let cells = client.upload(&cells_fill).unwrap();
    let readings = client.upload(&readings_fill).unwrap();

    queue_spectrum(
        client,
        &input,
        cells.whole(),
        readings.whole(),
        batch,
        SMALL_FRAME,
        0,
        threads,
    )
}

#[test]
fn a_finish_size_without_an_entry_is_refused() {
    let client = test_gpu_client();
    let batch = spectrum_batch(&client, SMALL_FRAME).unwrap();

    let queued = queue_small_frame(&client, &batch, 512);

    assert!(
        matches!(queued, Err(GpuError::MissingVariant { .. })),
        "{queued:?}"
    );
}

#[test]
fn a_batch_of_the_wrong_length_is_refused() {
    let client = test_gpu_client();
    let lanes = spectrum_lanes(SMALL_PLANE);
    let min_counts = [0_u32; SPECTRUM_TAGS as usize];
    let batch = GpuSelectBatch::new(&client, lanes + 1, &min_counts, &[SPECTRUM_QUERY]).unwrap();

    let queued = queue_small_frame(&client, &batch, TWIN_THREADS);

    let Err(GpuError::LaunchMismatch { what, .. }) = queued else {
        panic!("expected a lanes mismatch, got {queued:?}");
    };
    assert_eq!(what, "spectrum batch lanes");
}

#[test]
fn a_batch_of_another_shape_is_refused() {
    let client = test_gpu_client();
    let lanes = spectrum_lanes(SMALL_PLANE);
    let queries = [
        SelectQuery {
            tag: 0,
            rule: RankRule::QuartileLow,
        },
        SelectQuery {
            tag: 0,
            rule: RankRule::QuartileHigh,
        },
        SelectQuery {
            tag: 1,
            rule: RankRule::QuartileLow,
        },
        SelectQuery {
            tag: 1,
            rule: RankRule::QuartileHigh,
        },
    ];
    let batch = GpuSelectBatch::new(&client, lanes, &[0, 0], &queries).unwrap();

    let queued = queue_small_frame(&client, &batch, TWIN_THREADS);

    let Err(GpuError::LaunchMismatch { what, .. }) = queued else {
        panic!("expected a shape mismatch, got {queued:?}");
    };
    assert_eq!(what, "spectrum batch tags");
}

/// No histogram entry takes one tag with two queries, so the shape is checked without a batch.
#[test]
fn a_batch_with_more_queries_is_refused() {
    let lanes = spectrum_lanes(SMALL_PLANE);
    let shape = BatchShape {
        len: lanes,
        tag_count: SPECTRUM_TAGS,
        query_count: 2,
    };

    let checked = check_batch_shape(shape, lanes);

    let Err(GpuError::LaunchMismatch { what, .. }) = checked else {
        panic!("expected a queries mismatch, got {checked:?}");
    };
    assert_eq!(what, "spectrum batch queries");
}

/// Queues the spectrum of a two-cell frame into `cells_words` cell words and `readings_words`
/// reading words.
fn queue_into(client: &GpuClient, cells_words: usize, readings_words: usize) -> Result<u32, GpuError> {
    let ring = vec![0.5_f32; (SMALL_PLANE.width * SMALL_PLANE.height) as usize];
    let cells_fill = vec![CELLS_FILL; cells_words];
    let readings_fill = vec![READING_FILL; readings_words];

    let input = client.upload(&ring).unwrap();
    let cells = client.upload(&cells_fill).unwrap();
    let readings = client.upload(&readings_fill).unwrap();
    let batch = spectrum_batch(client, SMALL_FRAME).unwrap();

    queue_spectrum(
        client,
        &input,
        cells.whole(),
        readings.whole(),
        &batch,
        SMALL_FRAME,
        PARITY_SLOT,
        TWIN_THREADS,
    )
}

#[test]
fn short_cells_are_refused() {
    let client = test_gpu_client();
    let cells_words = spectrum_cells_bytes(SMALL_FRAME) as usize / size_of::<f32>();
    let readings_words = (RING_FRAMES * READING_WORDS) as usize;

    let queued = queue_into(&client, cells_words - 1, readings_words);

    let Err(GpuError::LaunchMismatch { what, .. }) = queued else {
        panic!("expected a cells mismatch, got {queued:?}");
    };
    assert_eq!(what, "cells bytes");
}

#[test]
fn readings_without_the_slot_are_refused() {
    let client = test_gpu_client();
    let cells_words = spectrum_cells_bytes(SMALL_FRAME) as usize / size_of::<f32>();
    let readings_words = (PARITY_SLOT * READING_WORDS) as usize;

    let queued = queue_into(&client, cells_words, readings_words);

    let Err(GpuError::LaunchMismatch { what, .. }) = queued else {
        panic!("expected a readings mismatch, got {queued:?}");
    };
    assert_eq!(what, "readings bytes");
}

#[test]
fn white_noise_reads_the_same_rms_in_every_band_on_rust_gpu() {
    check_white_noise_reads_the_same_rms_in_every_band(run_spectrum_on_rust_gpu);
}

#[test]
fn texture_outside_the_flattest_quarter_is_ignored_on_rust_gpu() {
    check_texture_outside_the_flattest_quarter_is_ignored(run_spectrum_on_rust_gpu);
}

#[test]
fn fine_grain_reads_higher_in_the_high_bands_on_rust_gpu() {
    check_fine_grain_reads_higher_in_the_high_bands(run_spectrum_on_rust_gpu);
}

#[test]
fn the_flat_cut_is_the_lower_quartile_cell_ac_energy_on_rust_gpu() {
    check_the_flat_cut_is_the_lower_quartile_cell_ac_energy(run_spectrum_on_rust_gpu);
}

#[test]
fn a_frame_smaller_than_one_cell_writes_a_zero_flat_cut_on_rust_gpu() {
    check_a_frame_smaller_than_one_cell_writes_a_zero_flat_cut(run_spectrum_on_rust_gpu);
}

#[test]
fn a_frame_whose_size_is_not_a_multiple_of_eight_ignores_partial_cells_on_rust_gpu() {
    check_a_frame_whose_size_is_not_a_multiple_of_eight_ignores_partial_cells(run_spectrum_on_rust_gpu);
}

#[test]
fn a_frame_smaller_than_one_cell_writes_zero_bands_on_rust_gpu() {
    check_a_frame_smaller_than_one_cell_writes_zero_bands(run_spectrum_on_rust_gpu);
}
