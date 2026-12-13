use super::NoiseParityCase;
use crate::collab::constants::dct8_basis;
use crate::engine::align::StorageAlign;
use crate::gpu::parity::assert_bits_eq;
use crate::gpu::shader_index::DCT8_BASIS_PROBE;
use crate::gpu::{GpuClient, GpuError, Launch};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::{NlmDenoiser, NlmParams};
use crate::noise::FrameGeometry;
use crate::noise::derived::DerivedValues;
use crate::noise::fold::NoiseSettings;
use crate::noise::reading::{
    READING_BANDS,
    READING_FLAT_CUT,
    READING_WORDS,
    SPECTRUM_BANDS,
    SPECTRUM_QUERY,
    SPECTRUM_TAGS,
};
use crate::noise::select::{RankRule, SelectBatch, SelectQuery};
use crate::noise::settings::{NoiseShape, ReadingSettings, frame_spectrum_lanes};
use crate::noise::spectrum::{
    BatchShape,
    check_batch_shape,
    queue_spectrum,
    spectrum_batch,
    spectrum_cells_bytes,
};
use crate::noise::state::NoiseState;
use crate::options::HqParams;
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::seeded_unit_gaussian;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const CELL: usize = 8;
const SIGMA: f32 = 2.0 / 255.0;
const BASE: f32 = 0.5;
/// The first band the fine grain frame boosts.
const FINE_BAND: usize = 10;
const BANDS: usize = SPECTRUM_BANDS as usize;

/// One cell's AC energy, then its energy in each band from `u + v = 1`.
type CellEnergy = [f64; BANDS + 1];

/// The size of one luma frame a test reads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Plane {
    /// The frame width in pixels.
    pub(crate) width: u32,
    /// The frame height in pixels.
    pub(crate) height: u32,
}

const FULL_HD: Plane = Plane {
    width: WIDTH,
    height: HEIGHT,
};

impl Plane {
    fn cells_x(self) -> usize {
        self.width as usize / CELL
    }

    fn cells_y(self) -> usize {
        self.height as usize / CELL
    }
}

/// The band rms and the flat cut one spectrum run writes into its reading.
pub(crate) struct SpectrumReading {
    /// The rms of each spectrum band.
    pub(crate) bands: Vec<f32>,
    /// The flat cut the bands set.
    pub(crate) flat_cut: f32,
}

/// Runs the spectrum chain over one single-frame luma ring and reads back its reading.
pub(crate) type SpectrumRunner = fn(Plane, &[f32]) -> SpectrumReading;

fn luma_shape(client: &GpuClient, plane: Plane) -> NoiseShape {
    NoiseShape {
        width: plane.width,
        height: plane.height,
        channels: 1,
        frames: 1,
        ring_radius: 1,
        temporal: false,
        scene_driven: false,
        align: StorageAlign::from_gpu_client(client),
    }
}

fn luma_state(client: &GpuClient, plane: Plane, frame_spectrum: bool) -> NoiseState {
    let shape = luma_shape(client, plane);
    let reading = ReadingSettings { frame_spectrum };
    let settings = NoiseSettings {
        reading,
        ..NoiseSettings::default()
    };

    NoiseState::new(client, shape, settings, DerivedValues::default()).expect("gpu noise state")
}

fn run_spectrum(plane: Plane, frame: &[f32]) -> SpectrumReading {
    let client = test_gpu_client();
    let state = luma_state(&client, plane, true);
    let ring = client.upload(frame).expect("upload frame");

    state.queue_spatial_stats(&ring, 0).expect("the stats queue");

    let bands = state.read_bands(0);
    let flat_cut = state.read_flat_cut(0);
    SpectrumReading { bands, flat_cut }
}

fn noise_frame(plane: Plane, seed: u32) -> Vec<f32> {
    let samples = plane.width * plane.height;
    let mut frame = Vec::with_capacity(samples as usize);

    for index in 0..samples {
        let unit = seeded_unit_gaussian(index, seed);
        frame.push(BASE + SIGMA * unit);
    }

    frame
}

/// Each whole cell's energies, from the host's orthonormal 8x8 DCT.
fn cell_energies(plane: Plane, frame: &[f32], first_cell_x: usize) -> Vec<CellEnergy> {
    let width = plane.width as usize;
    let mut energies = Vec::new();

    for cell_y in 0..plane.cells_y() {
        for cell_x in first_cell_x..plane.cells_x() {
            let origin = cell_y * CELL * width + cell_x * CELL;
            let energy = cell_energy(plane, frame, origin);
            energies.push(energy);
        }
    }

    energies
}

fn cell_energy(plane: Plane, frame: &[f32], origin: usize) -> CellEnergy {
    let width = plane.width as usize;
    let mut energy = [0.0f64; BANDS + 1];

    for u in 0..CELL {
        for v in 0..CELL {
            let mut coefficient = 0.0f64;

            for y in 0..CELL {
                for x in 0..CELL {
                    let pixel = frame[origin + y * width + x];
                    let sample = f64::from(pixel);
                    let vertical = dct8_basis(u as u32, y as u32);
                    let horizontal = dct8_basis(v as u32, x as u32);
                    coefficient += sample * vertical * horizontal;
                }
            }

            let band = u + v;
            if band > 0 {
                energy[band] += coefficient * coefficient;
                energy[0] += coefficient * coefficient;
            }
        }
    }

    energy
}

/// The host band rms over the cells at or below the AC energy `rank` places from the lowest.
fn host_bands(cells: &[CellEnergy], rank: usize) -> Vec<f32> {
    let mut ac: Vec<f64> = cells.iter().map(|cell| cell[0]).collect();
    ac.sort_by(f64::total_cmp);
    let threshold = ac[rank];

    let selected: Vec<&CellEnergy> = cells.iter().filter(|cell| cell[0] <= threshold).collect();
    let count = selected.len() as f64;

    (1..=BANDS)
        .map(|band| {
            let energy: f64 = selected.iter().map(|cell| cell[band]).sum();
            let coefficients = (band + 1).min(15 - band) as f64;
            let mean = energy / (count * coefficients);
            mean.sqrt() as f32
        })
        .collect()
}

fn host_flat_cut(cells: &[CellEnergy], rank: usize) -> f32 {
    let mut ac: Vec<f64> = cells.iter().map(|cell| cell[0]).collect();
    ac.sort_by(f64::total_cmp);

    ac[rank] as f32
}

fn quartile_rank(cells: usize) -> usize {
    (cells - 1) / 4
}

fn assert_within(got: &[f32], expected: &[f32], tolerance: f32, what: &str) {
    for (band, (&got, &expected)) in got.iter().zip(expected).enumerate() {
        let gap = (got / expected - 1.0).abs();
        assert!(
            gap <= tolerance,
            "{what}: band {} reads {got}, expected {expected}",
            band + 1,
        );
    }
}

#[test]
fn white_noise_reads_the_same_rms_in_every_band() {
    check_white_noise_reads_the_same_rms_in_every_band(run_spectrum);
}

#[test]
fn texture_outside_the_flattest_quarter_is_ignored() {
    check_texture_outside_the_flattest_quarter_is_ignored(run_spectrum);
}

#[test]
fn fine_grain_reads_higher_in_the_high_bands() {
    check_fine_grain_reads_higher_in_the_high_bands(run_spectrum);
}

#[test]
fn the_flat_cut_is_the_lower_quartile_cell_ac_energy() {
    check_the_flat_cut_is_the_lower_quartile_cell_ac_energy(run_spectrum);
}

#[test]
fn a_frame_smaller_than_one_cell_writes_a_zero_flat_cut() {
    check_a_frame_smaller_than_one_cell_writes_a_zero_flat_cut(run_spectrum);
}

#[test]
fn a_frame_whose_size_is_not_a_multiple_of_eight_ignores_partial_cells() {
    check_a_frame_whose_size_is_not_a_multiple_of_eight_ignores_partial_cells(run_spectrum);
}

#[test]
fn a_frame_smaller_than_one_cell_writes_zero_bands() {
    check_a_frame_smaller_than_one_cell_writes_zero_bands(run_spectrum);
}

pub(crate) fn check_white_noise_reads_the_same_rms_in_every_band(run: SpectrumRunner) {
    let frame = noise_frame(FULL_HD, 7);
    let bands = run(FULL_HD, &frame).bands;
    let cells = cell_energies(FULL_HD, &frame, 0);
    let rank = quartile_rank(cells.len());
    let expected = host_bands(&cells, rank);

    assert_eq!(bands.len(), BANDS);
    assert_within(&bands, &expected, 0.01, "the host reference");

    let mean = bands.iter().sum::<f32>() / BANDS as f32;
    let flat = vec![mean; BANDS];
    assert_within(&bands, &flat, 0.05, "the band mean");
}

pub(crate) fn check_texture_outside_the_flattest_quarter_is_ignored(run: SpectrumRunner) {
    let mut frame = noise_frame(FULL_HD, 11);
    let half = (WIDTH / 2) as usize;

    for y in 0..HEIGHT as usize {
        for x in 0..half {
            let wave_x = (x as f32 * 0.7).sin();
            let wave_y = (y as f32 * 0.9).cos();
            frame[y * WIDTH as usize + x] += 0.3 * wave_x * wave_y;
        }
    }

    let bands = run(FULL_HD, &frame).bands;
    let all_cells = FULL_HD.cells_x() * FULL_HD.cells_y();
    let flat_cells = cell_energies(FULL_HD, &frame, half / CELL);
    let rank = quartile_rank(all_cells);
    let expected = host_bands(&flat_cells, rank);

    assert_within(&bands, &expected, 0.01, "the flat half alone");
}

pub(crate) fn check_fine_grain_reads_higher_in_the_high_bands(run: SpectrumRunner) {
    let width = WIDTH as usize;
    let mut frame = vec![0.0f32; width * HEIGHT as usize];
    let cells_x = FULL_HD.cells_x();

    for cell_y in 0..FULL_HD.cells_y() {
        for cell_x in 0..cells_x {
            let cell = (cell_y * cells_x + cell_x) as u32;
            let origin = cell_y * CELL * width + cell_x * CELL;
            write_fine_grain_cell(&mut frame, origin, cell);
        }
    }

    let bands = run(FULL_HD, &frame).bands;
    let cells = cell_energies(FULL_HD, &frame, 0);
    let rank = quartile_rank(cells.len());
    let expected = host_bands(&cells, rank);
    let ratio = fine_over_coarse(&bands);
    let expected_ratio = fine_over_coarse(&expected);

    assert_within(&bands, &expected, 0.01, "the host reference");
    assert!(ratio >= 1.5, "high over low reads {ratio}, host {expected_ratio}");
}

/// The mean rms of the bands from [FINE_BAND] on over the mean rms of the bands below it.
fn fine_over_coarse(bands: &[f32]) -> f32 {
    let coarse = &bands[..FINE_BAND - 1];
    let fine = &bands[FINE_BAND - 1..];
    let coarse_mean = coarse.iter().sum::<f32>() / coarse.len() as f32;
    let fine_mean = fine.iter().sum::<f32>() / fine.len() as f32;

    fine_mean / coarse_mean
}

/// Writes one cell of grain whose bands from [FINE_BAND] on carry twice the rms of the rest.
fn write_fine_grain_cell(frame: &mut [f32], origin: usize, cell: u32) {
    let width = WIDTH as usize;
    let mut coefficients = [0.0f64; CELL * CELL];

    for u in 0..CELL {
        for v in 0..CELL {
            let index = u * CELL + v;
            let seed_index = cell * 64 + index as u32;
            let unit = seeded_unit_gaussian(seed_index, 3);
            let sample = f64::from(unit);
            let scale = if u + v >= FINE_BAND { 2.0 } else { 1.0 };
            coefficients[index] = sample * scale * f64::from(SIGMA);
        }
    }

    coefficients[0] = f64::from(BASE) * CELL as f64;

    for y in 0..CELL {
        for x in 0..CELL {
            let mut sample = 0.0f64;

            for u in 0..CELL {
                for v in 0..CELL {
                    let vertical = dct8_basis(u as u32, y as u32);
                    let horizontal = dct8_basis(v as u32, x as u32);
                    sample += coefficients[u * CELL + v] * vertical * horizontal;
                }
            }

            frame[origin + y * width + x] = sample as f32;
        }
    }
}

#[test]
fn the_band_words_stay_zero_with_the_frame_spectrum_off() {
    let client = test_gpu_client();
    let state = luma_state(&client, FULL_HD, false);
    let frame = noise_frame(FULL_HD, 5);
    let ring = client.upload(&frame).expect("upload frame");

    state.queue_spatial_stats(&ring, 0).expect("the stats queue");
    let bands = state.read_bands(0);

    assert!(!state.has_spectrum());
    assert!(bands.iter().all(|&band| band == 0.0), "the bands read {bands:?}");
}

pub(crate) fn check_the_flat_cut_is_the_lower_quartile_cell_ac_energy(run: SpectrumRunner) {
    let white = noise_frame(FULL_HD, 7);
    let mut fine = vec![0.0f32; white.len()];
    let width = WIDTH as usize;
    let cells_x = FULL_HD.cells_x();

    for cell_y in 0..FULL_HD.cells_y() {
        for cell_x in 0..cells_x {
            let cell = (cell_y * cells_x + cell_x) as u32;
            let origin = cell_y * CELL * width + cell_x * CELL;
            write_fine_grain_cell(&mut fine, origin, cell);
        }
    }

    for (name, frame) in [("white noise", white), ("fine grain", fine)] {
        let cells = cell_energies(FULL_HD, &frame, 0);
        let rank = quartile_rank(cells.len());
        let expected = host_flat_cut(&cells, rank);
        let cut = run(FULL_HD, &frame).flat_cut;

        assert!(expected > 0.0, "{name} has a host cut");
        assert!(
            (cut / expected - 1.0).abs() <= 1.0e-4,
            "{name} reads {cut}, expected {expected}"
        );
    }
}

#[test]
fn the_flat_cut_stays_zero_with_the_frame_spectrum_off() {
    let client = test_gpu_client();
    let state = luma_state(&client, FULL_HD, false);
    let frame = noise_frame(FULL_HD, 5);
    let ring = client.upload(&frame).expect("upload frame");

    state.queue_spatial_stats(&ring, 0).expect("the stats queue");

    assert_eq!(state.read_flat_cut(0), 0.0);
}

pub(crate) fn check_a_frame_smaller_than_one_cell_writes_a_zero_flat_cut(run: SpectrumRunner) {
    let plane = Plane { width: 6, height: 5 };
    let frame = noise_frame(plane, 17);
    let cut = run(plane, &frame).flat_cut;

    assert_eq!(cut, 0.0);
}

pub(crate) fn check_a_frame_whose_size_is_not_a_multiple_of_eight_ignores_partial_cells(run: SpectrumRunner) {
    let plane = Plane {
        width: 61,
        height: 45,
    };
    let frame = noise_frame(plane, 13);
    let bands = run(plane, &frame).bands;
    let cells = cell_energies(plane, &frame, 0);
    let rank = quartile_rank(cells.len());
    let expected = host_bands(&cells, rank);

    assert_eq!(cells.len(), 35);
    assert_within(&bands, &expected, 0.001, "the whole cells alone");
}

pub(crate) fn check_a_frame_smaller_than_one_cell_writes_zero_bands(run: SpectrumRunner) {
    let plane = Plane { width: 6, height: 5 };
    let frame = noise_frame(plane, 17);
    let bands = run(plane, &frame).bands;

    assert_eq!(bands.len(), BANDS);
    assert!(bands.iter().all(|&band| band == 0.0), "the bands read {bands:?}");
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn a_plain_front_leaves_the_frame_spectrum_off() {
    let client = crate::testing::test_gpu_client();
    let params = NlmParams {
        temporal_radius: 1,
        hq: Some(HqParams::default()),
        ..NlmParams::default()
    };
    let denoiser = NlmDenoiser::new(&client, params, 64, 48).expect("build denoiser");
    let noise = denoiser.measured_noise().expect("the noise is measured");

    assert!(!noise.has_spectrum());
}

/// The entries of the 8-point DCT basis.
const BASIS_ENTRIES: u32 = 64;

/// Frames in each parity ring, so the transformed frame sits past the first.
const RING_FRAMES: u32 = 2;

/// The ring slot each parity case transforms.
const PARITY_SLOT: u32 = 1;

/// The workgroup size of the finish the twins run on.
const TWIN_THREADS: u32 = 1024;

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

/// Every slot's reading from one spectrum chain.
struct ChainOutput {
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

    let readings = client.read(&readings);

    ChainOutput {
        readings: readings.expect("read the readings"),
    }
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
fn dct8_basis_literal_matches_host_table() {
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
fn queue_small_frame(client: &GpuClient, batch: &SelectBatch, threads: u32) -> Result<u32, GpuError> {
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
    let batch = SelectBatch::new(&client, lanes + 1, &min_counts, &[SPECTRUM_QUERY]).unwrap();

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
    let batch = SelectBatch::new(&client, lanes, &[0, 0], &queries).unwrap();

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
