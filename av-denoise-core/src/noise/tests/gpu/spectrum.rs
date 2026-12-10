use cubecl::prelude::*;

use super::{NOISE_PARITY_SIZES, NoiseParityCase, cubecl_client, read_cubecl, read_cubecl_u32};
use crate::collab::kernels::transforms::dct8_basis;
use crate::gpu::parity::{FieldBound, assert_bits_eq, assert_fma_field_parity, is_bit_exact};
use crate::gpu::shader_index::DCT8_BASIS_PROBE;
use crate::gpu::{GpuApi, GpuClient, GpuError, Launch};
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
use crate::noise::reading::{
    READING_BANDS,
    READING_FLAT_CUT,
    READING_WORDS,
    SPECTRUM_BANDS,
    SPECTRUM_QUERY,
    SPECTRUM_TAGS,
};
use crate::noise::select::{
    RankRule,
    SELECT_BINS,
    SELECT_DIGIT_BITS,
    SELECT_SHIFTS,
    SELECT_SLOT_WORDS,
    SELECT_SLOTS,
    SLOT_COUNT_WORD,
    SLOT_PREFIX_WORD,
    SLOT_RANK_WORD,
    SLOT_WRITTEN,
    SLOT_WRITTEN_WORD,
    SelectBatch,
    SelectQuery,
    batch_args,
    key_value_host,
    order_key_host,
};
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

/// How far a cell's AC energy, and the cut chosen from them, may stray from CubeCL's.
///
/// rust-gpu rounds every DCT tap once, while the driver splits CubeCL's taps. The largest gap seen
/// is 2.8e-7 relative, and this is about four times that. The rounding error grows slower than the
/// energy, so flat cells get a floor of four times the largest absolute gap seen, 1.4e-6.
const AC_BOUND: FieldBound = FieldBound::with_floor(1.2e-6, 5.6e-6);

/// How far a cell's band energy may stray from CubeCL's.
///
/// The largest gap seen is 9.5e-7, on band energies that reach near zero, so the floor is about
/// four times that gap.
const BAND_BOUND: FieldBound = FieldBound::with_floor(1.2e-6, 4.0e-6);

/// How far a reading's band rms may stray from CubeCL's.
///
/// A near-tie cell selected on one side only moves every band's mean. The largest gap seen is
/// 8.8e-5 relative, at 1080p.
const BAND_RMS_BOUND: FieldBound = FieldBound::relative(4.0e-4);

/// The bound of each cell word, the AC energy then each band.
const CELL_BOUNDS: [FieldBound; SPECTRUM_CELL_WORDS as usize] = cell_bounds();

/// The bound of each reading word. Only the band rms and the flat cut come from the spectrum.
const READING_BOUNDS: [FieldBound; READING_WORDS as usize] = reading_bounds();

/// The largest share of cells a near tie may select on one side only.
const MAX_SELECTION_FLIPS: f64 = 0.01;

/// How far a finish's band rms may stray from the host mean of the cells it selected.
///
/// The finish sums in f32 and the host in f64. The largest gap seen is 4.8e-7, and this is about
/// four times that.
const HOST_BAND_RMS_BOUND: FieldBound = FieldBound::relative(2.0e-6);

const fn cell_bounds() -> [FieldBound; SPECTRUM_CELL_WORDS as usize] {
    let mut bounds = [BAND_BOUND; SPECTRUM_CELL_WORDS as usize];
    bounds[0] = AC_BOUND;
    bounds
}

const fn reading_bounds() -> [FieldBound; READING_WORDS as usize] {
    let mut bounds = [FieldBound::EXACT; READING_WORDS as usize];
    let mut word = READING_BANDS;
    while word < READING_FLAT_CUT {
        bounds[word as usize] = BAND_RMS_BOUND;
        word += 1;
    }

    bounds[READING_FLAT_CUT as usize] = AC_BOUND;
    bounds
}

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

/// Compares two chains over `cell_count` cells.
///
/// The float buffers compare within their bounds. On a bit-exact API the discrete buffers follow a
/// near-tie rule. A cell may be selected on one side only when its AC energy sits within
/// [AC_BOUND] of that side's cut. Each side's keys, cut, slots, histogram and band rms must follow
/// from its own cells.
fn assert_chains_match(label: &str, api: GpuApi, cell_count: u32, expected: &ChainOutput, got: &ChainOutput) {
    let cells_label = format!("{label} cells");
    let readings_label = format!("{label} readings");
    assert_fma_field_parity(api, &cells_label, &expected.cells, &got.cells, &CELL_BOUNDS);
    assert_fma_field_parity(
        api,
        &readings_label,
        &expected.readings,
        &got.readings,
        &READING_BOUNDS,
    );

    if !is_bit_exact(api) {
        return;
    }

    let tags_label = format!("{label} tags");
    assert_bits_eq(&tags_label, &expected.tags, &got.tags);

    assert_selection_near_ties(label, cell_count, expected, got);

    for (side, output) in [("CubeCL", expected), ("rust-gpu", got)] {
        let side_label = format!("{label} {side}");
        assert_keys_encode_cells(&side_label, output, cell_count);
        assert_selection_follows_keys(&side_label, output, cell_count);

        let histogram_label = format!("{side_label} histogram");
        let modelled = modelled_histogram(output, cell_count);
        assert_bits_eq(&histogram_label, &modelled, &output.histogram);

        let reading = slot_words(&output.readings, PARITY_SLOT);
        assert_band_rms_follows_cells(&side_label, &output.cells, cell_count, reading);
    }

    let same_keys = expected.keys == got.keys;
    if same_keys {
        let state_label = format!("{label} state");
        assert_bits_eq(&state_label, &expected.state, &got.state);
    }
}

/// Checks each of `output`'s keys encodes its own cell's AC energy.
fn assert_keys_encode_cells(label: &str, output: &ChainOutput, cell_count: u32) {
    for cell in 0..cell_count as usize {
        let ac = output.cells[cell * SPECTRUM_CELL_WORDS as usize];
        let key = order_key_host(ac);
        assert_eq!(
            output.keys[cell], key,
            "{label}: cell {cell}'s key does not encode its AC energy {ac}"
        );
    }
}

/// Checks `output`'s flat cut and published slots against the rank its own keys give.
///
/// The cut must decode the key [SPECTRUM_QUERY]'s rank picks from the sorted keys. Each slot must
/// hold that key's prefix, the rank left among the keys sharing the prefix, and the key count.
fn assert_selection_follows_keys(label: &str, output: &ChainOutput, cell_count: u32) {
    let mut keys: Vec<u32> = (0..cell_count as usize)
        .filter(|cell| output.tags[*cell] == SPECTRUM_QUERY.tag)
        .map(|cell| output.keys[cell])
        .collect();
    keys.sort_unstable();

    let reading = slot_words(&output.readings, PARITY_SLOT);
    let cut_bits = reading[READING_FLAT_CUT as usize].to_bits();
    let count = keys.len() as u32;
    if count == 0 {
        assert_eq!(
            cut_bits,
            0.0_f32.to_bits(),
            "{label}: an empty frame writes a zero cut"
        );
        return;
    }

    let rank = SPECTRUM_QUERY.rule.rank(count);
    let target = keys[rank as usize];
    let target_value = key_value_host(target);
    assert_eq!(
        cut_bits,
        target_value.to_bits(),
        "{label}: the cut is not the key at rank {rank} of {count}"
    );

    let slots = output.state.chunks(SELECT_SLOT_WORDS as usize);
    let shifts = &SELECT_SHIFTS[..SELECT_SLOTS as usize];
    for (index, (slot, &shift)) in slots.zip(shifts).enumerate() {
        let prefix = target >> shift;
        let below = keys.iter().filter(|key| *key >> shift < prefix).count() as u32;
        let slot_label = format!("{label} slot {index}");

        assert_eq!(slot[SLOT_PREFIX_WORD] >> shift, prefix, "{slot_label} prefix");
        assert_eq!(slot[SLOT_RANK_WORD], rank - below, "{slot_label} remaining rank");
        assert_eq!(slot[SLOT_COUNT_WORD], count, "{slot_label} count");
        assert_eq!(slot[SLOT_WRITTEN_WORD], SLOT_WRITTEN, "{slot_label} written flag");
    }
}

/// Checks the band rms in `reading` against the host mean over `cells` at or below its own cut.
///
/// The host sums in f64, so the check follows the finish whichever near-tie cells it selected.
pub(super) fn assert_band_rms_follows_cells(label: &str, cells: &[f32], cell_count: u32, reading: &[f32]) {
    let cut = reading[READING_FLAT_CUT as usize];
    let expected = host_band_rms(cells, cell_count, cut);
    let bands = &reading[READING_BANDS as usize..READING_FLAT_CUT as usize];

    for (band, (&expected, &got)) in expected.iter().zip(bands).enumerate() {
        let allowed = HOST_BAND_RMS_BOUND.allows(expected, got);
        assert!(
            allowed,
            "{label}: band {} reads {got}, the host mean of its cells is {expected}",
            band + 1
        );
    }
}

/// The band rms of the cells whose AC energy is at or below `cut`, worked out in f64.
fn host_band_rms(cells: &[f32], cell_count: u32, cut: f32) -> Vec<f32> {
    let words = SPECTRUM_CELL_WORDS as usize;
    let selected: Vec<&[f32]> = cells[..cell_count as usize * words]
        .chunks(words)
        .filter(|cell| cell[0] <= cut)
        .collect();
    let selected_count = selected.len() as f64;

    (1..=SPECTRUM_BANDS)
        .map(|band| {
            let energy: f64 = selected.iter().map(|cell| f64::from(cell[band as usize])).sum();
            // The band holds one coefficient per `(u, v)` pair with `u + v` equal to it.
            let coefficients = (band + 1).min(SPECTRUM_BANDS + 1 - band);
            let samples = selected_count * f64::from(coefficients);
            let divisor = if samples > 0.0 { samples } else { 1.0 };
            let mean = energy / divisor;
            mean.sqrt() as f32
        })
        .collect()
}

fn slot_words(readings: &[f32], slot: u32) -> &[f32] {
    let start = (slot * READING_WORDS) as usize;
    let end = start + READING_WORDS as usize;
    &readings[start..end]
}

/// Checks every cell the two finishes select differently is a near tie with its side's cut.
///
/// A finish selects the cells whose AC energy is at or below the cut it writes. A cell selected on
/// one side only must sit within [AC_BOUND] of the cut on CubeCL's side or on rust-gpu's, and at
/// most [MAX_SELECTION_FLIPS] of the cells may flip.
fn assert_selection_near_ties(label: &str, cell_count: u32, expected: &ChainOutput, got: &ChainOutput) {
    let cut_word = (PARITY_SLOT * READING_WORDS + READING_FLAT_CUT) as usize;
    let expected_cut = expected.readings[cut_word];
    let got_cut = got.readings[cut_word];

    let mut flips = 0;
    for cell in 0..cell_count as usize {
        let ac_word = cell * SPECTRUM_CELL_WORDS as usize;
        let expected_ac = expected.cells[ac_word];
        let got_ac = got.cells[ac_word];

        let expected_kept = expected_ac <= expected_cut;
        let got_kept = got_ac <= got_cut;
        if expected_kept == got_kept {
            continue;
        }

        let expected_near = AC_BOUND.allows(expected_cut, expected_ac);
        let got_near = AC_BOUND.allows(got_cut, got_ac);
        assert!(
            expected_near | got_near,
            "{label}: cell {cell} is selected on one side only, AC {expected_ac} against cut \
             {expected_cut} on CubeCL and {got_ac} against {got_cut} on rust-gpu"
        );
        flips += 1;
    }

    let cap = (cell_count as f64 * MAX_SELECTION_FLIPS).ceil() as u32;
    assert!(
        flips <= cap,
        "{label}: {flips} of {cell_count} cells are selected on one side only, past {cap}"
    );
}

/// The histogram rows the three radix passes build from `output`'s keys and published slots.
///
/// Pass 0 counts the top digit of every key tagged 0. Passes 1 and 2 count the next digit of the
/// keys whose prefix matches the slot published before them.
fn modelled_histogram(output: &ChainOutput, cell_count: u32) -> Vec<u32> {
    let bins = SELECT_BINS as usize;
    let [top_shift, middle_shift, _] = SELECT_SHIFTS;
    let middle_mask = (1 << SELECT_DIGIT_BITS[1]) - 1;
    let low_mask = (1 << SELECT_DIGIT_BITS[2]) - 1;

    let first_slot = &output.state[..SELECT_SLOT_WORDS as usize];
    let second_slot = &output.state[SELECT_SLOT_WORDS as usize..];
    let first_written = first_slot[SLOT_WRITTEN_WORD] == SLOT_WRITTEN;
    let second_written = second_slot[SLOT_WRITTEN_WORD] == SLOT_WRITTEN;
    let first_prefix = first_slot[SLOT_PREFIX_WORD] >> top_shift;
    let second_prefix = second_slot[SLOT_PREFIX_WORD] >> middle_shift;

    let mut rows = vec![0_u32; 3 * bins];
    for cell in 0..cell_count as usize {
        if output.tags[cell] != 0 {
            continue;
        }

        let key = output.keys[cell];
        let top_digit = (key >> top_shift) as usize;
        rows[top_digit] += 1;

        if first_written & (key >> top_shift == first_prefix) {
            let digit = ((key >> middle_shift) & middle_mask) as usize;
            rows[bins + digit] += 1;
        }

        if second_written & (key >> middle_shift == second_prefix) {
            let digit = (key & low_mask) as usize;
            rows[2 * bins + digit] += 1;
        }
    }

    rows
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
    let api = client.api();

    for plane in parity_planes() {
        let ring = parity_ring(plane);
        let cell_count = spectrum_cells(plane.width, plane.height);

        for threads in FINISH_THREADS {
            let label = format!("{}x{} on {threads} threads", plane.width, plane.height);
            let expected = cubecl_chain(&cubecl, plane, &ring, PARITY_SLOT, threads);
            let got = rust_gpu_chain(&client, plane, &ring, PARITY_SLOT, threads);

            assert_chains_match(&label, api, cell_count, &expected, &got);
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
