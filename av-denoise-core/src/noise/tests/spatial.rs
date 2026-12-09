use cubecl::prelude::*;

use crate::engine::align::StorageAlign;
use crate::noise::spatial::{
    IMMERKAER_LANES,
    NoiseCtx,
    noise_partials_slot_stride_bytes,
    noise_partials_slot_view,
    partials_len,
    run_noise_estimate,
    sigma_block_p25_from_partials,
    sigma_from_abs_sum,
};
use crate::tune::tests::runtime::test_client;

/// Hand-computed interior areas of a 70x20 frame's ragged 3x3 block grid, summing to 1224.
const RAGGED_CUBE_AREAS: [[f32; 3]; 3] = [[217.0, 224.0, 35.0], [248.0, 256.0, 40.0], [93.0, 96.0, 15.0]];

#[test]
fn sigma_from_abs_sum_zero_for_zero_response() {
    let sigma = sigma_from_abs_sum(0.0, 64, 64);
    assert_eq!(sigma, 0.0);
}

#[test]
fn partials_len_matches_cube_grid() {
    let lanes = IMMERKAER_LANES as usize;
    let one_cube = partials_len(32, 8);
    let spilled = partials_len(33, 9);
    let full_hd = partials_len(1920, 1080);

    assert_eq!(one_cube, lanes); // exactly one BLOCK_X x BLOCK_Y cube
    assert_eq!(spilled, 4 * lanes); // spills into a 2x2 cube grid
    assert_eq!(full_hd, 60 * 135 * lanes);
}

#[test]
fn noise_partials_slot_stride_bytes_pads_odd_cube_count() {
    // One block's 8 bytes pad up to the next 32-byte multiple.
    let align = StorageAlign::new(32);
    let stride = noise_partials_slot_stride_bytes(32, 8, align);
    assert_eq!(stride, 32);
}

#[test]
fn noise_partials_slot_stride_bytes_aligned_count_unchanged() {
    // A 2x4 grid's 64 bytes are already a multiple of 32.
    let align = StorageAlign::new(32);
    let stride = noise_partials_slot_stride_bytes(33, 25, align);
    assert_eq!(stride, 64);
}

/// The area cancels out of each block's sigma, so a uniform response gives every block the same
/// sigma as the frame-wide estimate.
#[test]
fn sigma_block_p25_from_partials_uniform_response_matches_frame_wide() {
    let width = 70;
    let height = 20;
    let channels = 1;
    let response = 0.02f32;

    let mut partials = vec![0.0f32; 3 * 3 * IMMERKAER_LANES as usize];
    let mut total_sum = 0.0f32;
    for (cube_y, row) in RAGGED_CUBE_AREAS.iter().enumerate() {
        for (cube_x, &area) in row.iter().enumerate() {
            let sum = response * area;
            partials[(cube_y * 3 + cube_x) * IMMERKAER_LANES as usize] = sum;
            total_sum += sum;
        }
    }

    let sigma_low = sigma_block_p25_from_partials(&partials, channels, width, height);
    let expected = sigma_from_abs_sum(total_sum, width, height);

    assert!(
        (sigma_low[0] - expected).abs() < expected * 1e-4,
        "uniform response should reproduce the frame-wide estimate {expected}, got {}",
        sigma_low[0]
    );
}

/// Nine blocks get a shuffled 1..=9 run of 8-bit sigmas, so the lower quartile lands exactly on
/// the third smallest.
#[test]
fn sigma_block_p25_from_partials_distinct_sums_pick_expected_cube() {
    let width = 70;
    let height = 20;
    let channels = 1;
    let sigma_targets_255 = [5.0f32, 2.0, 8.0, 1.0, 9.0, 3.0, 7.0, 4.0, 6.0];

    let mut partials = vec![0.0f32; 3 * 3 * IMMERKAER_LANES as usize];
    for (cube_y, row) in RAGGED_CUBE_AREAS.iter().enumerate() {
        for (cube_x, &area) in row.iter().enumerate() {
            let cube = cube_y * 3 + cube_x;
            let sigma_target = sigma_targets_255[cube] / 255.0;
            let sum = sigma_target * 6.0 * area / std::f32::consts::FRAC_PI_2.sqrt();
            partials[cube * IMMERKAER_LANES as usize] = sum;
        }
    }

    let sigma_low = sigma_block_p25_from_partials(&partials, channels, width, height);
    let expected = 3.0 / 255.0;
    assert!(
        (sigma_low[0] - expected).abs() < 1e-4,
        "expected the lower quartile to land on the third-smallest cube sigma {expected}, got {}",
        sigma_low[0]
    );
}

#[test]
fn a_partials_slot_view_reads_only_its_slot() {
    let client = test_client();
    let align = StorageAlign::from_client(&client);
    let (width, height) = (70u32, 20u32);
    let frame_count = 3u32;
    let slot = 2u32;
    let stride_bytes = noise_partials_slot_stride_bytes(width, height, align);
    let stride_floats = stride_bytes as usize / size_of::<f32>();
    let ring_len = frame_count as usize * stride_floats;
    let partials: Vec<f32> = (0..ring_len).map(|index| 0.5 * index as f32).collect();
    let partials_bytes = f32::as_bytes(&partials);
    let partials_buf = client.create_from_slice(partials_bytes);

    let view = noise_partials_slot_view(&partials_buf, width, height, frame_count, slot, align);
    let bytes = client.read_one(view).expect("the view reads back");
    let values = f32::from_bytes(&bytes);

    let start = slot as usize * stride_floats;
    let end = start + partials_len(width, height);
    assert_eq!(values, &partials[start..end]);
}

/// The width, height and channels of a frame with no pixels, so it has no blocks.
pub(crate) const EMPTY_FRAME: (u32, u32, u32) = (0, 8, 1);

/// The results rows of each empty-frame ring.
pub(crate) const EMPTY_RING_FRAMES: u32 = 4;

/// The results row an empty-frame estimate writes.
pub(crate) const EMPTY_SLOT: u32 = 2;

/// Every results row after a CubeCL estimate of [EMPTY_FRAME] into [EMPTY_SLOT], with every other
/// row left NaN.
pub(crate) fn empty_frame_results(client: &Client) -> Vec<f32> {
    let (width, height, channels) = EMPTY_FRAME;
    let input_words = [0.0_f32];
    let partials_words = [f32::NAN; IMMERKAER_LANES as usize];
    let results_fill = vec![f32::NAN; (EMPTY_RING_FRAMES * IMMERKAER_LANES) as usize];

    let input_bytes = f32::as_bytes(&input_words);
    let input = client.create_from_slice(input_bytes);
    let partials_bytes = f32::as_bytes(&partials_words);
    let partials = client.create_from_slice(partials_bytes);
    let results_bytes = f32::as_bytes(&results_fill);
    let results = client.create_from_slice(results_bytes);

    let ctx = NoiseCtx {
        width,
        height,
        channels,
        frame_count: EMPTY_RING_FRAMES,
        frame: EMPTY_SLOT,
        slot: EMPTY_SLOT,
        input_buf: &input,
        partials_buf: &partials,
        results_buf: &results,
    };
    run_noise_estimate(client, &ctx).expect("the estimate queues");

    let bytes = client.read_one(results).expect("the results read back");
    f32::from_bytes(&bytes).to_vec()
}

/// Panics unless `run` leaves zeros in row [EMPTY_SLOT] and NaN in every other row.
pub(crate) fn check_an_empty_frame_zeroes_only_its_results_row(run: impl FnOnce() -> Vec<f32>) {
    let results = run();
    let rows = results.chunks(IMMERKAER_LANES as usize);

    for (row, values) in rows.enumerate() {
        if row == EMPTY_SLOT as usize {
            let zeros = values.iter().all(|value| value.to_bits() == 0);
            assert!(zeros, "row {row} holds {values:?}, not zeros");
            continue;
        }

        let untouched = values.iter().all(|value| value.is_nan());
        assert!(untouched, "row {row} holds {values:?}, not the NaN fill");
    }
}

#[test]
fn an_empty_frame_zeroes_only_its_results_row() {
    let client = test_client();
    check_an_empty_frame_zeroes_only_its_results_row(|| empty_frame_results(&client));
}
