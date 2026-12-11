use super::NoiseParityCase;
use crate::engine::align::StorageAlign;
use crate::gpu::parity::assert_field_parity;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError};
use crate::noise::FrameGeometry;
use crate::noise::spatial::{
    IMMERKAER_LANES,
    RESULTS_PER_SLOT,
    noise_partials_slot_stride_bytes,
    partials_len,
    run_noise_estimate,
    sigma_block_p25_from_partials,
    sigma_from_abs_sum,
};
use crate::noise::tests::reference::{host_noise_partials, host_noise_reduce};
use crate::testing::test_gpu_client;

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

/// The width, height and channels of a frame with no pixels, so it has no blocks.
pub(crate) const EMPTY_FRAME: (u32, u32, u32) = (0, 8, 1);

/// The results rows of each empty-frame ring.
pub(crate) const EMPTY_RING_FRAMES: u32 = 4;

/// The results row an empty-frame estimate writes.
pub(crate) const EMPTY_SLOT: u32 = 2;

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

/// Frames in each test ring.
const RING_FRAMES: u32 = 4;

/// A storage alignment past the device's, so ring slots carry padding.
const PADDED_ALIGN: u64 = 256;

/// The partials of one slot and every results row after an estimate.
struct Estimate {
    /// The per-block partial sums of the estimated slot.
    partials: Vec<f32>,
    /// Every slot's results row.
    results: Vec<f32>,
}

/// A ring of `case` on the rust-gpu client, with its partials ring and results rows.
struct GpuRing {
    /// The interleaved frames, one per slot.
    input: GpuBuffer,
    /// The partial sums, one padded slot per frame.
    partials: GpuBuffer,
    /// One results row per slot.
    results: GpuBuffer,
    /// The padded byte stride between partials slots.
    stride_bytes: u64,
}

impl GpuRing {
    /// Uploads `ring`, with every partials and results word set to `fill`.
    fn new(
        client: &GpuClient,
        case: NoiseParityCase,
        ring: &[f32],
        align: StorageAlign,
        fill: f32,
    ) -> GpuRing {
        let stride_bytes = noise_partials_slot_stride_bytes(case.width, case.height, align);
        let partials_words = (stride_bytes * u64::from(RING_FRAMES)) as usize / size_of::<f32>();
        let partials_fill = vec![fill; partials_words];
        let results_fill = vec![fill; RING_FRAMES as usize * RESULTS_PER_SLOT];

        let input = client.upload(ring).expect("upload the ring");
        let partials = client.upload(&partials_fill).expect("upload the partials");
        let results = client.upload(&results_fill).expect("upload the results");
        GpuRing {
            input,
            partials,
            results,
            stride_bytes,
        }
    }

    fn estimate(&self, client: &GpuClient, case: NoiseParityCase, slot: u32) {
        let results = self.results.whole();
        let queued = self.queue(client, case, slot, results);
        queued.expect("the estimate queues");
    }

    /// Queues the estimate of `slot` into `results`, with the partials of `slot`.
    fn queue(
        &self,
        client: &GpuClient,
        case: NoiseParityCase,
        slot: u32,
        results: BufferRange<'_>,
    ) -> Result<(), GpuError> {
        let partials_bytes = (partials_len(case.width, case.height) * size_of::<f32>()) as u64;
        let partials_offset = u64::from(slot) * self.stride_bytes;
        let partials = self.partials.range(partials_offset, partials_bytes);
        let geometry = case.geometry();

        run_noise_estimate(
            client,
            &self.input,
            partials,
            results,
            geometry,
            case.channels,
            slot,
        )
    }

    fn read_partials(&self, client: &GpuClient) -> Vec<f32> {
        client.read(&self.partials).expect("read the partials")
    }

    fn read_results(&self, client: &GpuClient) -> Vec<f32> {
        client.read(&self.results).expect("read the results")
    }

    /// The first words of `slot` in a partials ring read back with [GpuRing::read_partials].
    fn slot_words(&self, partials: &[f32], case: NoiseParityCase, slot: u32) -> Vec<f32> {
        let stride_words = self.stride_bytes as usize / size_of::<f32>();
        let start = slot as usize * stride_words;
        let end = start + partials_len(case.width, case.height);
        partials[start..end].to_vec()
    }
}

fn rust_gpu_estimate(client: &GpuClient, case: NoiseParityCase, ring: &[f32], slot: u32) -> Estimate {
    let align = StorageAlign::new(PADDED_ALIGN);
    let gpu_ring = GpuRing::new(client, case, ring, align, f32::NAN);
    gpu_ring.estimate(client, case, slot);

    let partials_ring = gpu_ring.read_partials(client);
    let partials = gpu_ring.slot_words(&partials_ring, case, slot);
    let results = gpu_ring.read_results(client);
    Estimate { partials, results }
}

/// The host reference estimate over frame 0 of `ring`.
fn reference_estimate(case: NoiseParityCase, ring: &[f32]) -> Estimate {
    let partials = host_noise_partials(ring, case.width, case.height, case.channels);
    let block_count = partials.len() as u32 / IMMERKAER_LANES;
    let results = host_noise_reduce(&partials, block_count);
    Estimate { partials, results }
}

/// A `width` by `height` luma frame of mid-grey with `amplitude` added on even pixels and taken
/// away on odd ones.
///
/// Every interior pixel gives the same mask response of 16 times `amplitude`.
fn checkerboard(width: u32, height: u32, amplitude: f32) -> Vec<f32> {
    let mut frame = Vec::with_capacity((width * height) as usize);

    for y in 0..height {
        for x in 0..width {
            let sign = if (x + y) % 2 == 0 { 1.0 } else { -1.0 };
            frame.push(0.5 + sign * amplitude);
        }
    }

    frame
}

#[test]
fn noise_estimate_matches_the_host_reference_on_rust_gpu() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for case in NoiseParityCase::all() {
        let ring = case.noisy_ring(1, case.channels + 7);
        let expected = reference_estimate(case, &ring);
        let got = rust_gpu_estimate(&gpu, case, &ring, 0);

        let partials_label = format!("{case:?} partials");
        let results_label = format!("{case:?} results");
        let got_results = &got.results[..RESULTS_PER_SLOT];
        assert_field_parity(
            api,
            &partials_label,
            &expected.partials,
            &got.partials,
            IMMERKAER_LANES,
        );
        assert_field_parity(
            api,
            &results_label,
            &expected.results,
            got_results,
            IMMERKAER_LANES,
        );
    }
}

#[test]
fn sigma_from_abs_sum_zero_for_zero_response_on_rust_gpu() {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: 64,
        height: 64,
        channels: 1,
    };
    let ring = vec![0.5_f32; case.pixels() * RING_FRAMES as usize];

    let estimate = rust_gpu_estimate(&gpu, case, &ring, 0);
    let sigma = sigma_from_abs_sum(estimate.results[0], case.width, case.height);

    assert_eq!(sigma, 0.0);
}

/// The area cancels out of each block's sigma, so a uniform response gives every block the same
/// sigma as the frame-wide estimate.
#[test]
fn sigma_block_p25_from_partials_uniform_response_matches_frame_wide_on_rust_gpu() {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: 70,
        height: 20,
        channels: 1,
    };
    let frame = checkerboard(case.width, case.height, 0.01);
    let ring = frame.repeat(RING_FRAMES as usize);

    let estimate = rust_gpu_estimate(&gpu, case, &ring, 0);
    let sigma_low = sigma_block_p25_from_partials(&estimate.partials, case.channels, case.width, case.height);
    let expected = sigma_from_abs_sum(estimate.results[0], case.width, case.height);

    assert!(
        (sigma_low[0] - expected).abs() < expected * 1e-4,
        "uniform response should reproduce the frame-wide estimate {expected}, got {}",
        sigma_low[0]
    );
}

#[test]
fn a_partials_slot_view_reads_only_its_slot_on_rust_gpu() {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: 70,
        height: 20,
        channels: 1,
    };
    let slot = 2;
    let align = StorageAlign::new(PADDED_ALIGN);
    let frame = checkerboard(case.width, case.height, 0.01);
    let ring = frame.repeat(RING_FRAMES as usize);

    let gpu_ring = GpuRing::new(&gpu, case, &ring, align, 1.0e30);
    gpu_ring.estimate(&gpu, case, slot);

    let partials = gpu_ring.read_partials(&gpu);
    let results = gpu_ring.read_results(&gpu);
    let slot_partials = gpu_ring.slot_words(&partials, case, slot);
    let slot_start = slot as usize * gpu_ring.stride_bytes as usize / size_of::<f32>();
    let slot_end = slot_start + slot_partials.len();
    let row_start = slot as usize * RESULTS_PER_SLOT;
    let total: f32 = slot_partials.iter().step_by(RESULTS_PER_SLOT).sum();

    let untouched = partials
        .iter()
        .enumerate()
        .filter(|(index, _)| !(slot_start..slot_end).contains(index))
        .all(|(_, &value)| value == 1.0e30);
    assert!(
        untouched,
        "the estimate wrote outside slot {slot} of the partials ring"
    );

    let expected = sigma_from_abs_sum(total, case.width, case.height);
    let got = sigma_from_abs_sum(results[row_start], case.width, case.height);
    assert!(
        (got - expected).abs() < expected * 1e-4,
        "the reduce should read only slot {slot}, expected sigma {expected}, got {got}"
    );
}

/// Every results row after a rust-gpu estimate of [EMPTY_FRAME] into [EMPTY_SLOT], with every
/// other row left NaN.
fn empty_frame_results_on_rust_gpu(client: &GpuClient) -> Vec<f32> {
    let (width, height, channels) = EMPTY_FRAME;
    let input_words = [0.0_f32];
    let partials_words = [f32::NAN; IMMERKAER_LANES as usize];
    let results_fill = vec![f32::NAN; (EMPTY_RING_FRAMES * IMMERKAER_LANES) as usize];

    let input = client.upload(&input_words).expect("upload the input");
    let partials = client.upload(&partials_words).expect("upload the partials");
    let results = client.upload(&results_fill).expect("upload the results");
    let geometry = FrameGeometry { width, height };

    let queued = run_noise_estimate(
        client,
        &input,
        partials.whole(),
        results.whole(),
        geometry,
        channels,
        EMPTY_SLOT,
    );
    queued.expect("the estimate queues");

    client.read(&results).expect("read the results")
}

#[test]
fn an_empty_frame_zeroes_only_its_results_row_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_an_empty_frame_zeroes_only_its_results_row(|| empty_frame_results_on_rust_gpu(&gpu));
}

/// A 64x16 luma ring of [RING_FRAMES] frames, with its partials and results set to 1.0.
fn small_ring(client: &GpuClient) -> (NoiseParityCase, GpuRing) {
    let case = NoiseParityCase {
        width: 64,
        height: 16,
        channels: 1,
    };
    let ring = case.noisy_ring(RING_FRAMES, 3);
    let align = StorageAlign::new(PADDED_ALIGN);
    let gpu_ring = GpuRing::new(client, case, &ring, align, 1.0);

    (case, gpu_ring)
}

/// Panics unless `gpu_ring`'s partials and results still hold the 1.0 of [small_ring].
fn assert_nothing_written(client: &GpuClient, gpu_ring: &GpuRing) {
    let partials = gpu_ring.read_partials(client);
    let results = gpu_ring.read_results(client);
    let untouched = partials.iter().chain(&results).all(|&value| value == 1.0);
    assert!(untouched, "a refused estimate wrote to the ring");
}

#[test]
fn results_short_of_the_slot_row_are_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (case, gpu_ring) = small_ring(&gpu);
    let slot = RING_FRAMES - 1;
    let short_bytes = u64::from(slot) * (RESULTS_PER_SLOT * size_of::<f32>()) as u64;
    let short = gpu_ring.results.range(0, short_bytes);

    let refused = gpu_ring.queue(&gpu, case, slot, short);
    let mismatch = matches!(
        &refused,
        Err(GpuError::LaunchMismatch {
            what: "results bytes",
            ..
        })
    );
    assert!(mismatch, "short results gave {refused:?}");
    assert_nothing_written(&gpu, &gpu_ring);
}

#[test]
fn a_slot_past_the_ring_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (case, gpu_ring) = small_ring(&gpu);
    let rows = (RING_FRAMES + 1) as usize * RESULTS_PER_SLOT;
    let results_fill = vec![1.0_f32; rows];
    let results = gpu.upload(&results_fill).expect("upload the results");
    let results_range = results.whole();

    let refused = gpu_ring.queue(&gpu, case, RING_FRAMES, results_range);
    let mismatch = matches!(
        &refused,
        Err(GpuError::LaunchMismatch {
            what: "input bytes",
            ..
        })
    );
    assert!(mismatch, "a slot past the ring gave {refused:?}");
    assert_nothing_written(&gpu, &gpu_ring);
}

#[test]
fn three_channels_are_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (case, gpu_ring) = small_ring(&gpu);
    let three_channels = NoiseParityCase { channels: 3, ..case };
    let results = gpu_ring.results.whole();

    let refused = gpu_ring.queue(&gpu, three_channels, 0, results);
    let mismatch = matches!(refused, Err(GpuError::ChannelCount { channels: 3, .. }));
    assert!(mismatch, "three channels gave {refused:?}");
}
