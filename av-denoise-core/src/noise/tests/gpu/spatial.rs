use cubecl::prelude::*;

use super::{NoiseParityCase, assert_sum_parity, cubecl_client};
use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::nlmeans::tests::noise_reference::{reference_noise_partial, reference_noise_reduce};
use crate::noise::gpu::FrameGeometry;
use crate::noise::gpu::spatial::run_noise_estimate;
use crate::noise::spatial::{
    NoiseCtx,
    RESULTS_PER_SLOT,
    noise_partials_slot_stride_bytes,
    noise_partials_slot_view,
    partials_len,
    run_noise_estimate as run_cubecl_noise_estimate,
    sigma_block_p25_from_partials,
    sigma_from_abs_sum,
};
use crate::noise::{IMMERKAER_BLOCK_X, IMMERKAER_BLOCK_Y, IMMERKAER_LANES, NOISE_BLOCK_1D};
use crate::testing::test_gpu_client;

/// Frames in each test ring, enough for the highest slot in [PARITY_SLOTS].
const RING_FRAMES: u32 = 4;

/// The ring slots each parity case runs in.
const PARITY_SLOTS: [u32; 2] = [0, 3];

/// A storage alignment past the device's, so ring slots carry padding.
const PADDED_ALIGN: u64 = 256;

/// The partials of one slot and every results row after an estimate.
struct Estimate {
    partials: Vec<f32>,
    results: Vec<f32>,
}

/// A ring of `case` on the rust-gpu client, with its partials ring and results rows.
struct GpuRing {
    input: GpuBuffer,
    partials: GpuBuffer,
    results: GpuBuffer,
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
        let partials_bytes = (partials_len(case.width, case.height) * size_of::<f32>()) as u64;
        let partials_offset = u64::from(slot) * self.stride_bytes;
        let partials = self.partials.range(partials_offset, partials_bytes);
        let geometry = FrameGeometry {
            width: case.width,
            height: case.height,
        };

        let queued = run_noise_estimate(
            client,
            &self.input,
            partials,
            self.results.whole(),
            geometry,
            case.channels,
            slot,
        );
        queued.expect("the estimate queues");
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

fn cubecl_estimate(client: &Client, case: NoiseParityCase, ring: &[f32], slot: u32) -> Estimate {
    let align = StorageAlign::from_client(client);
    let stride_bytes = noise_partials_slot_stride_bytes(case.width, case.height, align);
    let partials_words = (stride_bytes * u64::from(RING_FRAMES)) as usize / size_of::<f32>();
    let partials_fill = vec![f32::NAN; partials_words];
    let results_fill = vec![f32::NAN; RING_FRAMES as usize * RESULTS_PER_SLOT];

    let ring_bytes = f32::as_bytes(ring);
    let input = client.create_from_slice(ring_bytes);
    let partials_bytes = f32::as_bytes(&partials_fill);
    let partials_ring = client.create_from_slice(partials_bytes);
    let results_bytes = f32::as_bytes(&results_fill);
    let results = client.create_from_slice(results_bytes);
    let partials =
        noise_partials_slot_view(&partials_ring, case.width, case.height, RING_FRAMES, slot, align);

    let ctx = NoiseCtx {
        width: case.width,
        height: case.height,
        channels: case.channels,
        frame_count: RING_FRAMES,
        frame: slot,
        slot,
        input_buf: &input,
        partials_buf: &partials,
        results_buf: &results,
    };
    run_cubecl_noise_estimate(client, &ctx).expect("the estimate queues");

    let partials = read_cubecl(client, partials);
    let results = read_cubecl(client, results);
    Estimate { partials, results }
}

/// Runs the single-thread reference kernels over frame 0 of `ring`.
fn reference_estimate(client: &Client, case: NoiseParityCase, ring: &[f32]) -> Estimate {
    let partials_count = partials_len(case.width, case.height);
    let block_count = partials_count as u32 / IMMERKAER_LANES;
    let cubes_x = case.width.div_ceil(IMMERKAER_BLOCK_X);
    let cubes_y = case.height.div_ceil(IMMERKAER_BLOCK_Y);
    let partials_fill = vec![f32::NAN; partials_count];
    let results_fill = vec![f32::NAN; RESULTS_PER_SLOT];

    let ring_bytes = f32::as_bytes(ring);
    let input = client.create_from_slice(ring_bytes);
    let partials_bytes = f32::as_bytes(&partials_fill);
    let partials = client.create_from_slice(partials_bytes);
    let results_bytes = f32::as_bytes(&results_fill);
    let results = client.create_from_slice(results_bytes);

    unsafe {
        let input_arg = BufferArg::from_raw_parts(input.clone(), ring.len());
        let partials_arg = BufferArg::from_raw_parts(partials.clone(), partials_count);
        reference_noise_partial::launch_unchecked(
            client,
            CubeCount::new_2d(cubes_x, cubes_y),
            CubeDim::new_2d(IMMERKAER_BLOCK_X, IMMERKAER_BLOCK_Y),
            case.channels as usize,
            input_arg,
            partials_arg,
            0,
            case.width,
            case.height,
            case.channels,
            IMMERKAER_BLOCK_X,
            IMMERKAER_BLOCK_Y,
        );
    }

    unsafe {
        let partials_arg = BufferArg::from_raw_parts(partials.clone(), partials_count);
        let results_arg = BufferArg::from_raw_parts(results.clone(), RESULTS_PER_SLOT);
        reference_noise_reduce::launch_unchecked(
            client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(NOISE_BLOCK_1D),
            partials_arg,
            results_arg,
            0,
            block_count,
            NOISE_BLOCK_1D,
        );
    }

    let partials = read_cubecl(client, partials);
    let results = read_cubecl(client, results);
    Estimate { partials, results }
}

fn read_cubecl(client: &Client, handle: cubecl::server::Handle) -> Vec<f32> {
    let bytes = client.read_one(handle).expect("read the cubecl buffer");
    f32::from_bytes(&bytes).to_vec()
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
fn noise_estimate_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for case in NoiseParityCase::all() {
        let ring = case.noisy_ring(RING_FRAMES, case.channels);

        for slot in PARITY_SLOTS {
            let expected = cubecl_estimate(&cubecl, case, &ring, slot);
            let got = rust_gpu_estimate(&gpu, case, &ring, slot);

            let label = format!("{case:?} slot {slot}");
            let partials_label = format!("{label} partials");
            let results_label = format!("{label} results");
            assert_sum_parity(api, &partials_label, &expected.partials, &got.partials);
            assert_sum_parity(api, &results_label, &expected.results, &got.results);
        }
    }
}

#[test]
fn noise_estimate_matches_the_reference_kernels() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for case in NoiseParityCase::all() {
        let ring = case.noisy_ring(1, case.channels + 7);
        let expected = reference_estimate(&cubecl, case, &ring);
        let got = rust_gpu_estimate(&gpu, case, &ring, 0);

        let partials_label = format!("{case:?} partials");
        let results_label = format!("{case:?} results");
        let got_results = &got.results[..RESULTS_PER_SLOT];
        assert_sum_parity(api, &partials_label, &expected.partials, &got.partials);
        assert_sum_parity(api, &results_label, &expected.results, got_results);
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
