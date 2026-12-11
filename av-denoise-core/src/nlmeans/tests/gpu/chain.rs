use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::gpu::parity::{cubecl_client, read_cubecl};
use crate::gpu::{GpuApi, GpuClient, WORD_BYTES};
use crate::motion::neighbour_idx_for_k;
use crate::nlmeans::NlmDenoiser;
use crate::nlmeans::denoiser::PassFields;
use crate::nlmeans::gpu::NlmGeometry;
use crate::nlmeans::gpu::chain::{
    ChainConfidence,
    ChainInputs,
    run_main_chain,
    run_pilot_chain,
    run_separable_chain,
    separable_offsets,
};
use crate::nlmeans::gpu::window::aligned_slot_words;
use crate::nlmeans::params::{ChannelMode, HqParams, NlmParams};
use crate::nlmeans::prefilter::{DEFAULT_PILOT_STRENGTH_SCALE, PrefilterMode};
use crate::nlmeans::tests::reference::pixel::{
    host_accumulate,
    host_distance,
    host_distance_pair,
    host_finish,
};
use crate::nlmeans::tests::reference::separable::{
    BoxShape,
    ConfidenceGrid,
    PairLaunch,
    host_horizontal_sum,
    host_vertical_weight,
    host_vweight_pair_accumulate,
};
use crate::nlmeans::tests::reference::window::{
    HostAccum as WindowHostAccum,
    HostConfidence,
    HostWindow,
    HostWindowPair,
    host_window_pair,
    host_window_single,
};
use crate::nlmeans::tests::reference::{HostAccum, noisy_ring};
use crate::noise::{
    DERIVED_H2_INV_NORM,
    DERIVED_NOISE_OFFSET,
    DERIVED_PILOT_H2_INV_NORM,
    DERIVED_WORDS,
    spatial_offset_index,
    spatial_offset_lut_len,
};
use crate::testing::test_gpu_client;

/// Frame sizes covered by the CubeCL chain parity tests.
const CHAIN_PARITY_SIZES: [(u32, u32); 2] = [(1920, 1080), (641, 359)];

/// Frame sizes covered by the host-reference chain tests.
const HOST_CHAIN_SIZES: [(u32, u32); 2] = [(96, 64), (7, 5)];

/// Temporal radius for every chain test.
const TEMPORAL_RADIUS: u32 = 2;

/// Search radius for every chain test.
const SEARCH_RADIUS: u32 = 2;

/// Patch radius for the windowed main and pilot chains.
const MAIN_PATCH_RADIUS: u32 = 4;

/// Patch radius for the separable chain.
const SEPARABLE_PATCH_RADIUS: u32 = 9;

/// Fixed noise sigma for HQ confidence chain tests.
const FIXED_SIGMA: f32 = 8.0 / 255.0;

/// Seed for the noisy input ring.
const INPUT_SEED: u64 = 0x51a7;

/// Seed for the separate reference ring.
const REFERENCE_SEED: u64 = 0x9e37;

/// Motion block step for host-reference confidence grids.
const HOST_CONF_STEP: u32 = 8;

/// Minimum PSNR in dB on the 0..=1 scale for a bounded chain comparison.
const CHAIN_MIN_PSNR_DB: f64 = 100.0;

/// Largest allowed per-sample absolute error for a bounded chain comparison.
const CHAIN_MAX_ABS_DIFF: f32 = 1.0e-4;

/// Threshold above which a sample counts toward the tail-fraction budget.
const CHAIN_TAIL_THRESHOLD: f32 = 1.0e-6;

/// Largest allowed fraction of samples differing by more than [CHAIN_TAIL_THRESHOLD].
const CHAIN_MAX_TAIL_FRACTION: f64 = 0.001;

/// Configuration for one CubeCL chain parity case.
#[derive(Debug, Clone, Copy)]
struct ChainCase {
    /// Frame width in pixels.
    width: u32,
    /// Frame height in pixels.
    height: u32,
    /// Luma or chroma mode.
    channels: ChannelMode,
    /// Whether distances read a separate reference ring.
    reference: bool,
    /// Whether motion confidence scales temporal neighbour weights.
    confidence: bool,
}

/// Host-side confidence buffers for all temporal neighbours of a chain.
struct HostConfidencePlanes {
    /// One plane per neighbour in `neighbour_idx_for_k` order.
    planes: Vec<Vec<f32>>,
    /// Pixels between neighbouring motion blocks.
    step: u32,
    /// Motion blocks across the frame.
    blocks_x: u32,
    /// Motion blocks down the frame.
    blocks_y: u32,
}

impl HostConfidencePlanes {
    fn varied(width: u32, height: u32, temporal_radius: u32, step: u32) -> HostConfidencePlanes {
        let blocks_x = width.div_ceil(step).max(1);
        let blocks_y = height.div_ceil(step).max(1);
        let blocks = (blocks_x * blocks_y) as usize;
        let neighbours = (2 * temporal_radius) as usize;
        let mut planes = Vec::with_capacity(neighbours);

        for neighbour in 0..neighbours {
            let mut plane = Vec::with_capacity(blocks);
            for block in 0..blocks {
                let hash = ((block as u32).wrapping_mul(37) ^ (neighbour as u32).wrapping_mul(101)) % 76;
                let value = 0.25 + (hash as f32) * 0.01;
                plane.push(value);
            }

            planes.push(plane);
        }

        HostConfidencePlanes {
            planes,
            step,
            blocks_x,
            blocks_y,
        }
    }

    fn upload_cubecl(&self, client: &Client, stride_words: usize) -> Handle {
        let neighbours = self.planes.len();
        let mut packed = vec![0.0_f32; neighbours * stride_words];
        for (neighbour, plane) in self.planes.iter().enumerate() {
            let start = neighbour * stride_words;
            let end = start + plane.len();
            packed[start..end].copy_from_slice(plane);
        }

        let bytes = f32::as_bytes(&packed);
        client.create_from_slice(bytes)
    }

    fn upload_gpu(&self, gpu: &GpuClient) -> ChainConfidence {
        let alignment = gpu.properties().storage_offset_alignment;
        let block_count = self.blocks_x * self.blocks_y;
        let slot_words = aligned_slot_words(block_count, alignment);
        let neighbours = self.planes.len();
        let mut packed = vec![0.0_f32; neighbours * slot_words as usize];

        for (neighbour, plane) in self.planes.iter().enumerate() {
            let start = neighbour * slot_words as usize;
            let end = start + plane.len();
            packed[start..end].copy_from_slice(plane);
        }

        let buffer = gpu.upload(&packed).expect("upload chain confidence");
        ChainConfidence {
            buffer,
            slot_words,
            step: self.step,
            blocks_x: self.blocks_x,
            blocks_y: self.blocks_y,
        }
    }

    fn pair_grid(&self, temporal_radius: u32, q_k: i32) -> ConfidenceGrid {
        let fwd_idx = neighbour_idx_for_k(temporal_radius, q_k) as usize;
        let bwd_idx = neighbour_idx_for_k(temporal_radius, -q_k) as usize;

        ConfidenceGrid {
            forward: self.planes[fwd_idx].clone(),
            backward: self.planes[bwd_idx].clone(),
            step: self.step,
            blocks_x: self.blocks_x,
            blocks_y: self.blocks_y,
        }
    }
}

fn chain_params(channels: ChannelMode, patch_radius: u32, reference: bool, confidence: bool) -> NlmParams {
    let prefilter = if reference && patch_radius <= MAIN_PATCH_RADIUS {
        PrefilterMode::NlmSpatial {
            strength_scale: DEFAULT_PILOT_STRENGTH_SCALE,
        }
    } else if reference {
        PrefilterMode::Bilateral {
            sigma_s: 3.0,
            sigma_r: 0.08,
        }
    } else {
        PrefilterMode::None
    };

    let hq = if confidence {
        let params = HqParams {
            temporal_confidence: true,
            ..HqParams::with_sigma(FIXED_SIGMA)
        };
        Some(params)
    } else {
        None
    };

    NlmParams {
        temporal_radius: TEMPORAL_RADIUS,
        search_radius: SEARCH_RADIUS,
        patch_radius,
        strength: 1.5,
        self_weight: 1.0,
        channels,
        prefilter,
        hq,
    }
}

/// Checks the chain comparison rule on `expected` and `got`.
///
/// Both slices must hold finite values with matching NaNs, PSNR at least [CHAIN_MIN_PSNR_DB],
/// every sample within [CHAIN_MAX_ABS_DIFF], and at most [CHAIN_MAX_TAIL_FRACTION] differing by
/// more than [CHAIN_TAIL_THRESHOLD].
fn assert_chain_parity(_api: GpuApi, label: &str, expected: &[f32], got: &[f32]) {
    assert_eq!(
        expected.len(),
        got.len(),
        "{label}: expected {} samples, got {}",
        expected.len(),
        got.len()
    );

    let mut sum_sq = 0.0_f64;
    let mut max_abs = 0.0_f32;
    let mut max_index = 0_usize;
    let mut tail_count = 0_usize;

    for (index, (&exp, &act)) in expected.iter().zip(got.iter()).enumerate() {
        assert_eq!(
            exp.is_nan(),
            act.is_nan(),
            "{label}: NaN mismatch at {index}, expected {exp}, got {act}"
        );
        if exp.is_nan() {
            continue;
        }

        let diff = (exp - act).abs();
        if diff > max_abs {
            max_abs = diff;
            max_index = index;
        }

        if diff > CHAIN_TAIL_THRESHOLD {
            tail_count += 1;
        }

        let diff_f64 = f64::from(diff);
        sum_sq += diff_f64 * diff_f64;
    }

    let count = expected.len().max(1) as f64;
    let mse = sum_sq / count;
    let psnr_db = if mse == 0.0 {
        f64::INFINITY
    } else {
        -10.0 * mse.log10()
    };
    let tail_fraction = tail_count as f64 / count;

    assert!(
        psnr_db >= CHAIN_MIN_PSNR_DB,
        "{label}: PSNR {psnr_db:.2} dB is below {CHAIN_MIN_PSNR_DB} dB (max_abs={max_abs:.3e} at {max_index})"
    );
    assert!(
        max_abs <= CHAIN_MAX_ABS_DIFF,
        "{label}: max abs diff {max_abs:.3e} at {max_index} exceeds {CHAIN_MAX_ABS_DIFF:.1e} \
         (expected {}, got {})",
        expected[max_index],
        got[max_index]
    );
    assert!(
        tail_fraction <= CHAIN_MAX_TAIL_FRACTION,
        "{label}: {tail_count}/{} ({:.4}%) exceed {CHAIN_TAIL_THRESHOLD:.1e}, limit is {:.2}%",
        expected.len(),
        tail_fraction * 100.0,
        CHAIN_MAX_TAIL_FRACTION * 100.0
    );
}

/// Populates a CubeCL `NlmDenoiser` and matching rust-gpu [ChainInputs] from the same host data.
fn build_cubecl_and_gpu_inputs(
    cubecl: &Client,
    gpu: &GpuClient,
    case: ChainCase,
    patch_radius: u32,
) -> (NlmDenoiser, ChainInputs, NlmParams) {
    let params = chain_params(case.channels, patch_radius, case.reference, case.confidence);
    let mut denoiser = NlmDenoiser::new(cubecl, params.clone(), case.width, case.height);
    let channels = case.channels.count();
    let total_frames = params.total_frames();

    let input_data = noisy_ring(case.width, case.height, channels, total_frames, INPUT_SEED);
    let input_bytes = f32::as_bytes(&input_data);
    let input_handle = cubecl.create_from_slice(input_bytes);
    denoiser.input_buf = input_handle.clone();
    if denoiser.compensated_input_buf.is_some() {
        denoiser.compensated_input_buf = Some(input_handle);
    }

    let mut gpu_reference = None;
    if case.reference {
        let ref_data = noisy_ring(case.width, case.height, channels, total_frames, REFERENCE_SEED);
        let ref_bytes = f32::as_bytes(&ref_data);
        let ref_handle = cubecl.create_from_slice(ref_bytes);
        denoiser.reference_buf = Some(ref_handle.clone());
        if denoiser.compensated_reference_buf.is_some() {
            denoiser.compensated_reference_buf = Some(ref_handle);
        }

        let uploaded = gpu.upload(&ref_data).expect("upload reference ring");
        gpu_reference = Some(uploaded);
    }

    let mut gpu_confidence = None;
    if case.confidence {
        let mc_ctx = denoiser
            .mc_ctx
            .as_ref()
            .expect("confidence case allocates motion context");
        let conf_planes =
            HostConfidencePlanes::varied(case.width, case.height, params.temporal_radius, mc_ctx.step);
        let stride = mc_ctx.conf_stride() as usize;
        let conf_handle = conf_planes.upload_cubecl(cubecl, stride);
        let fields = PassFields {
            vectors: denoiser.placeholder.clone(),
            confidence: conf_handle,
        };
        denoiser.window_fields = Some(fields);

        let uploaded = conf_planes.upload_gpu(gpu);
        gpu_confidence = Some(uploaded);
    }

    let derived_handle = denoiser.derived_handle();
    let derived_words = read_cubecl(cubecl, derived_handle);
    let spatial_handle = denoiser.spatial_offsets_handle();
    let spatial_words = read_cubecl(cubecl, spatial_handle);
    let pilot_handle = denoiser.pilot_offsets_handle();
    let pilot_words = read_cubecl(cubecl, pilot_handle);

    let geometry = NlmGeometry {
        width: case.width,
        height: case.height,
        channels,
    };
    let input_ring = gpu.upload(&input_data).expect("upload input ring");
    let noise = gpu.upload(&derived_words).expect("upload derived words");
    let spatial_offsets = gpu.upload(&spatial_words).expect("upload spatial offsets");
    let pilot_offsets = gpu.upload(&pilot_words).expect("upload pilot offsets");
    let inputs = ChainInputs {
        geometry,
        input_ring,
        reference_ring: gpu_reference,
        noise,
        spatial_offsets,
        pilot_offsets,
        confidence: gpu_confidence,
        ring_start: 0,
    };

    (denoiser, inputs, params)
}

#[test]
fn main_chain_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in CHAIN_PARITY_SIZES {
        for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
            for reference in [false, true] {
                for confidence in [false, true] {
                    let case = ChainCase {
                        width,
                        height,
                        channels,
                        reference,
                        confidence,
                    };
                    let (denoiser, inputs, params) =
                        build_cubecl_and_gpu_inputs(&cubecl, &gpu, case, MAIN_PATCH_RADIUS);

                    denoiser
                        .run_windowed_kernels(0)
                        .expect("cubecl main chain failed");
                    let output_handle = denoiser.outputs[0].clone();
                    let expected = read_cubecl(&cubecl, output_handle);

                    let output = run_main_chain(&gpu, &inputs, &params).expect("rust-gpu main chain failed");
                    let got = gpu.read(&output).expect("read rust-gpu main chain output");

                    let label =
                        format!("main_chain {width}x{height} {channels:?} ref={reference} conf={confidence}");
                    assert_chain_parity(api, &label, &expected, &got);
                }
            }
        }
    }
}

#[test]
fn main_chain_with_pilot_reference_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in CHAIN_PARITY_SIZES {
        for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
            let case = ChainCase {
                width,
                height,
                channels,
                reference: true,
                confidence: false,
            };
            let (denoiser, mut inputs, params) =
                build_cubecl_and_gpu_inputs(&cubecl, &gpu, case, MAIN_PATCH_RADIUS);
            let total_frames = params.total_frames();

            for slot in 0..total_frames {
                denoiser
                    .run_nlm_spatial_pilot(slot)
                    .expect("cubecl pilot chain failed");
            }
            denoiser
                .run_windowed_kernels(0)
                .expect("cubecl main chain with pilot ref failed");
            let output_handle = denoiser.outputs[0].clone();
            let expected = read_cubecl(&cubecl, output_handle);

            let ring_bytes = inputs.geometry.frame_words() * u64::from(total_frames) * WORD_BYTES;
            let reference_ring = gpu.alloc(ring_bytes).expect("alloc pilot reference ring");
            for slot in 0..total_frames {
                run_pilot_chain(&gpu, &inputs, &params, slot, &reference_ring)
                    .expect("rust-gpu pilot chain failed");
            }
            inputs.reference_ring = Some(reference_ring);

            let output =
                run_main_chain(&gpu, &inputs, &params).expect("rust-gpu main chain with pilot ref failed");
            let got = gpu.read(&output).expect("read rust-gpu pilot+main output");

            let label = format!("pilot_plus_main {width}x{height} {channels:?}");
            assert_chain_parity(api, &label, &expected, &got);
        }
    }
}

#[test]
fn separable_chain_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in CHAIN_PARITY_SIZES {
        for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
            for (reference, confidence) in [(false, false), (true, true)] {
                let case = ChainCase {
                    width,
                    height,
                    channels,
                    reference,
                    confidence,
                };
                let (mut denoiser, inputs, params) =
                    build_cubecl_and_gpu_inputs(&cubecl, &gpu, case, SEPARABLE_PATCH_RADIUS);

                denoiser
                    .run_separable_kernels(0)
                    .expect("cubecl separable chain failed");
                let output_handle = denoiser.outputs[0].clone();
                let expected = read_cubecl(&cubecl, output_handle);

                let output =
                    run_separable_chain(&gpu, &inputs, &params).expect("rust-gpu separable chain failed");
                let got = gpu.read(&output).expect("read rust-gpu separable chain output");

                let label = format!(
                    "separable_chain {width}x{height} {channels:?} ref={reference} conf={confidence}"
                );
                assert_chain_parity(api, &label, &expected, &got);
            }
        }
    }
}

/// Composes the separable chain on the host from the per-kernel CPU references.
fn host_separable_chain(
    geometry: NlmGeometry,
    input_ring: &[f32],
    reference_ring: Option<&[f32]>,
    derived: &[f32],
    spatial_offsets: &[f32],
    confidence: Option<&HostConfidencePlanes>,
    params: &NlmParams,
) -> Vec<f32> {
    let pixels = geometry.pixels() as usize;
    let frame_words = geometry.frame_words() as usize;
    let mut sums = HostAccum {
        accum: vec![0.0_f32; frame_words],
        weight_sum: vec![0.0_f32; pixels],
        max_weight: vec![0.0_f32; pixels],
    };

    let shape = BoxShape {
        width: geometry.width,
        height: geometry.height,
        patch_radius: params.patch_radius,
    };
    let center_t = params.temporal_radius;
    let total_frames = params.total_frames() as i32;
    let dist_ring = reference_ring.unwrap_or(input_ring);
    let h2_inv_norm = derived[DERIVED_H2_INV_NORM as usize];
    let offsets = separable_offsets(params.temporal_radius, params.search_radius);

    for (q_k, q_y, q_x) in offsets {
        if q_k == 0 {
            let raw = host_distance(dist_ring, geometry, center_t, (q_x, q_y));
            let hsum = host_horizontal_sum(&raw, shape);
            let table_index = spatial_offset_index(params.search_radius, q_x, q_y) as usize;
            let offset_val = spatial_offsets[table_index];
            let weights = host_vertical_weight(&hsum, shape, h2_inv_norm, offset_val);
            host_accumulate(input_ring, geometry, &weights, &mut sums, center_t, (q_x, q_y));
        } else {
            let frame_fwd = (center_t as i32 + q_k).rem_euclid(total_frames) as u32;
            let frame_bwd = (center_t as i32 - q_k).rem_euclid(total_frames) as u32;
            let distances =
                host_distance_pair(dist_ring, geometry, center_t, frame_fwd, frame_bwd, (q_x, q_y));
            let hsum_fwd = host_horizontal_sum(&distances.forward, shape);
            let hsum_bwd = host_horizontal_sum(&distances.backward, shape);
            let pair_grid = confidence.map(|planes| planes.pair_grid(params.temporal_radius, q_k));
            let launch = PairLaunch {
                geometry,
                patch_radius: params.patch_radius,
                hsum_fwd: &hsum_fwd,
                hsum_bwd: &hsum_bwd,
                ring: input_ring,
                start: &sums,
                confidence: pair_grid.as_ref(),
                noise: derived,
                frames: (frame_fwd, frame_bwd),
                offset: (q_x, q_y),
            };
            sums = host_vweight_pair_accumulate(&launch);
        }
    }

    host_finish(input_ring, geometry, &sums, center_t, params.self_weight)
}

fn fixed_host_derived() -> Vec<f32> {
    let mut derived = vec![0.0_f32; DERIVED_WORDS as usize];
    derived[DERIVED_H2_INV_NORM as usize] = 0.25;
    derived[DERIVED_PILOT_H2_INV_NORM as usize] = 0.12;
    derived[DERIVED_NOISE_OFFSET as usize] = 0.04;
    derived
}

fn fixed_host_offsets(search_radius: u32, base: f32) -> Vec<f32> {
    let len = spatial_offset_lut_len(search_radius);
    let mut table = Vec::with_capacity(len);
    for index in 0..len {
        let value = base + (index as f32) * 0.001;
        table.push(value);
    }

    table
}

#[test]
fn separable_chain_matches_host_reference_on_rust_gpu() {
    let gpu = test_gpu_client();
    let api = gpu.api();
    let derived = fixed_host_derived();
    let spatial = fixed_host_offsets(SEARCH_RADIUS, 0.02);
    let pilot = fixed_host_offsets(SEARCH_RADIUS, 0.03);

    for (width, height) in HOST_CHAIN_SIZES {
        for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
            for (reference, confidence) in [(false, false), (true, true)] {
                let params = chain_params(channels, SEPARABLE_PATCH_RADIUS, reference, confidence);
                let channel_count = channels.count();
                let total_frames = params.total_frames();
                let geometry = NlmGeometry {
                    width,
                    height,
                    channels: channel_count,
                };

                let input_data = noisy_ring(width, height, channel_count, total_frames, INPUT_SEED);
                let ref_data =
                    reference.then(|| noisy_ring(width, height, channel_count, total_frames, REFERENCE_SEED));
                let conf_planes = confidence.then(|| {
                    HostConfidencePlanes::varied(width, height, params.temporal_radius, HOST_CONF_STEP)
                });

                let expected = host_separable_chain(
                    geometry,
                    &input_data,
                    ref_data.as_deref(),
                    &derived,
                    &spatial,
                    conf_planes.as_ref(),
                    &params,
                );

                let gpu_ref = ref_data
                    .as_ref()
                    .map(|data| gpu.upload(data).expect("upload host-ref reference ring"));
                let gpu_conf = conf_planes.as_ref().map(|planes| planes.upload_gpu(&gpu));
                let input_ring = gpu.upload(&input_data).expect("upload host-ref input ring");
                let noise = gpu.upload(&derived).expect("upload host-ref derived");
                let spatial_offsets = gpu.upload(&spatial).expect("upload host-ref spatial");
                let pilot_offsets = gpu.upload(&pilot).expect("upload host-ref pilot");
                let inputs = ChainInputs {
                    geometry,
                    input_ring,
                    reference_ring: gpu_ref,
                    noise,
                    spatial_offsets,
                    pilot_offsets,
                    confidence: gpu_conf,
                    ring_start: 0,
                };

                let output =
                    run_separable_chain(&gpu, &inputs, &params).expect("rust-gpu separable chain failed");
                let got = gpu.read(&output).expect("read rust-gpu separable chain output");

                let label = format!(
                    "separable_host_ref {width}x{height} {channels:?} ref={reference} conf={confidence}"
                );
                assert_chain_parity(api, &label, &expected, &got);
            }
        }
    }
}

/// Composes the windowed pilot chain for one slot on the host.
fn host_pilot_slot(
    geometry: NlmGeometry,
    input_ring: &[f32],
    derived: &[f32],
    pilot_offsets: &[f32],
    params: &NlmParams,
    slot: u32,
) -> Vec<f32> {
    let pixels = geometry.pixels() as usize;
    let frame_words = geometry.frame_words() as usize;
    let zero = WindowHostAccum {
        accum: vec![0.0_f32; frame_words],
        weight_sum: vec![0.0_f32; pixels],
        max_weight: vec![0.0_f32; pixels],
    };

    let window = HostWindow {
        input: input_ring,
        reference: None,
        geometry,
        patch_radius: params.patch_radius,
        search_radius: params.search_radius,
        frame_t: slot,
        h2_inv_norm: derived[DERIVED_PILOT_H2_INV_NORM as usize],
        offsets: pilot_offsets,
    };
    let sums = host_window_single(&window, &zero);
    let finish_sums = HostAccum {
        accum: sums.accum,
        weight_sum: sums.weight_sum,
        max_weight: sums.max_weight,
    };

    host_finish(input_ring, geometry, &finish_sums, slot, params.self_weight)
}

/// Composes the windowed main chain on the host.
fn host_main_chain(
    geometry: NlmGeometry,
    input_ring: &[f32],
    reference_ring: Option<&[f32]>,
    derived: &[f32],
    spatial_offsets: &[f32],
    confidence: Option<&HostConfidencePlanes>,
    params: &NlmParams,
) -> Vec<f32> {
    let pixels = geometry.pixels() as usize;
    let frame_words = geometry.frame_words() as usize;
    let mut sums = WindowHostAccum {
        accum: vec![0.0_f32; frame_words],
        weight_sum: vec![0.0_f32; pixels],
        max_weight: vec![0.0_f32; pixels],
    };

    let center_t = params.temporal_radius;
    let total_frames = params.total_frames() as i32;
    let h2_inv_norm = derived[DERIVED_H2_INV_NORM as usize];
    let noise_offset = derived[DERIVED_NOISE_OFFSET as usize];
    let k_start = -(params.temporal_radius as i32);

    for q_k in k_start..0 {
        let frame_fwd = (center_t as i32 + q_k).rem_euclid(total_frames) as u32;
        let frame_bwd = (center_t as i32 - q_k).rem_euclid(total_frames) as u32;
        let pair_conf = confidence.map(|planes| {
            let fwd_idx = neighbour_idx_for_k(params.temporal_radius, q_k) as usize;
            let bwd_idx = neighbour_idx_for_k(params.temporal_radius, -q_k) as usize;
            HostConfidence {
                forward: &planes.planes[fwd_idx],
                backward: &planes.planes[bwd_idx],
                step: planes.step,
                blocks_x: planes.blocks_x,
                blocks_y: planes.blocks_y,
            }
        });
        let pair = HostWindowPair {
            input: input_ring,
            reference: reference_ring,
            geometry,
            patch_radius: params.patch_radius,
            search_radius: params.search_radius,
            frame_t: center_t,
            frame_fwd,
            frame_bwd,
            h2_inv_norm,
            noise_offset,
            confidence: pair_conf,
        };
        sums = host_window_pair(&pair, &sums);
    }

    let single = HostWindow {
        input: input_ring,
        reference: reference_ring,
        geometry,
        patch_radius: params.patch_radius,
        search_radius: params.search_radius,
        frame_t: center_t,
        h2_inv_norm,
        offsets: spatial_offsets,
    };
    sums = host_window_single(&single, &sums);

    let finish_sums = HostAccum {
        accum: sums.accum,
        weight_sum: sums.weight_sum,
        max_weight: sums.max_weight,
    };
    host_finish(input_ring, geometry, &finish_sums, center_t, params.self_weight)
}

#[test]
fn main_and_pilot_chains_match_host_reference_on_rust_gpu() {
    let gpu = test_gpu_client();
    let api = gpu.api();
    let derived = fixed_host_derived();
    let spatial = fixed_host_offsets(SEARCH_RADIUS, 0.02);
    let pilot = fixed_host_offsets(SEARCH_RADIUS, 0.03);

    for (width, height) in HOST_CHAIN_SIZES {
        for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
            let params = chain_params(channels, MAIN_PATCH_RADIUS, true, true);
            let channel_count = channels.count();
            let total_frames = params.total_frames();
            let geometry = NlmGeometry {
                width,
                height,
                channels: channel_count,
            };

            let input_data = noisy_ring(width, height, channel_count, total_frames, INPUT_SEED);
            let conf_planes =
                HostConfidencePlanes::varied(width, height, params.temporal_radius, HOST_CONF_STEP);

            let mut host_ref_ring = Vec::with_capacity(input_data.len());
            for slot in 0..total_frames {
                let pilot_frame = host_pilot_slot(geometry, &input_data, &derived, &pilot, &params, slot);
                host_ref_ring.extend_from_slice(&pilot_frame);
            }

            let expected = host_main_chain(
                geometry,
                &input_data,
                Some(&host_ref_ring),
                &derived,
                &spatial,
                Some(&conf_planes),
                &params,
            );

            let gpu_conf = conf_planes.upload_gpu(&gpu);
            let input_ring = gpu.upload(&input_data).expect("upload input ring");
            let noise = gpu.upload(&derived).expect("upload derived");
            let spatial_offsets = gpu.upload(&spatial).expect("upload spatial");
            let pilot_offsets = gpu.upload(&pilot).expect("upload pilot");
            let mut inputs = ChainInputs {
                geometry,
                input_ring,
                reference_ring: None,
                noise,
                spatial_offsets,
                pilot_offsets,
                confidence: Some(gpu_conf),
                ring_start: 0,
            };

            let ring_bytes = geometry.frame_words() * u64::from(total_frames) * WORD_BYTES;
            let reference_ring = gpu.alloc(ring_bytes).expect("alloc reference ring");
            for slot in 0..total_frames {
                run_pilot_chain(&gpu, &inputs, &params, slot, &reference_ring)
                    .expect("rust-gpu pilot chain failed");
            }
            inputs.reference_ring = Some(reference_ring);

            let output = run_main_chain(&gpu, &inputs, &params).expect("rust-gpu main chain failed");
            let got = gpu.read(&output).expect("read rust-gpu main chain output");

            let label = format!("main_pilot_host_ref {width}x{height} {channels:?}");
            assert_chain_parity(api, &label, &expected, &got);
        }
    }
}
