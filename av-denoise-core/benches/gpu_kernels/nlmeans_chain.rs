use std::sync::{Arc, Mutex};

use av_denoise_core::PrefilterMode;
use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::kernels::{gpu_zero_buffers, nlm_finish};
use av_denoise_core::bench_api::nlmeans_gpu::{
    AccumBuffers,
    ChainInputs,
    ChainScratch,
    NlmGeometry,
    run_main_chain_into,
    run_pilot_chain_into,
    run_separable_chain_into,
};
use av_denoise_core::bench_api::tune_sites::{AccumOutputs, WindowCandidate, WindowPass, WindowSite};
use av_denoise_core::bench_api::{
    BLOCK_X,
    BLOCK_Y,
    ChannelMode,
    DERIVED_PILOT_H2_INV_NORM,
    DerivedValues,
    HostIo,
    MAX_GRID_1D,
    NlmDenoiser,
    NlmParams,
};
use av_denoise_core::tune::VariantSite;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::{
    BLOCK_1D,
    HEIGHT,
    PATCH_RADIUS,
    SEARCH_RADIUS,
    WIDTH,
    block_sync,
    h2_inv_norm,
    make_synthetic_frame,
};

/// Temporal radius for the main and separable chain rows.
const CHAIN_TEMPORAL_RADIUS: u32 = 2;

/// Patch radius for the separable chain row.
const SEPARABLE_PATCH_RADIUS: u32 = 9;

/// Luma channel count for every chain row.
const CHANNELS: u32 = 1;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    let main_params = chain_params(CHAIN_TEMPORAL_RADIUS, PATCH_RADIUS);
    let main_bench = DenoiserChainBench {
        name: "nlm_chain/main_t2_1080p_c1",
        client: cubecl.clone(),
        params: main_params.clone(),
    };
    let main_launch = main_chain_launch(gpu, main_params);
    compare_or_report(cubecl, &main_bench, gpu, main_launch);

    let sep_params = chain_params(CHAIN_TEMPORAL_RADIUS, SEPARABLE_PATCH_RADIUS);
    let sep_bench = DenoiserChainBench {
        name: "nlm_chain/separable_p9_t2_1080p_c1",
        client: cubecl.clone(),
        params: sep_params.clone(),
    };
    let sep_launch = separable_chain_launch(gpu, sep_params);
    compare_or_report(cubecl, &sep_bench, gpu, sep_launch);

    let pilot_params = chain_params(0, PATCH_RADIUS);
    let pilot_bench = PilotChainBench {
        client: cubecl.clone(),
    };
    let pilot_launch = pilot_chain_launch(gpu, pilot_params);
    compare_or_report(cubecl, &pilot_bench, gpu, pilot_launch);
}

fn chain_params(temporal_radius: u32, patch_radius: u32) -> NlmParams {
    NlmParams {
        temporal_radius,
        search_radius: SEARCH_RADIUS,
        patch_radius,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq: None,
    }
}

fn upload_chain_inputs(gpu: &GpuClient, temporal_radius: u32) -> Result<ChainInputs, GpuError> {
    let geometry = NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels: CHANNELS,
    };
    let total_frames = (1 + 2 * temporal_radius) as usize;
    let frame = make_synthetic_frame(WIDTH, HEIGHT, CHANNELS);
    let mut ring = Vec::with_capacity(frame.len() * total_frames);
    for _ in 0..total_frames {
        ring.extend_from_slice(&frame);
    }

    let h2 = h2_inv_norm();
    let derived = DerivedValues {
        h2_inv_norm: h2,
        pilot_h2_inv_norm: h2,
        ..DerivedValues::default()
    };
    let derived_words = derived.to_words();
    let side = (2 * SEARCH_RADIUS + 1) as usize;
    let zero_offsets = vec![0.0_f32; side * side];

    let input_ring = gpu.upload(&ring)?;
    let noise = gpu.upload(&derived_words)?;
    let spatial_offsets = gpu.upload(&zero_offsets)?;
    let pilot_offsets = gpu.upload(&zero_offsets)?;
    let inputs = ChainInputs {
        geometry,
        input_ring,
        reference_ring: None,
        noise,
        spatial_offsets,
        pilot_offsets,
        confidence: None,
        ring_start: 0,
    };

    Ok(inputs)
}

fn main_chain_launch(
    gpu: &GpuClient,
    params: NlmParams,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let inputs = upload_chain_inputs(gpu, params.temporal_radius)?;
    let accum = AccumBuffers::alloc(gpu, inputs.geometry)?;
    let frame_bytes = inputs.geometry.frame_words() * WORD_BYTES;
    let output = gpu.alloc(frame_bytes)?;

    let launch = move |gpu: &GpuClient| run_main_chain_into(gpu, &inputs, &params, &accum, &output);
    Ok(launch)
}

fn separable_chain_launch(
    gpu: &GpuClient,
    params: NlmParams,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let inputs = upload_chain_inputs(gpu, params.temporal_radius)?;
    let scratch = ChainScratch::alloc(gpu, inputs.geometry)?;

    let launch = move |gpu: &GpuClient| run_separable_chain_into(gpu, &inputs, &params, &scratch);
    Ok(launch)
}

fn pilot_chain_launch(
    gpu: &GpuClient,
    params: NlmParams,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let inputs = upload_chain_inputs(gpu, 0)?;
    let accum = AccumBuffers::alloc(gpu, inputs.geometry)?;
    let frame_bytes = inputs.geometry.frame_words() * WORD_BYTES;
    let reference_ring = gpu.alloc(frame_bytes)?;

    let launch =
        move |gpu: &GpuClient| run_pilot_chain_into(gpu, &inputs, &params, 0, &reference_ring, &accum);
    Ok(launch)
}

/// CubeCL `NlmDenoiser` main or separable chain benchmark over a pre-filled temporal ring.
struct DenoiserChainBench {
    /// Benchmark row name.
    name: &'static str,
    /// CubeCL client.
    client: Client,
    /// NLMeans parameters selecting windowed or separable path.
    params: NlmParams,
}

impl Benchmark for DenoiserChainBench {
    type Input = Arc<Mutex<NlmDenoiser>>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let mut denoiser = NlmDenoiser::new(&self.client, self.params.clone(), WIDTH, HEIGHT);
        let frame = make_synthetic_frame(WIDTH, HEIGHT, CHANNELS);
        let total_frames = 1 + 2 * self.params.temporal_radius;
        for _ in 0..total_frames {
            denoiser.push_frame(&frame);
        }

        let shared = Mutex::new(denoiser);
        Arc::new(shared)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let mut denoiser = input.lock().map_err(|error| error.to_string())?;
        let submitted = denoiser.denoise_submit_gpu();
        let output = submitted.map_err(|error| error.to_string())?;
        if output.is_none() {
            return Err("denoiser window was not filled".to_string());
        }

        Ok(())
    }

    fn name(&self) -> String {
        self.name.to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Device handles for the 3-dispatch CubeCL spatial pilot chain.
#[derive(Clone)]
struct PilotHandles {
    /// Single-frame noisy input ring.
    input: Handle,
    /// Single-frame reference output ring.
    reference: Handle,
    /// Running weighted pixel sums.
    accum: Handle,
    /// Running weight sums.
    weight_sum: Handle,
    /// Running maximum weights.
    max_weight: Handle,
    /// Derived noise words.
    noise: Handle,
    /// Pilot noise offset lookup table.
    offsets: Handle,
    /// Offset table length in words.
    offsets_len: usize,
}

/// CubeCL spatial pilot chain benchmark (zero, single window, finish).
struct PilotChainBench {
    /// CubeCL client.
    client: Client,
}

impl Benchmark for PilotChainBench {
    type Input = PilotHandles;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let frame = make_synthetic_frame(WIDTH, HEIGHT, CHANNELS);
        let frame_bytes = f32::as_bytes(&frame);
        let pixels = (WIDTH * HEIGHT) as usize;
        let pixel_bytes = pixels * size_of::<f32>();

        let h2 = h2_inv_norm();
        let derived = DerivedValues {
            h2_inv_norm: h2,
            pilot_h2_inv_norm: h2,
            ..DerivedValues::default()
        };
        let derived_words = derived.to_words();
        let derived_bytes = f32::as_bytes(&derived_words);

        let side = (2 * SEARCH_RADIUS + 1) as usize;
        let offsets_len = side * side;
        let zero_offsets = vec![0.0_f32; offsets_len];
        let offset_bytes = f32::as_bytes(&zero_offsets);

        let input = self.client.create_from_slice(frame_bytes);
        let reference = self.client.empty(pixel_bytes);
        let accum = self.client.empty(pixel_bytes);
        let weight_sum = self.client.empty(pixel_bytes);
        let max_weight = self.client.empty(pixel_bytes);
        let noise = self.client.create_from_slice(derived_bytes);
        let offsets = self.client.create_from_slice(offset_bytes);

        PilotHandles {
            input,
            reference,
            accum,
            weight_sum,
            max_weight,
            noise,
            offsets,
            offsets_len,
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let pixels = (WIDTH * HEIGHT) as usize;
        let grid = (pixels as u32).div_ceil(BLOCK_1D).min(MAX_GRID_1D);
        let total_threads = grid * BLOCK_1D;

        let zero_count = CubeCount::new_1d(grid);
        let zero_dim = CubeDim::new_1d(BLOCK_1D);
        let zero_accum = unsafe { BufferArg::from_raw_parts(input.accum.clone(), pixels) };
        let zero_wsum = unsafe { BufferArg::from_raw_parts(input.weight_sum.clone(), pixels) };
        let zero_wmax = unsafe { BufferArg::from_raw_parts(input.max_weight.clone(), pixels) };
        unsafe {
            gpu_zero_buffers::launch_unchecked(
                &self.client,
                zero_count,
                zero_dim,
                zero_accum,
                zero_wsum,
                zero_wmax,
                pixels as u32,
                pixels as u32,
                total_threads,
            );
        }

        let outputs = AccumOutputs {
            accum: input.accum.clone(),
            weight_sum: input.weight_sum.clone(),
            max_weight: input.max_weight.clone(),
            accum_len: pixels,
            pixels,
        };
        let pass = WindowPass::Single {
            offsets: input.offsets,
            offsets_len: input.offsets_len,
        };
        let site = WindowSite {
            client: self.client.clone(),
            pass,
            input: input.input.clone(),
            reference: None,
            ring_len: pixels,
            outputs,
            frame_t: 0,
            noise: input.noise,
            h2_field: DERIVED_PILOT_H2_INV_NORM,
            width: WIDTH,
            height: HEIGHT,
            channels: CHANNELS,
            patch_radius: PATCH_RADIUS,
            search_radius: SEARCH_RADIUS,
        };
        site.launch(WindowCandidate::Block32x8, &site.outputs);

        let cubes_x = WIDTH.div_ceil(BLOCK_X);
        let cubes_y = HEIGHT.div_ceil(BLOCK_Y);
        let finish_count = CubeCount::new_2d(cubes_x, cubes_y);
        let finish_dim = CubeDim::new_2d(BLOCK_X, BLOCK_Y);
        let finish_input = unsafe { BufferArg::from_raw_parts(input.input, pixels) };
        let finish_ref = unsafe { BufferArg::from_raw_parts(input.reference, pixels) };
        let finish_accum = unsafe { BufferArg::from_raw_parts(input.accum, pixels) };
        let finish_wsum = unsafe { BufferArg::from_raw_parts(input.weight_sum, pixels) };
        let finish_wmax = unsafe { BufferArg::from_raw_parts(input.max_weight, pixels) };
        unsafe {
            nlm_finish::launch_unchecked(
                &self.client,
                finish_count,
                finish_dim,
                CHANNELS as usize,
                finish_input,
                finish_ref,
                finish_accum,
                finish_wsum,
                finish_wmax,
                0,
                0,
                1.0,
                WIDTH,
                HEIGHT,
                CHANNELS,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "nlm_chain/pilot_1080p_c1".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
