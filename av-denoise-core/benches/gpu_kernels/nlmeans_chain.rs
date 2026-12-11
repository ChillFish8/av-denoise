use av_denoise_core::PrefilterMode;
use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::nlmeans_gpu::{
    AccumBuffers,
    ChainInputs,
    ChainScratch,
    NlmGeometry,
    run_main_chain_into,
    run_pilot_chain_into,
    run_separable_chain_into,
};
use av_denoise_core::bench_api::{ChannelMode, DerivedValues, NlmParams};

use super::{
    HEIGHT,
    PATCH_RADIUS,
    SEARCH_RADIUS,
    SEPARABLE_PATCH_RADIUS,
    WIDTH,
    h2_inv_norm,
    make_synthetic_frame,
    measure_or_report,
};

const CHAIN_TEMPORAL_RADIUS: u32 = 2;
const CHANNELS: u32 = 1;

pub fn run_all(gpu: &GpuClient) {
    let main_params = chain_params(CHAIN_TEMPORAL_RADIUS, PATCH_RADIUS);
    let main_launch = main_chain_launch(gpu, main_params);
    measure_or_report("nlm_chain/main_t2_1080p_c1", gpu, main_launch);

    let sep_params = chain_params(CHAIN_TEMPORAL_RADIUS, SEPARABLE_PATCH_RADIUS);
    let sep_launch = separable_chain_launch(gpu, sep_params);
    measure_or_report("nlm_chain/separable_p9_t2_1080p_c1", gpu, sep_launch);

    let pilot_params = chain_params(0, PATCH_RADIUS);
    let pilot_launch = pilot_chain_launch(gpu, pilot_params);
    measure_or_report("nlm_chain/pilot_1080p_c1", gpu, pilot_launch);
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
