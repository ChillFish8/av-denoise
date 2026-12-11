use av_denoise_core::bench_api::gpu_io::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::nlmeans_gpu::{
    AccumBuffers,
    AccumulateShape,
    NlmGeometry,
    run_accumulate,
    run_distance,
    run_distance_pair,
    run_finish,
    zero_accumulators,
};
use av_denoise_core::bench_api::tune_sites::AccumulateCandidate;
use av_denoise_core::tune::SiteCandidate;

use super::{CHANNELS, HEIGHT, Q_X, Q_Y, WIDTH, make_synthetic_frame, measure_or_report};

const ACCUMULATE_WEIGHT: f32 = 0.5;
const FINISH_ACCUM: f32 = 0.25;
const FINISH_WEIGHT_SUM: f32 = 1.0;
const FINISH_MAX_WEIGHT: f32 = 0.8;
const FINISH_WREF: f32 = 1.0;

pub fn run_all(gpu: &GpuClient) {
    for &(channels, _) in CHANNELS {
        let name = format!("nlm_zero_accumulators/1080p_c{channels}");
        let launch = zero_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        for &candidate in AccumulateCandidate::ALL {
            let candidate_name = candidate.name();
            let name = format!("nlm_accumulate/{candidate_name}/1080p_{channel_name}");
            let shape = AccumulateShape::from(candidate);
            let launch = accumulate_launch(gpu, shape, channels);
            measure_or_report(&name, gpu, launch);
        }
    }

    for &(channels, channel_name) in CHANNELS {
        let name = format!("nlm_finish_1080p_{channel_name}");
        let launch = finish_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        let name = format!("nlm_distance_1080p_{channel_name}");
        let launch = distance_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        let name = format!("nlm_distance_pair_1080p_{channel_name}");
        let launch = distance_pair_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }
}

fn geometry(channels: u32) -> NlmGeometry {
    NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
    }
}

fn filled_sums(
    gpu: &GpuClient,
    channels: u32,
    accum: f32,
    weight_sum: f32,
    max_weight: f32,
) -> Result<AccumBuffers, GpuError> {
    let pixels = (WIDTH * HEIGHT) as usize;
    let accum_values = vec![accum; pixels * channels as usize];
    let sum_values = vec![weight_sum; pixels];
    let max_values = vec![max_weight; pixels];

    Ok(AccumBuffers {
        accum: gpu.upload(&accum_values)?,
        weight_sum: gpu.upload(&sum_values)?,
        max_weight: gpu.upload(&max_values)?,
    })
}

fn frame_buffer(gpu: &GpuClient, channels: u32) -> Result<GpuBuffer, GpuError> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);

    gpu.upload(&frame)
}

fn pixel_buffer(gpu: &GpuClient) -> Result<GpuBuffer, GpuError> {
    let pixel_bytes = u64::from(WIDTH * HEIGHT) * WORD_BYTES;

    gpu.alloc(pixel_bytes)
}

fn zero_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let sums = filled_sums(gpu, channels, 0.0, 0.0, 0.0)?;

    let launch = move |gpu: &GpuClient| zero_accumulators(gpu, &sums);
    Ok(launch)
}

fn accumulate_launch(
    gpu: &GpuClient,
    shape: AccumulateShape,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let input = frame_buffer(gpu, channels)?;
    let weight_values = vec![ACCUMULATE_WEIGHT; (WIDTH * HEIGHT) as usize];
    let weights = gpu.upload(&weight_values)?;
    let sums = filled_sums(gpu, channels, 0.0, 0.0, 0.0)?;
    let frame_geometry = geometry(channels);

    let launch = move |gpu: &GpuClient| {
        run_accumulate(gpu, shape, frame_geometry, &input, &weights, &sums, 0, (Q_X, Q_Y))
    };
    Ok(launch)
}

fn finish_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let input = frame_buffer(gpu, channels)?;
    let frame_bytes = u64::from(WIDTH * HEIGHT * channels) * WORD_BYTES;
    let output = gpu.alloc(frame_bytes)?;
    let sums = filled_sums(gpu, channels, FINISH_ACCUM, FINISH_WEIGHT_SUM, FINISH_MAX_WEIGHT)?;
    let frame_geometry = geometry(channels);

    let launch =
        move |gpu: &GpuClient| run_finish(gpu, frame_geometry, &input, &output, &sums, 0, 0, FINISH_WREF);
    Ok(launch)
}

fn distance_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frames = frame_buffer(gpu, channels)?;
    let dist = pixel_buffer(gpu)?;
    let frame_geometry = geometry(channels);

    let launch = move |gpu: &GpuClient| run_distance(gpu, frame_geometry, &frames, &dist, 0, (Q_X, Q_Y));
    Ok(launch)
}

fn distance_pair_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frames = frame_buffer(gpu, channels)?;
    let dist_fwd = pixel_buffer(gpu)?;
    let dist_bwd = pixel_buffer(gpu)?;
    let frame_geometry = geometry(channels);

    let launch = move |gpu: &GpuClient| {
        run_distance_pair(
            gpu,
            frame_geometry,
            &frames,
            &dist_fwd,
            &dist_bwd,
            0,
            0,
            0,
            (Q_X, Q_Y),
        )
    };
    Ok(launch)
}
