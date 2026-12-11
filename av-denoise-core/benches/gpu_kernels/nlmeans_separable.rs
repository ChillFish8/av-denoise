use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::nlmeans_gpu::{
    AccumBuffers,
    NlmGeometry,
    run_horizontal_sum,
    run_horizontal_sum_pair,
    run_vertical_weight,
    run_vweight_pair_accumulate,
};
use cubecl::prelude::*;

use super::compare_or_report;
use crate::kernels::horizontal_sum::HSumBench;
use crate::kernels::horizontal_sum_pair::HSumPairBench;
use crate::kernels::vertical_weight::VWeightBench;
use crate::kernels::vweight_pair_accumulate::VWeightPairAccBench;
use crate::kernels::{
    CHANNELS,
    HEIGHT,
    Q_X,
    Q_Y,
    SEARCH_RADIUS,
    WIDTH,
    make_synthetic_frame,
    window_noise_words,
};

/// The patch radii every separable kernel has a row at, the smallest and largest it runs.
const PATCH_RADII: [u32; 2] = [9, 16];

/// The value of every row sum and distance the rows read.
const PLANE_VALUE: f32 = 0.5;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for patch_radius in PATCH_RADII {
        let bench = HSumBench {
            client: cubecl.clone(),
            patch_radius,
        };
        let launch = horizontal_launch(gpu, patch_radius);
        compare_or_report(cubecl, &bench, gpu, launch);

        let bench = HSumPairBench {
            client: cubecl.clone(),
            patch_radius,
        };
        let launch = horizontal_pair_launch(gpu, patch_radius);
        compare_or_report(cubecl, &bench, gpu, launch);

        let bench = VWeightBench {
            client: cubecl.clone(),
            patch_radius,
        };
        let launch = vertical_launch(gpu, patch_radius);
        compare_or_report(cubecl, &bench, gpu, launch);

        for &(channels, channel_name) in CHANNELS {
            let bench = VWeightPairAccBench {
                client: cubecl.clone(),
                channels,
                channel_name,
                patch_radius,
            };
            let launch = vertical_pair_launch(gpu, patch_radius, channels);
            compare_or_report(cubecl, &bench, gpu, launch);
        }
    }
}

fn frame_geometry(channels: u32) -> NlmGeometry {
    NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
    }
}

fn plane_bytes() -> u64 {
    u64::from(WIDTH) * u64::from(HEIGHT) * WORD_BYTES
}

fn constant_plane() -> Vec<f32> {
    let pixels = (WIDTH * HEIGHT) as usize;

    vec![PLANE_VALUE; pixels]
}

/// The rust-gpu launch of one horizontal sum row.
fn horizontal_launch(
    gpu: &GpuClient,
    patch_radius: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let geometry = frame_geometry(1);
    let plane = constant_plane();
    let input = gpu.upload(&plane)?;
    let output = gpu.alloc(plane_bytes())?;

    let launch = move |gpu: &GpuClient| run_horizontal_sum(gpu, geometry, patch_radius, &input, &output);

    Ok(launch)
}

/// The rust-gpu launch of one paired horizontal sum row.
fn horizontal_pair_launch(
    gpu: &GpuClient,
    patch_radius: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let geometry = frame_geometry(1);
    let plane = constant_plane();
    let input_fwd = gpu.upload(&plane)?;
    let input_bwd = gpu.upload(&plane)?;
    let output_fwd = gpu.alloc(plane_bytes())?;
    let output_bwd = gpu.alloc(plane_bytes())?;

    let launch = move |gpu: &GpuClient| {
        run_horizontal_sum_pair(
            gpu,
            geometry,
            patch_radius,
            &input_fwd,
            &input_bwd,
            &output_fwd,
            &output_bwd,
        )
    };

    Ok(launch)
}

/// The rust-gpu launch of one vertical weight row, reading entry 0 of a table of zeros.
fn vertical_launch(
    gpu: &GpuClient,
    patch_radius: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let geometry = frame_geometry(1);
    let plane = constant_plane();
    let noise_words = window_noise_words();
    let side = (2 * SEARCH_RADIUS + 1) as usize;
    let table = vec![0.0_f32; side * side];

    let input = gpu.upload(&plane)?;
    let output = gpu.alloc(plane_bytes())?;
    let noise = gpu.upload(&noise_words)?;
    let offsets = gpu.upload(&table)?;

    let launch = move |gpu: &GpuClient| {
        run_vertical_weight(gpu, geometry, patch_radius, &input, &output, &noise, &offsets, 0)
    };

    Ok(launch)
}

/// The rust-gpu launch of one paired vertical weight row, with confidence off.
fn vertical_pair_launch(
    gpu: &GpuClient,
    patch_radius: u32,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let geometry = frame_geometry(channels);
    let plane = constant_plane();
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let noise_words = window_noise_words();

    let hsum_fwd = gpu.upload(&plane)?;
    let hsum_bwd = gpu.upload(&plane)?;
    let input = gpu.upload(&frame)?;
    let noise = gpu.upload(&noise_words)?;
    let accum = AccumBuffers::alloc(gpu, geometry)?;

    let launch = move |gpu: &GpuClient| {
        run_vweight_pair_accumulate(
            gpu,
            geometry,
            patch_radius,
            &hsum_fwd,
            &hsum_bwd,
            &input,
            &accum,
            None,
            &noise,
            (0, 0),
            (Q_X, Q_Y),
        )
    };

    Ok(launch)
}
