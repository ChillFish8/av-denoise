use av_denoise_core::bench_api::collab::geometry::ref_count;
use av_denoise_core::bench_api::collab::grid_frames;
use av_denoise_core::bench_api::collab::kernels::aggregate::{cross_frame_accum_scale, kaiser_window};
use av_denoise_core::bench_api::collab_gpu::{CollabAccumulators, CollabFilterLaunch, CollabFrame};
use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::tune_sites::FilterCandidate;
use av_denoise_core::tune::SiteCandidate;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::collab_aggregate::{CollabNormaliseBench, CollabZeroAccumBench};
use crate::kernels::collab_split::{CollabSplitBench, CollabSplitInput, SplitKernel};
use crate::kernels::nl4d_geometry::{CENTRE_SLOT, LAMBDA_HT, N_FRAMES, RADIUS, SPATIAL_RADIUS};
use crate::kernels::{CHANNELS, HEIGHT, WIDTH};

/// Runs every collab and nl4d row, CubeCL against rust-gpu.
pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let bench = CollabNormaliseBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = normalise_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        let bench = CollabZeroAccumBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = zero_accum_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }

    run_filter_rows(cubecl, gpu);
}

/// Runs the six split collab filter rows (groups 8, 4, 16 for luma and chroma).
pub fn run_filter_rows(cubecl: &Client, gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let probe = CollabSplitBench {
            client: cubecl.clone(),
            channels,
            channel_name,
            kernel: SplitKernel::Filter(FilterCandidate::ALL[0]),
            f16_search: false,
        };
        let prepared = probe.prepare();

        for &candidate in FilterCandidate::ALL {
            let bench = CollabSplitBench {
                client: cubecl.clone(),
                channels,
                channel_name,
                kernel: SplitKernel::Filter(candidate),
                f16_search: false,
            };
            let launch = filter_launch(cubecl, gpu, &prepared, channels, candidate.groups());
            compare_or_report(cubecl, &bench, gpu, launch);
        }
    }
}

/// The 1080p frame every collab row runs on.
fn frame(channels: u32) -> CollabFrame {
    CollabFrame {
        width: WIDTH,
        height: HEIGHT,
        channels,
    }
}

fn read_f32_handle(client: &Client, handle: &Handle) -> Vec<f32> {
    let bytes = client.read_one(handle.clone()).expect("read cubecl f32 buffer");
    f32::from_bytes(&bytes).to_vec()
}

fn read_u32_handle(client: &Client, handle: &Handle) -> Vec<u32> {
    let bytes = client.read_one(handle.clone()).expect("read cubecl u32 buffer");
    u32::from_bytes(&bytes).to_vec()
}

/// A `run_collab_filter` launch over the 1080p ring and search members `CollabSplitBench` prepares.
fn filter_launch(
    cubecl: &Client,
    gpu: &GpuClient,
    prepared: &CollabSplitInput,
    channels: u32,
    groups: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let fused = &prepared.fused;
    let ring_data = read_f32_handle(cubecl, &fused.ring);
    let members_data = read_u32_handle(cubecl, &prepared.members);
    let slots_data = read_u32_handle(cubecl, &fused.neighbour_slots);
    let noise_data = read_f32_handle(cubecl, &fused.noise);
    let gains_data = read_f32_handle(cubecl, &fused.colour_gains);
    let means_data = read_f32_handle(cubecl, &fused.colour_means);
    let map_data = read_f32_handle(cubecl, &fused.noise_map);
    let profile_data = read_f32_handle(cubecl, &fused.dct_profile);
    let kaiser_data = read_f32_handle(cubecl, &fused.kaiser);

    let ring = gpu.upload_read_only(&ring_data)?;
    let members = gpu.upload_read_only(&members_data)?;
    let neighbour_slots = gpu.upload_read_only(&slots_data)?;
    let noise = gpu.upload_read_only(&noise_data)?;
    let colour_gains = gpu.upload_read_only(&gains_data)?;
    let colour_means = gpu.upload_read_only(&means_data)?;
    let noise_map = gpu.upload_read_only(&map_data)?;
    let dct_profile = gpu.upload_read_only(&profile_data)?;
    let kaiser = gpu.upload_read_only(&kaiser_data)?;

    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let frames = u64::from(N_FRAMES);
    let accum_bytes = pixels * u64::from(channels) * frames * WORD_BYTES;
    let wsum_bytes = pixels * frames * WORD_BYTES;
    let refs = ref_count(WIDTH, HEIGHT) as u64;
    let weight_bytes = refs * WORD_BYTES;

    let accum = gpu.alloc(accum_bytes)?;
    let wsum = gpu.alloc(wsum_bytes)?;
    let group_weight = gpu.alloc(weight_bytes)?;

    let accum_scale = cross_frame_accum_scale(SPATIAL_RADIUS, RADIUS);
    let frames_per_volume = grid_frames(RADIUS);

    let launch = move |gpu: &GpuClient| {
        let params = CollabFilterLaunch {
            ring: &ring,
            members: &members,
            neighbour_slots: &neighbour_slots,
            noise: &noise,
            colour_gains: (channels == 2).then_some(&colour_gains),
            colour_means: (channels == 2).then_some(&colour_means),
            noise_map: (channels == 1).then_some(&noise_map),
            dct_profile: &dct_profile,
            kaiser: &kaiser,
            accum: &accum,
            wsum: &wsum,
            group_weight: &group_weight,
            centre_slot: CENTRE_SLOT,
            lambda_ht: LAMBDA_HT,
            accum_scale,
            pool_ratio: 0.0,
            colour_scale: 0.0,
            colour_on: false,
            grid_frames: frames_per_volume,
            width: WIDTH,
            height: HEIGHT,
            channels,
            pooled: false,
        };
        gpu.run_collab_filter(&params, groups)
    };

    Ok(launch)
}

/// A `run_collab_normalise` launch on the accumulators `CollabNormaliseBench` fills.
fn normalise_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = frame(channels);
    let pixels = frame.pixels() as usize;
    let accum_data: Vec<i32> = (0..pixels * channels as usize)
        .map(|index| (index % 97) as i32 * 8192)
        .collect();
    let wsum_data: Vec<i32> = (0..pixels)
        .map(|index| ((index % 31) + 20) as i32 * 8192)
        .collect();
    let window = kaiser_window(2.0);

    let accum = gpu.upload(&accum_data)?;
    let wsum = gpu.upload_read_only(&wsum_data)?;
    let kaiser = gpu.upload_read_only(&window)?;
    let output_bytes = accum_data.len() as u64 * WORD_BYTES;
    let output = gpu.alloc(output_bytes)?;

    let launch = move |gpu: &GpuClient| {
        let accumulators = CollabAccumulators {
            accum: &accum,
            wsum: &wsum,
        };
        gpu.run_collab_normalise(&accumulators, &kaiser, &output, 0, frame)
    };

    Ok(launch)
}

/// A `run_collab_zero_accum` launch over one region, as `CollabZeroAccumBench` clears.
fn zero_accum_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = frame(channels);
    let pixels = frame.pixels();
    let accum_bytes = u64::from(pixels * channels) * WORD_BYTES;
    let wsum_bytes = u64::from(pixels) * WORD_BYTES;
    let accum = gpu.alloc(accum_bytes)?;
    let wsum = gpu.alloc(wsum_bytes)?;

    let launch = move |gpu: &GpuClient| {
        let accumulators = CollabAccumulators {
            accum: &accum,
            wsum: &wsum,
        };
        gpu.run_collab_zero_accum(&accumulators, 0, pixels, channels)
    };

    Ok(launch)
}
