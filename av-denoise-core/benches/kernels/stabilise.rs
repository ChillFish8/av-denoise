use av_denoise_core::bench_api::io::{GpuBuffer, GpuClient, GpuError};
use av_denoise_core::bench_api::nl4d::{
    StabiliseBenchBuffers,
    StabiliseBenchPlane,
    stabilise,
    stabilise_blend,
    stabilise_weights,
};
use av_denoise_core::{StabilizeSmoothing, StabilizeStrength};

use super::{make_synthetic_frame, measure_or_report};

const STEP: u32 = 4;
const RADIUS: u32 = 2;

#[derive(Copy, Clone)]
enum BenchMode {
    Combined,
    WeightsOnly,
    BlendOnly,
}

struct OwnedBenchBuffers {
    plane: StabiliseBenchPlane,
    frames: GpuBuffer,
    subpixel_mv: GpuBuffer,
    confidence: GpuBuffer,
    neighbour_slots: GpuBuffer,
    refined_mv: GpuBuffer,
    block_weights: GpuBuffer,
    output: GpuBuffer,
}

impl OwnedBenchBuffers {
    fn as_refs(&self) -> StabiliseBenchBuffers<'_> {
        StabiliseBenchBuffers {
            frames: &self.frames,
            subpixel_mv: &self.subpixel_mv,
            confidence: &self.confidence,
            neighbour_slots: &self.neighbour_slots,
            refined_mv: &self.refined_mv,
            block_weights: &self.block_weights,
            output: &self.output,
        }
    }
}

fn build_bench_buffers(
    gpu: &GpuClient,
    width: u32,
    height: u32,
    channels: u32,
    mv_x: f32,
    mv_y: f32,
) -> Result<OwnedBenchBuffers, GpuError> {
    let blocks_x = width.div_ceil(STEP);
    let blocks_y = height.div_ceil(STEP);
    let blocks = (blocks_x * blocks_y) as usize;
    let neighbours = (2 * RADIUS) as usize;
    let ring_frames = (2 * RADIUS + 1) as usize;
    let plane = StabiliseBenchPlane {
        width,
        height,
        channels,
        blocks_x,
        blocks_y,
        temporal_radius: RADIUS,
    };

    let base_host = make_synthetic_frame(width, height, channels);
    let mut frames_host = Vec::with_capacity(ring_frames * base_host.len());
    for slot in 0..ring_frames {
        let delta = (slot as f32 - RADIUS as f32) * (0.25 / 255.0);
        frames_host.extend(base_host.iter().map(|&sample| (sample + delta).clamp(0.0, 1.0)));
    }

    let mut mv_host = vec![0.0_f32; neighbours * blocks * 2];
    for nb_k in 0..neighbours {
        let base = nb_k * blocks * 2;
        for block_idx in 0..blocks {
            mv_host[base + block_idx * 2] = mv_x;
            mv_host[base + block_idx * 2 + 1] = mv_y;
        }
    }
    let conf_host = vec![0.95_f32; neighbours * blocks];
    let slots_host = [0_u32, 1, 3, 4];

    let frames = gpu.upload(&frames_host)?;
    let subpixel_mv = gpu.upload(&mv_host)?;
    let confidence = gpu.upload(&conf_host)?;
    let neighbour_slots = gpu.upload(&slots_host)?;
    let refined_mv = gpu.alloc((neighbours * blocks * 2) as u64 * 4)?;
    let block_weights = gpu.alloc((neighbours * blocks) as u64 * 4)?;
    let output = gpu.alloc(u64::from(width * height * channels) * 4)?;

    Ok(OwnedBenchBuffers {
        plane,
        frames,
        subpixel_mv,
        confidence,
        neighbour_slots,
        refined_mv,
        block_weights,
        output,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "bench helper configures plane shape, motion offset, and pass mode"
)]
fn bench_case(
    name: &str,
    gpu: &GpuClient,
    width: u32,
    height: u32,
    channels: u32,
    mv_x: f32,
    mv_y: f32,
    mode: BenchMode,
) {
    let setup = || -> Result<_, GpuError> {
        let owned = build_bench_buffers(gpu, width, height, channels, mv_x, mv_y)?;

        if matches!(mode, BenchMode::BlendOnly) {
            let buffers = owned.as_refs();
            stabilise_weights(
                gpu,
                &owned.plane,
                StabilizeStrength::MEDIUM,
                StabilizeSmoothing::OFF,
                &buffers,
            )?;
        }

        Ok(move |client: &GpuClient| {
            let buffers = owned.as_refs();
            match mode {
                BenchMode::Combined => stabilise(
                    client,
                    &owned.plane,
                    StabilizeStrength::MEDIUM,
                    StabilizeSmoothing::OFF,
                    &buffers,
                ),
                BenchMode::WeightsOnly => stabilise_weights(
                    client,
                    &owned.plane,
                    StabilizeStrength::MEDIUM,
                    StabilizeSmoothing::OFF,
                    &buffers,
                ),
                BenchMode::BlendOnly => stabilise_blend(client, &owned.plane, &buffers),
            }
        })
    };

    measure_or_report(name, gpu, setup());
}

pub fn run_all(gpu: &GpuClient) {
    bench_case(
        "stabilise/1080p_static_c1",
        gpu,
        1920,
        1080,
        1,
        0.0,
        0.0,
        BenchMode::Combined,
    );
    bench_case(
        "stabilise/1080p_frac_c1",
        gpu,
        1920,
        1080,
        1,
        0.5,
        0.25,
        BenchMode::Combined,
    );
    bench_case(
        "stabilise/1080p_frac_c2",
        gpu,
        960,
        540,
        2,
        0.5,
        0.25,
        BenchMode::Combined,
    );
    bench_case(
        "stabilise/4k_static_c1",
        gpu,
        3840,
        2160,
        1,
        0.0,
        0.0,
        BenchMode::Combined,
    );
    bench_case(
        "stabilise/4k_frac_c1",
        gpu,
        3840,
        2160,
        1,
        0.5,
        0.25,
        BenchMode::Combined,
    );
    bench_case(
        "stabilise/4k_frac_c2",
        gpu,
        1920,
        1080,
        2,
        0.5,
        0.25,
        BenchMode::Combined,
    );
    bench_case(
        "stabilise_weights/1080p_frac_c1",
        gpu,
        1920,
        1080,
        1,
        0.5,
        0.25,
        BenchMode::WeightsOnly,
    );
    bench_case(
        "stabilise_blend/1080p_frac_c1",
        gpu,
        1920,
        1080,
        1,
        0.5,
        0.25,
        BenchMode::BlendOnly,
    );
}
