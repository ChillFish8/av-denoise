use av_denoise_core::bench_api::io::{GpuClient, GpuError};
use av_denoise_core::bench_api::nl4d::{StabiliseBenchBuffers, StabiliseBenchPlane, stabilise_fir};
use av_denoise_core::{StabilizeSmoothing, StabilizeStrength};

use super::{make_synthetic_frame, measure_or_report};

const STEP: u32 = 4;
const RADIUS: u32 = 2;

fn bench_case(name: &str, gpu: &GpuClient, width: u32, height: u32, channels: u32, mv_x: f32, mv_y: f32) {
    let setup = || -> Result<_, GpuError> {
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
        let output = gpu.alloc(u64::from(width * height * channels) * 4)?;

        Ok(move |client: &GpuClient| {
            let buffers = StabiliseBenchBuffers {
                frames: &frames,
                subpixel_mv: &subpixel_mv,
                confidence: &confidence,
                neighbour_slots: &neighbour_slots,
                output: &output,
            };
            stabilise_fir(
                client,
                &plane,
                StabilizeStrength::MEDIUM,
                StabilizeSmoothing::OFF,
                &buffers,
            )
        })
    };

    measure_or_report(name, gpu, setup());
}

pub fn run_all(gpu: &GpuClient) {
    bench_case("stabilise_fir/1080p_static_c1", gpu, 1920, 1080, 1, 0.0, 0.0);
    bench_case("stabilise_fir/1080p_frac_c1", gpu, 1920, 1080, 1, 0.5, 0.25);
    bench_case("stabilise_fir/1080p_frac_c2", gpu, 960, 540, 2, 0.5, 0.25);
    bench_case("stabilise_fir/4k_static_c1", gpu, 3840, 2160, 1, 0.0, 0.0);
    bench_case("stabilise_fir/4k_frac_c1", gpu, 3840, 2160, 1, 0.5, 0.25);
    bench_case("stabilise_fir/4k_frac_c2", gpu, 1920, 1080, 2, 0.5, 0.25);
}
