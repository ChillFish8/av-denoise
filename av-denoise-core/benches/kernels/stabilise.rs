use av_denoise_core::StabilizeStrength;
use av_denoise_core::bench_api::io::{GpuClient, GpuError};
use av_denoise_core::bench_api::nl4d::{StabiliseBenchBuffers, StabiliseBenchPlane, stabilise_iir};

use super::{make_synthetic_frame, measure_or_report};

const STEP: u32 = 4;

fn bench_case(name: &str, gpu: &GpuClient, width: u32, height: u32, channels: u32, mv_x: f32, mv_y: f32) {
    let setup = || -> Result<_, GpuError> {
        let blocks_x = width.div_ceil(STEP);
        let blocks_y = height.div_ceil(STEP);
        let blocks = (blocks_x * blocks_y) as usize;
        let plane = StabiliseBenchPlane {
            width,
            height,
            channels,
            blocks_x,
            blocks_y,
        };

        let denoised_host = make_synthetic_frame(width, height, channels);
        let history_host: Vec<f32> = denoised_host
            .iter()
            .map(|&sample| (sample + 0.5 / 255.0).clamp(0.0, 1.0))
            .collect();
        let mut flow_host = vec![0.0_f32; blocks * 2];
        for block_idx in 0..blocks {
            flow_host[block_idx * 2] = mv_x;
            flow_host[block_idx * 2 + 1] = mv_y;
        }
        let conf_host = vec![0.95_f32; blocks];

        let denoised = gpu.upload(&denoised_host)?;
        let history = gpu.upload(&history_host)?;
        let backward_flow = gpu.upload(&flow_host)?;
        let confidence = gpu.upload(&conf_host)?;
        let pair_flags = gpu.upload(&[0_u32])?;
        let output = gpu.alloc(u64::from(width * height * channels) * 4)?;

        Ok(move |client: &GpuClient| {
            let buffers = StabiliseBenchBuffers {
                denoised: &denoised,
                history: &history,
                backward_flow: &backward_flow,
                confidence: &confidence,
                pair_flags: &pair_flags,
                output: &output,
            };
            stabilise_iir(client, &plane, StabilizeStrength::Medium, &buffers)
        })
    };

    measure_or_report(name, gpu, setup());
}

pub fn run_all(gpu: &GpuClient) {
    bench_case("stabilise_iir/1080p_static_c1", gpu, 1920, 1080, 1, 0.0, 0.0);
    bench_case("stabilise_iir/1080p_frac_c1", gpu, 1920, 1080, 1, 0.5, 0.25);
    bench_case("stabilise_iir/1080p_frac_c2", gpu, 960, 540, 2, 0.5, 0.25);
    bench_case("stabilise_iir/4k_static_c1", gpu, 3840, 2160, 1, 0.0, 0.0);
    bench_case("stabilise_iir/4k_frac_c1", gpu, 3840, 2160, 1, 0.5, 0.25);
    bench_case("stabilise_iir/4k_frac_c2", gpu, 1920, 1080, 2, 0.5, 0.25);
}
