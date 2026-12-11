use av_denoise_core::bench_api::kernels::nlm_bilateral;
use av_denoise_core::bench_api::prefilter::bilateral_radius;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::{
    BILATERAL_SIGMA_R,
    BLOCK_X,
    BLOCK_Y,
    HEIGHT,
    InputOutput,
    WIDTH,
    block_sync,
    cube_count_2d,
    cube_dim_2d,
    make_synthetic_frame,
    shapes_with_channels,
};

pub struct BilateralBench {
    pub client: Client,
    pub channels: u32,
    pub channel_name: &'static str,
    /// The spatial sigma, which sets the radius.
    pub sigma_s: f32,
}

impl Benchmark for BilateralBench {
    type Input = InputOutput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let pixels = (WIDTH * HEIGHT) as usize;
        let channels = self.channels as usize;
        let frame = make_synthetic_frame(WIDTH, HEIGHT, self.channels);
        let frame_bytes = f32::as_bytes(&frame);
        let input = self.client.create_from_slice(frame_bytes);
        let output = self.client.empty(pixels * channels * size_of::<f32>());

        InputOutput {
            input,
            output,
            frame_len: frame.len(),
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let pixels = (WIDTH * HEIGHT) as usize;
        let channels = self.channels as usize;
        let radius = bilateral_radius(self.sigma_s);
        let cube_count = cube_count_2d();
        let cube_dim = cube_dim_2d();

        unsafe {
            nlm_bilateral::launch_unchecked(
                &self.client,
                cube_count,
                cube_dim,
                channels,
                BufferArg::from_raw_parts(args.input.clone(), args.frame_len),
                BufferArg::from_raw_parts(args.output.clone(), pixels * channels),
                0u32,
                1.0 / (2.0 * self.sigma_s * self.sigma_s),
                1.0 / (2.0 * BILATERAL_SIGMA_R * BILATERAL_SIGMA_R),
                WIDTH,
                HEIGHT,
                self.channels,
                radius,
                BLOCK_X,
                BLOCK_Y,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        let radius = bilateral_radius(self.sigma_s);

        format!("bilateral_1080p_{}_r{radius}", self.channel_name)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(self.channels)
    }
}
