use av_denoise_core::bench_api::DERIVED_WORDS;
use av_denoise_core::bench_api::kernels::nlm_vweight_pair_accumulate;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{
    BLOCK_X,
    BLOCK_Y,
    HEIGHT,
    Q_X,
    Q_Y,
    WIDTH,
    block_sync,
    cube_count_2d,
    cube_dim_2d,
    make_synthetic_frame,
    shapes_with_channels,
    window_noise,
};

#[derive(Clone)]
pub struct VWeightPairAccInput {
    hsum_fwd: Handle,
    hsum_bwd: Handle,
    input: Handle,
    accum: Handle,
    weight_sum: Handle,
    max_weight: Handle,
    confidence_dummy: Handle,
    noise: Handle,
    frame_len: usize,
}

pub struct VWeightPairAccBench {
    pub client: Client,
    pub channels: u32,
    pub channel_name: &'static str,
    /// The row sums each column sum reaches either side of its pixel.
    pub patch_radius: u32,
}

impl Benchmark for VWeightPairAccBench {
    type Input = VWeightPairAccInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let pixels = (WIDTH * HEIGHT) as usize;
        let channels = self.channels as usize;
        let frame = make_synthetic_frame(WIDTH, HEIGHT, self.channels);
        let hsum = vec![0.5f32; pixels];
        let hsum_bytes = f32::as_bytes(&hsum);
        let hsum_fwd = self.client.create_from_slice(hsum_bytes);
        let hsum_bwd = self.client.create_from_slice(hsum_bytes);
        let frame_bytes = f32::as_bytes(&frame);
        let input = self.client.create_from_slice(frame_bytes);
        let accum = self.client.empty(pixels * channels * size_of::<f32>());
        let weight_sum = self.client.empty(pixels * size_of::<f32>());
        let max_weight = self.client.empty(pixels * size_of::<f32>());
        let confidence_dummy = self.client.empty(size_of::<f32>());
        let noise = window_noise(&self.client);

        VWeightPairAccInput {
            hsum_fwd,
            hsum_bwd,
            input,
            accum,
            weight_sum,
            max_weight,
            confidence_dummy,
            noise,
            frame_len: frame.len(),
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let pixels = (WIDTH * HEIGHT) as usize;
        let channels = self.channels as usize;
        let cube_count = cube_count_2d();
        let cube_dim = cube_dim_2d();

        unsafe {
            nlm_vweight_pair_accumulate::launch_unchecked(
                &self.client,
                cube_count,
                cube_dim,
                channels,
                BufferArg::from_raw_parts(args.hsum_fwd.clone(), pixels),
                BufferArg::from_raw_parts(args.hsum_bwd.clone(), pixels),
                BufferArg::from_raw_parts(args.input.clone(), args.frame_len),
                BufferArg::from_raw_parts(args.accum.clone(), pixels * channels),
                BufferArg::from_raw_parts(args.weight_sum.clone(), pixels),
                BufferArg::from_raw_parts(args.max_weight.clone(), pixels),
                BufferArg::from_raw_parts(args.confidence_dummy.clone(), 1),
                BufferArg::from_raw_parts(args.confidence_dummy.clone(), 1),
                false,
                0u32,
                0u32,
                Q_X,
                Q_Y,
                BufferArg::from_raw_parts(args.noise.clone(), DERIVED_WORDS as usize),
                WIDTH,
                HEIGHT,
                self.patch_radius,
                BLOCK_X,
                BLOCK_Y,
                1u32,
                1u32,
                1u32,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        let channel_name = self.channel_name;
        let patch_radius = self.patch_radius;
        format!("vweight_pair_accumulate_1080p_{channel_name}_p{patch_radius}")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(self.channels)
    }
}
