use av_denoise_core::bench_api::kernels::motion::mc_warp;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame, shapes_with_channels};

/// The pixels between neighbouring motion blocks.
pub const FINE_STEP: u32 = 8;

/// The largest vector component of the benched field.
const MAX_SHIFT: i32 = 6;

/// The benched motion field, two `i32` per block, each component between `-MAX_SHIFT` and
/// `MAX_SHIFT`.
pub fn warp_vectors() -> Vec<i32> {
    let blocks_x = WIDTH.div_ceil(FINE_STEP);
    let blocks_y = HEIGHT.div_ceil(FINE_STEP);
    let words = (blocks_x * blocks_y * 2) as i32;
    let span = 2 * MAX_SHIFT + 1;

    (0..words).map(|word| (word * 7) % span - MAX_SHIFT).collect()
}

/// Warps a neighbour into spatial alignment with the centre using the motion field.
///
/// Cost is roughly one packed `Vector<f32, N>` read and store per output pixel.
pub struct WarpBench {
    pub client: Client,
    pub channels: u32,
    pub channel_name: &'static str,
}

#[derive(Clone)]
pub struct WarpInput {
    pub src: Handle,
    pub dst: Handle,
    pub mv_field: Handle,
    pub frame_len: usize,
    pub mv_len: usize,
}

impl Benchmark for WarpBench {
    type Input = WarpInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let frame = make_synthetic_frame(WIDTH, HEIGHT, self.channels);
        let frame_bytes = f32::as_bytes(&frame);
        let src = self.client.create_from_slice(frame_bytes);
        let dst = self.client.empty(frame.len() * size_of::<f32>());

        let vectors = warp_vectors();
        let mv_len = vectors.len();
        let vector_bytes = i32::as_bytes(&vectors);
        let mv_field = self.client.create_from_slice(vector_bytes);

        WarpInput {
            src,
            dst,
            mv_field,
            frame_len: frame.len(),
            mv_len,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let channels = self.channels as usize;
        let block_x = 16u32;
        let block_y = 16u32;
        let cubes_x = WIDTH.div_ceil(block_x);
        let cubes_y = HEIGHT.div_ceil(block_y);
        let grid = CubeCount::new_2d(cubes_x, cubes_y);
        let dim = CubeDim::new_2d(block_x, block_y);
        let blocks_x = WIDTH.div_ceil(FINE_STEP);
        let blocks_y = HEIGHT.div_ceil(FINE_STEP);

        unsafe {
            mc_warp::launch_unchecked(
                &self.client,
                grid,
                dim,
                channels,
                BufferArg::from_raw_parts(args.src.clone(), args.frame_len),
                BufferArg::from_raw_parts(args.dst.clone(), args.frame_len),
                BufferArg::from_raw_parts(args.mv_field.clone(), args.mv_len),
                0u32,
                0u32,
                FINE_STEP,
                blocks_x,
                blocks_y,
                WIDTH,
                HEIGHT,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("mc_warp_1080p_{}", self.channel_name)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(self.channels)
    }
}
