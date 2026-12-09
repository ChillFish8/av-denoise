use av_denoise_core::bench_api::noise_kernels::{nlm_temporal_noise_stats, temporal_stats_record_len};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame, shapes_with_channels};

/// Matches `noise::TEMPORAL_NOISE_BLOCK`.
const TEMPORAL_BLOCK: u32 = 16;
/// The motion grid step of every row.
pub const MOTION_STEP: u32 = 8;
/// The whole-pixel vector every motion block holds.
const MOTION_VECTOR: [i32; 2] = [3, -2];

/// The temporal-residual noise-stats kernel over two 1080p ring slots.
///
/// It diffs the slots and reduces every `16 × 16` block into its stats record. `chroma` picks which
/// of the kernel's compiled variants this row times. Every row follows a uniform [MOTION_VECTOR]
/// field on a [MOTION_STEP] grid.
pub struct TemporalNoiseStatsBench {
    pub client: Client,
    pub chroma: bool,
}

#[derive(Clone)]
pub struct TemporalNoiseStatsInput {
    pub input: Handle,
    pub stats: Handle,
    pub mv_field: Handle,
}

fn blocks() -> (u32, u32) {
    (WIDTH.div_ceil(TEMPORAL_BLOCK), HEIGHT.div_ceil(TEMPORAL_BLOCK))
}

pub fn motion_blocks() -> (u32, u32) {
    (WIDTH.div_ceil(MOTION_STEP), HEIGHT.div_ceil(MOTION_STEP))
}

fn mv_len() -> usize {
    let (blocks_x, blocks_y) = motion_blocks();
    (blocks_x * blocks_y * 2) as usize
}

/// The stats buffer length, one `noise::temporal_stats_record_len` record per block.
pub fn stats_len(channels: u32) -> usize {
    let (blocks_x, blocks_y) = blocks();
    let record_len = temporal_stats_record_len(channels);
    (blocks_x * blocks_y * record_len) as usize
}

/// Every motion block's vector, [MOTION_VECTOR] repeated.
pub fn motion_vectors() -> Vec<i32> {
    let block_count = mv_len() / 2;
    MOTION_VECTOR.repeat(block_count)
}

/// Two ring slots. The second is the first read along the motion vector plus a small offset, so
/// a block following its vector sees a near-constant residual and the zero vector does not.
pub fn stats_ring(channels: u32) -> Vec<f32> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let shifted = shifted_slot(&frame, channels);
    let mut ring = frame;
    ring.extend(shifted);

    ring
}

/// The slot whose pixel `(x, y)` is the frame's pixel `(x, y) + MOTION_VECTOR` plus 0.01.
///
/// Positions past the frame edge clamp to it.
fn shifted_slot(frame: &[f32], channels: u32) -> Vec<f32> {
    let channels = channels as usize;
    let max_x = WIDTH as i32 - 1;
    let max_y = HEIGHT as i32 - 1;
    let mut shifted = Vec::with_capacity(frame.len());
    for y in 0..HEIGHT as i32 {
        for x in 0..WIDTH as i32 {
            let source_x = (x + MOTION_VECTOR[0]).clamp(0, max_x) as usize;
            let source_y = (y + MOTION_VECTOR[1]).clamp(0, max_y) as usize;
            let start = (source_y * WIDTH as usize + source_x) * channels;
            let pixel = &frame[start..start + channels];
            let offset_pixel = pixel.iter().map(|&sample| sample + 0.01);
            shifted.extend(offset_pixel);
        }
    }

    shifted
}

impl TemporalNoiseStatsBench {
    pub fn channels(&self) -> u32 {
        if self.chroma { 2 } else { 1 }
    }
}

impl Benchmark for TemporalNoiseStatsBench {
    type Input = TemporalNoiseStatsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let channels = self.channels();
        let ring = stats_ring(channels);

        let ring_bytes = f32::as_bytes(&ring);
        let input = self.client.create_from_slice(ring_bytes);
        let total_stats = stats_len(channels);
        let stats = self.client.empty(total_stats * size_of::<f32>());

        let vectors = motion_vectors();
        let vector_bytes = i32::as_bytes(&vectors);
        let mv_field = self.client.create_from_slice(vector_bytes);

        TemporalNoiseStatsInput {
            input,
            stats,
            mv_field,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let channels = self.channels();
        let total_input = (2 * WIDTH * HEIGHT * channels) as usize;
        let (blocks_x, blocks_y) = blocks();
        let total_stats = stats_len(channels);
        let total_mv = mv_len();
        let (mv_blocks_x, mv_blocks_y) = motion_blocks();

        unsafe {
            nlm_temporal_noise_stats::launch_unchecked(
                &self.client,
                CubeCount::new_2d(blocks_x, blocks_y),
                CubeDim::new_2d(TEMPORAL_BLOCK, TEMPORAL_BLOCK),
                channels as usize,
                BufferArg::from_raw_parts(args.input.clone(), total_input),
                BufferArg::from_raw_parts(args.stats.clone(), total_stats),
                BufferArg::from_raw_parts(args.mv_field.clone(), total_mv),
                1u32,
                0u32,
                0u32,
                WIDTH,
                HEIGHT,
                channels,
                TEMPORAL_BLOCK,
                MOTION_STEP,
                mv_blocks_x,
                mv_blocks_y,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        let plane = if self.chroma { "chroma" } else { "luma" };
        format!("temporal_noise_stats_1080p_{plane}_compensated")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(self.channels())
    }
}
