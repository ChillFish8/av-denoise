use av_denoise_core::bench_api::kernels::motion::{BLOCK_MATCH_THREADS, mc_block_match_fine};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{HEIGHT, WIDTH, block_sync, make_synthetic_frame, neighbour_bench_name, shapes_with_channels};

const FINE_BLKSIZE: u32 = 16;
const FINE_STEP: u32 = 8;
const SEARCH_RADIUS: u32 = 4;
/// The camera model's pan, far enough from the zero seed that both windows always run.
const MODEL_PAN: f32 = 12.0;

/// The fine refinement pass at full resolution.
///
/// It reads no seed, so the cost is bounded by the `(2·r + 1)²` search window per block and stays
/// fair even if the coarse bench's tuning changes.
///
/// With `model_candidate`, every block also searches a window around a [MODEL_PAN] camera pan. With
/// `write_sad`, it also writes each block's winning and window mean SAD, as the camera model fit
/// reads them.
pub struct BlockMatchFineBench {
    pub client: Client,
    /// Neighbours matched in one launch, each against the centre frame.
    pub neighbours: u32,
    pub model_candidate: bool,
    pub write_sad: bool,
}

#[derive(Clone)]
pub struct FineInput {
    /// The centre frame in slot 0 and each neighbour in the slots after it.
    pub pyramid: Handle,
    /// One entry per neighbour, naming slots 1 onwards.
    pub neighbour_slots: Handle,
    pub mv_field: Handle,
    /// Each block's winning SAD, then each block's window mean SAD.
    pub sad: Handle,
    /// One pan prediction per neighbour.
    pub predictions: Handle,
}

impl Benchmark for BlockMatchFineBench {
    type Input = FineInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let mut frames = make_synthetic_frame(WIDTH, HEIGHT, 1);

        for _ in 0..self.neighbours {
            let neighbour_frame = make_synthetic_frame(WIDTH, HEIGHT, 1);
            frames.extend_from_slice(&neighbour_frame);
        }

        let frame_bytes = f32::as_bytes(&frames);
        let pyramid = self.client.create_from_slice(frame_bytes);
        let table: Vec<u32> = (1..=self.neighbours).collect();
        let table_bytes = u32::as_bytes(&table);
        let neighbour_slots = self.client.create_from_slice(table_bytes);

        let blocks_x = WIDTH.div_ceil(FINE_STEP);
        let blocks_y = HEIGHT.div_ceil(FINE_STEP);
        let blocks = (blocks_x * blocks_y) as usize;
        let neighbours = self.neighbours as usize;
        let mv_field = self.client.empty(neighbours * blocks * 2 * size_of::<i32>());
        let sad = self.client.empty(2 * neighbours * blocks * size_of::<f32>());

        let pan = [1.0f32, 0.0, 0.0, 1.0, MODEL_PAN, 0.0];
        let prediction_words = pan.repeat(neighbours);
        let prediction_bytes = f32::as_bytes(&prediction_words);
        let predictions = self.client.create_from_slice(prediction_bytes);

        FineInput {
            pyramid,
            neighbour_slots,
            mv_field,
            sad,
            predictions,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let level_len = (WIDTH * HEIGHT) as usize;
        let neighbours = self.neighbours as usize;
        let pyramid_len = (neighbours + 1) * level_len;
        let blocks_x = WIDTH.div_ceil(FINE_STEP);
        let blocks_y = HEIGHT.div_ceil(FINE_STEP);
        let conf_stride = blocks_x * blocks_y;
        let mv_stride = 2 * conf_stride;
        let mv_len = neighbours * mv_stride as usize;
        let sad_len = 2 * neighbours * conf_stride as usize;

        let grid = CubeCount::new_3d(blocks_x, blocks_y, self.neighbours);
        let dim = CubeDim::new_1d(BLOCK_MATCH_THREADS);

        unsafe {
            let pyramid_arg = BufferArg::from_raw_parts(args.pyramid, pyramid_len);
            let neighbour_slots_arg = BufferArg::from_raw_parts(args.neighbour_slots, neighbours);
            let mv_field_arg = BufferArg::from_raw_parts(args.mv_field, mv_len);
            let sad_arg = BufferArg::from_raw_parts(args.sad, sad_len);
            let predictions_arg = BufferArg::from_raw_parts(args.predictions, 6 * neighbours);

            mc_block_match_fine::launch_unchecked(
                &self.client,
                grid,
                dim,
                pyramid_arg,
                neighbour_slots_arg,
                mv_field_arg,
                sad_arg,
                predictions_arg,
                0u32,
                self.write_sad,
                self.model_candidate,
                WIDTH,
                HEIGHT,
                level_len as u32,
                FINE_BLKSIZE,
                FINE_STEP,
                SEARCH_RADIUS,
                0u32, // `use_seed = 0`, the worst case without a coarse seed.
                blocks_x,
                mv_stride,
                conf_stride,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        let base = match (self.model_candidate, self.write_sad) {
            (false, false) => "mc_block_match_fine_1080p_luma",
            (false, true) => "mc_block_match_fine_sad_1080p_luma",
            (true, false) => "mc_block_match_fine_model_1080p_luma",
            (true, true) => "mc_block_match_fine_model_sad_1080p_luma",
        };

        neighbour_bench_name(base, self.neighbours)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}
