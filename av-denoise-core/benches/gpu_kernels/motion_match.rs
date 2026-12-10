use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::kernels::motion::{mc_block_match_coarse, mc_block_match_fine};
use av_denoise_core::bench_api::motion_match_gpu::{
    MatchBuffers,
    MatchEntry,
    MatchGeometry,
    match_geometry,
    queue_match,
};
use av_denoise_core::bench_api::pass_kernels::AFFINE_WORDS;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::{HEIGHT, WIDTH, block_sync, make_synthetic_frame};

/// The camera model's full-resolution pan, far enough from zero that both windows always run.
const MODEL_PAN: f32 = 24.0;

/// Neighbours the motion refine matches in one launch.
const REFINE_NEIGHBOURS: u32 = 4;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for entry in MatchEntry::ALL {
        let neighbours = neighbours(entry);
        let geometry = match_geometry(gpu, entry, WIDTH, HEIGHT, neighbours);
        let bench = BlockMatchBench {
            client: cubecl.clone(),
            entry,
            neighbours,
            geometry,
        };
        let launch = match_launch(gpu, entry, geometry, neighbours);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

/// The neighbours production matches in one launch of `entry`.
fn neighbours(entry: MatchEntry) -> u32 {
    match entry {
        MatchEntry::FineRefine => REFINE_NEIGHBOURS,
        _ => 1,
    }
}

/// Every frame slot of a pyramid of `words` values, each slot a synthetic frame.
fn pyramid_values(words: usize) -> Vec<f32> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, 1);

    frame.iter().copied().cycle().take(words).collect()
}

/// Neighbour `n` in slot `n + 1`, matched against the centre frame in slot 0.
fn neighbour_table(neighbours: u32) -> Vec<u32> {
    (1..=neighbours).collect()
}

/// One [MODEL_PAN] camera pan per neighbour.
fn pan_predictions(neighbours: u32) -> Vec<f32> {
    let pan: [f32; AFFINE_WORDS] = [1.0, 0.0, 0.0, 1.0, MODEL_PAN, 0.0];
    pan.repeat(neighbours as usize)
}

/// The buffers one block match reads and writes.
#[derive(Clone)]
struct MatchInput {
    /// Every level of every frame slot.
    pyramid: Handle,
    /// One frame slot per neighbour.
    neighbour_slots: Handle,
    /// The field the search seeds from and writes.
    mv_field: Handle,
    /// Each neighbour's camera model.
    predictions: Handle,
    /// The SAD output.
    sad: Handle,
}

/// One production block-match entry over a 1080p frame.
struct BlockMatchBench {
    /// The CubeCL client the match runs on.
    client: Client,
    /// The entry the row times.
    entry: MatchEntry,
    /// Neighbours matched in one launch.
    neighbours: u32,
    /// Every value the launch takes.
    geometry: MatchGeometry,
}

impl Benchmark for BlockMatchBench {
    type Input = MatchInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let geometry = self.geometry;
        let pyramid_words = pyramid_values(geometry.pyramid_words);
        let pyramid_bytes = f32::as_bytes(&pyramid_words);
        let pyramid = self.client.create_from_slice(pyramid_bytes);
        let table = neighbour_table(self.neighbours);
        let table_bytes = u32::as_bytes(&table);
        let neighbour_slots = self.client.create_from_slice(table_bytes);
        let zeros = vec![0i32; geometry.mv_words];
        let zero_bytes = i32::as_bytes(&zeros);
        let mv_field = self.client.create_from_slice(zero_bytes);
        let pans = pan_predictions(self.neighbours);
        let pan_bytes = f32::as_bytes(&pans);
        let predictions = self.client.create_from_slice(pan_bytes);
        let sad = self.client.empty(geometry.sad_words * size_of::<f32>());

        MatchInput {
            pyramid,
            neighbour_slots,
            mv_field,
            predictions,
            sad,
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let geometry = self.geometry;
        let grid = CubeCount::new_3d(geometry.blocks_x, geometry.blocks_y, self.neighbours);
        let dim = CubeDim::new_1d(geometry.threads);
        let prediction_words = AFFINE_WORDS * self.neighbours as usize;

        unsafe {
            let pyramid = BufferArg::from_raw_parts(args.pyramid, geometry.pyramid_words);
            let slots = BufferArg::from_raw_parts(args.neighbour_slots, self.neighbours as usize);
            let mv_field = BufferArg::from_raw_parts(args.mv_field, geometry.mv_words);
            let predictions = BufferArg::from_raw_parts(args.predictions, prediction_words);

            if self.entry.is_coarse() {
                mc_block_match_coarse::launch_unchecked(
                    &self.client,
                    grid,
                    dim,
                    pyramid,
                    slots,
                    mv_field,
                    predictions,
                    0u32,
                    self.entry.reads_predictions(),
                    geometry.level_width,
                    geometry.level_height,
                    geometry.level_offset,
                    geometry.slot_pixels,
                    geometry.blksize,
                    geometry.step,
                    geometry.search_radius,
                    geometry.scale,
                    geometry.fine_blocks_x,
                    geometry.fine_blocks_y,
                    geometry.fine_step,
                    geometry.mv_stride,
                );
            } else {
                let sad = BufferArg::from_raw_parts(args.sad, geometry.sad_words);

                mc_block_match_fine::launch_unchecked(
                    &self.client,
                    grid,
                    dim,
                    pyramid,
                    slots,
                    mv_field,
                    sad,
                    predictions,
                    0u32,
                    self.entry.writes_sad(),
                    self.entry.reads_predictions(),
                    geometry.level_width,
                    geometry.level_height,
                    geometry.slot_pixels,
                    geometry.blksize,
                    geometry.step,
                    geometry.search_radius,
                    geometry.use_seed,
                    geometry.blocks_x,
                    geometry.mv_stride,
                    geometry.conf_stride,
                );
            }
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("mc_block_match_{}_1080p", self.entry.name())
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// A `queue_match` launch on the buffers `BlockMatchBench` prepares.
fn match_launch(
    gpu: &GpuClient,
    entry: MatchEntry,
    geometry: MatchGeometry,
    neighbours: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let pyramid_words = pyramid_values(geometry.pyramid_words);
    let pyramid = gpu.upload_read_only(&pyramid_words)?;
    let table = neighbour_table(neighbours);
    let neighbour_slots = gpu.upload_read_only(&table)?;
    let zeros = vec![0i32; geometry.mv_words];
    let mv_field = gpu.upload(&zeros)?;
    let pans = pan_predictions(neighbours);
    let predictions = gpu.upload_read_only(&pans)?;
    let sad_values = vec![0.0f32; geometry.sad_words];
    let sad = gpu.upload(&sad_values)?;

    let buffers = MatchBuffers {
        pyramid,
        neighbour_slots,
        mv_field,
        predictions: entry.reads_predictions().then_some(predictions),
        sad: entry.writes_sad().then_some(sad),
    };
    let launch = move |gpu: &GpuClient| queue_match(gpu, entry, WIDTH, HEIGHT, neighbours, &buffers);

    Ok(launch)
}
