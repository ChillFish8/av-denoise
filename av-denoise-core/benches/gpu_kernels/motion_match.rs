use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::motion::AFFINE_WORDS;
use av_denoise_core::bench_api::motion_match_gpu::{
    MatchBuffers,
    MatchEntry,
    MatchGeometry,
    match_geometry,
    queue_match,
};

use super::{HEIGHT, WIDTH, make_synthetic_frame, measure_or_report};

/// The camera model's full-resolution pan, far enough from zero that both windows always run.
const MODEL_PAN: f32 = 24.0;

/// Neighbours the motion refine matches in one launch.
const REFINE_NEIGHBOURS: u32 = 4;

pub fn run_all(gpu: &GpuClient) {
    for entry in MatchEntry::ALL {
        let neighbours = neighbours(entry);
        let geometry = match_geometry(gpu, entry, WIDTH, HEIGHT, neighbours);
        let name = format!("mc_block_match_{}_1080p", entry.name());
        let launch = match_launch(gpu, entry, geometry, neighbours);
        measure_or_report(&name, gpu, launch);
    }
}

fn neighbours(entry: MatchEntry) -> u32 {
    match entry {
        MatchEntry::FineRefine => REFINE_NEIGHBOURS,
        _ => 1,
    }
}

fn pyramid_values(words: usize) -> Vec<f32> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, 1);

    frame.iter().copied().cycle().take(words).collect()
}

fn neighbour_table(neighbours: u32) -> Vec<u32> {
    (1..=neighbours).collect()
}

fn pan_predictions(neighbours: u32) -> Vec<f32> {
    let pan: [f32; AFFINE_WORDS as usize] = [1.0, 0.0, 0.0, 1.0, MODEL_PAN, 0.0];
    pan.repeat(neighbours as usize)
}

fn match_launch(
    gpu: &GpuClient,
    entry: MatchEntry,
    geometry: MatchGeometry,
    neighbours: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let pyramid_words = pyramid_values(geometry.pyramid_words);
    let pyramid = gpu.upload(&pyramid_words)?;
    let table = neighbour_table(neighbours);
    let neighbour_slots = gpu.upload_read_only(&table)?;
    let zeros = vec![0i32; geometry.mv_words];
    let mv_field = gpu.upload(&zeros)?;
    let pans = pan_predictions(neighbours);
    let predictions = gpu.upload(&pans)?;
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
