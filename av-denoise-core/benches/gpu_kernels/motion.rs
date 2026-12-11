use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::motion::{MODEL_WORDS, PRODUCER_STEP};
use av_denoise_core::bench_api::motion_gpu::{
    ChromaMapGrid,
    block_means,
    downscale,
    extract_luma,
    map_confidence_420,
    map_fields_420,
    means_sad_words,
    pyramid_words,
    run_box_rows,
    run_high_pass_cols,
    run_model_identity,
    warp,
};

use super::{CHANNELS, HEIGHT, WIDTH, make_synthetic_frame, measure_or_report};

/// The slots of the benched model ring.
const RING_DEPTH: u32 = 4;

/// The model ring slot the identity row writes.
const IDENTITY_SLOT: u32 = 1;

const WARP_STEP: u32 = 8;
const MAX_SHIFT: i32 = 6;
const MAP_STEP: u32 = 8;
const MAP_BLKSIZE: u32 = 16;
const MAP_FIELDS: u32 = 8;
const CONF_STEP: u32 = 4;
const CONF_BLKSIZE: u32 = 8;
const CONF_NEIGHBOURS: u32 = 4;

#[derive(Debug, Clone, Copy)]
enum HighPassStage {
    Rows,
    Cols,
}

pub fn run_all(gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let name = format!("mc_extract_luma_1080p_{channel_name}");
        let launch = extract_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }

    let launch = downscale_launch(gpu);
    measure_or_report("mc_downscale_1080p", gpu, launch);

    let launch = high_pass_launch(gpu, HighPassStage::Rows);
    measure_or_report("mc_box_rows_1080p", gpu, launch);

    let launch = high_pass_launch(gpu, HighPassStage::Cols);
    measure_or_report("mc_high_pass_cols_1080p", gpu, launch);

    for &(channels, channel_name) in CHANNELS {
        let name = format!("mc_warp_1080p_{channel_name}");
        let launch = warp_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }

    let launch = block_means_launch(gpu);
    measure_or_report("mc_block_means_1080p", gpu, launch);

    let launch = identity_launch(gpu);
    measure_or_report("mc_model_identity", gpu, launch);

    let launch = map_fields_launch(gpu);
    measure_or_report("mc_chroma_map_1080p_420_8_fields", gpu, launch);

    let launch = map_confidence_launch(gpu);
    measure_or_report("mc_chroma_confidence_map_1080p_420_4_fields", gpu, launch);
}

fn plane_words() -> usize {
    (WIDTH * HEIGHT) as usize
}

fn warp_vectors() -> Vec<i32> {
    let blocks_x = WIDTH.div_ceil(WARP_STEP);
    let blocks_y = HEIGHT.div_ceil(WARP_STEP);
    let words = (blocks_x * blocks_y * 2) as i32;
    let span = 2 * MAX_SHIFT + 1;

    (0..words).map(|word| (word * 7) % span - MAX_SHIFT).collect()
}

fn extract_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let full_res = gpu.upload(&frame)?;
    let level0_words = pyramid_words(gpu, WIDTH, HEIGHT, 1) as u64;
    let pyramid = gpu.alloc(level0_words * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| extract_luma(gpu, &full_res, &pyramid, WIDTH, HEIGHT, channels);

    Ok(launch)
}

fn downscale_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let words = pyramid_words(gpu, WIDTH, HEIGHT, 2);
    let mut levels = make_synthetic_frame(WIDTH, HEIGHT, 1);
    levels.resize(words, 0.0);
    let pyramid = gpu.upload(&levels)?;

    let launch = move |gpu: &GpuClient| downscale(gpu, &pyramid, WIDTH, HEIGHT);

    Ok(launch)
}

fn high_pass_launch(
    gpu: &GpuClient,
    stage: HighPassStage,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let plane = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let luma = gpu.upload(&plane)?;
    let rows = gpu.upload(&plane)?;
    let plane_bytes = plane_words() as u64 * WORD_BYTES;
    let level0 = gpu.alloc(plane_bytes)?;

    let launch = move |gpu: &GpuClient| match stage {
        HighPassStage::Rows => run_box_rows(gpu, &luma, &rows, WIDTH, HEIGHT),
        HighPassStage::Cols => {
            let level0 = level0.whole();
            run_high_pass_cols(gpu, &luma, &rows, level0, WIDTH, HEIGHT)
        },
    };

    Ok(launch)
}

fn warp_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let src = gpu.upload(&frame)?;
    let frame_bytes = frame.len() as u64 * WORD_BYTES;
    let dst = gpu.alloc(frame_bytes)?;
    let vectors = warp_vectors();
    let mv_field = gpu.upload(&vectors)?;

    let launch = move |gpu: &GpuClient| warp(gpu, &src, &dst, &mv_field, WIDTH, HEIGHT, channels, WARP_STEP);

    Ok(launch)
}

fn block_means_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let plane = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let luma = gpu.upload(&plane)?;
    let sad_words = means_sad_words(gpu, WIDTH, HEIGHT, PRODUCER_STEP) as u64;
    let sad = gpu.alloc(sad_words * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| block_means(gpu, &luma, &sad, WIDTH, HEIGHT, PRODUCER_STEP);

    Ok(launch)
}

fn identity_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let words = u64::from(RING_DEPTH * MODEL_WORDS);
    let models = gpu.alloc(words * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| run_model_identity(gpu, &models, IDENTITY_SLOT);

    Ok(launch)
}

fn map_fields_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let grid = ChromaMapGrid {
        width: WIDTH,
        height: HEIGHT,
        step: MAP_STEP,
        blksize: MAP_BLKSIZE,
    };
    let luma_blocks_x = WIDTH.div_ceil(MAP_STEP);
    let luma_blocks_y = HEIGHT.div_ceil(MAP_STEP);
    let luma_len = (MAP_FIELDS * luma_blocks_x * luma_blocks_y * 2) as usize;
    let vectors: Vec<i32> = (0..luma_len)
        .map(|index| (index as i32 * 7919) % 33 - 16)
        .collect();
    let luma_field = gpu.upload(&vectors)?;
    let chroma_blocks_x = WIDTH.div_ceil(2).div_ceil(MAP_STEP);
    let chroma_blocks_y = HEIGHT.div_ceil(2).div_ceil(MAP_STEP);
    let chroma_words = u64::from(MAP_FIELDS * chroma_blocks_x * chroma_blocks_y * 2);
    let chroma_field = gpu.alloc(chroma_words * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| map_fields_420(gpu, grid, &luma_field, &chroma_field, MAP_FIELDS);

    Ok(launch)
}

fn map_confidence_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let grid = ChromaMapGrid {
        width: WIDTH,
        height: HEIGHT,
        step: CONF_STEP,
        blksize: CONF_BLKSIZE,
    };
    let luma_blocks_x = WIDTH.div_ceil(CONF_STEP);
    let luma_blocks_y = HEIGHT.div_ceil(CONF_STEP);
    let luma_len = CONF_NEIGHBOURS * luma_blocks_x * luma_blocks_y;
    let confidence: Vec<f32> = (0..luma_len).map(|index| (index % 101) as f32 / 100.0).collect();
    let luma_confidence = gpu.upload(&confidence)?;
    let chroma_blocks_x = WIDTH.div_ceil(2).div_ceil(CONF_STEP);
    let chroma_blocks_y = HEIGHT.div_ceil(2).div_ceil(CONF_STEP);
    let chroma_words = u64::from(CONF_NEIGHBOURS * chroma_blocks_x * chroma_blocks_y);
    let chroma_confidence = gpu.alloc(chroma_words * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| {
        map_confidence_420(gpu, grid, &luma_confidence, &chroma_confidence, CONF_NEIGHBOURS)
    };

    Ok(launch)
}
