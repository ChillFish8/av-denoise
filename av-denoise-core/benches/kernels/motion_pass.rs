use av_denoise_core::bench_api::io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::motion_pass::{
    COARSE_SCALE,
    GATHER_WORDS,
    PAIR_STATS_WORDS,
    POOLED_WORDS,
    pass_level_block,
    pass_level_count,
};
use av_denoise_core::bench_api::motion_pass_kernels::{
    BenchGather,
    BenchPassRing,
    apply_pooled,
    gather_lags,
    gather_strides,
    pass_fused_guides,
    pass_guide,
    run_downsample,
    run_frame_plane,
};

use super::{CHANNELS, HEIGHT, WIDTH, make_synthetic_frame, measure_or_report};

const POOLED: [f32; POOLED_WORDS as usize] = [1.0e-4, 2.0, 1.0];
const PAIRED_LAG: i32 = 3;
const LONE_LAG: i32 = 2;
const FINE_STEP: u32 = 4;
const NEIGHBOURS: u32 = 4;
const RECALC_K: f32 = 3.0;
const DEAD_NEIGHBOUR: u32 = 2;
const STATS_STRIDE: u32 = 8;
const STATS_V: usize = 2;
const STATS_AREA: usize = 3;

#[derive(Debug, Clone, Copy)]
enum GuideStage {
    Rows,
    Cols,
}

pub fn run_all(gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let name = format!("pass_frame_plane_1080p_{channel_name}");
        let launch = frame_plane_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }

    for level_index in 0..pass_level_count() {
        let block = pass_level_block(level_index);
        for stage in [GuideStage::Rows, GuideStage::Cols] {
            let name = match stage {
                GuideStage::Rows => format!("pass_guide_rows/{block}"),
                GuideStage::Cols => format!("pass_guide_cols/{block}"),
            };
            let launch = guide_launch(gpu, level_index, stage);
            measure_or_report(&name, gpu, launch);
        }
    }

    for stage in [GuideStage::Rows, GuideStage::Cols] {
        let name = match stage {
            GuideStage::Rows => "pass_guide_rows/fused",
            GuideStage::Cols => "pass_guide_cols/fused",
        };
        let launch = fused_guide_launch(gpu, stage);
        measure_or_report(name, gpu, launch);
    }

    let launch = downsample_launch(gpu);
    measure_or_report("pass_downsample_1080p", gpu, launch);

    let launch = clear_launch(gpu);
    measure_or_report("pass_clear_lag_1080p", gpu, launch);

    let launch = gather_launch(gpu);
    measure_or_report("pass_gather_lags_1080p_4_neighbours", gpu, launch);

    for has_before in [false, true] {
        let name = if has_before {
            "pass_extrapolate_seeds_1080p_paired"
        } else {
            "pass_extrapolate_seeds_1080p_lone"
        };
        let launch = seeds_launch(gpu, has_before);
        measure_or_report(name, gpu, launch);
    }

    let launch = pool_launch(gpu);
    measure_or_report("pass_pool_quick", gpu, launch);
}

fn plane_words() -> usize {
    (WIDTH * HEIGHT) as usize
}

fn fine_blocks() -> u32 {
    let blocks_x = WIDTH.div_ceil(FINE_STEP);
    let blocks_y = HEIGHT.div_ceil(FINE_STEP);

    blocks_x * blocks_y
}

fn frame_plane_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let frames = [frame.as_slice(), frame.as_slice()].concat();
    let frames = gpu.upload(&frames)?;
    let plane_bytes = plane_words() as u64 * WORD_BYTES;
    let plane = gpu.alloc(plane_bytes)?;
    let pixels = WIDTH * HEIGHT;
    let offset = pixels * channels;

    let launch = move |gpu: &GpuClient| run_frame_plane(gpu, &frames, &plane, offset, pixels, channels);

    Ok(launch)
}

fn guide_launch(
    gpu: &GpuClient,
    level_index: usize,
    stage: GuideStage,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let guide = pass_guide(gpu, level_index)?;
    let plane = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let source = gpu.upload(&plane)?;
    let target_bytes = plane_words() as u64 * WORD_BYTES;
    let target = gpu.alloc(target_bytes)?;

    let launch = move |gpu: &GpuClient| match stage {
        GuideStage::Rows => guide.run_rows(gpu, &source, WIDTH, HEIGHT, &target),
        GuideStage::Cols => guide.run_cols(gpu, &source, WIDTH, HEIGHT, &target),
    };

    Ok(launch)
}

fn fused_guide_launch(
    gpu: &GpuClient,
    stage: GuideStage,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let guide = pass_fused_guides(gpu)?;
    let plane = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let source = gpu.upload(&plane)?;
    let row_0 = gpu.upload(&plane)?;
    let row_1 = gpu.upload(&plane)?;
    let row_2 = gpu.upload(&plane)?;
    let target_bytes = plane_words() as u64 * WORD_BYTES;
    let out_0 = gpu.alloc(target_bytes)?;
    let out_1 = gpu.alloc(target_bytes)?;
    let out_2 = gpu.alloc(target_bytes)?;

    let launch = move |gpu: &GpuClient| match stage {
        GuideStage::Rows => guide.run_rows(gpu, &source, WIDTH, HEIGHT, [&out_0, &out_1, &out_2]),
        GuideStage::Cols => guide.run_cols(
            gpu,
            [&row_0, &row_1, &row_2],
            WIDTH,
            HEIGHT,
            [&out_0, &out_1, &out_2],
        ),
    };

    Ok(launch)
}

fn downsample_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let plane = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let guide = gpu.upload(&plane)?;
    let coarse_width = WIDTH.div_ceil(COARSE_SCALE);
    let coarse_height = HEIGHT.div_ceil(COARSE_SCALE);
    let coarse_bytes = u64::from(coarse_width * coarse_height) * WORD_BYTES;
    let coarse = gpu.alloc(coarse_bytes)?;

    let launch = move |gpu: &GpuClient| run_downsample(gpu, &guide, WIDTH, HEIGHT, &coarse);

    Ok(launch)
}

fn clear_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let ring = BenchPassRing::new(gpu, WIDTH, HEIGHT)?;

    let launch = move |gpu: &GpuClient| ring.clear_slice(gpu, 0);

    Ok(launch)
}

fn gather_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let blocks = fine_blocks();
    let vector_len = (NEIGHBOURS * 2 * blocks) as usize;
    let vectors: Vec<i32> = (0..vector_len as i32)
        .map(|index| (index * 7919) % 33 - 16)
        .collect();
    let cost_len = (NEIGHBOURS * blocks) as usize;
    let costs: Vec<f32> = (0..cost_len).map(|index| (index % 101) as f32 * 1.0e-4).collect();
    let mut one_stats = vec![0u32; STATS_STRIDE as usize];
    one_stats[STATS_V] = 2.0e-5f32.to_bits();
    one_stats[STATS_AREA] = 60.0f32.to_bits();
    let stats: Vec<u32> = one_stats.repeat(NEIGHBOURS as usize);
    let table: Vec<u32> = (0..NEIGHBOURS)
        .flat_map(|neighbour| {
            if neighbour == DEAD_NEIGHBOUR {
                return [0; GATHER_WORDS as usize];
            }

            let vector_base = neighbour * 2 * blocks;
            let cost_base = neighbour * blocks;
            let stats_base = neighbour * STATS_STRIDE;
            [vector_base, cost_base, stats_base, 1]
        })
        .collect();

    let (vector_stride, confidence_stride) = gather_strides(gpu, WIDTH, HEIGHT);
    let out_vector_bytes = u64::from(NEIGHBOURS * vector_stride) * WORD_BYTES;
    let out_confidence_bytes = u64::from(NEIGHBOURS * confidence_stride) * WORD_BYTES;
    let gather = BenchGather {
        vectors: gpu.upload(&vectors)?,
        costs: gpu.upload(&costs)?,
        stats: gpu.upload(&stats)?,
        table: gpu.upload(&table)?,
        rows: NEIGHBOURS,
        out_vectors: gpu.alloc(out_vector_bytes)?,
        out_confidence: gpu.alloc(out_confidence_bytes)?,
    };

    let launch = move |gpu: &GpuClient| gather_lags(gpu, &gather, WIDTH, HEIGHT, RECALC_K);

    Ok(launch)
}

fn seeds_launch(
    gpu: &GpuClient,
    has_before: bool,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let ring = BenchPassRing::new(gpu, WIDTH, HEIGHT)?;
    let seed_bytes = ring.seed_words() as u64 * WORD_BYTES;
    let seeds = gpu.alloc(seed_bytes)?;
    let lag = if has_before { PAIRED_LAG } else { LONE_LAG };

    let launch = move |gpu: &GpuClient| ring.extrapolate_seeds(gpu, lag, &seeds);

    Ok(launch)
}

fn pool_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let pooled = gpu.upload(&POOLED)?;
    let stats_words = [0.0_f32; PAIR_STATS_WORDS];
    let stats = gpu.upload(&stats_words)?;

    let launch = move |gpu: &GpuClient| apply_pooled(gpu, &pooled, stats.whole());

    Ok(launch)
}
