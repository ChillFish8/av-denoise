use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::motion_pass::{
    fine_grid_dims,
    pass_fine_step,
    pass_level_block,
    pass_level_count,
    pass_level_grid_dims,
    pass_level_step,
    pass_level_weights,
};
use av_denoise_core::bench_api::motion_pass_gpu::{
    BenchGather,
    BenchPassRing,
    apply_pooled,
    gather_lags,
    gather_strides,
    pass_guide,
    run_downsample,
    run_frame_plane,
};
use av_denoise_core::bench_api::pass_kernels::{
    CLEAR_UNITS,
    COARSE_SCALE,
    GUIDE_UNITS,
    PAIR_STATS_WORDS,
    POOLED_WORDS,
    SEED_UNITS,
    pass_clear_lag,
    pass_extrapolate_seeds,
    pass_guide_cols,
    pass_guide_rows,
    pass_pool_quick,
};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::pass_gather::{
    NEIGHBOURS,
    PassGatherBench,
    PassPlaneBench,
    RECALC_K,
    fine_blocks,
    gather_source,
};
use crate::kernels::pass_search::PassDownsampleBench;
use crate::kernels::{CHANNELS, HEIGHT, WIDTH, block_sync, make_synthetic_frame};

/// The pooled quick stats every pool row writes, with the pooled flag set.
const POOLED: [f32; POOLED_WORDS as usize] = [1.0e-4, 2.0, 1.0];

/// The level 1 seed rows' lag with a second field to extrapolate from.
const PAIRED_LAG: i32 = 3;

/// The level 1 seed rows' lag with only the nearer field.
const LONE_LAG: i32 = 2;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let plane_bench = PassPlaneBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = frame_plane_launch(gpu, channels);
        compare_or_report(cubecl, &plane_bench, gpu, launch);
    }

    for level_index in 0..pass_level_count() {
        for stage in [GuideStage::Rows, GuideStage::Cols] {
            let guide_bench = GuideStageBench {
                client: cubecl.clone(),
                level_index,
                stage,
            };
            let launch = guide_launch(gpu, level_index, stage);
            compare_or_report(cubecl, &guide_bench, gpu, launch);
        }
    }

    let downsample_bench = PassDownsampleBench {
        client: cubecl.clone(),
    };
    let launch = downsample_launch(gpu);
    compare_or_report(cubecl, &downsample_bench, gpu, launch);

    let clear_bench = ClearLagBench {
        client: cubecl.clone(),
    };
    let launch = clear_launch(gpu);
    compare_or_report(cubecl, &clear_bench, gpu, launch);

    let gather_bench = PassGatherBench {
        client: cubecl.clone(),
    };
    let launch = gather_launch(gpu);
    compare_or_report(cubecl, &gather_bench, gpu, launch);

    for has_before in [false, true] {
        let seeds_bench = ExtrapolateSeedsBench {
            client: cubecl.clone(),
            has_before,
        };
        let launch = seeds_launch(gpu, has_before);
        compare_or_report(cubecl, &seeds_bench, gpu, launch);
    }

    let pool_bench = PoolQuickBench {
        client: cubecl.clone(),
    };
    let launch = pool_launch(gpu);
    compare_or_report(cubecl, &pool_bench, gpu, launch);
}

/// The words of one 1080p plane.
fn plane_words() -> usize {
    (WIDTH * HEIGHT) as usize
}

/// A `run_frame_plane` launch on the second of two frames, as `PassPlaneBench` reads.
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

/// One of the two blurs of a pass guide.
#[derive(Debug, Clone, Copy)]
enum GuideStage {
    /// The blur along each row.
    Rows,
    /// The blur along each column of the row blur.
    Cols,
}

/// The planes and taps one guide blur reads and writes.
#[derive(Clone)]
struct GuideInput {
    /// The 1080p plane the blur reads.
    source: Handle,
    /// The level's Gaussian taps.
    weights: Handle,
    /// The number of Gaussian taps.
    taps: usize,
    /// The 1080p plane the blur writes.
    target: Handle,
}

/// One blur of a motion pass level's guide over a 1080p plane.
struct GuideStageBench {
    /// The CubeCL client the blur runs on.
    client: Client,
    /// The pass level, where 0 is the coarsest.
    level_index: usize,
    /// Which blur the row times.
    stage: GuideStage,
}

impl Benchmark for GuideStageBench {
    type Input = GuideInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let plane = make_synthetic_frame(WIDTH, HEIGHT, 1);
        let plane_bytes = f32::as_bytes(&plane);
        let weights = pass_level_weights(self.level_index);
        let weight_bytes = f32::as_bytes(&weights);
        let target_bytes = plane_words() * size_of::<f32>();

        GuideInput {
            source: self.client.create_from_slice(plane_bytes),
            weights: self.client.create_from_slice(weight_bytes),
            taps: weights.len(),
            target: self.client.empty(target_bytes),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let taps = input.taps;
        let radius = (taps / 2) as u32;
        let pixels = plane_words();
        let cubes_x = WIDTH.div_ceil(GUIDE_UNITS);
        let cubes_y = HEIGHT.div_ceil(GUIDE_UNITS);
        let grid = CubeCount::new_2d(cubes_x, cubes_y);
        let dim = CubeDim::new_2d(GUIDE_UNITS, GUIDE_UNITS);

        unsafe {
            let source = BufferArg::from_raw_parts(input.source, pixels);
            let weights = BufferArg::from_raw_parts(input.weights, taps);
            let target = BufferArg::from_raw_parts(input.target, pixels);

            match self.stage {
                GuideStage::Rows => {
                    pass_guide_rows::launch_unchecked(
                        &self.client,
                        grid,
                        dim,
                        source,
                        weights,
                        target,
                        WIDTH,
                        HEIGHT,
                        radius,
                    );
                },
                GuideStage::Cols => {
                    pass_guide_cols::launch_unchecked(
                        &self.client,
                        grid,
                        dim,
                        source,
                        weights,
                        target,
                        WIDTH,
                        HEIGHT,
                        radius,
                    );
                },
            }
        }

        Ok(())
    }

    fn name(&self) -> String {
        let block = pass_level_block(self.level_index);
        match self.stage {
            GuideStage::Rows => format!("pass_guide_rows/{block}"),
            GuideStage::Cols => format!("pass_guide_cols/{block}"),
        }
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// The `stage` blur of level `level_index`'s guide over the plane `GuideStageBench` reads.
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

/// A `run_downsample` launch over a 1080p guide, as `PassDownsampleBench` averages.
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

/// One lag's buffers of a 1080p pass ring.
#[derive(Clone)]
struct LagInput {
    /// The lag's whole-pixel vectors.
    vectors: Handle,
    /// The lag's sub-pixel offsets.
    offsets: Handle,
    /// The lag's match costs.
    costs: Handle,
    /// The lag's pair stats.
    stats: Handle,
}

/// The clear of one lag of a 1080p pass ring before a window that holds no such lag.
struct ClearLagBench {
    /// The CubeCL client the clear runs on.
    client: Client,
}

impl Benchmark for ClearLagBench {
    type Input = LagInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let blocks = fine_blocks() as usize;
        let word = size_of::<u32>();

        LagInput {
            vectors: self.client.empty(2 * blocks * word),
            offsets: self.client.empty(2 * blocks * word),
            costs: self.client.empty(blocks * word),
            stats: self.client.empty(PAIR_STATS_WORDS * word),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let blocks = fine_blocks();
        let groups = blocks.div_ceil(CLEAR_UNITS);
        let cubes = CubeCount::new_1d(groups);
        let dim = CubeDim::new_1d(CLEAR_UNITS);
        let vector_len = 2 * blocks as usize;

        unsafe {
            let vectors = BufferArg::from_raw_parts(input.vectors, vector_len);
            let offsets = BufferArg::from_raw_parts(input.offsets, vector_len);
            let costs = BufferArg::from_raw_parts(input.costs, blocks as usize);
            let stats = BufferArg::from_raw_parts(input.stats, PAIR_STATS_WORDS);

            pass_clear_lag::launch_unchecked(
                &self.client,
                cubes,
                dim,
                vectors,
                offsets,
                costs,
                stats,
                blocks,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "pass_clear_lag_1080p".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// A `clear_slice` launch on the first slice of a 1080p pass ring.
fn clear_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let ring = BenchPassRing::new(gpu, WIDTH, HEIGHT)?;

    let launch = move |gpu: &GpuClient| ring.clear_slice(gpu, 0);

    Ok(launch)
}

/// A `gather_lags` launch on the ring and table `PassGatherBench` reads.
fn gather_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let source = gather_source();
    let (vector_stride, confidence_stride) = gather_strides(gpu, WIDTH, HEIGHT);
    let blocks = fine_blocks();
    let cubecl_strides = (2 * blocks, blocks);
    if (vector_stride, confidence_stride) != cubecl_strides {
        let reason =
            format!("gather strides {vector_stride}, {confidence_stride} differ from {cubecl_strides:?}");

        return Err(GpuError::Device(reason));
    }

    let out_vector_bytes = u64::from(NEIGHBOURS * vector_stride) * WORD_BYTES;
    let out_confidence_bytes = u64::from(NEIGHBOURS * confidence_stride) * WORD_BYTES;
    let gather = BenchGather {
        vectors: gpu.upload(&source.vectors)?,
        costs: gpu.upload(&source.costs)?,
        stats: gpu.upload(&source.stats)?,
        table: gpu.upload(&source.table)?,
        rows: NEIGHBOURS,
        out_vectors: gpu.alloc(out_vector_bytes)?,
        out_confidence: gpu.alloc(out_confidence_bytes)?,
    };

    let launch = move |gpu: &GpuClient| gather_lags(gpu, &gather, WIDTH, HEIGHT, RECALC_K);

    Ok(launch)
}

/// The fine fields and seeds of one level 1 extrapolation.
#[derive(Clone)]
struct SeedsInput {
    /// The fine field one lag nearer the centre.
    previous: Handle,
    /// The fine field two lags nearer the centre.
    before: Handle,
    /// Level 1's seeds.
    seeds: Handle,
}

/// The extrapolation of level 1's seeds from the fine fields of a 1080p frame.
struct ExtrapolateSeedsBench {
    /// The CubeCL client the extrapolation runs on.
    client: Client,
    /// Whether the extrapolation reads a second field.
    has_before: bool,
}

impl ExtrapolateSeedsBench {
    fn fine_words(&self) -> usize {
        2 * fine_blocks() as usize
    }

    fn seed_words(&self) -> usize {
        let (blocks_x, blocks_y) = pass_level_grid_dims(0, WIDTH, HEIGHT);
        2 * (blocks_x * blocks_y) as usize
    }
}

impl Benchmark for ExtrapolateSeedsBench {
    type Input = SeedsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let fine_words = self.fine_words() as i32;
        let previous: Vec<i32> = (0..fine_words).map(|index| (index * 7919) % 33 - 16).collect();
        let before: Vec<i32> = (0..fine_words).map(|index| (index * 31) % 21 - 10).collect();
        let previous_bytes = i32::as_bytes(&previous);
        let before_bytes = i32::as_bytes(&before);
        let seed_bytes = self.seed_words() * size_of::<i32>();

        SeedsInput {
            previous: self.client.create_from_slice(previous_bytes),
            before: self.client.create_from_slice(before_bytes),
            seeds: self.client.empty(seed_bytes),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let (blocks_x, blocks_y) = pass_level_grid_dims(0, WIDTH, HEIGHT);
        let (fine_blocks_x, fine_blocks_y) = fine_grid_dims(WIDTH, HEIGHT);
        let groups = (blocks_x * blocks_y).div_ceil(SEED_UNITS);
        let cubes = CubeCount::new_1d(groups);
        let dim = CubeDim::new_1d(SEED_UNITS);
        let fine_words = self.fine_words();
        let seed_words = self.seed_words();
        let step = pass_level_step(0);
        let fine_step = pass_fine_step();

        unsafe {
            let previous = BufferArg::from_raw_parts(input.previous, fine_words);
            let before = BufferArg::from_raw_parts(input.before, fine_words);
            let seeds = BufferArg::from_raw_parts(input.seeds, seed_words);

            pass_extrapolate_seeds::launch_unchecked(
                &self.client,
                cubes,
                dim,
                previous,
                before,
                seeds,
                blocks_x,
                blocks_y,
                fine_blocks_x,
                fine_blocks_y,
                step,
                fine_step,
                self.has_before,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        if self.has_before {
            "pass_extrapolate_seeds_1080p_paired".to_string()
        } else {
            "pass_extrapolate_seeds_1080p_lone".to_string()
        }
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// An `extrapolate_seeds` launch on a 1080p pass ring, reading a second field when `has_before`.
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

/// The pooled quick stats and one lag's stats.
#[derive(Clone)]
struct PoolInput {
    /// The window's pooled quick stats.
    pooled: Handle,
    /// One lag's pair stats.
    stats: Handle,
}

/// The write of the window's pooled quick stats over one lag's, a single workgroup.
struct PoolQuickBench {
    /// The CubeCL client the write runs on.
    client: Client,
}

impl Benchmark for PoolQuickBench {
    type Input = PoolInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let stats = [0.0_f32; PAIR_STATS_WORDS];
        let pooled_bytes = f32::as_bytes(&POOLED);
        let stats_bytes = f32::as_bytes(&stats);

        PoolInput {
            pooled: self.client.create_from_slice(pooled_bytes),
            stats: self.client.create_from_slice(stats_bytes),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let cubes = CubeCount::new_1d(1);
        let dim = CubeDim::new_1d(1);

        unsafe {
            let pooled = BufferArg::from_raw_parts(input.pooled, POOLED_WORDS as usize);
            let stats = BufferArg::from_raw_parts(input.stats, PAIR_STATS_WORDS);

            pass_pool_quick::launch_unchecked(&self.client, cubes, dim, pooled, stats);
        }

        Ok(())
    }

    fn name(&self) -> String {
        "pass_pool_quick".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// An `apply_pooled` launch on the stats `PoolQuickBench` writes.
fn pool_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let pooled = gpu.upload(&POOLED)?;
    let stats_words = [0.0_f32; PAIR_STATS_WORDS];
    let stats = gpu.upload(&stats_words)?;

    let launch = move |gpu: &GpuClient| apply_pooled(gpu, &pooled, stats.whole());

    Ok(launch)
}
