use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::kernels::motion::{
    mc_block_means,
    mc_box_rows,
    mc_extract_luma,
    mc_high_pass_cols,
    mc_model_identity,
};
use av_denoise_core::bench_api::motion::{
    FIT_THREADS,
    HIGH_PASS_RADIUS,
    MODEL_WORDS,
    PRODUCER_BLKSIZE,
    PRODUCER_STEP,
};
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
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::mc_chroma_map::{
    BLKSIZE,
    ChromaMapBench,
    ConfidenceMapBench,
    FIELDS,
    FINE_BLKSIZE,
    FINE_STEP as CONFIDENCE_STEP,
    NEIGHBOURS,
    STEP,
    chroma_confidence_words,
    chroma_field_words,
    chroma_map_confidence,
    chroma_map_vectors,
};
use crate::kernels::mc_downscale::DownscaleBench;
use crate::kernels::mc_warp::{FINE_STEP, WarpBench, warp_vectors};
use crate::kernels::{BLOCK_X, BLOCK_Y, CHANNELS, HEIGHT, WIDTH, block_sync, make_synthetic_frame};

/// The slots of the benched model ring.
const RING_DEPTH: u32 = 4;

/// The model ring slot the identity row writes.
const IDENTITY_SLOT: u32 = 1;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let extract_bench = ExtractLumaBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = extract_launch(gpu, channels);
        compare_or_report(cubecl, &extract_bench, gpu, launch);
    }

    let downscale_bench = DownscaleBench {
        client: cubecl.clone(),
    };
    let launch = downscale_launch(gpu);
    compare_or_report(cubecl, &downscale_bench, gpu, launch);

    let box_rows_bench = HighPassBench {
        client: cubecl.clone(),
        stage: HighPassStage::Rows,
    };
    let launch = high_pass_launch(gpu, HighPassStage::Rows);
    compare_or_report(cubecl, &box_rows_bench, gpu, launch);

    let high_pass_bench = HighPassBench {
        client: cubecl.clone(),
        stage: HighPassStage::Cols,
    };
    let launch = high_pass_launch(gpu, HighPassStage::Cols);
    compare_or_report(cubecl, &high_pass_bench, gpu, launch);

    for &(channels, channel_name) in CHANNELS {
        let warp_bench = WarpBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = warp_launch(gpu, channels);
        compare_or_report(cubecl, &warp_bench, gpu, launch);
    }

    let means_bench = BlockMeansBench {
        client: cubecl.clone(),
    };
    let launch = block_means_launch(gpu);
    compare_or_report(cubecl, &means_bench, gpu, launch);

    let identity_bench = ModelIdentityBench {
        client: cubecl.clone(),
    };
    let launch = identity_launch(gpu);
    compare_or_report(cubecl, &identity_bench, gpu, launch);

    let fields_bench = ChromaMapBench {
        client: cubecl.clone(),
    };
    let launch = map_fields_launch(gpu);
    compare_or_report(cubecl, &fields_bench, gpu, launch);

    let confidence_bench = ConfidenceMapBench {
        client: cubecl.clone(),
    };
    let launch = map_confidence_launch(gpu);
    compare_or_report(cubecl, &confidence_bench, gpu, launch);
}

/// The 2D grid that covers the 1080p frame one 16x16 tile each.
fn frame_grid() -> (CubeCount, CubeDim) {
    let cubes_x = WIDTH.div_ceil(BLOCK_X);
    let cubes_y = HEIGHT.div_ceil(BLOCK_Y);
    let grid = CubeCount::new_2d(cubes_x, cubes_y);
    let dim = CubeDim::new_2d(BLOCK_X, BLOCK_Y);

    (grid, dim)
}

/// The words of one 1080p plane.
fn plane_words() -> usize {
    (WIDTH * HEIGHT) as usize
}

/// The blocks of the producer's grid over the 1080p frame.
fn producer_blocks() -> u32 {
    let blocks_x = WIDTH.div_ceil(PRODUCER_STEP);
    let blocks_y = HEIGHT.div_ceil(PRODUCER_STEP);

    blocks_x * blocks_y
}

/// The frame and level 0 buffers of one luma extraction.
#[derive(Clone)]
struct ExtractInput {
    /// The interleaved 1080p frame.
    frame: Handle,
    /// Level 0 of the pyramid.
    level0: Handle,
}

/// The copy of lane 0 of a 1080p frame into level 0 of the motion pyramid.
struct ExtractLumaBench {
    /// The CubeCL client the copy runs on.
    client: Client,
    /// The interleaved channels of the frame.
    channels: u32,
    /// The row label of the channel count.
    channel_name: &'static str,
}

impl Benchmark for ExtractLumaBench {
    type Input = ExtractInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let frame = make_synthetic_frame(WIDTH, HEIGHT, self.channels);
        let frame_bytes = f32::as_bytes(&frame);
        let frame = self.client.create_from_slice(frame_bytes);
        let level0_bytes = plane_words() * size_of::<f32>();
        let level0 = self.client.empty(level0_bytes);

        ExtractInput { frame, level0 }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let (grid, dim) = frame_grid();
        let pixels = plane_words();
        let frame_len = pixels * self.channels as usize;

        unsafe {
            let frame = BufferArg::from_raw_parts(args.frame, frame_len);
            let level0 = BufferArg::from_raw_parts(args.level0, pixels);

            mc_extract_luma::launch_unchecked(
                &self.client,
                grid,
                dim,
                self.channels as usize,
                frame,
                level0,
                0u32,
                0u32,
                WIDTH,
                HEIGHT,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("mc_extract_luma_1080p_{}", self.channel_name)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// An `extract_luma` launch on the frame `ExtractLumaBench` copies.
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

/// A `downscale` launch from the 1080p level 0 `DownscaleBench` reads to its 540p level 1.
fn downscale_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let words = pyramid_words(gpu, WIDTH, HEIGHT, 2);
    let mut levels = make_synthetic_frame(WIDTH, HEIGHT, 1);
    levels.resize(words, 0.0);
    let pyramid = gpu.upload(&levels)?;

    let launch = move |gpu: &GpuClient| downscale(gpu, &pyramid, WIDTH, HEIGHT);

    Ok(launch)
}

/// One of the producer's two high-pass launches.
#[derive(Debug, Clone, Copy)]
enum HighPassStage {
    /// The box average along each row.
    Rows,
    /// The frame minus the column average of the row averages.
    Cols,
}

/// The planes the producer's high pass reads and writes.
#[derive(Clone)]
struct HighPassInput {
    /// The 1080p luma plane.
    luma: Handle,
    /// The luma averaged along each row.
    rows: Handle,
    /// Level 0 of the pyramid.
    level0: Handle,
}

/// One launch of the producer's high pass over a 1080p luma plane.
struct HighPassBench {
    /// The CubeCL client the launch runs on.
    client: Client,
    /// Which launch the row times.
    stage: HighPassStage,
}

impl Benchmark for HighPassBench {
    type Input = HighPassInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let plane = make_synthetic_frame(WIDTH, HEIGHT, 1);
        let plane_bytes = f32::as_bytes(&plane);
        let luma = self.client.create_from_slice(plane_bytes);
        let rows = self.client.create_from_slice(plane_bytes);
        let level0_bytes = plane_words() * size_of::<f32>();
        let level0 = self.client.empty(level0_bytes);

        HighPassInput { luma, rows, level0 }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let (grid, dim) = frame_grid();
        let pixels = plane_words();

        unsafe {
            let luma = BufferArg::from_raw_parts(args.luma, pixels);
            let rows = BufferArg::from_raw_parts(args.rows, pixels);

            match self.stage {
                HighPassStage::Rows => {
                    mc_box_rows::launch_unchecked(
                        &self.client,
                        grid,
                        dim,
                        luma,
                        rows,
                        WIDTH,
                        HEIGHT,
                        HIGH_PASS_RADIUS,
                    );
                },
                HighPassStage::Cols => {
                    let level0 = BufferArg::from_raw_parts(args.level0, pixels);

                    mc_high_pass_cols::launch_unchecked(
                        &self.client,
                        grid,
                        dim,
                        luma,
                        rows,
                        level0,
                        WIDTH,
                        HEIGHT,
                        HIGH_PASS_RADIUS,
                    );
                },
            }
        }

        Ok(())
    }

    fn name(&self) -> String {
        match self.stage {
            HighPassStage::Rows => "mc_box_rows_1080p".to_string(),
            HighPassStage::Cols => "mc_high_pass_cols_1080p".to_string(),
        }
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// The `stage` launch on the planes `HighPassBench` reads and writes.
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

/// A `warp` launch on the frame and field `WarpBench` reads.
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

    let launch = move |gpu: &GpuClient| warp(gpu, &src, &dst, &mv_field, WIDTH, HEIGHT, channels, FINE_STEP);

    Ok(launch)
}

/// The plane and means one block means launch reads and writes.
#[derive(Clone)]
struct BlockMeansInput {
    /// The 1080p luma plane.
    luma: Handle,
    /// One mean per block.
    means: Handle,
}

/// The producer's block means over a 1080p luma plane.
struct BlockMeansBench {
    /// The CubeCL client the means run on.
    client: Client,
}

impl Benchmark for BlockMeansBench {
    type Input = BlockMeansInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let plane = make_synthetic_frame(WIDTH, HEIGHT, 1);
        let plane_bytes = f32::as_bytes(&plane);
        let luma = self.client.create_from_slice(plane_bytes);
        let blocks = producer_blocks() as usize;
        let means = self.client.empty(blocks * size_of::<f32>());

        BlockMeansInput { luma, means }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let blocks = producer_blocks();
        let blocks_x = WIDTH.div_ceil(PRODUCER_STEP);
        let blocks_y = HEIGHT.div_ceil(PRODUCER_STEP);
        let pixels = plane_words();
        let groups = blocks.div_ceil(FIT_THREADS);
        let cube_count = CubeCount::new_1d(groups);
        let cube_dim = CubeDim::new_1d(FIT_THREADS);

        unsafe {
            let luma = BufferArg::from_raw_parts(args.luma, pixels);
            let means = BufferArg::from_raw_parts(args.means, blocks as usize);

            mc_block_means::launch_unchecked(
                &self.client,
                cube_count,
                cube_dim,
                luma,
                means,
                WIDTH,
                HEIGHT,
                PRODUCER_BLKSIZE,
                PRODUCER_STEP,
                blocks_x,
                blocks_y,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "mc_block_means_1080p".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// A `block_means` launch on the plane `BlockMeansBench` reads.
fn block_means_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let plane = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let luma = gpu.upload(&plane)?;
    let sad_words = means_sad_words(gpu, WIDTH, HEIGHT, PRODUCER_STEP) as u64;
    let sad = gpu.alloc(sad_words * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| block_means(gpu, &luma, &sad, WIDTH, HEIGHT, PRODUCER_STEP);

    Ok(launch)
}

/// The identity write into one slot of a model ring, a single workgroup.
struct ModelIdentityBench {
    /// The CubeCL client the write runs on.
    client: Client,
}

impl Benchmark for ModelIdentityBench {
    type Input = Handle;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let words = (RING_DEPTH * MODEL_WORDS) as usize;
        self.client.empty(words * size_of::<f32>())
    }

    fn execute(&self, models: Self::Input) -> Result<(), String> {
        let words = (RING_DEPTH * MODEL_WORDS) as usize;
        let cube_count = CubeCount::new_1d(1);
        let cube_dim = CubeDim::new_1d(1);

        unsafe {
            let models = BufferArg::from_raw_parts(models, words);

            mc_model_identity::launch_unchecked(&self.client, cube_count, cube_dim, models, IDENTITY_SLOT);
        }

        Ok(())
    }

    fn name(&self) -> String {
        "mc_model_identity".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// A `run_model_identity` launch on a ring as deep as the one `ModelIdentityBench` writes.
fn identity_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let words = u64::from(RING_DEPTH * MODEL_WORDS);
    let models = gpu.alloc(words * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| run_model_identity(gpu, &models, IDENTITY_SLOT);

    Ok(launch)
}

/// A `map_fields_420` launch on the fields `ChromaMapBench` maps.
fn map_fields_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let grid = ChromaMapGrid {
        width: WIDTH,
        height: HEIGHT,
        step: STEP,
        blksize: BLKSIZE,
    };
    let vectors = chroma_map_vectors();
    let luma_field = gpu.upload(&vectors)?;
    let chroma_words = chroma_field_words() as u64;
    let chroma_field = gpu.alloc(chroma_words * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| map_fields_420(gpu, grid, &luma_field, &chroma_field, FIELDS);

    Ok(launch)
}

/// A `map_confidence_420` launch on the planes `ConfidenceMapBench` maps.
fn map_confidence_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let grid = ChromaMapGrid {
        width: WIDTH,
        height: HEIGHT,
        step: CONFIDENCE_STEP,
        blksize: FINE_BLKSIZE,
    };
    let confidence = chroma_map_confidence();
    let luma_confidence = gpu.upload(&confidence)?;
    let chroma_words = chroma_confidence_words() as u64;
    let chroma_confidence = gpu.alloc(chroma_words * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| {
        map_confidence_420(gpu, grid, &luma_confidence, &chroma_confidence, NEIGHBOURS)
    };

    Ok(launch)
}
