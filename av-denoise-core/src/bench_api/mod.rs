//! Internal items and host helpers shared by the benches and tests. Not a stable interface.

pub mod grain_autocov;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod motion_fit;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod motion_match_gpu;
pub mod motion_pass;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod motion_pass_gpu;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod motion_pass_run_gpu;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod motion_producer_gpu;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod nl4d_gpu;
pub mod noise_colour;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod noise_fold;
pub mod noise_reading;
pub mod scene;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod scene_cells;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
mod tests;

pub mod collab {
    pub use crate::collab::*;
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod collab_gpu {
    pub use crate::collab::gpu::aggregate::{CollabAccumulators, CollabFrame};
    pub use crate::collab::gpu::filter::CollabFilterLaunch;
    pub use crate::collab::gpu::fused::CollabFusedLaunch;
    pub use crate::collab::gpu::search::CollabSearchLaunch;
}

pub mod engine_kernels {
    pub use crate::engine::kernels::*;
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod gpu_io {
    pub use crate::engine::gpu_io::*;
    pub use crate::gpu::{GpuApi, GpuBuffer, GpuClient, GpuError, OpenOptions, WORD_BYTES};
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod noise_gpu {
    use crate::engine::align::StorageAlign;
    pub use crate::gpu::BufferRange;
    use crate::gpu::{GpuBuffer, GpuClient, GpuError};
    pub use crate::noise::gpu::FrameGeometry;
    pub use crate::noise::gpu::history::{GpuReadingHistory, record_reading};
    pub use crate::noise::gpu::select::GpuSelectBatch;
    pub use crate::noise::gpu::slot::{
        GpuReadingScratch,
        GpuSampleScratch,
        ReadingViews,
        partials_words,
        queue_block_accept,
        queue_block_derive,
        queue_reading,
        queue_sample_finish,
        records_words,
    };
    pub use crate::noise::gpu::spatial::run_noise_estimate;
    pub use crate::noise::gpu::spectrum::{queue_spectrum, spectrum_batch, spectrum_cells_bytes};
    pub use crate::noise::gpu::temporal::{MotionFieldShape, StatsSlots, run_temporal_noise_stats};
    pub use crate::noise::gpu::temporal_ring::zero_temporal_stats_on_cut;
    use crate::noise::gpu::temporal_ring::zero_temporal_stats_slot;
    pub use crate::noise::scene::gpu::{run_cell_colour, run_map_predict};

    /// The `f32` words of one ring slot's reading.
    pub const READING_WORDS: u32 = crate::noise::READING_WORDS;

    /// The history slots a stream with `temporal_radius` keeps.
    pub fn history_capacity(temporal_radius: u32) -> u32 {
        crate::noise::history_capacity(temporal_radius)
    }

    /// Queues zeros over ring slot `slot` of `stats`, with slots padded to the device's alignment.
    pub fn zero_stats_slot(
        client: &GpuClient,
        stats: &GpuBuffer,
        frame: FrameGeometry,
        channels: u32,
        slot: u32,
    ) -> Result<(), GpuError> {
        let alignment = client.properties().storage_offset_alignment;
        let align = StorageAlign::new(alignment);
        zero_temporal_stats_slot(client, stats, frame, channels, slot, align)
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod motion_gpu {
    use crate::engine::align::StorageAlign;
    use crate::gpu::{GpuBuffer, GpuClient, GpuError};
    use crate::motion::gpu::chroma_map::{GpuConfidencePlanes, map_luma_confidence, map_luma_fields};
    use crate::motion::gpu::compensate::run_compensate;
    use crate::motion::gpu::producer_kernels::run_block_means;
    pub use crate::motion::gpu::producer_kernels::{
        high_pass_into,
        run_box_rows,
        run_high_pass_cols,
        run_model_identity,
    };
    use crate::motion::gpu::pyramid::{run_pyramid_build, run_pyramid_downscale};
    use crate::motion::{FieldLayout, MotionCtx, PRODUCER_BLKSIZE, Subsampling, pyramid_pixels_per_frame};

    /// The search radius of every benched motion grid, which no benched kernel reads.
    const SEARCH_RADIUS: u32 = 4;

    /// The subsampling of a 4:2:0 frame.
    const FOUR_TWO_ZERO: Subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };

    /// A `width` by `height` block grid every `step` pixels with `levels` pyramid levels, laid out
    /// on `client`'s storage alignment.
    fn bench_ctx(client: &GpuClient, step: u32, levels: u32, width: u32, height: u32) -> MotionCtx {
        let alignment = client.properties().storage_offset_alignment;
        let align = StorageAlign::new(alignment);

        MotionCtx::new(
            PRODUCER_BLKSIZE,
            step,
            SEARCH_RADIUS,
            levels,
            width,
            height,
            align,
        )
    }

    /// The `f32` words of a one-frame pyramid of `levels` levels on `client`.
    pub fn pyramid_words(client: &GpuClient, width: u32, height: u32, levels: u32) -> usize {
        let ctx = bench_ctx(client, PRODUCER_BLKSIZE, levels, width, height);
        pyramid_pixels_per_frame(width, height, levels, ctx.align)
    }

    /// Queues lane 0 of the one-frame ring `full_res` into the one-level, one-frame `pyramid`.
    pub fn extract_luma(
        client: &GpuClient,
        full_res: &GpuBuffer,
        pyramid: &GpuBuffer,
        width: u32,
        height: u32,
        channels: u32,
    ) -> Result<(), GpuError> {
        let ctx = bench_ctx(client, PRODUCER_BLKSIZE, 1, width, height);
        run_pyramid_build(client, &ctx, width, height, 1, 0, full_res, pyramid, channels)
    }

    /// Queues level 1 of the two-level, one-frame `pyramid` from its level 0.
    pub fn downscale(
        client: &GpuClient,
        pyramid: &GpuBuffer,
        width: u32,
        height: u32,
    ) -> Result<(), GpuError> {
        let ctx = bench_ctx(client, PRODUCER_BLKSIZE, 2, width, height);
        run_pyramid_downscale(client, &ctx, width, height, 1, 0, pyramid)
    }

    /// Queues the warp of the one-frame ring `src` into `dst` by the block vectors of `mv_field`,
    /// one per `step` pixels.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument mirrors one input of the CubeCL launch"
    )]
    pub fn warp(
        client: &GpuClient,
        src: &GpuBuffer,
        dst: &GpuBuffer,
        mv_field: &GpuBuffer,
        width: u32,
        height: u32,
        channels: u32,
        step: u32,
    ) -> Result<(), GpuError> {
        let ctx = bench_ctx(client, step, 1, width, height);
        run_compensate(client, &ctx, channels, width, height, 1, 0, 0, src, dst, mv_field)
    }

    /// The `f32` words of a `sad` buffer whose third stride holds the means of a `step` grid.
    pub fn means_sad_words(client: &GpuClient, width: u32, height: u32, step: u32) -> usize {
        let ctx = bench_ctx(client, step, 1, width, height);
        3 * ctx.conf_stride() as usize
    }

    /// Queues the 16x16 block means of `luma` every `step` pixels into the third stride of `sad`.
    pub fn block_means(
        client: &GpuClient,
        luma: &GpuBuffer,
        sad: &GpuBuffer,
        width: u32,
        height: u32,
        step: u32,
    ) -> Result<(), GpuError> {
        let ctx = bench_ctx(client, step, 1, width, height);
        run_block_means(client, &ctx, width, height, luma, sad)
    }

    /// The luma block grid of a frame the chroma map benches read.
    #[derive(Debug, Clone, Copy)]
    pub struct ChromaMapGrid {
        /// The frame width in pixels.
        pub width: u32,
        /// The frame height in pixels.
        pub height: u32,
        /// Pixels between neighbouring blocks, on both planes.
        pub step: u32,
        /// The block size in pixels, on both planes.
        pub blksize: u32,
    }

    impl ChromaMapGrid {
        /// The block grid of a `width` by `height` plane, `words` words per block.
        fn plane(&self, width: u32, height: u32, words: u32) -> FieldLayout {
            let blocks_x = width.div_ceil(self.step);
            let blocks_y = height.div_ceil(self.step);

            FieldLayout {
                blocks_x,
                blocks_y,
                step: self.step,
                blksize: self.blksize,
                stride: blocks_x * blocks_y * words,
            }
        }

        /// The luma grid, `words` words per block.
        fn luma(&self, words: u32) -> FieldLayout {
            self.plane(self.width, self.height, words)
        }

        /// The 4:2:0 chroma grid, `words` words per block.
        fn chroma(&self, words: u32) -> FieldLayout {
            let chroma_width = self.width.div_ceil(2);
            let chroma_height = self.height.div_ceil(2);

            self.plane(chroma_width, chroma_height, words)
        }
    }

    /// Queues the 4:2:0 chroma map of `fields` tightly packed luma motion fields of `grid`.
    pub fn map_fields_420(
        client: &GpuClient,
        grid: ChromaMapGrid,
        luma_field: &GpuBuffer,
        chroma_field: &GpuBuffer,
        fields: u32,
    ) -> Result<(), GpuError> {
        let luma = grid.luma(2);
        let chroma = grid.chroma(2);

        map_luma_fields(
            client,
            luma_field,
            luma,
            chroma_field,
            chroma,
            FOUR_TWO_ZERO,
            fields,
        )
    }

    /// Queues the 4:2:0 chroma map of `fields` tightly packed luma confidence planes of `grid`.
    pub fn map_confidence_420(
        client: &GpuClient,
        grid: ChromaMapGrid,
        luma_confidence: &GpuBuffer,
        chroma_confidence: &GpuBuffer,
        fields: u32,
    ) -> Result<(), GpuError> {
        let luma_layout = grid.luma(1);
        let chroma_layout = grid.chroma(1);
        let luma = GpuConfidencePlanes {
            planes: luma_confidence,
            layout: luma_layout,
            stride: luma_layout.stride,
        };
        let chroma = GpuConfidencePlanes {
            planes: chroma_confidence,
            layout: chroma_layout,
            stride: chroma_layout.stride,
        };

        map_luma_confidence(client, luma, chroma, FOUR_TWO_ZERO, fields)
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod nlmeans_gpu {
    pub use crate::nlmeans::gpu::bilateral::run_bilateral;
    pub use crate::nlmeans::gpu::buckets::{
        BilateralBucket,
        SeparableBucket,
        WindowBucket,
        window_shared_words,
    };
    pub use crate::nlmeans::gpu::cast::cast_slot_f16;
    pub use crate::nlmeans::gpu::chain::{
        ChainConfidence,
        ChainInputs,
        ChainScratch,
        run_main_chain,
        run_main_chain_into,
        run_pilot_chain,
        run_pilot_chain_into,
        run_separable_chain,
        run_separable_chain_into,
    };
    pub use crate::nlmeans::gpu::distance::{run_distance, run_distance_pair};
    pub use crate::nlmeans::gpu::pixel::{AccumulateShape, run_accumulate, run_finish};
    pub use crate::nlmeans::gpu::separable::{
        run_horizontal_sum,
        run_horizontal_sum_pair,
        run_vertical_weight,
        run_vweight_pair_accumulate,
    };
    pub use crate::nlmeans::gpu::window::{WindowLaunch, WindowRadii, aligned_slot_words};
    pub use crate::nlmeans::gpu::zero::{zero_accumulators, zero_words};
    pub use crate::nlmeans::gpu::{AccumBuffers, ConfidenceViews, NlmGeometry};
}

pub mod harness {
    pub use crate::nl4d::harness::*;
}

pub mod kernels {
    pub use crate::nlmeans::kernels::*;

    pub mod motion {
        pub use crate::motion::kernels::*;
    }
}

pub const MAX_GRID_1D: u32 = crate::engine::MAX_GRID_1D;

pub mod motion {
    pub use crate::motion::*;

    /// The pixels either side the producer's high-pass box reaches.
    pub const HIGH_PASS_RADIUS: u32 = crate::motion::HIGH_PASS_RADIUS;

    /// The side of each block the producer matches and averages.
    pub const PRODUCER_BLKSIZE: u32 = crate::motion::PRODUCER_BLKSIZE;

    /// The pixels between neighbouring producer blocks.
    pub const PRODUCER_STEP: u32 = crate::motion::PRODUCER_STEP;
}

pub mod nl4d_kernels {
    pub use crate::nl4d::kernels::*;
}

pub mod pass_kernels {
    pub use crate::motion::pass::guide::GUIDE_UNITS;
    pub use crate::motion::pass::kernels::{
        CLEAR_UNITS,
        GATHER_WORDS,
        POOLED_WORDS,
        SEARCH_UNITS,
        SEED_UNITS,
        pass_clear_lag,
        pass_extrapolate_seeds,
        pass_frame_plane,
        pass_gather_lags,
        pass_guide_cols,
        pass_guide_rows,
        pass_pool_quick,
        pass_quick_search,
        pass_residual_stats,
        pass_stats_finish,
        pass_stats_scope,
    };

    /// The words of one lag's pair stats.
    pub const PAIR_STATS_WORDS: usize = crate::motion::pass::ring::PAIR_STATS_WORDS as usize;

    /// The words of one camera model.
    pub const AFFINE_WORDS: usize = crate::motion::AFFINE_WORDS as usize;

    /// The side of one quick estimate block, which touches its neighbours without overlap.
    pub const QUICK_BLOCK: u32 = crate::motion::pass::stats::QUICK_LEVEL.block;

    /// How far the quick estimate searches either side of the camera's motion.
    pub const QUICK_RADIUS: u32 = crate::motion::pass::stats::QUICK_LEVEL.radius;

    /// The side of one grain area block, which touches its neighbours without overlap.
    pub const AREA_BLOCK: u32 = crate::motion::pass::stats::AREA_LEVEL.block;

    /// The side of the guide square one coarse guide sample averages.
    pub const COARSE_SCALE: u32 = crate::motion::pass::params::COARSE_SCALE;
}

pub mod scene_kernels {
    pub use crate::noise::scene::cells::cell_fields::FIELDS as CELL_FIELDS;
    pub use crate::noise::scene::kernels::{
        CELL_UNITS,
        COEFF_BETA,
        COEFF_HUE,
        COEFF_LUMA,
        COEFF_SATURATION,
        COEFF_WORDS,
        COLOUR_UNITS,
        MEMBER_WORDS,
        PREDICT_UNITS,
        STACK_MEMBERS,
        scene_cell_colour,
        scene_cell_readings,
        scene_map_predict,
    };

    /// The values each block of colour means holds.
    pub const COLOUR_MEAN_FIELDS: u32 = crate::noise::colour::COLOUR_MEAN_FIELDS;
}

pub mod scene_fit {
    pub use crate::noise::scene::fit::{CellSample, SceneFit, fit_scene};

    /// The most frames one scene window holds.
    pub const NOISE_WINDOW_LEN: u32 = crate::noise::NOISE_WINDOW_LEN;
    /// The most cells one frame gives a scene window.
    pub const FRAME_SAMPLE_CELLS: usize = crate::noise::scene::window::FRAME_SAMPLE_CELLS;
}

pub mod noise_kernels {
    pub use crate::noise::kernels::*;

    /// How many words one block's temporal-stats record holds.
    pub const fn temporal_stats_record_len(channels: u32) -> u32 {
        crate::noise::temporal_stats_record_len(channels)
    }
}

pub mod noise_select {
    pub use crate::noise::select::{
        RankRule,
        SELECT_CUBE_THREADS,
        SELECT_QUERY_WORDS,
        SELECT_TAG_WORDS,
        SelectQuery,
        UNTAGGED,
        histogram_len,
        order_key_host,
        pass_rows,
        query_table,
        read_pass,
        resolve_cube_threads,
        state_len,
        tag_table,
    };

    /// The sample batch's run of channel 0's accepted flag lanes.
    pub const SAMPLE_RUN_ACCEPTED: u32 = crate::noise::SAMPLE_RUN_ACCEPTED;

    /// The sample batch tag of the blocks channel 0 accepts.
    pub const TAG_ACCEPTED: u32 = crate::noise::TAG_ACCEPTED;

    /// The sample batch's lanes for each block.
    pub const fn sample_lanes_per_block(channels: u32) -> u32 {
        crate::noise::sample_lanes_per_block(channels)
    }

    /// The sample batch's tags.
    pub const fn sample_tags(channels: u32) -> u32 {
        crate::noise::sample_tags(channels)
    }

    /// The sample batch's queries.
    pub fn sample_queries(channels: u32) -> Vec<SelectQuery> {
        crate::noise::sample_queries(channels)
    }
}

pub mod prefilter {
    pub use crate::nlmeans::prefilter::*;
}

pub mod tune_sites {
    pub use crate::tune::sites::*;
}

use std::future::Future;
use std::pin::Pin;
use std::str::FromStr;

use anyhow::Context;
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::{Handle, ServerError};

use crate::engine::{DevicePlane, EgressSource, SampleFormat, egress};
pub use crate::nl4d::denoiser::Nl4dDenoiser;
pub use crate::nl4d::params::Nl4dParams;
pub use crate::nl4d::snapshot::MotionSnapshot;
pub use crate::nlmeans::denoiser::{GpuOutput, NlmDenoiser};
pub use crate::nlmeans::params::{ChannelMode, NlmParams};
pub use crate::noise::DerivedValues;

pub const BLOCK_X: u32 = crate::nlmeans::BLOCK_X;
pub const BLOCK_Y: u32 = crate::nlmeans::BLOCK_Y;
pub const IMMERKAER_LANES: u32 = crate::noise::IMMERKAER_LANES;
pub const NOISE_CHANNELS: u32 = crate::noise::NOISE_CHANNELS;
pub const SAMPLE_RUN_RHO: u32 = crate::noise::SAMPLE_RUN_RHO;
pub const TAG_RHO: u32 = crate::noise::TAG_RHO;
pub const DERIVED_WORDS: u32 = crate::noise::DERIVED_WORDS;
pub const DERIVED_H2_INV_NORM: u32 = crate::noise::DERIVED_H2_INV_NORM;
pub const DERIVED_PILOT_H2_INV_NORM: u32 = crate::noise::DERIVED_PILOT_H2_INV_NORM;
pub const GRAIN_AUTOCOV_WORDS: u32 = crate::noise::GRAIN_AUTOCOV_WORDS;

/// A readback in flight, resolving to one buffer per handle read.
pub type ReadFuture = Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ServerError>> + Send>>;

/// Starts reading `handle` back. Nothing is read until the future is first polled.
pub fn start_read(client: &Client, handle: Handle) -> ReadFuture {
    let client = client.clone();
    let future = async move { client.read_async(vec![handle]).await };

    Box::pin(future)
}

/// Blocks on a readback and copies the frame out as f32.
pub fn wait_read(read: ReadFuture) -> Vec<f32> {
    let buffers = cubecl::future::block_on(read).expect("readback failed");
    let samples = f32::from_bytes(&buffers[0]);

    samples.to_vec()
}

/// Pushes interleaved host frames and reads denoised frames back as interleaved f32.
pub trait HostIo {
    /// Uploads one frame of `width * height * channels` values and pushes it.
    ///
    /// Frames follow the [SampleFormat::F32](crate::SampleFormat::F32) convention, so chroma is
    /// centred going in and comes back centred.
    fn push_frame(&mut self, frame: &[f32]);

    /// Denoises the next frame, or returns `None` while the window is still filling.
    fn denoise(&mut self) -> Result<Option<Vec<f32>>, anyhow::Error>;

    /// Hands every frame the stream still holds to `sink`, then starts a fresh stream.
    fn flush(&mut self, sink: impl FnMut(&[f32])) -> Result<(), anyhow::Error>;
}

impl HostIo for NlmDenoiser {
    fn push_frame(&mut self, frame: &[f32]) {
        let (width, height, channels) = self.frame_shape();
        let handles = upload_frame(self.compute_client(), frame, width, height, channels);
        let planes = device_planes(&handles, width, height);

        let pushed = self.push_planes(&planes, SampleFormat::F32);
        pushed.expect("frame push failed");
    }

    fn denoise(&mut self) -> Result<Option<Vec<f32>>, anyhow::Error> {
        let Some(output) = self.denoise_submit_gpu()? else {
            return Ok(None);
        };

        let frame = self.read_back(&output.handle)?;
        Ok(Some(frame))
    }

    fn flush(&mut self, mut sink: impl FnMut(&[f32])) -> Result<(), anyhow::Error> {
        let target = self.flush_target();

        for _ in 0..target {
            let output = loop {
                let step = self.flush_step_gpu()?;
                if let Some(output) = step {
                    break output;
                }
            };

            let frame = self.read_back(&output.handle)?;
            sink(&frame);
        }

        self.reset_stream_state();

        Ok(())
    }
}

impl NlmDenoiser {
    fn read_back(&self, frame: &Handle) -> Result<Vec<f32>, anyhow::Error> {
        let shape = self.frame_shape();
        read_frame(self.compute_client(), self.placeholder(), frame, shape)
    }
}

impl HostIo for Nl4dDenoiser {
    fn push_frame(&mut self, frame: &[f32]) {
        let (width, height, channels) = self.frame_shape();
        let handles = upload_frame(self.compute_client(), frame, width, height, channels);
        let planes = device_planes(&handles, width, height);

        let pushed = self.push_planes(&planes, SampleFormat::F32);
        pushed.expect("frame push failed");
    }

    fn denoise(&mut self) -> Result<Option<Vec<f32>>, anyhow::Error> {
        let Some(region) = self.submit_passes()? else {
            return Ok(None);
        };

        let handle = self.read_region(region);
        let frame = self.read_back(&handle)?;
        Ok(Some(frame))
    }

    fn flush(&mut self, mut sink: impl FnMut(&[f32])) -> Result<(), anyhow::Error> {
        while let Some(region) = self.drain_lookahead()? {
            let handle = self.read_region(region);
            let frame = self.read_back(&handle)?;
            sink(&frame);
        }

        let regions = self.finish_passes()?;

        for region in regions {
            let handle = self.read_region(region);
            let frame = self.read_back(&handle)?;
            sink(&frame);
        }

        self.reset_stream();

        Ok(())
    }
}

impl Nl4dDenoiser {
    fn read_back(&self, frame: &Handle) -> Result<Vec<f32>, anyhow::Error> {
        let shape = self.frame_shape();
        read_frame(self.compute_client(), self.placeholder(), frame, shape)
    }
}

/// Splits an interleaved frame into one uploaded f32 plane per channel.
fn upload_frame(
    client: &Client,
    frame: &[f32],
    width: u32,
    height: u32,
    channels: ChannelMode,
) -> Vec<Handle> {
    let channel_count = channels.count() as usize;
    let expected = width as usize * height as usize * channel_count;

    assert_eq!(
        frame.len(),
        expected,
        "frame size mismatch: expected {expected}, got {}",
        frame.len()
    );

    let mut handles = Vec::with_capacity(channel_count);

    for channel in 0..channel_count {
        let samples: Vec<f32> = frame
            .iter()
            .skip(channel)
            .step_by(channel_count)
            .copied()
            .collect();
        let bytes = f32::as_bytes(&samples);
        let handle = client.create_from_slice(bytes);
        handles.push(handle);
    }

    handles
}

fn device_planes(handles: &[Handle], width: u32, height: u32) -> Vec<DevicePlane<'_>> {
    handles
        .iter()
        .map(|handle| DevicePlane::new(handle, width, height))
        .collect()
}

/// Egresses an internal interleaved frame into f32 planes and reads them back interleaved.
fn read_frame(
    client: &Client,
    placeholder: &Handle,
    frame: &Handle,
    shape: (u32, u32, ChannelMode),
) -> Result<Vec<f32>, anyhow::Error> {
    let (width, height, channels) = shape;
    let pixels = width * height;
    let channel_count = channels.count() as usize;
    let plane_bytes = pixels as usize * size_of::<f32>();

    let handles: Vec<Handle> = (0..channel_count).map(|_| client.empty(plane_bytes)).collect();
    let planes = device_planes(&handles, width, height);
    let source = EgressSource {
        frame,
        pixels,
        channels: channels.count(),
        bias: channels.float_bias(),
    };

    egress(client, source, &planes, SampleFormat::F32, placeholder);

    let mut plane_samples = Vec::with_capacity(channel_count);

    for handle in handles {
        let bytes = client.read_one(handle).context("plane readback failed")?;
        let samples = f32::from_bytes(&bytes).to_vec();
        plane_samples.push(samples);
    }

    let mut interleaved = Vec::with_capacity(pixels as usize * channel_count);

    for pixel in 0..pixels as usize {
        for samples in &plane_samples {
            interleaved.push(samples[pixel]);
        }
    }

    Ok(interleaved)
}

/// A `--device` selector, such as `default` or `discrete:1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Default,
    Discrete(usize),
    Integrated(usize),
    Virtual(usize),
    Cpu,
}

impl FromStr for Device {
    type Err = String;

    fn from_str(selector: &str) -> Result<Self, Self::Err> {
        let (kind, suffix) = match selector.split_once(':') {
            Some((kind, index)) => (kind, Some(index)),
            None => (selector, None),
        };

        if matches!(kind, "default" | "cpu") && suffix.is_some() {
            return Err(format!("device kind '{kind}' takes no index, got '{selector}'"));
        }

        let index_text = suffix.unwrap_or("0");
        let index = index_text.parse::<usize>();
        let index = index.map_err(|_| format!("invalid device index '{index_text}' in '{selector}'"));

        match kind {
            "default" => Ok(Device::Default),
            "cpu" => Ok(Device::Cpu),
            "discrete" => Ok(Device::Discrete(index?)),
            "integrated" => Ok(Device::Integrated(index?)),
            "virtual" => Ok(Device::Virtual(index?)),
            other => {
                let message = format!(
                    "unknown device kind '{other}', expected default, discrete[:N], integrated[:N], \
                     virtual[:N], or cpu"
                );
                Err(message)
            },
        }
    }
}

/// The tuner's own timing path, for checking its rankings against other methods.
pub mod tune_timing {
    use cubecl::prelude::*;

    use crate::tune::gpu::{self, GpuSampler};
    use crate::tune::{self, Sampler, VariantSite};

    /// The tuner's sampler over `candidates`, `launches` launches per sample.
    pub fn gpu_sampler<'a, S: VariantSite>(
        site: &'a S,
        candidates: &'a [S::Candidate],
        outputs: &'a S::Outputs,
        launches: u32,
    ) -> impl Sampler + 'a {
        GpuSampler::new(site, candidates, outputs, launches)
    }

    /// Waits for every launch queued on `client`.
    pub fn sync(client: &Client) -> Result<(), anyhow::Error> {
        gpu::sync(client)
    }

    /// Runs the baseline for the tuner's re-warm time.
    pub fn rewarm<S: VariantSite>(site: &S, outputs: &S::Outputs) -> Result<(), anyhow::Error> {
        tune::rewarm(site, outputs)
    }

    /// The launches per sample the tuner would pick for `site`.
    pub fn calibrate<S: VariantSite>(site: &S, outputs: &S::Outputs) -> Result<u32, anyhow::Error> {
        tune::calibrate(site, outputs)
    }
}
