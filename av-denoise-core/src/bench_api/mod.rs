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
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod scene;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod scene_cells;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
mod tests;

pub mod collab {
    pub use crate::collab::constants::{
        Centre,
        CollabVariant,
        MEMBER_WORDS,
        cross_frame_accum_scale,
        dct_noise_profile,
        kaiser_window,
        weight_scale,
    };
    pub use crate::collab::{PATCH_SIZE, geometry, grid_frames};
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod collab_gpu {
    pub use crate::collab::gpu::aggregate::{CollabAccumulators, CollabFrame};
    pub use crate::collab::gpu::filter::CollabFilterLaunch;
    pub use crate::collab::gpu::fused::CollabFusedLaunch;
    pub use crate::collab::gpu::search::CollabSearchLaunch;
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
    pub const COLOUR_MEAN_FIELDS: u32 = crate::noise::colour::COLOUR_MEAN_FIELDS;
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
    pub use crate::noise::scene::cells::cell_fields::FIELDS as CELL_FIELDS;
    pub use crate::noise::scene::constants::COEFF_WORDS;
    pub use crate::noise::scene::gpu::{run_cell_colour, run_map_predict};

    /// The `f32` words of one ring slot's reading.
    pub const READING_WORDS: u32 = crate::noise::READING_WORDS;

    /// The history slots a stream with `temporal_radius` keeps.
    pub fn history_capacity(temporal_radius: u32) -> u32 {
        crate::noise::history_capacity(temporal_radius)
    }

    /// How many words one block's temporal-stats record holds.
    pub const fn temporal_stats_record_len(channels: u32) -> u32 {
        crate::noise::temporal_stats_record_len(channels)
    }

    /// Queues zeros over ring slot `slot` of `stats`, with slots padded to the device's alignment.
    pub fn zero_stats_slot(
        client: &GpuClient,
        stats: &GpuBuffer,
        frame: FrameGeometry,
        channels: u32,
        slot: u32,
    ) -> Result<(), GpuError> {
        let align = StorageAlign::from_gpu_client(client);
        zero_temporal_stats_slot(client, stats, frame, channels, slot, align)
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod motion_gpu {
    use crate::engine::SampleFormat;
    use crate::engine::align::StorageAlign;
    use crate::gpu::{GpuBuffer, GpuClient, GpuError};
    use crate::motion::gpu::chroma_map::{GpuConfidencePlanes, map_luma_confidence, map_luma_fields};
    use crate::motion::gpu::compensate::run_compensate;
    use crate::motion::gpu::producer::GpuPairModelProducer;

    /// Wrapper around [GpuPairModelProducer] for benchmark binaries.
    pub struct BenchPairModelProducer(GpuPairModelProducer);

    impl BenchPairModelProducer {
        pub fn new(
            client: &GpuClient,
            width: u32,
            height: u32,
            input: SampleFormat,
            depth: u32,
        ) -> Result<Self, GpuError> {
            let producer = GpuPairModelProducer::new(client, width, height, input, depth)?;
            Ok(Self(producer))
        }

        pub fn push(&mut self, client: &GpuClient, luma: &GpuBuffer, frame: u32) -> Result<(), GpuError> {
            self.0.push(client, luma, frame)
        }

        pub fn models(&self) -> &GpuBuffer {
            self.0.models()
        }
    }
    use crate::motion::gpu::producer_kernels::run_block_means;
    pub use crate::motion::gpu::producer_kernels::{
        high_pass_into,
        run_box_rows,
        run_high_pass_cols,
        run_model_identity,
    };
    use crate::motion::gpu::pyramid::{run_pyramid_build, run_pyramid_downscale};
    use crate::motion::{FieldLayout, MotionCtx, PRODUCER_BLKSIZE, Subsampling, pyramid_pixels_per_frame};

    const SEARCH_RADIUS: u32 = 4;

    const FOUR_TWO_ZERO: Subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };

    fn bench_ctx(client: &GpuClient, step: u32, levels: u32, width: u32, height: u32) -> MotionCtx {
        let align = StorageAlign::from_gpu_client(client);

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

    pub fn pyramid_words(client: &GpuClient, width: u32, height: u32, levels: u32) -> usize {
        let ctx = bench_ctx(client, PRODUCER_BLKSIZE, levels, width, height);
        pyramid_pixels_per_frame(width, height, levels, ctx.align)
    }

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

    pub fn downscale(
        client: &GpuClient,
        pyramid: &GpuBuffer,
        width: u32,
        height: u32,
    ) -> Result<(), GpuError> {
        let ctx = bench_ctx(client, PRODUCER_BLKSIZE, 2, width, height);
        run_pyramid_downscale(client, &ctx, width, height, 1, 0, pyramid)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument mirrors one input of the warp launch"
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

    pub fn means_sad_words(client: &GpuClient, width: u32, height: u32, step: u32) -> usize {
        let ctx = bench_ctx(client, step, 1, width, height);
        3 * ctx.conf_stride() as usize
    }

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

    #[derive(Debug, Clone, Copy)]
    pub struct ChromaMapGrid {
        pub width: u32,
        pub height: u32,
        pub step: u32,
        pub blksize: u32,
    }

    impl ChromaMapGrid {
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

        fn luma(&self, words: u32) -> FieldLayout {
            self.plane(self.width, self.height, words)
        }

        fn chroma(&self, words: u32) -> FieldLayout {
            let chroma_width = self.width.div_ceil(2);
            let chroma_height = self.height.div_ceil(2);

            self.plane(chroma_width, chroma_height, words)
        }
    }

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

pub const MAX_GRID_1D: u32 = crate::engine::MAX_GRID_1D;

pub mod motion {
    pub use crate::motion::{AFFINE_WORDS, MAX_PYRAMID_LEVELS, MODEL_WORDS};

    pub const HIGH_PASS_RADIUS: u32 = crate::motion::HIGH_PASS_RADIUS;
    pub const PRODUCER_BLKSIZE: u32 = crate::motion::PRODUCER_BLKSIZE;
    pub const PRODUCER_STEP: u32 = crate::motion::PRODUCER_STEP;
}

pub mod scene_fit {
    pub use crate::noise::scene::fit::{CellSample, SceneFit, fit_scene};

    pub const NOISE_WINDOW_LEN: u32 = crate::noise::NOISE_WINDOW_LEN;
    pub const FRAME_SAMPLE_CELLS: usize = crate::noise::scene::window::FRAME_SAMPLE_CELLS;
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
        state_len,
        tag_table,
    };

    pub const SAMPLE_RUN_ACCEPTED: u32 = crate::noise::SAMPLE_RUN_ACCEPTED;
    pub const TAG_ACCEPTED: u32 = crate::noise::TAG_ACCEPTED;

    pub const fn sample_lanes_per_block(channels: u32) -> u32 {
        crate::noise::sample_lanes_per_block(channels)
    }

    pub const fn sample_tags(channels: u32) -> u32 {
        crate::noise::sample_tags(channels)
    }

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

use anyhow::Context;
use cubecl::prelude::*;
use cubecl::server::Handle;

pub use crate::engine::CubePlane;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::engine::gpu_io::{GpuEgressSource, egress as gpu_egress};
use crate::engine::{EgressSource, SampleFormat, egress};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
pub use crate::nl4d::denoiser::Nl4dDenoiser;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use crate::nl4d::gpu::denoiser::GpuNl4dDenoiser;
pub use crate::nl4d::params::Nl4dParams;
pub use crate::nl4d::snapshot::MotionSnapshot;
pub use crate::nlmeans::denoiser::{GpuOutput, NlmDenoiser};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use crate::nlmeans::gpu::denoiser::{GpuNlmDenoiser, GpuNlmOutput};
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

/// Pushes interleaved host frames and reads denoised frames back as interleaved f32.
pub trait HostIo {
    /// Uploads one frame of `width * height * channels` values and pushes it.
    fn push_frame(&mut self, frame: &[f32]);

    /// Denoises the next frame, or returns `None` while the window is still filling.
    fn denoise(&mut self) -> Result<Option<Vec<f32>>, anyhow::Error>;

    /// Hands every frame the stream still holds to `sink`, then starts a fresh stream.
    fn flush(&mut self, sink: impl FnMut(&[f32])) -> Result<(), anyhow::Error>;
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl HostIo for GpuNlmDenoiser {
    fn push_frame(&mut self, frame: &[f32]) {
        let (width, height, channels) = self.frame_shape();
        let buffers =
            upload_gpu_frame(self.gpu_client(), frame, width, height, channels).expect("frame upload failed");

        let pushed = self.push_planes(&buffers, SampleFormat::F32);
        pushed.expect("frame push failed");
    }

    fn denoise(&mut self) -> Result<Option<Vec<f32>>, anyhow::Error> {
        let Some(output) = self.denoise_submit_gpu()? else {
            return Ok(None);
        };

        let frame = read_gpu_frame(
            self.gpu_client(),
            self.placeholder(),
            &output.buffer,
            self.frame_shape(),
        )?;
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

            let frame = read_gpu_frame(
                self.gpu_client(),
                self.placeholder(),
                &output.buffer,
                self.frame_shape(),
            )?;
            sink(&frame);
        }

        self.reset_stream_state();

        Ok(())
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl HostIo for GpuNl4dDenoiser {
    fn push_frame(&mut self, frame: &[f32]) {
        let (width, height, channels) = self.frame_shape();
        let buffers =
            upload_gpu_frame(self.gpu_client(), frame, width, height, channels).expect("frame upload failed");

        let pushed = self.push_planes(&buffers, SampleFormat::F32);
        pushed.expect("frame push failed");
    }

    fn denoise(&mut self) -> Result<Option<Vec<f32>>, anyhow::Error> {
        let Some(region) = self.submit_passes()? else {
            return Ok(None);
        };

        let buffer = self.read_region(region)?;
        let frame = read_gpu_frame(self.gpu_client(), self.placeholder(), &buffer, self.frame_shape())?;
        Ok(Some(frame))
    }

    fn flush(&mut self, mut sink: impl FnMut(&[f32])) -> Result<(), anyhow::Error> {
        while let Some(region) = self.drain_lookahead()? {
            let buffer = self.read_region(region)?;
            let frame = read_gpu_frame(self.gpu_client(), self.placeholder(), &buffer, self.frame_shape())?;
            sink(&frame);
        }

        let regions = self.finish_passes()?;

        for region in regions {
            let buffer = self.read_region(region)?;
            let frame = read_gpu_frame(self.gpu_client(), self.placeholder(), &buffer, self.frame_shape())?;
            sink(&frame);
        }

        self.reset_stream();

        Ok(())
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn upload_gpu_frame(
    client: &GpuClient,
    frame: &[f32],
    width: u32,
    height: u32,
    channels: ChannelMode,
) -> Result<Vec<GpuBuffer>, anyhow::Error> {
    let channel_count = channels.count() as usize;
    let expected = width as usize * height as usize * channel_count;

    assert_eq!(
        frame.len(),
        expected,
        "frame size mismatch: expected {expected}, got {}",
        frame.len()
    );

    let mut buffers = Vec::with_capacity(channel_count);

    for channel in 0..channel_count {
        let samples: Vec<f32> = frame
            .iter()
            .skip(channel)
            .step_by(channel_count)
            .copied()
            .collect();
        let buffer = client.upload(&samples)?;
        buffers.push(buffer);
    }

    Ok(buffers)
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn read_gpu_frame(
    client: &GpuClient,
    placeholder: &GpuBuffer,
    frame: &GpuBuffer,
    shape: (u32, u32, ChannelMode),
) -> Result<Vec<f32>, anyhow::Error> {
    let (width, height, channels) = shape;
    let pixels = width * height;
    let channel_count = channels.count() as usize;
    let plane_bytes = u64::from(pixels) * WORD_BYTES;

    let mut buffers = Vec::with_capacity(channel_count);
    for _ in 0..channel_count {
        let buffer = client.alloc(plane_bytes)?;
        buffers.push(buffer);
    }

    let source = GpuEgressSource {
        frame,
        pixels,
        channels: channels.count(),
        bias: channels.float_bias(),
    };
    gpu_egress(client, source, &buffers, SampleFormat::F32, placeholder)?;

    let mut plane_samples = Vec::with_capacity(channel_count);
    for buffer in &buffers {
        let samples: Vec<f32> = client.read(buffer)?;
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

fn device_planes(handles: &[Handle], width: u32, height: u32) -> Vec<CubePlane<'_>> {
    handles
        .iter()
        .map(|handle| CubePlane::new(handle, width, height))
        .collect()
}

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

pub use crate::gpu::Device;

/// The tuner's own timing path, for checking its rankings against other methods.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub mod tune_timing {
    use std::time::{Duration, Instant};

    use crate::gpu::{GpuClient, GpuError};
    use crate::tune::{GpuVariantSite, Sampler, TimestampSampler, median};

    const REWARM: Duration = Duration::from_millis(500);
    const REWARM_BATCH: u32 = 8;
    const CALIBRATION_SAMPLES: usize = 5;
    const SAMPLE_TARGET: Duration = Duration::from_millis(5);
    const MAX_LAUNCHES_PER_SAMPLE: u32 = 128;

    /// The tuner's sampler over `candidates`, `launches` launches per sample.
    pub fn gpu_sampler<'a, S: GpuVariantSite>(
        site: &'a S,
        candidates: &'a [S::Candidate],
        outputs: &'a S::Outputs,
        launches: u32,
    ) -> impl Sampler + 'a {
        TimestampSampler::new(site, candidates, outputs, launches)
    }

    /// Waits for every launch queued on `client`.
    pub fn sync(client: &GpuClient) -> Result<(), GpuError> {
        client.sync()
    }

    /// Runs the baseline for the tuner's re-warm time.
    pub fn rewarm<S: GpuVariantSite>(site: &S, outputs: &S::Outputs) -> Result<(), GpuError> {
        let client = site.client();
        let baseline = site.baseline();
        let started = Instant::now();

        while started.elapsed() < REWARM {
            for _ in 0..REWARM_BATCH {
                site.launch(baseline, outputs)?;
            }

            client.sync()?;
        }

        Ok(())
    }

    /// The launches per sample the tuner would pick for `site`.
    pub fn calibrate<S: GpuVariantSite>(site: &S, outputs: &S::Outputs) -> Result<u32, GpuError> {
        let client = site.client();
        let baseline = site.baseline();
        let mut singles = Vec::with_capacity(CALIBRATION_SAMPLES);

        for _ in 0..CALIBRATION_SAMPLES {
            let (_, elapsed) = client.profile(|_| site.launch(baseline, outputs))?;
            singles.push(elapsed);
        }

        let single_median = median(&singles);
        let single = single_median.max(Duration::from_nanos(1));
        let needed = SAMPLE_TARGET.as_secs_f64() / single.as_secs_f64();
        let launches = needed.ceil() as u32;
        let clamped = launches.clamp(1, MAX_LAUNCHES_PER_SAMPLE);

        Ok(clamped)
    }
}
