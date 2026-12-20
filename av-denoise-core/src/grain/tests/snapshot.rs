#![cfg(any(feature = "vulkan", feature = "metal"))]

use crate::bench_api::HostIo;
use crate::engine::{ChromaLayout, ChromaSiting, Geometry, PassGeometry, SampleFormat};
use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
use crate::grain::GrainChunk;
use crate::grain::consts::{
    CHROMA_PLANES,
    CHROMA_RECORD_LEN,
    CHROMA_SIGMA_LEN,
    FRAME_RECORD_LEN,
    FRAME_TABLE_LEN,
    LUMA_SIGMA_LEN,
};
use crate::nl4d::{Nl4d, Nl4dDenoiser, Nl4dOptions, resolve_params};
use crate::noise::colour::ColourGrid;
use crate::noise::colour_blocks::ColourBlocks;
use crate::noise::history_capacity;
use crate::options::ChannelMode;
use crate::testing::signals::{centre, noisy_frames};
use crate::testing::test_gpu_client;

pub(super) const WIDTH: u32 = 128;
pub(super) const HEIGHT: u32 = 96;
const RADIUS: u32 = 2;
/// Fewer frames than the reading history holds, so it still holds every frame at the end.
const FRAMES: usize = 18;

fn options() -> Nl4dOptions {
    Nl4dOptions {
        temporal_radius: RADIUS,
        grain_data: true,
        ..Nl4dOptions::default()
    }
}

/// The plane size a pass over `channels` reads, half each way for 4:2:0 chroma.
fn plane_size(channels: ChannelMode) -> (u32, u32) {
    match channels {
        ChannelMode::Luma => (WIDTH, HEIGHT),
        ChannelMode::Chroma => (WIDTH / 2, HEIGHT / 2),
    }
}

fn pass_geometry(channels: ChannelMode) -> PassGeometry {
    let (width, height) = plane_size(channels);

    PassGeometry {
        width,
        height,
        channels,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        full_range: false,
    }
}

fn frame_geometry() -> Geometry {
    Geometry {
        width: WIDTH,
        height: HEIGHT,
        chroma: ChromaLayout::Yuv420,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        chroma_siting: ChromaSiting::Left,
        full_range: false,
    }
}

fn upload_gpu_planes(client: &GpuClient, interleaved: &[f32], channels: usize) -> Vec<GpuBuffer> {
    let mut buffers = Vec::with_capacity(channels);
    for channel in 0..channels {
        let samples: Vec<f32> = interleaved
            .iter()
            .skip(channel)
            .step_by(channels)
            .copied()
            .collect();
        let buffer = client.upload(&samples).expect("upload plane");
        buffers.push(buffer);
    }

    buffers
}

/// An engine fed the block colour of every frame, as the planar engine feeds its passes.
pub(super) struct ColourRun {
    client: GpuClient,
    channels: ChannelMode,
    engine: Nl4d,
    blocks: ColourBlocks,
    /// Each frame's luma plane, then its Cb and Cr planes.
    planes: Vec<Vec<GpuBuffer>>,
}

impl ColourRun {
    fn new(options: Nl4dOptions, channels: ChannelMode) -> Self {
        let luma_frames = noisy_frames(WIDTH, HEIGHT, 1, FRAMES);
        let chroma_frames: Vec<Vec<f32>> = noisy_frames(WIDTH / 2, HEIGHT / 2, 2, FRAMES)
            .iter()
            .map(|frame| centre(frame, 2))
            .collect();

        Self::with_frames(options, channels, &luma_frames, &chroma_frames)
    }

    /// A run over `luma_frames` and their interleaved 4:2:0 `chroma_frames`.
    pub(super) fn with_frames(
        options: Nl4dOptions,
        channels: ChannelMode,
        luma_frames: &[Vec<f32>],
        chroma_frames: &[Vec<f32>],
    ) -> Self {
        let client = test_gpu_client();
        let geometry = pass_geometry(channels);
        let mut engine = Nl4d::new(&client, options, geometry).expect("build");
        let held_frames = engine.max_held_frames();
        let clip_geometry = frame_geometry();
        let blocks = ColourBlocks::new(&client, clip_geometry, held_frames)
            .expect("colour blocks")
            .expect("a colour clip");
        let grid = match channels {
            ChannelMode::Luma => ColourGrid::Luma,
            ChannelMode::Chroma => ColourGrid::Chroma,
        };
        let source = blocks.source(grid);
        engine.measure_colour(source);

        let mut planes = Vec::with_capacity(luma_frames.len());
        for (luma, chroma) in luma_frames.iter().zip(chroma_frames) {
            let mut buffers = upload_gpu_planes(&client, luma, 1);
            let chroma_buffers = upload_gpu_planes(&client, chroma, 2);
            buffers.extend(chroma_buffers);
            planes.push(buffers);
        }

        Self {
            client,
            channels,
            engine,
            blocks,
            planes,
        }
    }

    /// Pushes every frame and the tail, emitting each frame, and drains the grain chunks.
    pub(super) fn drive(&mut self) -> Vec<GrainChunk> {
        for index in 0..self.planes.len() {
            let ready = self.push(index);
            self.emit(ready);
        }

        let tail = self.engine.finish().expect("finish");
        self.emit(tail);

        self.engine.drain_grain_chunks().expect("drain")
    }

    fn push(&mut self, index: usize) -> usize {
        let frame = self.engine.next_frame();
        let buffers = &self.planes[index];
        let trio = [&buffers[0], &buffers[1], &buffers[2]];
        self.blocks.queue(trio, frame).expect("queue colour");

        let pass_planes = match self.channels {
            ChannelMode::Luma => &buffers[..1],
            ChannelMode::Chroma => &buffers[1..],
        };

        self.engine.push(pass_planes).expect("push")
    }

    fn emit(&mut self, count: usize) {
        let (width, height) = plane_size(self.channels);
        let pixels = u64::from(width) * u64::from(height);
        let plane_count = self.channels.count() as usize;
        for _ in 0..count {
            let mut outputs = Vec::with_capacity(plane_count);
            for _ in 0..plane_count {
                let output = self.client.alloc(pixels * WORD_BYTES).expect("alloc");
                outputs.push(output);
            }
            self.engine.emit_into(&outputs).expect("emit");
        }
    }
}

/// Every chunk's frames of `field`, joined in frame order.
fn joined(chunks: &[GrainChunk], field: fn(&GrainChunk) -> &Vec<f32>) -> Vec<f32> {
    chunks.iter().flat_map(|chunk| field(chunk).clone()).collect()
}

fn frame_count(chunks: &[GrainChunk]) -> usize {
    chunks.iter().map(|chunk| chunk.frames as usize).sum()
}

#[test]
fn the_documented_frame_lengths_hold() {
    assert_eq!(FRAME_TABLE_LEN, 752);
    assert_eq!(FRAME_RECORD_LEN, 24);
    assert_eq!(CHROMA_RECORD_LEN, 6);
    assert_eq!(LUMA_SIGMA_LEN, 6);
    assert_eq!(CHROMA_SIGMA_LEN, 12);
}

#[test]
fn a_grain_data_run_keeps_scene_sigma_and_curves_per_frame() {
    assert!(FRAMES <= history_capacity(RADIUS) as usize);

    let client = test_gpu_client();
    let params = resolve_params(&options(), ChannelMode::Luma).expect("resolve");
    let mut denoiser = Nl4dDenoiser::new(&client, params, WIDTH, HEIGHT).expect("build");
    let scene = denoiser.scene_mut().expect("a luma denoiser reads the scene");
    scene.start_trace();

    let frames = noisy_frames(WIDTH, HEIGHT, 1, FRAMES);
    for frame in &frames {
        denoiser.push_frame(frame);
        denoiser.denoise().expect("denoise");
    }

    denoiser.flush(|_| {}).expect("flush");

    let scene = denoiser.scene_mut().expect("a luma denoiser reads the scene");
    let trace = scene.take_trace();
    let mut scene_sigmas = [f32::NAN; FRAMES];
    for fit in &trace.fits {
        scene_sigmas[fit.centre as usize] = fit.sigma;
    }

    let chunks = denoiser.drain_grain_chunks().expect("drain");
    let frame_sigma = joined(&chunks, |chunk| &chunk.frame_sigma);
    let (per_frame, _) = frame_sigma.as_chunks::<LUMA_SIGMA_LEN>();

    assert_eq!(frame_count(&chunks), FRAMES);
    assert_eq!(frame_sigma.len(), FRAMES * LUMA_SIGMA_LEN);
    for (frame, values) in per_frame.iter().enumerate() {
        assert_eq!(values[0], scene_sigmas[frame]);
        assert!(
            values[1..].iter().all(|value| value.is_finite() && *value > 0.0),
            "frame {frame} curve holds invalid values: {:?}",
            &values[1..]
        );
    }
}

#[test]
fn a_pinned_sigma_records_a_flat_curve() {
    let client = test_gpu_client();
    let pinned_sigma = 4.0 / 255.0;
    let pinned = Nl4dOptions {
        sigma: Some(pinned_sigma),
        ..options()
    };
    let params = resolve_params(&pinned, ChannelMode::Luma).expect("resolve");
    let mut denoiser = Nl4dDenoiser::new(&client, params, WIDTH, HEIGHT).expect("build");
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 9);
    for frame in &frames {
        denoiser.push_frame(frame);
        denoiser.denoise().expect("denoise");
    }

    denoiser.flush(|_| {}).expect("flush");

    let chunks = denoiser.drain_grain_chunks().expect("drain");
    let frame_sigma = joined(&chunks, |chunk| &chunk.frame_sigma);

    assert_eq!(frame_count(&chunks), 9);
    assert_eq!(frame_sigma, vec![pinned_sigma; 9 * LUMA_SIGMA_LEN]);
    assert!(chunks.iter().all(|chunk| !chunk.frame_tables.is_empty()));
}

#[test]
fn a_luma_grain_data_run_keeps_scene_snapshots() {
    let mut run = ColourRun::new(options(), ChannelMode::Luma);
    let chunks = run.drive();

    assert_eq!(frame_count(&chunks), FRAMES);
    assert_eq!(
        joined(&chunks, |chunk| &chunk.frame_sigma).len(),
        FRAMES * LUMA_SIGMA_LEN
    );
}

#[test]
fn a_chroma_pass_keeps_grain_tables_and_chroma_sigma() {
    let mut run = ColourRun::new(options(), ChannelMode::Chroma);
    let chunks = run.drive();
    let chroma_sigma = joined(&chunks, |chunk| &chunk.frame_sigma);

    assert_eq!(frame_count(&chunks), FRAMES);
    assert_eq!(chroma_sigma.len(), FRAMES * CHROMA_SIGMA_LEN);
    assert!(
        chroma_sigma.iter().all(|value| value.is_finite() && *value > 0.0),
        "chroma sigma holds invalid values"
    );
    for chunk in &chunks {
        let tables_len = chunk.frames as usize * CHROMA_PLANES * FRAME_TABLE_LEN;
        assert_eq!(chunk.frame_tables.len(), tables_len);
    }
}
