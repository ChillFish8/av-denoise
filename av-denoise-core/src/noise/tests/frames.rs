use std::collections::BTreeMap;

use cubecl::prelude::*;

use super::records::{hashed_unit, ulp_gap};
use super::y4m::read_y4m;
use crate::engine::align::StorageAlign;
use crate::noise::NOISE_CHANNELS;
use crate::noise::derived::DerivedValues;
use crate::noise::fold::NoiseSettings;
use crate::noise::history::WindowBounds;
use crate::noise::reading::ReadingRecord;
use crate::noise::snapshot::NoiseSnapshot;
use crate::noise::spatial::{RESULTS_PER_SLOT, sigma_block_p25_from_partials};
use crate::noise::state::{BLOCK_ACCEPTED, NoiseShape, NoiseState};
use crate::noise::temporal::{
    TemporalNoiseSample,
    accepted_channel_indices,
    aggregate_temporal_noise_stats,
    temporal_stats_blocks,
};
use crate::tune::gpu::sync;
use crate::tune::tests::fixtures::upload;
use crate::tune::tests::runtime::test_client;

/// The lowest share of blocks whose decisions must match on any frame.
const MIN_AGREEMENT: f64 = 0.999;
/// The largest relative gap any value may show on a frame whose decisions all match.
pub(crate) const MAX_RELATIVE: f32 = 1.0e-5;
pub(super) const RADIUS: u32 = 2;
const SYNTHETIC_FRAMES: u32 = 12;
/// 24 grained frames of tree bark and grass from Big Buck Bunny.
///
/// (c) Blender Foundation, CC BY 3.0, peach.blender.org.
pub(super) const TEXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/noise/tests/clips/texture.y4m");
/// 24 grained frames of flowers against the sky from Big Buck Bunny.
///
/// (c) Blender Foundation, CC BY 3.0, peach.blender.org.
pub(super) const EDGES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/noise/tests/clips/edges.y4m");

/// The geometry of one plane a stream runs on.
#[derive(Debug, Clone, Copy)]
pub(super) struct Plane {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) channels: u32,
}

impl Plane {
    pub(super) fn luma(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            channels: 1,
        }
    }

    pub(super) fn chroma(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            channels: 2,
        }
    }

    pub(super) fn frame_len(self) -> usize {
        (self.width * self.height * self.channels) as usize
    }

    fn blocks(self) -> usize {
        let (blocks_x, blocks_y) = temporal_stats_blocks(self.width, self.height);
        (blocks_x * blocks_y) as usize
    }
}

/// What the GPU wrote for one slot.
pub(super) struct GpuSlot {
    /// The slot's reading record.
    pub(super) reading: ReadingRecord,
    /// Each block's flag word.
    pub(super) block_flags: Vec<u32>,
}

/// What the host reference reads from the same slot's stats.
pub(super) struct HostSlot {
    /// The Immerkær abs sums both sides fold.
    pub(super) sums: [f32; RESULTS_PER_SLOT],
    pub(super) immerkaer_low: [f32; NOISE_CHANNELS as usize],
    pub(super) sample: Option<TemporalNoiseSample>,
    accepted: Vec<bool>,
}

/// A noise state on one backend over a ring of `2 * radius + 1` slots that reads every pushed
/// frame.
pub(super) trait ReadingStream {
    /// The plane the stream reads.
    fn plane(&self) -> Plane;

    /// Pushes `frame` into the next slot, queues its stats and reading, and returns the slot.
    fn queue_frame(&mut self, frame: &[f32]) -> u32;

    /// What the GPU wrote for `slot`.
    fn read_gpu(&self, slot: u32) -> GpuSlot;

    /// The partials, the Immerkær abs sums and the records of `slot`.
    fn read_slot_stats(&self, slot: u32) -> (Vec<f32>, [f32; RESULTS_PER_SLOT], Vec<f32>);

    /// Queues the copy of `slot`'s reading into the history as stream frame `frame`.
    fn record_reading(&mut self, slot: u32, frame: u32);

    /// Queues one fold of the recorded frames `bounds` names.
    fn queue_window_fold(&mut self, bounds: WindowBounds);

    /// Reads the stream state and the derived values back.
    fn snapshot(&self) -> NoiseSnapshot;

    /// Waits for every queued launch.
    fn sync(&self);

    /// Pushes `frame` and reads back what the GPU wrote for its slot.
    fn push_gpu(&mut self, frame: &[f32]) -> GpuSlot {
        let slot = self.queue_frame(frame);
        self.read_gpu(slot)
    }

    /// Pushes `frame` and reads its slot back, with the host's reading of the same stats.
    fn push(&mut self, frame: &[f32]) -> (GpuSlot, HostSlot) {
        let slot = self.queue_frame(frame);
        let gpu = self.read_gpu(slot);
        let (partials, sums, records) = self.read_slot_stats(slot);
        let plane = self.plane();
        let host = host_slot(plane, &partials, sums, &records);

        (gpu, host)
    }
}

/// Opens a stream over `plane` with the noise settings given.
pub(super) type OpenStream<'a> = &'a dyn Fn(Plane, NoiseSettings) -> Box<dyn ReadingStream>;

/// A CubeCL noise state over a ring of `2 * radius + 1` slots that reads every pushed frame.
pub(super) struct ReadingHarness {
    pub(super) client: Client,
    pub(super) plane: Plane,
    pub(super) state: NoiseState,
    /// The host copy of the input ring, uploaded whole on every push.
    ring: Vec<f32>,
    pub(super) pushed: u32,
}

/// Opens a [ReadingHarness].
pub(super) fn open_cubecl(plane: Plane, settings: NoiseSettings) -> Box<dyn ReadingStream> {
    let harness = ReadingHarness::with_settings(plane, settings);
    Box::new(harness)
}

impl ReadingHarness {
    pub(super) fn with_settings(plane: Plane, noise_settings: NoiseSettings) -> Self {
        let client = test_client();
        let frames = 2 * RADIUS + 1;
        let shape = NoiseShape {
            width: plane.width,
            height: plane.height,
            channels: plane.channels,
            frames,
            ring_radius: frames / 2,
            temporal: true,
            align: StorageAlign::from_client(&client),
        };
        let state = NoiseState::new(&client, shape, noise_settings, DerivedValues::default());
        let ring = vec![0.0f32; plane.frame_len() * frames as usize];

        Self {
            client,
            plane,
            state,
            ring,
            pushed: 0,
        }
    }
}

impl ReadingStream for ReadingHarness {
    fn plane(&self) -> Plane {
        self.plane
    }

    fn queue_frame(&mut self, frame: &[f32]) -> u32 {
        let frames = self.state.shape().frames;
        let frame_len = self.plane.frame_len();
        let slot = self.pushed % frames;
        let previous = (self.pushed > 0).then_some((slot + frames - 1) % frames);

        let frame_size = frame.len();
        assert_eq!(frame_size, frame_len, "one frame's samples");

        let start = slot as usize * frame_len;
        self.ring[start..start + frame_len].copy_from_slice(frame);

        let input = upload(&self.client, &self.ring);
        let queued = match previous {
            Some(previous) => self.state.queue_still_stats(&input, slot, previous),
            None => self.state.queue_lone_stats(&input, slot),
        };
        queued.expect("the stats queue");
        self.state.queue_reading(slot).expect("the reading queues");
        self.pushed += 1;

        slot
    }

    fn read_gpu(&self, slot: u32) -> GpuSlot {
        let reading = self.state.read_reading(slot);
        let block_flags = self.state.read_block_flags();

        GpuSlot { reading, block_flags }
    }

    fn read_slot_stats(&self, slot: u32) -> (Vec<f32>, [f32; RESULTS_PER_SLOT], Vec<f32>) {
        self.state.read_slot_stats(slot)
    }

    fn record_reading(&mut self, slot: u32, frame: u32) {
        self.state.record_reading(slot, frame);
    }

    fn queue_window_fold(&mut self, bounds: WindowBounds) {
        self.state
            .queue_window_fold(bounds)
            .expect("the window fold queues");
    }

    fn snapshot(&self) -> NoiseSnapshot {
        self.state.snapshot().expect("the snapshot reads back")
    }

    fn sync(&self) {
        sync(&self.client).expect("the device syncs");
    }
}

/// What the host reads from one slot's `partials`, Immerkær abs `sums` and `records`.
pub(super) fn host_slot(
    plane: Plane,
    partials: &[f32],
    sums: [f32; RESULTS_PER_SLOT],
    records: &[f32],
) -> HostSlot {
    let immerkaer_low = sigma_block_p25_from_partials(partials, plane.channels, plane.width, plane.height);
    let sample = aggregate_temporal_noise_stats(records, plane.channels, plane.width, plane.height);
    let accepted_indices = accepted_channel_indices(records, plane.channels, plane.width, plane.height, 0);

    let mut accepted = vec![false; plane.blocks()];
    for &index in accepted_indices.iter().flatten() {
        accepted[index] = true;
    }

    HostSlot {
        sums,
        immerkaer_low,
        sample,
        accepted,
    }
}

/// How many decisions of one frame the GPU and the host make alike.
#[derive(Debug, Clone, Copy)]
pub(super) struct Agreement {
    blocks: usize,
    block_flips: usize,
    none_paths_agree: bool,
}

impl Agreement {
    pub(super) fn measure(gpu: &GpuSlot, host: &HostSlot) -> Self {
        let blocks = host.accepted.len();
        let gpu_blocks = gpu.block_flags.len();
        assert_eq!(gpu_blocks, blocks, "block flag count");

        let block_flips = gpu
            .block_flags
            .iter()
            .zip(&host.accepted)
            .filter(|(flags, accepted)| (**flags & BLOCK_ACCEPTED != 0) != **accepted)
            .count();

        let gpu_sampled = gpu.reading.sample.is_some();
        let host_sampled = host.sample.is_some();
        let none_paths_agree = gpu_sampled == host_sampled;

        Self {
            blocks,
            block_flips,
            none_paths_agree,
        }
    }

    pub(super) fn decisions_match(&self) -> bool {
        self.block_flips == 0 && self.none_paths_agree
    }

    fn lowest(&self) -> f64 {
        share(self.block_flips, self.blocks)
    }
}

fn share(flips: usize, total: usize) -> f64 {
    if total == 0 {
        return 1.0;
    }

    1.0 - flips as f64 / total as f64
}

/// The largest gaps one quantity showed.
#[derive(Debug, Clone, Copy, Default)]
struct Gap {
    ulps: u32,
    relative: f32,
}

/// The largest gap of every quantity over the frames whose decisions all match.
#[derive(Debug, Default)]
struct Gaps {
    quantities: BTreeMap<&'static str, Gap>,
}

impl Gaps {
    fn record(&mut self, name: &'static str, gpu: f32, host: f32) {
        let ulps = ulp_gap(gpu, host);
        let measured = relative_gap(gpu, host);

        // `f32::max` drops a NaN, so a gap that is not finite is kept as infinite.
        let relative = if measured.is_finite() {
            measured
        } else {
            f32::INFINITY
        };

        let gap = self.quantities.entry(name).or_default();

        gap.ulps = gap.ulps.max(ulps);
        gap.relative = gap.relative.max(relative);
    }

    fn record_slot(&mut self, gpu: &GpuSlot, host: &HostSlot, channels: usize) {
        if let (Some(gpu_sample), Some(host_sample)) = (gpu.reading.sample, host.sample) {
            for channel in 0..channels {
                self.record("sigma", gpu_sample.sigma[channel], host_sample.sigma[channel]);
                self.record(
                    "sigma_low",
                    gpu_sample.sigma_low[channel],
                    host_sample.sigma_low[channel],
                );
            }

            self.record("rho", gpu_sample.rho, host_sample.rho);
            self.record(
                "static_fraction",
                gpu_sample.static_fraction,
                host_sample.static_fraction,
            );
        }
    }
}

fn relative_gap(gpu: f32, host: f32) -> f32 {
    if gpu == host {
        return 0.0;
    }

    let difference = (gpu - host).abs();
    difference / host.abs()
}

/// What one stream showed over all its frames.
#[derive(Debug, Default)]
struct StreamSummary {
    frames: usize,
    sampled: usize,
    /// Each frame with a flip, with its agreement.
    flipped: Vec<(usize, Agreement)>,
    /// The immerkaer quartile's gaps over every frame.
    immerkaer: Gaps,
    /// The gaps over the frames whose decisions all match.
    matched: Gaps,
}

impl StreamSummary {
    fn print(&self, what: &str) {
        let frames = self.frames;
        let sampled = self.sampled;
        let flipped = self.flipped.len();
        println!("{what}: {frames} frames, {sampled} sampled, {flipped} with a flip");

        for (frame, agreement) in &self.flipped {
            let Agreement {
                blocks,
                block_flips,
                none_paths_agree,
            } = agreement;
            println!(
                "{what}: frame {frame}: {block_flips}/{blocks} blocks, none paths agree {none_paths_agree}"
            );
        }

        let gap_sets = [
            ("every frame", &self.immerkaer),
            ("matched frames", &self.matched),
        ];
        for (label, gaps) in gap_sets {
            for (name, gap) in &gaps.quantities {
                let Gap { ulps, relative } = gap;
                println!("{what}: {label}: {name} largest gap {ulps} ulp, {relative:e} relative");
            }
        }
    }

    fn assert_agrees(&self, what: &str) {
        for (frame, agreement) in &self.flipped {
            let none_paths_agree = agreement.none_paths_agree;
            let lowest = agreement.lowest();
            assert!(
                none_paths_agree,
                "{what}: frame {frame} takes a None path on one side"
            );
            assert!(
                lowest >= MIN_AGREEMENT,
                "{what}: frame {frame} agrees on {lowest} of its decisions, {agreement:?}"
            );
        }

        for (name, gap) in &self.immerkaer.quantities {
            let relative = gap.relative;
            assert!(relative <= MAX_RELATIVE, "{what}: {name} is {relative:e} apart");
        }

        for (name, gap) in &self.matched.quantities {
            let relative = gap.relative;
            assert!(relative <= MAX_RELATIVE, "{what}: {name} is {relative:e} apart");
        }
    }
}

/// Runs `frames` through a stream `open` opens and compares every slot's reading with the host's.
fn check_stream<'a>(
    open: OpenStream<'_>,
    plane: Plane,
    frames: impl IntoIterator<Item = &'a [f32]>,
) -> StreamSummary {
    let settings = NoiseSettings::default();
    let mut stream = open(plane, settings);
    let channels = plane.channels as usize;
    let mut summary = StreamSummary::default();

    for (index, frame) in frames.into_iter().enumerate() {
        let (gpu, host) = stream.push(frame);
        let agreement = Agreement::measure(&gpu, &host);

        for channel in 0..channels {
            let gpu_low = gpu.reading.immerkaer_low[channel];
            let host_low = host.immerkaer_low[channel];
            summary.immerkaer.record("immerkaer_low", gpu_low, host_low);
        }

        if agreement.decisions_match() {
            summary.matched.record_slot(&gpu, &host, channels);
        } else {
            summary.flipped.push((index, agreement));
        }

        summary.frames += 1;
        summary.sampled += usize::from(host.sample.is_some());
    }

    stream.sync();
    summary
}

/// A smooth gradient with grain that grows with brightness, a frozen corner and a band that moves
/// five pixels per frame.
fn grain_frame(width: u32, height: u32, seed: u32, frame: u32) -> Vec<f32> {
    let frozen_width = width / 8;
    let frozen_height = height / 8;
    let band_width = width / 8;
    let band_start = width / 4 + 5 * frame;
    let band_end = band_start + band_width;
    let spread = 12.0f32.sqrt();
    let mut samples = Vec::with_capacity((width * height) as usize);

    for y in 0..height {
        for x in 0..width {
            let across = x as f32 / width as f32;
            let down = y as f32 / height as f32;
            let base = 0.3 + 0.3 * across + 0.05 * down;
            let in_band = (band_start..band_end).contains(&x);
            let luma = if in_band { base + 0.15 } else { base };

            let frozen = x < frozen_width && y < frozen_height;
            let grain_frame = if frozen { 0 } else { frame };
            let grain_seed = seed.wrapping_add(grain_frame.wrapping_mul(7919));
            let unit = hashed_unit(grain_seed, y * width + x);
            let sigma = (3.0 + 1.5 * luma) / 255.0;
            let grain = (unit - 0.5) * spread * sigma;

            samples.push(luma + grain);
        }
    }

    samples
}

/// [grain_frame] for each channel of `plane`, interleaved per pixel.
pub(super) fn synthetic_frame(plane: Plane, seed: u32, frame: u32) -> Vec<f32> {
    let mut channels = Vec::with_capacity(plane.channels as usize);
    for channel in 0..plane.channels {
        let channel_seed = seed + 1000 * channel;
        let samples = grain_frame(plane.width, plane.height, channel_seed, frame);
        channels.push(samples);
    }

    let pixels = (plane.width * plane.height) as usize;
    let mut interleaved = Vec::with_capacity(plane.frame_len());
    for pixel in 0..pixels {
        for samples in &channels {
            interleaved.push(samples[pixel]);
        }
    }

    interleaved
}

pub(super) fn synthetic_stream(plane: Plane, seed: u32) -> Vec<Vec<f32>> {
    (0..SYNTHETIC_FRAMES)
        .map(|frame| synthetic_frame(plane, seed, frame))
        .collect()
}

/// Checks a synthetic luma and chroma stream through streams `open` opens.
pub(super) fn check_synthetic_streams(open: OpenStream<'_>) {
    let luma = Plane::luma(256, 256);
    let chroma = Plane::chroma(128, 128);
    let cases = [(luma, 3, "synthetic luma"), (chroma, 5, "synthetic chroma")];

    for (plane, seed, what) in cases {
        let frames = synthetic_stream(plane, seed);
        let frame_slices = frames.iter().map(Vec::as_slice);
        let summary = check_stream(open, plane, frame_slices);
        summary.print(what);
        summary.assert_agrees(what);

        // Frame 0 has no previous frame, so only the frames after it carry a sample.
        let sampled = summary.sampled;
        let expected = frames.len() - 1;
        assert_eq!(sampled, expected, "{what}: sampled frames");
    }
}

#[test]
fn synthetic_streams_agree_with_the_host_reading() {
    check_synthetic_streams(&open_cubecl);
}

/// Checks the luma and chroma planes of the clip at `path` through streams `open` opens.
pub(super) fn check_clip(open: OpenStream<'_>, path: &str, name: &str) {
    let clip = read_y4m(path).expect("the clip reads");
    let luma = Plane::luma(clip.width, clip.height);
    let (chroma_width, chroma_height) = clip.chroma_dims();
    let chroma = Plane::chroma(chroma_width, chroma_height);

    let cases = [(luma, "luma"), (chroma, "chroma")];

    let mut summaries = Vec::with_capacity(cases.len());
    for (plane, label) in cases {
        let is_luma = plane.channels == 1;
        let frames = clip.frames.iter().map(|frame| {
            let samples = if is_luma { &frame.luma } else { &frame.chroma };
            samples.as_slice()
        });
        let summary = check_stream(open, plane, frames);
        let what = format!("{name} {label}");
        summary.print(&what);
        summaries.push((what, summary));
    }

    for (what, summary) in &summaries {
        summary.assert_agrees(what);
    }
}

#[test]
fn texture_agrees_with_the_host_reading() {
    check_clip(&open_cubecl, TEXTURE, "texture");
}

#[test]
fn edges_agrees_with_the_host_reading() {
    check_clip(&open_cubecl, EDGES, "edges");
}

/// Checks that two streams `open` opens read a synthetic stream to the same bits.
pub(super) fn check_runs_are_byte_identical(open: OpenStream<'_>) {
    let plane = Plane::luma(256, 256);
    let frames = synthetic_stream(plane, 9);
    let settings = NoiseSettings::default();
    let mut first = open(plane, settings);
    let mut second = open(plane, settings);

    for (index, frame) in frames.iter().enumerate() {
        let first_slot = first.push_gpu(frame);
        let second_slot = second.push_gpu(frame);
        let first_words = first_slot.reading.to_words().map(f32::to_bits);
        let second_words = second_slot.reading.to_words().map(f32::to_bits);

        assert_eq!(first_words, second_words, "frame {index} reading");
        assert_eq!(
            first_slot.block_flags, second_slot.block_flags,
            "frame {index} block flags"
        );
    }

    first.sync();
}

#[test]
fn the_per_slot_path_is_byte_identical_across_runs() {
    check_runs_are_byte_identical(&open_cubecl);
}

#[test]
#[should_panic(expected = "sigma is inf apart")]
fn a_nan_gpu_value_fails_the_value_check() {
    let mut summary = StreamSummary::default();
    summary.matched.record("sigma", 0.01, 0.01);
    summary.matched.record("sigma", f32::NAN, 0.01);

    summary.assert_agrees("nan");
}
