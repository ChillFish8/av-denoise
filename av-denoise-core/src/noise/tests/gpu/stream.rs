use cubecl::prelude::*;
use cubecl::server::Handle;

use super::fold::{DERIVED_BOUNDS, TABLE_BOUNDS};
use super::noise_stream::GpuNoiseStream;
use super::spectrum::assert_band_rms_follows_cells;
use super::{cubecl_client, read_cubecl};
use crate::engine::align::StorageAlign;
use crate::engine::{ChromaLayout, ChromaSiting, DevicePlane, Geometry, SampleFormat};
use crate::gpu::parity::FieldBound;
use crate::gpu::tests::stream::{FieldKind, FieldLayout, FrameRing, RingSlot, StreamTwin, run_twins};
use crate::motion::pass::kernels::STATS_CUT;
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::noise::colour::{COLOUR_CELL_WORDS, COLOUR_CELLS, ColourBlocks, ColourGrid, record_count};
use crate::noise::correlation::spatial_offset_lut_len;
use crate::noise::derived::{DERIVED_FLAT_CUT, DERIVED_SPECTRUM, DERIVED_WORDS, DerivedValues};
use crate::noise::fold::{FoldSettings, NoiseSettings, STATE_WORDS};
use crate::noise::history::WindowBounds;
use crate::noise::kernels::spectrum_cells;
use crate::noise::reading::{READING_BANDS, READING_FLAT_CUT, READING_WORDS, ReadingRecord};
use crate::noise::select::resolve_cube_threads;
use crate::noise::state::{NoiseShape, NoiseState, ReadingSettings, frame_block_count};
use crate::noise::tests::fold_reference::{COEFFICIENTS, CONSUMER};
use crate::noise::tests::frames::{Plane, RADIUS, synthetic_frame};
use crate::testing::test_gpu_client;

/// The frames of the stream parity test.
const STREAM_FRAMES: usize = 40;

/// The push the stream parity test starts a new stream on.
const RESET_PUSH: usize = 23;

/// The first push after the scene cut of the stream parity test.
const CUT_PUSH: usize = 31;

/// The width and height of every stream parity frame.
const STREAM_SIZE: (u32, u32) = (512, 384);

/// The grain seed of the frames before the cut.
const FIRST_SCENE_SEED: u32 = 300;

/// The grain seed of the frames from the cut on.
const SECOND_SCENE_SEED: u32 = 900;

/// The search radius of the offset tables the stream parity folds keep.
const OFFSET_RADIUS: u32 = 3;

/// The names of every field a luma stream reads back.
const LUMA_NAMES: [&str; 10] = [
    "luma reading",
    "luma block flags",
    "luma fold state",
    "luma derived values",
    "luma spatial offsets",
    "luma pilot offsets",
    "luma colour window",
    "luma colour table",
    "luma colour gains",
    "luma recorded frames",
];

/// The names of every field a chroma stream reads back.
const CHROMA_NAMES: [&str; 10] = [
    "chroma reading",
    "chroma block flags",
    "chroma fold state",
    "chroma derived values",
    "chroma spatial offsets",
    "chroma pilot offsets",
    "chroma colour window",
    "chroma colour table",
    "chroma colour gains",
    "chroma recorded frames",
];

/// How far a log grain table entry may stray from CubeCL's after a stream of fits, about four
/// times the largest gap seen.
const COLOUR_TABLE_BOUNDS: [FieldBound; 1] = [FieldBound::relative(2.0e-5)];

/// How far a log gain may stray from CubeCL's after a stream of fits.
///
/// Gains sit near zero, so the floor is a hundred-thousandth of a log unit.
const GAIN_BOUNDS: [FieldBound; 1] = [FieldBound::with_floor(2.0e-5, 1.0e-5)];

/// How far a luma reading's band rms may stray from CubeCL's after a stream of pushes.
///
/// rust-gpu rounds every DCT tap once, so a cell near the flat cut can be selected on one side only.
/// One such cell moves the mean of the 768 cells a 512x384 frame selects by about 6.5e-4, and this
/// allows about nine. No cell flipped in the runs seen, where the largest gap is 5.2e-7.
const BAND_RMS_BOUND: FieldBound = FieldBound::relative(6.0e-3);

/// How far a luma reading's flat cut may stray from CubeCL's, about four times the 2.8e-6 seen.
const FLAT_CUT_BOUND: FieldBound = FieldBound::relative(1.2e-5);

/// How far a derived band factor may stray from CubeCL's, which follows [BAND_RMS_BOUND].
///
/// The largest gap seen is 1.2e-6.
const BAND_FACTOR_BOUND: FieldBound = FieldBound::relative(4.2e-3);

/// How far the derived flat cut may stray from CubeCL's, about four times the 2.8e-6 seen.
const DERIVED_FLAT_CUT_BOUND: FieldBound = FieldBound::relative(1.2e-5);

/// The bound of each luma reading word. Only the band rms and the flat cut come from the spectrum.
const LUMA_READING_BOUNDS: [FieldBound; READING_WORDS as usize] = luma_reading_bounds();

/// The bound of each luma derived word, the fold's bounds plus the spectrum's band factors and
/// flat cut.
const LUMA_DERIVED_BOUNDS: [FieldBound; DERIVED_WORDS as usize] = luma_derived_bounds();

const fn luma_reading_bounds() -> [FieldBound; READING_WORDS as usize] {
    let mut bounds = [FieldBound::EXACT; READING_WORDS as usize];
    let mut word = READING_BANDS;
    while word < READING_FLAT_CUT {
        bounds[word as usize] = BAND_RMS_BOUND;
        word += 1;
    }

    bounds[READING_FLAT_CUT as usize] = FLAT_CUT_BOUND;
    bounds
}

/// The DC factor stays exact, since no band rms feeds it.
const fn luma_derived_bounds() -> [FieldBound; DERIVED_WORDS as usize] {
    let mut bounds = DERIVED_BOUNDS;
    let mut word = DERIVED_SPECTRUM + 1;
    while word < DERIVED_FLAT_CUT {
        bounds[word as usize] = BAND_FACTOR_BOUND;
        word += 1;
    }

    bounds[DERIVED_FLAT_CUT as usize] = DERIVED_FLAT_CUT_BOUND;
    bounds
}

/// The pair stats of one push, whose cut word flags the pair as crossing a scene cut.
type PairStats = [u32; PAIR_STATS_WORDS as usize];

/// The per-frame steps of one backend's noise state, which a [NoiseTwin] runs in the order the
/// CubeCL front runs them.
trait NoiseSteps {
    /// Uploads `ring` as the input ring.
    fn upload_input(&mut self, ring: &[f32]) -> Result<(), anyhow::Error>;

    /// Queues the block means of stream frame `frame` from its 8-bit `planes`, luma first.
    fn queue_colour_planes(&mut self, planes: &[Vec<u8>; 3], frame: u32) -> Result<(), anyhow::Error>;

    fn queue_lone_stats(&self, slot: u32) -> Result<(), anyhow::Error>;

    fn queue_still_stats(&self, slot: u32, previous: u32) -> Result<(), anyhow::Error>;

    /// Queues the cut gate of `slot` on the pair stats `pair_stats`.
    fn queue_cut_flag(&self, slot: u32, pair_stats: &PairStats) -> Result<(), anyhow::Error>;

    fn queue_reading(&self, slot: u32) -> Result<(), anyhow::Error>;

    fn queue_colour_cells(&self, slot: u32, frame: u32) -> Result<(), anyhow::Error>;

    fn record_reading(&mut self, slot: u32, frame: u32) -> Result<(), anyhow::Error>;

    fn queue_window_fold(&self, bounds: WindowBounds) -> Result<(), anyhow::Error>;

    fn reset_stream(&mut self);

    /// The stream frames recorded since the last reset.
    fn stream_frame_count(&self) -> u32;

    fn read_reading_words(&self, slot: u32) -> Vec<f32>;

    fn read_block_flags(&self) -> Vec<u32>;

    fn read_fold_state(&self) -> Vec<f32>;

    fn read_derived_words(&self) -> Vec<f32>;

    /// The spatial offset table, then the pilot offset table.
    fn read_offset_tables(&self) -> Vec<f32>;

    /// The colour window's sums, then the fit's table, then its gains.
    fn read_colour_words(&self) -> Vec<f32>;

    /// The energies of every cell of the latest spectrum, on a stream that reads one.
    fn read_spectrum_cells(&self) -> Option<Vec<f32>>;
}

/// A CubeCL noise state, with the block means it pools colour cells from.
struct CubeclNoiseStream {
    client: Client,
    /// The production noise state the twin drives.
    state: NoiseState,
    /// The input ring last uploaded.
    input: Handle,
    /// The block means of every frame.
    blocks: ColourBlocks,
    /// The frames the block means are measured on.
    geometry: Geometry,
}

impl CubeclNoiseStream {
    /// A state over `frames` frames of `plane` that pools colour cells from `geometry`'s block
    /// means.
    fn new(client: &Client, plane: Plane, frames: u32, settings: NoiseSettings, geometry: Geometry) -> Self {
        let shape = NoiseShape {
            width: plane.width,
            height: plane.height,
            channels: plane.channels,
            frames,
            ring_radius: frames / 2,
            temporal: true,
            align: StorageAlign::from_client(client),
        };
        let initial = DerivedValues::default();
        let mut state = NoiseState::new(client, shape, settings, initial);

        let blocks = ColourBlocks::new(client, geometry, 0).expect("a colour frame has block means");
        let grid = colour_grid(plane);
        let source = blocks.source(grid);
        state.measure_colour(source);

        let ring = vec![0.0_f32; plane.frame_len() * frames as usize];
        let ring_bytes = f32::as_bytes(&ring);
        let input = client.create_from_slice(ring_bytes);

        Self {
            client: client.clone(),
            state,
            input,
            blocks,
            geometry,
        }
    }
}

impl NoiseSteps for CubeclNoiseStream {
    fn upload_input(&mut self, ring: &[f32]) -> Result<(), anyhow::Error> {
        let bytes = f32::as_bytes(ring);
        self.input = self.client.create_from_slice(bytes);

        Ok(())
    }

    fn queue_colour_planes(&mut self, planes: &[Vec<u8>; 3], frame: u32) -> Result<(), anyhow::Error> {
        let handles: Vec<Handle> = planes
            .iter()
            .map(|plane| self.client.create_from_slice(plane))
            .collect();
        let geometry = self.geometry;
        let device_planes: Vec<DevicePlane<'_>> = handles
            .iter()
            .map(|handle| DevicePlane::new(handle, geometry.width, geometry.height))
            .collect();
        self.blocks.queue(&device_planes, frame);

        Ok(())
    }

    fn queue_lone_stats(&self, slot: u32) -> Result<(), anyhow::Error> {
        self.state.queue_lone_stats(&self.input, slot)
    }

    fn queue_still_stats(&self, slot: u32, previous: u32) -> Result<(), anyhow::Error> {
        self.state.queue_still_stats(&self.input, slot, previous)
    }

    fn queue_cut_flag(&self, slot: u32, pair_stats: &PairStats) -> Result<(), anyhow::Error> {
        let bytes = u32::as_bytes(pair_stats);
        let handle = self.client.create_from_slice(bytes);
        self.state.queue_cut_gate(slot, &handle, STATS_CUT);

        Ok(())
    }

    fn queue_reading(&self, slot: u32) -> Result<(), anyhow::Error> {
        self.state.queue_reading(slot)?;
        Ok(())
    }

    fn queue_colour_cells(&self, slot: u32, frame: u32) -> Result<(), anyhow::Error> {
        self.state.queue_colour_cells(slot, frame)
    }

    fn record_reading(&mut self, slot: u32, frame: u32) -> Result<(), anyhow::Error> {
        self.state.record_reading(slot, frame);
        Ok(())
    }

    fn queue_window_fold(&self, bounds: WindowBounds) -> Result<(), anyhow::Error> {
        self.state.queue_window_fold(bounds)
    }

    fn reset_stream(&mut self) {
        self.state.reset_stream();
    }

    fn stream_frame_count(&self) -> u32 {
        self.state.stream_frame_count()
    }

    fn read_reading_words(&self, slot: u32) -> Vec<f32> {
        self.state.read_reading_words(slot)
    }

    fn read_block_flags(&self) -> Vec<u32> {
        self.state.read_block_flags()
    }

    fn read_fold_state(&self) -> Vec<f32> {
        self.state.read_fold_state()
    }

    fn read_derived_words(&self) -> Vec<f32> {
        self.state.read_derived_words()
    }

    fn read_offset_tables(&self) -> Vec<f32> {
        let spatial = self
            .state
            .spatial_offsets()
            .expect("the stream keeps offset tables");
        let pilot = self
            .state
            .pilot_offsets()
            .expect("the stream keeps offset tables");
        let spatial = spatial.clone();
        let pilot = pilot.clone();

        let mut words = read_cubecl(&self.client, spatial);
        let pilot_words = read_cubecl(&self.client, pilot);
        words.extend(pilot_words);

        words
    }

    fn read_colour_words(&self) -> Vec<f32> {
        let cells = self.state.colour_cells().expect("the stream pools colour cells");
        let fit = self.state.colour_fit().expect("the stream fits the colour cells");
        let window = cells.window().clone();
        let table = fit.table().clone();
        let gains = fit.gains().clone();

        let mut words = read_cubecl(&self.client, window);
        let table_words = read_cubecl(&self.client, table);
        let gain_words = read_cubecl(&self.client, gains);
        words.extend(table_words);
        words.extend(gain_words);

        words
    }

    fn read_spectrum_cells(&self) -> Option<Vec<f32>> {
        let measurement = self.state.measurement.as_ref()?;
        let spectrum = measurement.spectrum.as_ref()?;
        let cells = spectrum.cells.clone();

        Some(read_cubecl(&self.client, cells))
    }
}

impl NoiseSteps for GpuNoiseStream {
    fn upload_input(&mut self, ring: &[f32]) -> Result<(), anyhow::Error> {
        GpuNoiseStream::upload_input(self, ring)
    }

    fn queue_colour_planes(&mut self, planes: &[Vec<u8>; 3], frame: u32) -> Result<(), anyhow::Error> {
        let client = self.client();
        let luma = client.upload_read_only(&planes[0])?;
        let cb = client.upload_read_only(&planes[1])?;
        let cr = client.upload_read_only(&planes[2])?;

        self.queue_colour_means([&luma, &cb, &cr], frame)
    }

    fn queue_lone_stats(&self, slot: u32) -> Result<(), anyhow::Error> {
        GpuNoiseStream::queue_lone_stats(self, slot)
    }

    fn queue_still_stats(&self, slot: u32, previous: u32) -> Result<(), anyhow::Error> {
        GpuNoiseStream::queue_still_stats(self, slot, previous)
    }

    fn queue_cut_flag(&self, slot: u32, pair_stats: &PairStats) -> Result<(), anyhow::Error> {
        let client = self.client();
        let buffer = client.upload_read_only(pair_stats)?;

        self.queue_cut_gate(slot, &buffer)
    }

    fn queue_reading(&self, slot: u32) -> Result<(), anyhow::Error> {
        GpuNoiseStream::queue_reading(self, slot)
    }

    fn queue_colour_cells(&self, slot: u32, frame: u32) -> Result<(), anyhow::Error> {
        GpuNoiseStream::queue_colour_cells(self, slot, frame)
    }

    fn record_reading(&mut self, slot: u32, frame: u32) -> Result<(), anyhow::Error> {
        GpuNoiseStream::record_reading(self, slot, frame)
    }

    fn queue_window_fold(&self, bounds: WindowBounds) -> Result<(), anyhow::Error> {
        GpuNoiseStream::queue_window_fold(self, bounds)
    }

    fn reset_stream(&mut self) {
        GpuNoiseStream::reset_stream(self);
    }

    fn stream_frame_count(&self) -> u32 {
        GpuNoiseStream::stream_frame_count(self)
    }

    fn read_reading_words(&self, slot: u32) -> Vec<f32> {
        GpuNoiseStream::read_reading_words(self, slot)
    }

    fn read_block_flags(&self) -> Vec<u32> {
        GpuNoiseStream::read_block_flags(self)
    }

    fn read_fold_state(&self) -> Vec<f32> {
        GpuNoiseStream::read_fold_state(self)
    }

    fn read_derived_words(&self) -> Vec<f32> {
        GpuNoiseStream::read_derived_words(self)
    }

    fn read_offset_tables(&self) -> Vec<f32> {
        GpuNoiseStream::read_offset_tables(self)
    }

    fn read_colour_words(&self) -> Vec<f32> {
        GpuNoiseStream::read_colour_words(self)
    }

    fn read_spectrum_cells(&self) -> Option<Vec<f32>> {
        GpuNoiseStream::read_spectrum_cells(self)
    }
}

/// One backend's noise stream, pushed frame by frame in the order the CubeCL front runs a frame
/// whose motion it reads along.
///
/// Each push measures its block means, reads its stats, gates them on its pair's cut flag, pools
/// its colour cells, records the reading and folds the window around `RADIUS` frames back.
struct NoiseTwin<'a, S: NoiseSteps> {
    /// The backend name a failed check is reported under.
    side: &'static str,
    /// The backend's per-frame steps.
    steps: S,
    /// The whole 8x8 cells of each frame.
    cell_count: u32,
    /// The host copy of the input ring.
    ring: FrameRing,
    /// Each push's 8-bit planes, luma then Cb then Cr.
    colour: &'a [[Vec<u8>; 3]],
    /// Each push's pair stats.
    pair_stats: &'a [PairStats],
    /// The pushes so far, across every reset.
    pushes: usize,
    /// The ring slot of the newest push.
    slot: u32,
    /// Whether each push's reading holds a temporal sample.
    sampled: Vec<bool>,
}

impl<'a, S: NoiseSteps> NoiseTwin<'a, S> {
    fn new(
        side: &'static str,
        steps: S,
        plane: Plane,
        colour: &'a [[Vec<u8>; 3]],
        pair_stats: &'a [PairStats],
    ) -> Self {
        let frames = 2 * RADIUS + 1;
        let frame_len = plane.frame_len();
        let ring = FrameRing::new(frames, frame_len);
        let cell_count = spectrum_cells(plane.width, plane.height);

        Self {
            side,
            steps,
            cell_count,
            ring,
            colour,
            pair_stats,
            pushes: 0,
            slot: 0,
            sampled: Vec::new(),
        }
    }
}

impl<S: NoiseSteps> StreamTwin for NoiseTwin<'_, S> {
    fn push(&mut self, frame: &[f32]) -> Result<(), anyhow::Error> {
        let push = self.pushes;
        let stream_frame = self.ring.pushed();
        let RingSlot { slot, previous } = self.ring.push(frame);

        let samples = self.ring.samples();
        self.steps.upload_input(samples)?;
        let planes = &self.colour[push];
        self.steps.queue_colour_planes(planes, stream_frame)?;

        match previous {
            Some(previous) => {
                self.steps.queue_still_stats(slot, previous)?;
                let pair_stats = &self.pair_stats[push];
                self.steps.queue_cut_flag(slot, pair_stats)?;
            },
            None => self.steps.queue_lone_stats(slot)?,
        }

        self.steps.queue_reading(slot)?;
        self.steps.queue_colour_cells(slot, stream_frame)?;
        self.steps.record_reading(slot, stream_frame)?;

        let centre = stream_frame.saturating_sub(RADIUS);
        let bounds = WindowBounds::around(centre, stream_frame);
        self.steps.queue_window_fold(bounds)?;

        let reading_words = self.steps.read_reading_words(slot);
        let reading = ReadingRecord::from_words(&reading_words);
        self.sampled.push(reading.sample.is_some());

        if let Some(cells) = self.steps.read_spectrum_cells() {
            let label = format!("{} push {push}", self.side);
            assert_band_rms_follows_cells(&label, &cells, self.cell_count, &reading_words);
        }

        self.pushes += 1;
        self.slot = slot;

        Ok(())
    }

    fn reset(&mut self) {
        self.ring.reset();
        self.steps.reset_stream();
    }

    fn read(&self) -> Vec<u32> {
        let reading = self.steps.read_reading_words(self.slot);
        let block_flags = self.steps.read_block_flags();
        let fold_state = self.steps.read_fold_state();
        let derived = self.steps.read_derived_words();
        let tables = self.steps.read_offset_tables();
        let colour = self.steps.read_colour_words();
        let frame_count = self.steps.stream_frame_count();

        let reading_bits = reading.iter().map(|value| value.to_bits());
        let fold_state_bits = fold_state.iter().map(|value| value.to_bits());
        let derived_bits = derived.iter().map(|value| value.to_bits());
        let table_bits = tables.iter().map(|value| value.to_bits());
        let colour_bits = colour.iter().map(|value| value.to_bits());

        let mut words = Vec::new();
        words.extend(reading_bits);
        words.extend(block_flags);
        words.extend(fold_state_bits);
        words.extend(derived_bits);
        words.extend(table_bits);
        words.extend(colour_bits);
        words.push(frame_count);

        words
    }
}

/// The colour grid a pass over `plane` reads its block means from.
fn colour_grid(plane: Plane) -> ColourGrid {
    if plane.channels == 1 {
        ColourGrid::Luma
    } else {
        ColourGrid::Chroma
    }
}

/// The 8-bit 4:4:4 frames a `plane` stream measures its block means on.
fn stream_geometry(plane: Plane) -> Geometry {
    Geometry {
        width: plane.width,
        height: plane.height,
        chroma: ChromaLayout::Yuv444,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

/// The settings of a `plane` stream, with the band rms and the offset tables in use.
fn stream_settings(plane: Plane) -> NoiseSettings {
    let luma = plane.channels == 1;
    let reading = ReadingSettings { frame_spectrum: luma };
    let fold = FoldSettings {
        sigma_scale: 1.0,
        consumer: CONSUMER,
        coefficients: COEFFICIENTS,
        offset_tables: Some(OFFSET_RADIUS),
        spectrum: luma,
    };

    NoiseSettings { reading, fold }
}

/// The layout of every word a `plane` stream reads back after a push.
fn stream_fields(plane: Plane) -> Vec<FieldLayout> {
    let luma = plane.channels == 1;
    let names = if luma { LUMA_NAMES } else { CHROMA_NAMES };
    let [
        reading,
        block_flags,
        fold_state,
        derived,
        spatial_offsets,
        pilot_offsets,
        colour_window,
        colour_table,
        colour_gains,
        recorded_frames,
    ] = names;

    let blocks = frame_block_count(plane.width, plane.height) as usize;
    let table_words = spatial_offset_lut_len(OFFSET_RADIUS);
    let cell_records = record_count(plane.channels, luma);
    let window_words = (cell_records * COLOUR_CELL_WORDS) as usize;
    let plane_cells = (plane.channels * COLOUR_CELLS) as usize;

    // Only luma reads the frame spectrum, so chroma's readings and derived words stay as the fold's.
    let reading_kind = if luma {
        FieldKind::FmaFloats(&LUMA_READING_BOUNDS)
    } else {
        FieldKind::Floats(READING_WORDS)
    };

    let derived_bounds: &'static [FieldBound] = if luma {
        &LUMA_DERIVED_BOUNDS
    } else {
        &DERIVED_BOUNDS
    };

    vec![
        FieldLayout {
            name: reading,
            words: READING_WORDS as usize,
            kind: reading_kind,
        },
        FieldLayout {
            name: block_flags,
            words: blocks,
            kind: FieldKind::Bits,
        },
        FieldLayout {
            name: fold_state,
            words: STATE_WORDS as usize,
            kind: FieldKind::Floats(STATE_WORDS),
        },
        FieldLayout {
            name: derived,
            words: DERIVED_WORDS as usize,
            kind: FieldKind::FmaFloats(derived_bounds),
        },
        FieldLayout {
            name: spatial_offsets,
            words: table_words,
            kind: FieldKind::FmaFloats(&TABLE_BOUNDS),
        },
        FieldLayout {
            name: pilot_offsets,
            words: table_words,
            kind: FieldKind::FmaFloats(&TABLE_BOUNDS),
        },
        FieldLayout {
            name: colour_window,
            words: window_words,
            kind: FieldKind::Floats(COLOUR_CELL_WORDS),
        },
        FieldLayout {
            name: colour_table,
            words: plane_cells,
            kind: FieldKind::FmaFloats(&COLOUR_TABLE_BOUNDS),
        },
        FieldLayout {
            name: colour_gains,
            words: plane_cells,
            kind: FieldKind::FmaFloats(&GAIN_BOUNDS),
        },
        FieldLayout {
            name: recorded_frames,
            words: 1,
            kind: FieldKind::Bits,
        },
    ]
}

/// Every push of a `plane` stream.
///
/// The second scene starts at [CUT_PUSH] with its own grain seed and its moving band back at the
/// start.
fn stream_frames(plane: Plane) -> Vec<Vec<f32>> {
    let mut frames = Vec::with_capacity(STREAM_FRAMES);

    for push in 0..STREAM_FRAMES {
        let (seed, scene_frame) = if push < CUT_PUSH {
            (FIRST_SCENE_SEED, push)
        } else {
            (SECOND_SCENE_SEED, push - CUT_PUSH)
        };
        let frame = synthetic_frame(plane, seed, scene_frame as u32);
        frames.push(frame);
    }

    frames
}

/// The 8-bit code of normalised `value`.
fn eight_bit_code(value: f32) -> u8 {
    let code = (value * 255.0).round();
    code.clamp(0.0, 255.0) as u8
}

/// Each push's 8-bit planes, luma from `luma_frames` and Cb and Cr from `chroma_frames`.
fn colour_frames(luma_frames: &[Vec<f32>], chroma_frames: &[Vec<f32>]) -> Vec<[Vec<u8>; 3]> {
    let pushes = luma_frames.iter().zip(chroma_frames);
    let mut frames = Vec::with_capacity(luma_frames.len());

    for (luma, chroma) in pushes {
        let luma_codes = luma.iter().copied().map(eight_bit_code).collect();
        let cb_codes = chroma.iter().step_by(2).copied().map(eight_bit_code).collect();
        let cr_codes = chroma
            .iter()
            .skip(1)
            .step_by(2)
            .copied()
            .map(eight_bit_code)
            .collect();
        frames.push([luma_codes, cb_codes, cr_codes]);
    }

    frames
}

/// The pair stats of each push, with the cut word set on [CUT_PUSH] alone.
fn cut_pair_stats() -> Vec<PairStats> {
    let mut pair_stats = vec![[0_u32; PAIR_STATS_WORDS as usize]; STREAM_FRAMES];
    pair_stats[CUT_PUSH][STATS_CUT as usize] = 1;

    pair_stats
}

/// Whether each push should read a temporal sample, which every push but the first of each
/// stream and the cut does.
fn expected_samples() -> Vec<bool> {
    let unpaired = [0, RESET_PUSH, CUT_PUSH];
    let pushes = 0..STREAM_FRAMES;

    pushes.map(|push| !unpaired.contains(&push)).collect()
}

/// Runs `frames` through a CubeCL `plane` stream and its rust-gpu twin, with a reset at
/// [RESET_PUSH], and compares every push.
fn check_stream_parity(
    client: &Client,
    plane: Plane,
    frames: &[Vec<f32>],
    colour: &[[Vec<u8>; 3]],
    pair_stats: &[PairStats],
) {
    let gpu = test_gpu_client();
    let ring_frames = 2 * RADIUS + 1;
    let settings = stream_settings(plane);
    let geometry = stream_geometry(plane);
    let cube_threads = resolve_cube_threads(client);

    let cubecl_steps = CubeclNoiseStream::new(client, plane, ring_frames, settings, geometry);
    let rust_gpu_steps = GpuNoiseStream::new(&gpu, plane, ring_frames, settings, cube_threads);
    let mut rust_gpu_steps = rust_gpu_steps.expect("the stream builds");
    let grid = colour_grid(plane);
    rust_gpu_steps
        .measure_colour(geometry, grid)
        .expect("a colour frame has block means");

    let mut cubecl = NoiseTwin::new("CubeCL", cubecl_steps, plane, colour, pair_stats);
    let mut rust_gpu = NoiseTwin::new("rust-gpu", rust_gpu_steps, plane, colour, pair_stats);
    let fields = stream_fields(plane);
    let api = gpu.api();
    run_twins(api, &mut cubecl, &mut rust_gpu, frames, &[RESET_PUSH], &fields);

    let expected = expected_samples();
    assert_eq!(
        cubecl.sampled, expected,
        "the CubeCL cut gate clears the cut push alone"
    );
    assert_eq!(
        rust_gpu.sampled, expected,
        "the rust-gpu cut gate clears the cut push alone"
    );
}

#[test]
fn noise_stream_matches_cubecl() {
    let client = cubecl_client();
    let (width, height) = STREAM_SIZE;
    let luma = Plane::luma(width, height);
    let chroma = Plane::chroma(width, height);
    let luma_frames = stream_frames(luma);
    let chroma_frames = stream_frames(chroma);

    let colour = colour_frames(&luma_frames, &chroma_frames);
    let pair_stats = cut_pair_stats();
    let streams = [(luma, &luma_frames), (chroma, &chroma_frames)];
    for (plane, frames) in streams {
        check_stream_parity(&client, plane, frames, &colour, &pair_stats);
    }
}
