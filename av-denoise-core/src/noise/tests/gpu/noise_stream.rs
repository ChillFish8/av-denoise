use anyhow::ensure;

use super::device_align;
use crate::engine::Geometry;
use crate::engine::align::StorageAlign;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient};
use crate::motion::pass::kernels::STATS_CUT;
use crate::noise::colour::{ColourGrid, eight_bit_scale};
use crate::noise::derived::DerivedValues;
use crate::noise::fold::NoiseSettings;
use crate::noise::gpu::colour::{GpuCellFrame, GpuColourBlocks, GpuColourCells};
use crate::noise::gpu::colour_fit::GpuColourFit;
use crate::noise::gpu::fold::{GpuNoiseFold, fold_history};
use crate::noise::gpu::history::{GpuReadingHistory, record_reading};
use crate::noise::gpu::select::GpuSelectBatch;
use crate::noise::gpu::slot::{
    GpuReadingScratch,
    ReadingViews,
    partials_words,
    queue_reading,
    records_words,
};
use crate::noise::gpu::spatial::run_noise_estimate;
use crate::noise::gpu::spectrum::{queue_spectrum, spectrum_batch, spectrum_cells_bytes};
use crate::noise::gpu::temporal::{MotionFieldShape, StatsSlots, run_temporal_noise_stats};
use crate::noise::gpu::temporal_ring::{zero_temporal_stats_on_cut, zero_temporal_stats_slot};
use crate::noise::gpu::{FrameGeometry, WORD_BYTES};
use crate::noise::history::{NOISE_WINDOW_LEN, WindowBounds, history_capacity};
use crate::noise::reading::{READING_WORDS, ReadingRecord};
use crate::noise::snapshot::NoiseSnapshot;
use crate::noise::spatial::{RESULTS_PER_SLOT, noise_partials_slot_stride_bytes, partials_len};
use crate::noise::temporal::{
    temporal_stats_buf_bytes,
    temporal_stats_slot_len,
    temporal_stats_slot_stride_bytes,
};
use crate::noise::tests::frames::Plane;

/// The workgroup size the finishes of a test stream run on.
pub(super) const STREAM_THREADS: u32 = 1024;

/// The cell energies and the batch one slot's band rms is built in.
struct GpuSpectrum {
    /// The energies of every whole 8x8 cell.
    cells: GpuBuffer,
    /// Each whole cell's AC energy.
    batch: GpuSelectBatch,
}

/// The block means one stream pools colour cells from, and the cells and fit it pools into.
struct GpuColourMeasure {
    /// The block means of the newest frames.
    blocks: GpuColourBlocks,
    /// The grid of block means the stream's plane reads.
    grid: ColourGrid,
    /// The grain of every frame per colour cell, and the sums of the last window.
    cells: GpuColourCells,
    /// The grain model fitted from the last window.
    fit: GpuColourFit,
    /// The factor from a normalised residual to the 8-bit scale.
    grain_scale: f32,
}

/// A rust-gpu twin of [NoiseState](crate::noise::state::NoiseState), which measures one plane's
/// frames over a ring of slots, records each reading and folds the window.
///
/// It always keeps temporal stats. Each step queues its launches in the order the CubeCL state
/// queues them.
pub(super) struct GpuNoiseStream {
    client: GpuClient,
    /// The plane every frame covers.
    plane: Plane,
    /// The frames the input ring holds.
    frames: u32,
    /// The alignment each ring slot of the stats starts on.
    align: StorageAlign,
    /// The workgroup size the finishes run on.
    cube_threads: u32,
    /// The input ring last uploaded.
    input: GpuBuffer,
    /// One zero vector, which reads a pair of frames as held still.
    still_field: GpuBuffer,
    /// The first stage of each slot's Immerkær estimate, one padded region per slot.
    partials: GpuBuffer,
    /// The per-channel Immerkær totals, one row per slot.
    results: GpuBuffer,
    /// The temporal residual statistics, one padded region per slot.
    stats: GpuBuffer,
    /// One reading per slot.
    readings: GpuBuffer,
    /// The batches and block scratch each reading is built in.
    scratch: GpuReadingScratch,
    /// The band rms scratch, on a luma stream with the frame spectrum on.
    spectrum: Option<GpuSpectrum>,
    /// The readings of the latest stream frames.
    history: GpuReadingHistory,
    /// The fold settings, the stream state, the derived values and the offset tables.
    fold: GpuNoiseFold,
    /// The colour cells each reading pools into, once the stream measures colour.
    colour: Option<GpuColourMeasure>,
    /// The stream frames recorded since the last reset.
    recorded: u32,
}

impl GpuNoiseStream {
    /// A stream over a ring of `frames` frames of `plane`, whose derived values start at their
    /// defaults.
    pub(super) fn new(
        client: &GpuClient,
        plane: Plane,
        frames: u32,
        settings: NoiseSettings,
        cube_threads: u32,
    ) -> Result<Self, anyhow::Error> {
        let align = device_align(client);
        let geometry = frame_geometry(plane);
        let (width, height, channels) = (plane.width, plane.height, plane.channels);

        let ring_zeroes = vec![0.0_f32; plane.frame_len() * frames as usize];
        let still_vector = [0_i32; 2];
        let partials_stride = noise_partials_slot_stride_bytes(width, height, align);
        let partials_bytes = partials_stride * u64::from(frames);
        let results_zeroes = vec![0.0_f32; frames as usize * RESULTS_PER_SLOT];
        let stats_bytes = temporal_stats_buf_bytes(width, height, channels, frames, align) as u64;
        let reading_zeroes = vec![0.0_f32; (frames * READING_WORDS) as usize];

        let scratch = GpuReadingScratch::new(client, geometry, channels, true)?;
        let spectrum = if channels == 1 && settings.reading.frame_spectrum {
            let cells_bytes = spectrum_cells_bytes(geometry);
            let spectrum = GpuSpectrum {
                cells: client.alloc(cells_bytes)?,
                batch: spectrum_batch(client, geometry)?,
            };
            Some(spectrum)
        } else {
            None
        };

        let ring_radius = frames / 2;
        let history = GpuReadingHistory::new(client, ring_radius)?;
        let initial = DerivedValues::default();
        let fold = GpuNoiseFold::new(client, width, height, channels, settings.fold, initial)?;

        let stream = GpuNoiseStream {
            client: client.clone(),
            plane,
            frames,
            align,
            cube_threads,
            input: client.upload(&ring_zeroes)?,
            still_field: client.upload(&still_vector)?,
            partials: client.alloc(partials_bytes)?,
            results: client.upload(&results_zeroes)?,
            stats: client.alloc(stats_bytes)?,
            readings: client.upload(&reading_zeroes)?,
            scratch,
            spectrum,
            history,
            fold,
            colour: None,
            recorded: 0,
        };

        Ok(stream)
    }

    pub(super) fn plane(&self) -> Plane {
        self.plane
    }

    pub(super) fn client(&self) -> &GpuClient {
        &self.client
    }

    /// Pools each reading's blocks into colour cells from the next reading on, with the block
    /// means of `geometry` frames on `grid`.
    ///
    /// Gray frames have no block means, so the stream then pools nothing.
    pub(super) fn measure_colour(
        &mut self,
        geometry: Geometry,
        grid: ColourGrid,
    ) -> Result<(), anyhow::Error> {
        let blocks = GpuColourBlocks::new(&self.client, geometry, 0)?;
        let Some(blocks) = blocks else {
            return Ok(());
        };

        let channels = self.plane.channels;
        let luma = grid == ColourGrid::Luma;
        let capacity = history_capacity(self.frames / 2);
        let format = geometry.input;
        let grain_scale = format.max_value() * eight_bit_scale(format);

        let measure = GpuColourMeasure {
            blocks,
            grid,
            cells: GpuColourCells::new(&self.client, channels, luma, capacity)?,
            fit: GpuColourFit::new(&self.client, channels, luma)?,
            grain_scale,
        };
        self.colour = Some(measure);

        Ok(())
    }

    /// Uploads `ring` as the input ring every later step reads.
    pub(super) fn upload_input(&mut self, ring: &[f32]) -> Result<(), anyhow::Error> {
        self.input = self.client.upload_read_only(ring)?;
        Ok(())
    }

    /// Queues the measure of stream frame `frame`'s block means from its `planes`, luma first.
    ///
    /// A stream that pools no colour cells queues nothing.
    pub(super) fn queue_colour_means(
        &self,
        planes: [&GpuBuffer; 3],
        frame: u32,
    ) -> Result<(), anyhow::Error> {
        let Some(colour) = self.colour.as_ref() else {
            return Ok(());
        };

        colour.blocks.queue(&self.client, planes, frame)?;
        Ok(())
    }

    /// Queues the Immerkær estimate and the band rms of the frame in `slot`, and zeroes its
    /// temporal statistics.
    pub(super) fn queue_lone_stats(&self, slot: u32) -> Result<(), anyhow::Error> {
        self.queue_spatial_stats(slot)?;

        let geometry = frame_geometry(self.plane);
        let channels = self.plane.channels;
        zero_temporal_stats_slot(&self.client, &self.stats, geometry, channels, slot, self.align)?;

        Ok(())
    }

    /// Queues the Immerkær estimate and the band rms of the frame in `slot`.
    pub(super) fn queue_spatial_stats(&self, slot: u32) -> Result<(), anyhow::Error> {
        let geometry = frame_geometry(self.plane);
        let partials = self.partials_view(slot);
        let results = self.results.whole();
        let channels = self.plane.channels;
        run_noise_estimate(
            &self.client,
            &self.input,
            partials,
            results,
            geometry,
            channels,
            slot,
        )?;

        let Some(spectrum) = self.spectrum.as_ref() else {
            return Ok(());
        };

        let cells = spectrum.cells.whole();
        let readings = self.readings.whole();
        let batch = &spectrum.batch;
        let threads = self.cube_threads;
        queue_spectrum(
            &self.client,
            &self.input,
            cells,
            readings,
            batch,
            geometry,
            slot,
            threads,
        )?;

        Ok(())
    }

    /// Queues the stats of the frame in `slot` against the frame in `previous`, with no motion
    /// between the two.
    pub(super) fn queue_still_stats(&self, slot: u32, previous: u32) -> Result<(), anyhow::Error> {
        self.queue_spatial_stats(slot)?;

        let geometry = frame_geometry(self.plane);
        let records = self.records_view(slot);
        let channels = self.plane.channels;
        let field = MotionFieldShape::STILL;
        let slots = StatsSlots {
            new: slot,
            prev: previous,
        };
        let input = &self.input;
        let still = &self.still_field;
        run_temporal_noise_stats(
            &self.client,
            input,
            still,
            records,
            geometry,
            channels,
            field,
            slots,
        )?;

        Ok(())
    }

    /// Clears the temporal statistics of `slot` when the cut word of `pair_stats` flags the pair
    /// they measured as straddling a scene cut.
    pub(super) fn queue_cut_gate(&self, slot: u32, pair_stats: &GpuBuffer) -> Result<(), anyhow::Error> {
        let records = self.records_view(slot);
        zero_temporal_stats_on_cut(&self.client, records, pair_stats, STATS_CUT)?;

        Ok(())
    }

    /// Queues the reading of the stats in `slot` into the slot's reading.
    pub(super) fn queue_reading(&self, slot: u32) -> Result<(), anyhow::Error> {
        let views = ReadingViews {
            partials: self.partials_view(slot),
            records: Some(self.records_view(slot)),
            readings: self.readings.whole(),
        };
        queue_reading(&self.client, &self.scratch, views, slot, self.cube_threads)?;

        Ok(())
    }

    /// Queues the pooling of the stats in `slot`, read as stream frame `frame`, into that frame's
    /// colour cells.
    ///
    /// A stream that pools no colour cells queues nothing.
    ///
    /// # Errors
    ///
    /// Returns an error when the block means of `frame` are not held.
    pub(super) fn queue_colour_cells(&self, slot: u32, frame: u32) -> Result<(), anyhow::Error> {
        let Some(colour) = self.colour.as_ref() else {
            return Ok(());
        };

        let means = colour.blocks.read(colour.grid, frame);
        let Some(means) = means else {
            anyhow::bail!("the block colour of stream frame {frame} is not held");
        };

        let input = GpuCellFrame {
            records: self.records_view(slot),
            means,
            width: self.plane.width,
            height: self.plane.height,
            grain_scale: colour.grain_scale,
        };
        colour.cells.queue_frame(&self.client, &input, frame)?;

        Ok(())
    }

    /// Queues the copy of `slot`'s reading into the history slot of stream frame `frame`, which
    /// then counts every frame up to `frame` as recorded.
    pub(super) fn record_reading(&mut self, slot: u32, frame: u32) -> Result<(), anyhow::Error> {
        let readings = &self.readings;
        let results = &self.results;
        record_reading(&self.client, readings, results, &self.history, slot, frame)?;

        let count = frame + 1;
        self.recorded = self.recorded.max(count);

        Ok(())
    }

    /// The stream frames recorded since the last reset.
    pub(super) fn stream_frame_count(&self) -> u32 {
        self.recorded
    }

    /// Queues one fold of the recorded frames `bounds` names, then the window's colour sums and
    /// their grain model.
    ///
    /// # Errors
    ///
    /// Returns an error when `bounds` reaches past the frames recorded since the last reset, or
    /// holds more frames than a fold reads.
    pub(super) fn queue_window_fold(&self, bounds: WindowBounds) -> Result<(), anyhow::Error> {
        let recorded = self.recorded;
        let last = bounds.last();
        ensure!(
            last < recorded,
            "the window reaches frame {last} of the {recorded} recorded since the reset"
        );

        let frames = bounds.len();
        let capacity = self.history.capacity();
        ensure!(
            frames <= NOISE_WINDOW_LEN,
            "a window of {frames} frames is past the {NOISE_WINDOW_LEN} a fold reads"
        );
        ensure!(
            frames <= capacity,
            "a window of {frames} frames is past the {capacity} history slots"
        );

        fold_history(&self.client, &self.fold, &self.history, bounds, None)?;

        let Some(colour) = self.colour.as_ref() else {
            return Ok(());
        };

        colour.cells.queue_window(&self.client, bounds)?;
        let window = colour.cells.window();
        colour.fit.queue(&self.client, window)?;

        Ok(())
    }

    /// Starts a new stream, so the next fold reads only frames recorded after this call.
    pub(super) fn reset_stream(&mut self) {
        self.recorded = 0;
    }

    /// The last window's colour sums, `None` for a stream that pools no colour cells.
    pub(super) fn colour_window(&self) -> Option<&GpuBuffer> {
        let colour = self.colour.as_ref();
        colour.map(|colour| colour.cells.window())
    }

    pub(super) fn read_reading_words(&self, slot: u32) -> Vec<f32> {
        let readings = self.read_words(&self.readings);
        let start = (slot * READING_WORDS) as usize;
        let end = start + READING_WORDS as usize;

        readings[start..end].to_vec()
    }

    /// The energies of every cell of the latest spectrum, on a stream that reads one.
    pub(super) fn read_spectrum_cells(&self) -> Option<Vec<f32>> {
        let spectrum = self.spectrum.as_ref()?;
        let cells = self.read_words(&spectrum.cells);

        Some(cells)
    }

    pub(super) fn read_reading(&self, slot: u32) -> ReadingRecord {
        let words = self.read_reading_words(slot);
        ReadingRecord::from_words(&words)
    }

    pub(super) fn read_block_flags(&self) -> Vec<u32> {
        let sample = self.scratch.sample().expect("the stream keeps temporal stats");
        let block_flags = sample.block_flags();
        let flags = self.client.read(block_flags);

        flags.expect("the block flags read back")
    }

    /// Reads the partials, the Immerkær abs sums and the records of `slot` back.
    pub(super) fn read_slot_stats(&self, slot: u32) -> (Vec<f32>, [f32; RESULTS_PER_SLOT], Vec<f32>) {
        let (width, height, channels) = (self.plane.width, self.plane.height, self.plane.channels);

        let partials = self.read_words(&self.partials);
        let partials_stride = noise_partials_slot_stride_bytes(width, height, self.align);
        let partials_start = slot as usize * partials_stride as usize / size_of::<f32>();
        let partials_end = partials_start + partials_len(width, height);

        let results = self.read_words(&self.results);
        let results_start = slot as usize * RESULTS_PER_SLOT;
        let results_end = results_start + RESULTS_PER_SLOT;
        let mut sums = [0.0_f32; RESULTS_PER_SLOT];
        sums.copy_from_slice(&results[results_start..results_end]);

        let records = self.read_words(&self.stats);
        let records_stride = temporal_stats_slot_stride_bytes(width, height, channels, self.align);
        let records_start = slot as usize * records_stride as usize / size_of::<f32>();
        let records_end = records_start + temporal_stats_slot_len(width, height, channels);

        let slot_partials = partials[partials_start..partials_end].to_vec();
        let slot_records = records[records_start..records_end].to_vec();

        (slot_partials, sums, slot_records)
    }

    pub(super) fn read_fold_state(&self) -> Vec<f32> {
        let state = self.fold.state();
        self.read_words(state)
    }

    pub(super) fn read_derived_words(&self) -> Vec<f32> {
        let derived = self.fold.derived();
        self.read_words(derived)
    }

    /// The spatial offset table, then the pilot offset table, empty without tables.
    pub(super) fn read_offset_tables(&self) -> Vec<f32> {
        let spatial = self.fold.spatial_offsets();
        let pilot = self.fold.pilot_offsets();
        let (Some(spatial), Some(pilot)) = (spatial, pilot) else {
            return Vec::new();
        };

        let mut words = self.read_words(spatial);
        let pilot_words = self.read_words(pilot);
        words.extend(pilot_words);

        words
    }

    /// The colour window's sums, then the fit's table, then its gains, empty without colour cells.
    pub(super) fn read_colour_words(&self) -> Vec<f32> {
        let Some(colour) = self.colour.as_ref() else {
            return Vec::new();
        };

        let window = colour.cells.window();
        let table = colour.fit.table();
        let gains = colour.fit.gains();

        let mut words = self.read_words(window);
        let table_words = self.read_words(table);
        let gain_words = self.read_words(gains);
        words.extend(table_words);
        words.extend(gain_words);

        words
    }

    /// Reads the stream state and the derived values back.
    pub(super) fn snapshot(&self) -> NoiseSnapshot {
        let state = self.read_fold_state();
        let derived_words = self.read_derived_words();
        let derived = DerivedValues::from_words(&derived_words);

        NoiseSnapshot::from_state(&state, derived)
    }

    /// Waits for every queued launch.
    pub(super) fn sync(&self) {
        self.client.sync().expect("the device syncs");
    }

    fn read_words(&self, buffer: &GpuBuffer) -> Vec<f32> {
        let words = self.client.read(buffer);
        words.expect("the buffer reads back")
    }

    /// The partials of `slot`.
    fn partials_view(&self, slot: u32) -> BufferRange<'_> {
        let geometry = frame_geometry(self.plane);
        let stride = noise_partials_slot_stride_bytes(geometry.width, geometry.height, self.align);
        let offset = u64::from(slot) * stride;
        let bytes = partials_words(geometry) as u64 * WORD_BYTES;

        self.partials.range(offset, bytes)
    }

    /// The temporal stats records of `slot`.
    fn records_view(&self, slot: u32) -> BufferRange<'_> {
        let geometry = frame_geometry(self.plane);
        let channels = self.plane.channels;
        let stride = temporal_stats_slot_stride_bytes(geometry.width, geometry.height, channels, self.align);
        let offset = u64::from(slot) * stride;
        let bytes = records_words(geometry, channels) as u64 * WORD_BYTES;

        self.stats.range(offset, bytes)
    }
}

/// The frame geometry of `plane`.
fn frame_geometry(plane: Plane) -> FrameGeometry {
    FrameGeometry {
        width: plane.width,
        height: plane.height,
    }
}
