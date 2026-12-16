use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Context, ensure};

use super::colour_blocks::ColourMeasure;
use super::correlation::build_spatial_offset_lut;
use super::derived::DerivedValues;
use super::fold::{FoldSettings, NoiseFold, NoiseSettings, fold_history};
use super::history::{NOISE_WINDOW_LEN, ReadingHistory, WindowBounds};
use super::reading::READING_WORDS;
use super::select::{SELECT_CUBE_THREADS, SelectBatch};
use super::settings::{NoiseShape, ReadingSettings};
use super::slot::{ReadingScratch, ReadingViews, partials_words, queue_reading, records_words};
#[cfg(test)]
use super::snapshot::NoiseSnapshot;
use super::spatial::{RESULTS_PER_SLOT, noise_partials_slot_stride_bytes, run_noise_estimate};
use super::spectrum::{queue_spectrum, spectrum_batch, spectrum_cells_bytes};
use super::temporal::{
    MotionFieldShape,
    StatsSlots,
    run_temporal_noise_stats,
    temporal_stats_buf_bytes,
    temporal_stats_slot_stride_bytes,
};
use super::temporal_ring::{zero_temporal_stats_on_cut, zero_temporal_stats_slot};
use super::{FrameGeometry, WORD_BYTES};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError};

/// Threads in a workgroup that resolves a whole select batch, capped at 1024.
///
/// A device offering fewer than 1024 invocations per workgroup gets 256.
pub(crate) fn resolve_cube_threads(client: &GpuClient) -> u32 {
    let invocations = client.properties().max_workgroup_invocations;

    if invocations >= 1024 {
        1024
    } else {
        SELECT_CUBE_THREADS
    }
}

/// The NLM noise-floor tables held by a fixed noise state.
struct FixedOffsetTables {
    radius: u32,
    spatial: GpuBuffer,
    pilot: GpuBuffer,
}

impl FixedOffsetTables {
    fn from_host(client: &GpuClient, radius: u32, derived: DerivedValues) -> Result<Self, GpuError> {
        let spatial_entries = build_spatial_offset_lut(radius, 0.0, derived.noise_offset);
        let pilot_entries = build_spatial_offset_lut(radius, 0.0, derived.input_noise_offset);
        let spatial = client.upload(&spatial_entries)?;
        let pilot = client.upload(&pilot_entries)?;

        Ok(Self {
            radius,
            spatial,
            pilot,
        })
    }
}

/// The buffers one slot's band rms is built in.
pub(super) struct SpectrumScratch {
    pub(super) cells: GpuBuffer,
    pub(super) batch: SelectBatch,
}

pub(super) struct Measurement {
    pub(super) partials: Option<GpuBuffer>,
    pub(super) results: GpuBuffer,
    pub(super) stats: Option<GpuBuffer>,
    pub(super) readings: GpuBuffer,
    pub(super) scratch: Option<ReadingScratch>,
    pub(super) spectrum: Option<SpectrumScratch>,
    pub(super) fold: NoiseFold,
    pub(super) history: ReadingHistory,
    pub(super) recorded: AtomicU32,
}

/// The noise values every consumer reads and, when measured, the buffers one ring of frames is
/// measured in.
pub(crate) struct NoiseState {
    pub(super) client: GpuClient,
    pub(super) shape: NoiseShape,
    settings: NoiseSettings,
    cube_threads: u32,
    fixed_derived: GpuBuffer,
    fixed_tables: Option<FixedOffsetTables>,
    fixed_values: DerivedValues,
    pub(super) measurement: Option<Measurement>,
    pub(super) colour: Option<ColourMeasure>,
}

impl NoiseState {
    /// A state for `shape` whose derived buffer holds `initial` until the first fold.
    #[cfg(test)]
    pub(crate) fn new(
        client: &GpuClient,
        shape: NoiseShape,
        settings: NoiseSettings,
        initial: DerivedValues,
    ) -> Result<Self, GpuError> {
        let offset_tables = settings.fold.offset_tables;
        let mut state = Self::fixed(client, shape, initial, offset_tables)?;
        state.settings = settings;
        state.start_measuring()?;

        Ok(state)
    }

    /// A state that measures nothing and holds `derived`.
    ///
    /// With `offset_tables` it also holds the offset tables of that search radius, built from
    /// `derived` at a rho of 0. Every queue is a no-op, and a snapshot holds `derived` with no
    /// chains.
    pub(crate) fn fixed(
        client: &GpuClient,
        shape: NoiseShape,
        derived: DerivedValues,
        offset_tables: Option<u32>,
    ) -> Result<Self, GpuError> {
        let fixed_values = derived;
        let fixed_tables = offset_tables
            .map(|radius| FixedOffsetTables::from_host(client, radius, fixed_values))
            .transpose()?;
        let fold = FoldSettings {
            offset_tables,
            ..FoldSettings::default()
        };
        let settings = NoiseSettings {
            fold,
            ..NoiseSettings::default()
        };

        let derived_words = derived.to_words();
        let fixed_derived = client.upload(&derived_words)?;
        let cube_threads = resolve_cube_threads(client);

        Ok(Self {
            client: client.clone(),
            shape,
            settings,
            cube_threads,
            fixed_derived,
            fixed_tables,
            fixed_values,
            measurement: None,
            colour: None,
        })
    }

    /// Whether the state measures the noise rather than holding fixed values.
    pub(crate) fn is_measured(&self) -> bool {
        self.measurement.is_some()
    }

    /// Allocates the measurement buffers for the current settings, so the state measures the noise
    /// from its next queued slot.
    ///
    /// The derived buffer keeps its values until the first fold.
    pub(crate) fn start_measuring(&mut self) -> Result<(), GpuError> {
        let measurement = measurement_buffers(&self.client, self.shape, self.settings, self.fixed_values)?;
        self.measurement = Some(measurement);

        Ok(())
    }

    /// Replaces the derived values of a state that holds fixed values, and rebuilds its offset
    /// tables from them.
    ///
    /// # Panics
    ///
    /// Panics on a state that measures the noise.
    pub(crate) fn set_fixed(&mut self, derived: DerivedValues) -> Result<(), GpuError> {
        let measured = self.is_measured();
        assert!(!measured, "a measured noise state writes its own derived values");

        let derived_words = derived.to_words();
        self.fixed_derived = self.client.upload(&derived_words)?;
        self.fixed_values = derived;

        let radius = self.settings.fold.offset_tables;
        self.fixed_tables = radius
            .map(|radius| FixedOffsetTables::from_host(&self.client, radius, derived))
            .transpose()?;

        Ok(())
    }

    pub(crate) fn settings(&self) -> NoiseSettings {
        self.settings
    }

    /// Replaces the settings before the first queued slot.
    ///
    /// A new offset table radius rebuilds the tables from the last fixed derived values. A
    /// measured state allocates or drops the spectrum buffers to match, and rewrites the fold
    /// settings.
    pub(crate) fn set_settings(&mut self, settings: NoiseSettings) -> Result<(), GpuError> {
        let radius = settings.fold.offset_tables;
        let table_radius = self.fixed_tables.as_ref().map(|tables| tables.radius);

        if radius != table_radius {
            let fixed_values = self.fixed_values;
            self.fixed_tables = radius
                .map(|radius| FixedOffsetTables::from_host(&self.client, radius, fixed_values))
                .transpose()?;
        }

        self.settings = settings;

        let client = self.client.clone();
        let shape = self.shape;
        let fixed_values = self.fixed_values;
        let Some(measurement) = self.measurement.as_mut() else {
            return Ok(());
        };

        let reading = settings.reading;
        let has_spectrum = measurement.spectrum.is_some();
        let wants_spectrum = measures_spectrum(shape, reading);

        if wants_spectrum && !has_spectrum {
            measurement.spectrum = spectrum_scratch(&client, shape, reading)?;
        }

        if !wants_spectrum {
            measurement.spectrum = None;
        }

        measurement.fold = NoiseFold::new(
            &client,
            shape.width,
            shape.height,
            shape.channels,
            settings.fold,
            fixed_values,
        )?;

        Ok(())
    }

    /// The derived values every consumer reads.
    pub(crate) fn derived(&self) -> &GpuBuffer {
        match self.measurement.as_ref() {
            Some(measurement) => measurement.fold.derived(),
            None => &self.fixed_derived,
        }
    }

    /// The main pass's noise-floor table, one entry per search candidate, `None` without tables.
    pub(crate) fn spatial_offsets(&self) -> Option<&GpuBuffer> {
        match self.measurement.as_ref() {
            Some(measurement) => measurement.fold.spatial_offsets(),
            None => self.fixed_tables.as_ref().map(|tables| &tables.spatial),
        }
    }

    /// The NLM pilot's noise-floor table, one entry per search candidate, `None` without tables.
    pub(crate) fn pilot_offsets(&self) -> Option<&GpuBuffer> {
        match self.measurement.as_ref() {
            Some(measurement) => measurement.fold.pilot_offsets(),
            None => self.fixed_tables.as_ref().map(|tables| &tables.pilot),
        }
    }

    /// Queues the Immerkær estimate and the band rms for the frame in `slot` of `input`, and
    /// zeroes its temporal statistics.
    ///
    /// It reads a frame with no neighbour to difference against. A state that holds fixed values
    /// queues nothing.
    pub(crate) fn queue_lone_stats(&self, input: &GpuBuffer, slot: u32) -> Result<(), anyhow::Error> {
        let Some(measurement) = self.measurement.as_ref() else {
            return Ok(());
        };

        self.queue_spatial_stats(input, slot)?;

        let Some(stats_buf) = measurement.stats.as_ref() else {
            return Ok(());
        };

        let geometry = self.geometry();
        zero_temporal_stats_slot(
            &self.client,
            stats_buf,
            geometry,
            self.shape.channels,
            slot,
            self.shape.align,
        )
        .context("temporal noise stats zero failed")
    }

    /// Queues the Immerkær estimate and the band rms for the frame in `slot` of `input`.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_spatial_stats(&self, input: &GpuBuffer, slot: u32) -> Result<(), anyhow::Error> {
        let Some(measurement) = self.measurement.as_ref() else {
            return Ok(());
        };

        if let Some(partials) = self.partials_range(slot) {
            let geometry = self.geometry();
            let results = measurement.results.whole();
            run_noise_estimate(
                &self.client,
                input,
                partials,
                results,
                geometry,
                self.shape.channels,
                slot,
            )
            .context("noise estimate dispatch failed")?;
        }

        self.queue_spectrum(input, slot)?;

        Ok(())
    }

    /// Queues the band rms of the flattest quarter of the luma cells of the frame in `slot` of
    /// `input`, into the band words of the slot's reading, returning how many launches that took.
    ///
    /// A state with the frame spectrum off, which every chroma state is, or one that holds fixed
    /// values queues nothing.
    pub(crate) fn queue_spectrum(&self, input: &GpuBuffer, slot: u32) -> Result<u32, anyhow::Error> {
        let Some(measurement) = self.measurement.as_ref() else {
            return Ok(0);
        };

        let Some(spectrum) = measurement.spectrum.as_ref() else {
            return Ok(0);
        };

        let geometry = self.geometry();
        let cells = spectrum.cells.whole();
        let readings = measurement.readings.whole();
        let launches = queue_spectrum(
            &self.client,
            input,
            cells,
            readings,
            &spectrum.batch,
            geometry,
            slot,
            self.cube_threads,
        )
        .context("noise spectrum dispatch failed")?;

        Ok(launches)
    }

    /// Queues the stats of the frame in `slot` of `input` against the frame in `previous`, with no
    /// motion between the two.
    #[cfg(test)]
    pub(crate) fn queue_still_stats(
        &self,
        input: &GpuBuffer,
        slot: u32,
        previous: u32,
    ) -> Result<(), anyhow::Error> {
        self.queue_spatial_stats(input, slot)?;

        let still_vector = [0_i32; 2];
        let still_field = self.client.upload_read_only(&still_vector)?;
        let field = MotionFieldShape::STILL;
        self.queue_compensated_stats(input, slot, previous, &still_field, field)
    }

    /// Queues the temporal statistics of `slot` against `neighbour` shifted along `mv_field`.
    ///
    /// It overwrites the records of `slot` and runs no Immerkær pass. A state that holds fixed
    /// values or keeps no temporal stats queues nothing.
    pub(crate) fn queue_compensated_stats(
        &self,
        input: &GpuBuffer,
        slot: u32,
        neighbour: u32,
        mv_field: &GpuBuffer,
        field: MotionFieldShape,
    ) -> Result<(), anyhow::Error> {
        let Some(records) = self.records_range(slot) else {
            return Ok(());
        };

        let geometry = self.geometry();
        let slots = StatsSlots {
            new: slot,
            prev: neighbour,
        };
        run_temporal_noise_stats(
            &self.client,
            input,
            mv_field,
            records,
            geometry,
            self.shape.channels,
            field,
            slots,
        )
        .context("temporal noise stats dispatch failed")
    }

    /// Clears the temporal statistics of `slot` when word `cut_word` of `pair_stats` flags the
    /// pair they measured as straddling a scene cut, so the frame keeps no temporal sample.
    ///
    /// A state that holds fixed values or keeps no temporal stats queues nothing.
    pub(crate) fn queue_cut_gate(
        &self,
        slot: u32,
        pair_stats: &GpuBuffer,
        cut_word: u32,
    ) -> Result<(), anyhow::Error> {
        let Some(records) = self.records_range(slot) else {
            return Ok(());
        };

        zero_temporal_stats_on_cut(&self.client, records, pair_stats, cut_word)
            .context("temporal noise stats cut gate failed")
    }

    /// Queues the reading of the stats in `slot` into the slot's reading words, returning how many
    /// launches that took.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_reading(&self, slot: u32) -> Result<u32, anyhow::Error> {
        let Some(measurement) = self.measurement.as_ref() else {
            return Ok(0);
        };

        let Some(scratch) = measurement.scratch.as_ref() else {
            return Ok(0);
        };

        let Some(views) = self.reading_views(slot) else {
            return Ok(0);
        };

        let launches = queue_reading(&self.client, scratch, views, slot, self.cube_threads)
            .context("noise reading dispatch failed")?;

        Ok(launches)
    }

    /// Queues one fold of the recorded frames `bounds` names into the stream state, the derived
    /// values and the offset tables, in one launch.
    ///
    /// A state that pools colour cells also sums the same frames' cells and fits the grain model
    /// from them. A state that holds fixed values queues nothing.
    ///
    /// # Errors
    ///
    /// Returns an error when `bounds` reaches past the frames recorded since the last reset.
    pub(crate) fn queue_window_fold(&self, bounds: WindowBounds) -> Result<(), anyhow::Error> {
        self.queue_fold(bounds, None)
    }

    /// [Self::queue_window_fold] with `sigmas`, the scene reading's frame sigmas, in place of the
    /// active channels' chains in the derived values.
    pub(crate) fn queue_scene_fold(
        &self,
        bounds: WindowBounds,
        sigmas: [f32; 2],
    ) -> Result<(), anyhow::Error> {
        self.queue_fold(bounds, Some(sigmas))
    }

    fn queue_fold(&self, bounds: WindowBounds, scene_sigmas: Option<[f32; 2]>) -> Result<(), anyhow::Error> {
        let Some(measurement) = self.measurement.as_ref() else {
            return Ok(());
        };

        self.check_recorded(bounds)?;

        let frames = bounds.len();
        ensure!(
            frames <= NOISE_WINDOW_LEN,
            "a window of {frames} frames is past the {NOISE_WINDOW_LEN} a fold reads"
        );

        let capacity = measurement.history.capacity();
        ensure!(
            frames <= capacity,
            "a window of {frames} frames is past the {capacity} history slots"
        );

        fold_history(
            &self.client,
            &measurement.fold,
            &measurement.history,
            bounds,
            scene_sigmas,
        )
        .context("noise window fold dispatch failed")?;

        self.queue_colour_window(bounds)
            .context("noise colour window dispatch failed")?;

        Ok(())
    }

    /// Starts a new stream, so the next fold reads only frames recorded after this call.
    pub(crate) fn reset_stream(&self) {
        let Some(measurement) = self.measurement.as_ref() else {
            return;
        };

        measurement.recorded.store(0, Ordering::Relaxed);
    }

    /// Reads the stream state and the derived values back, waiting for every queued fold.
    ///
    /// A state that holds fixed values has no chains.
    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> Result<NoiseSnapshot, anyhow::Error> {
        let derived_words = self
            .client
            .read::<f32>(self.derived())
            .context("the derived values read back failed")?;
        let derived = DerivedValues::from_words(&derived_words);

        let Some(measurement) = self.measurement.as_ref() else {
            let snapshot = NoiseSnapshot {
                median: None,
                low: None,
                low_unboosted: None,
                temporal_only: None,
                rho: None,
                derived,
            };
            return Ok(snapshot);
        };

        let state = self
            .client
            .read::<f32>(measurement.fold.state())
            .context("the noise state read back failed")?;
        let snapshot = NoiseSnapshot::from_state(&state, derived);

        Ok(snapshot)
    }

    pub(super) fn records_range(&self, slot: u32) -> Option<BufferRange<'_>> {
        let measurement = self.measurement.as_ref()?;
        let stats_buf = measurement.stats.as_ref()?;
        let shape = self.shape;
        let stride = temporal_stats_slot_stride_bytes(shape.width, shape.height, shape.channels, shape.align);
        let offset = u64::from(slot) * stride;
        let bytes = records_words(self.geometry(), shape.channels) as u64 * WORD_BYTES;

        Some(stats_buf.range(offset, bytes))
    }

    fn partials_range(&self, slot: u32) -> Option<BufferRange<'_>> {
        let measurement = self.measurement.as_ref()?;
        let partials_buf = measurement.partials.as_ref()?;
        let shape = self.shape;
        let stride = noise_partials_slot_stride_bytes(shape.width, shape.height, shape.align);
        let offset = u64::from(slot) * stride;
        let bytes = partials_words(self.geometry()) as u64 * WORD_BYTES;

        Some(partials_buf.range(offset, bytes))
    }

    fn reading_views(&self, slot: u32) -> Option<ReadingViews<'_>> {
        let measurement = self.measurement.as_ref()?;
        let partials = self.partials_range(slot)?;

        Some(ReadingViews {
            partials,
            records: self.records_range(slot),
            readings: measurement.readings.whole(),
        })
    }

    fn geometry(&self) -> FrameGeometry {
        FrameGeometry {
            width: self.shape.width,
            height: self.shape.height,
        }
    }

    #[cfg(test)]
    pub(crate) fn read_history_frame(
        &self,
        frame: u32,
    ) -> (super::reading::ReadingRecord, [f32; RESULTS_PER_SLOT]) {
        let history = &self.measurement.as_ref().expect("noise is measured").history;
        let slot = (frame % history.capacity()) as usize;

        let records: Vec<f32> = self.client.read(history.records()).expect("read records");
        let reading_words = READING_WORDS as usize;
        let reading_start = slot * reading_words;
        let reading_end = reading_start + reading_words;
        let reading = super::reading::ReadingRecord::from_words(&records[reading_start..reading_end]);

        let results: Vec<f32> = self.client.read(history.results()).expect("read results");
        let results_start = slot * RESULTS_PER_SLOT;
        let mut sums = [0.0f32; RESULTS_PER_SLOT];
        sums.copy_from_slice(&results[results_start..results_start + RESULTS_PER_SLOT]);

        (reading, sums)
    }

    #[cfg(test)]
    pub(crate) fn set_reading_words_for_test(&mut self, readings: &[f32], sums: &[[f32; RESULTS_PER_SLOT]]) {
        let measurement = self.measurement.as_mut().expect("noise is measured");
        let flat_sums: Vec<f32> = sums.iter().flat_map(|row| row.iter().copied()).collect();
        measurement.readings = self.client.upload(readings).expect("upload test readings");
        measurement.results = self.client.upload(&flat_sums).expect("upload test results");
    }

    #[cfg(test)]
    pub(crate) fn read_history_bands(&self, frame: u32) -> Vec<f32> {
        let history = &self.measurement.as_ref().expect("noise is measured").history;
        let slot = (frame % history.capacity()) as usize;
        let records: Vec<f32> = self.client.read(history.records()).expect("read records");
        let start = slot * READING_WORDS as usize + super::reading::READING_BANDS as usize;
        let end = start + super::reading::SPECTRUM_BANDS as usize;

        records[start..end].to_vec()
    }

    #[cfg(test)]
    pub(crate) fn read_bands(&self, slot: u32) -> Vec<f32> {
        let measurement = self.measurement.as_ref().expect("noise is measured");
        let words: Vec<f32> = self.client.read(&measurement.readings).expect("read readings");
        let start = slot as usize * READING_WORDS as usize + super::reading::READING_BANDS as usize;
        let end = start + super::reading::SPECTRUM_BANDS as usize;

        words[start..end].to_vec()
    }

    #[cfg(test)]
    pub(crate) fn read_flat_cut(&self, slot: u32) -> f32 {
        let measurement = self.measurement.as_ref().expect("noise is measured");
        let words: Vec<f32> = self.client.read(&measurement.readings).expect("read readings");
        let index = slot as usize * READING_WORDS as usize + super::reading::READING_FLAT_CUT as usize;

        words[index]
    }

    #[cfg(test)]
    pub(crate) fn read_slot_stats(&self, slot: u32) -> (Vec<f32>, [f32; RESULTS_PER_SLOT], Vec<f32>) {
        let measurement = self.measurement.as_ref().expect("noise is measured");
        let partials = match measurement.partials.as_ref() {
            Some(partials_buf) => {
                let partials_all: Vec<f32> = self.client.read(partials_buf).expect("read partials");
                let partials_stride =
                    noise_partials_slot_stride_bytes(self.shape.width, self.shape.height, self.shape.align)
                        as usize
                        / size_of::<f32>();
                let partials_start = slot as usize * partials_stride;
                let partials_len = super::partials_len(self.shape.width, self.shape.height);
                partials_all[partials_start..partials_start + partials_len].to_vec()
            },
            None => Vec::new(),
        };

        let results_all: Vec<f32> = self.client.read(&measurement.results).expect("read results");
        let results_start = slot as usize * RESULTS_PER_SLOT;
        let mut sums = [0.0f32; RESULTS_PER_SLOT];
        sums.copy_from_slice(&results_all[results_start..results_start + RESULTS_PER_SLOT]);

        let records = match measurement.stats.as_ref() {
            Some(stats_buf) => {
                let all: Vec<f32> = self.client.read(stats_buf).expect("read stats");
                let stride = temporal_stats_slot_stride_bytes(
                    self.shape.width,
                    self.shape.height,
                    self.shape.channels,
                    self.shape.align,
                ) as usize
                    / size_of::<f32>();
                let start = slot as usize * stride;
                let (blocks_x, blocks_y) = super::temporal_stats_blocks(self.shape.width, self.shape.height);
                let blocks = (blocks_x * blocks_y) as usize;
                let len = blocks * super::temporal_stats_record_len(self.shape.channels) as usize;
                all[start..start + len].to_vec()
            },
            None => Vec::new(),
        };

        (partials, sums, records)
    }

    #[cfg(test)]
    pub(crate) fn has_spectrum(&self) -> bool {
        self.measurement
            .as_ref()
            .is_some_and(|measurement| measurement.spectrum.is_some())
    }

    #[cfg(test)]
    pub(crate) fn set_fixed_rho_for_test(&mut self, rho: f32) {
        let measured = self.is_measured();
        assert!(!measured, "a measured noise state's folds write its own tables");

        let noise_offset = self.fixed_values.noise_offset;
        let tables = self.fixed_tables.as_mut().expect("the state keeps offset tables");
        let entries = build_spatial_offset_lut(tables.radius, rho, noise_offset);

        tables.spatial = self.client.upload(&entries).expect("upload offset table");
    }

    #[cfg(test)]
    pub(crate) fn partials(&self) -> Option<&GpuBuffer> {
        self.measurement
            .as_ref()
            .expect("noise is measured")
            .partials
            .as_ref()
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> Option<&GpuBuffer> {
        self.measurement
            .as_ref()
            .expect("noise is measured")
            .stats
            .as_ref()
    }

    #[cfg(test)]
    pub(crate) fn buffers_for_test(&self) -> Vec<(&'static str, Option<&GpuBuffer>)> {
        fn push_batch<'a>(
            buffers: &mut Vec<(&'static str, Option<&'a GpuBuffer>)>,
            names: [&'static str; 3],
            batch: Option<&'a SelectBatch>,
        ) {
            buffers.push((names[0], batch.map(|b| &b.keys)));
            buffers.push((names[1], batch.map(|b| &b.tags)));
            buffers.push((names[2], batch.map(|b| &b.histogram)));
        }

        let measurement = self.measurement.as_ref().expect("noise is measured");
        let scratch = measurement.scratch.as_ref();
        let sample = scratch.and_then(|scratch| scratch.sample.as_ref());
        let mut buffers = vec![("noise readings", Some(&measurement.readings))];

        if !self.shape.scene_driven {
            push_batch(
                &mut buffers,
                [
                    "noise immerkaer keys",
                    "noise immerkaer tags",
                    "noise immerkaer histogram",
                ],
                scratch.map(|scratch| &scratch.immerkaer),
            );
        }

        if self.shape.temporal && !self.shape.scene_driven {
            buffers.push(("noise block values", sample.map(|s| &s.block_values)));
            buffers.push(("noise block flags", sample.map(|s| &s.block_flags)));
            push_batch(
                &mut buffers,
                ["noise sample keys", "noise sample tags", "noise sample histogram"],
                sample.map(|s| &s.batch),
            );
        }

        if self.shape.channels == 1 {
            let spectrum = measurement.spectrum.as_ref();
            buffers.push(("noise spectrum cells", spectrum.map(|s| &s.cells)));
            push_batch(
                &mut buffers,
                [
                    "noise spectrum keys",
                    "noise spectrum tags",
                    "noise spectrum histogram",
                ],
                spectrum.map(|s| &s.batch),
            );
        }

        buffers.push(("noise stream state", Some(measurement.fold.state())));
        buffers.push(("noise history records", Some(measurement.history.records())));
        buffers.push(("noise history results", Some(measurement.history.results())));

        buffers
    }
}

/// The measurement buffers of a state for `shape` built with `settings`.
fn measurement_buffers(
    client: &GpuClient,
    shape: NoiseShape,
    settings: NoiseSettings,
    initial: DerivedValues,
) -> Result<Measurement, GpuError> {
    let geometry = FrameGeometry {
        width: shape.width,
        height: shape.height,
    };
    let frames = u64::from(shape.frames);
    let partials = if !shape.scene_driven {
        let partials_stride = noise_partials_slot_stride_bytes(shape.width, shape.height, shape.align);
        let partials_bytes = (partials_stride * frames).max(WORD_BYTES);
        let partials = client.alloc(partials_bytes)?;
        Some(partials)
    } else {
        None
    };

    let results_len = shape.frames as usize * RESULTS_PER_SLOT;
    let results_zeros = vec![0.0_f32; results_len];
    let results = client.upload(&results_zeros)?;

    let stats = if shape.temporal && !shape.scene_driven {
        let stats_bytes = temporal_stats_buf_bytes(
            shape.width,
            shape.height,
            shape.channels,
            shape.frames,
            shape.align,
        ) as u64;
        let stats = client.alloc(stats_bytes.max(WORD_BYTES))?;
        Some(stats)
    } else {
        None
    };

    let readings_len = (shape.frames * READING_WORDS) as usize;
    let reading_zeros = vec![0.0_f32; readings_len];
    let readings = client.upload(&reading_zeros)?;

    let scratch = if !shape.scene_driven {
        let scratch = ReadingScratch::new(client, geometry, shape.channels, shape.temporal)?;
        Some(scratch)
    } else {
        None
    };
    let spectrum = spectrum_scratch(client, shape, settings.reading)?;
    let fold = NoiseFold::new(
        client,
        shape.width,
        shape.height,
        shape.channels,
        settings.fold,
        initial,
    )?;
    let history = ReadingHistory::new(client, shape.ring_radius)?;

    Ok(Measurement {
        partials,
        results,
        stats,
        readings,
        scratch,
        spectrum,
        fold,
        history,
        recorded: AtomicU32::new(0),
    })
}

/// Whether a state for `shape` built with `settings` reads the band rms, which only a luma plane
/// with the frame spectrum on does.
fn measures_spectrum(shape: NoiseShape, settings: ReadingSettings) -> bool {
    shape.channels == 1 && settings.frame_spectrum
}

/// The cell energies and the spectrum batch, when the state reads the band rms.
fn spectrum_scratch(
    client: &GpuClient,
    shape: NoiseShape,
    settings: ReadingSettings,
) -> Result<Option<SpectrumScratch>, GpuError> {
    if !measures_spectrum(shape, settings) {
        return Ok(None);
    }

    let geometry = FrameGeometry {
        width: shape.width,
        height: shape.height,
    };
    let cells_bytes = spectrum_cells_bytes(geometry);
    let cells = client.alloc(cells_bytes)?;
    let batch = spectrum_batch(client, geometry)?;

    Ok(Some(SpectrumScratch { cells, batch }))
}
