use anyhow::Context;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::NOISE_BLOCK_1D;
use super::kernels::{
    SPECTRUM_CELL_WORDS,
    SPECTRUM_CUBE_CELLS,
    SPECTRUM_CUBE_THREADS,
    noise_block_accept,
    noise_block_derive,
    noise_curve_bins,
    noise_sample_finish,
    noise_spectrum_cells,
    noise_spectrum_finish,
    spectrum_cells,
};
use super::reading::READING_WORDS;
use super::select::{SELECT_CUBE_THREADS, SelectBatch, batch_args, resolve_cube_threads};
use super::spatial::{
    NoiseCtx,
    immerkaer_sigma_scale,
    noise_partials_slot_view,
    partials_len,
    run_noise_estimate,
};
use super::state::{BLOCK_FIELDS, NoiseState, block_count, cube_count, spectrum_lanes};
use super::temporal::{
    StatsMotion,
    TemporalStatsCtx,
    run_temporal_noise_stats,
    temporal_stats_slot_len,
    temporal_stats_slot_view,
    zero_temporal_stats_on_cut,
    zero_temporal_stats_slot,
};
use crate::tune::gpu::bind;

impl NoiseState {
    /// Queues the Immerkær estimate, the band rms and the temporal statistics for the frame in
    /// `slot` of `input`.
    ///
    /// `previous` is the slot the residual is taken against. `None`, for a stream's first frame,
    /// zeroes the record. A state that holds fixed values queues nothing.
    pub(crate) fn queue_stats(
        &self,
        input: &Handle,
        slot: u32,
        previous: Option<u32>,
    ) -> Result<(), anyhow::Error> {
        let Some(measurement) = self.measurement.as_ref() else {
            return Ok(());
        };

        self.queue_immerkaer(input, slot)?;
        self.queue_spectrum(input, slot);

        let Some(stats_buf) = measurement.stats.as_ref() else {
            return Ok(());
        };

        let shape = self.shape;
        let Some(slot_prev) = previous else {
            zero_temporal_stats_slot(
                &self.client,
                stats_buf,
                shape.width,
                shape.height,
                shape.channels,
                slot,
                shape.align,
            );
            return Ok(());
        };

        self.queue_temporal_stats(input, stats_buf, slot, slot_prev, None)
    }

    /// Queues the Immerkær estimate and the band rms for the frame in `slot` of `input`.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_spatial_stats(&self, input: &Handle, slot: u32) -> Result<(), anyhow::Error> {
        if self.measurement.is_none() {
            return Ok(());
        }

        self.queue_immerkaer(input, slot)?;
        self.queue_spectrum(input, slot);

        Ok(())
    }

    /// Queues the band rms of the flattest quarter of the luma cells of the frame in `slot` of
    /// `input`, into the band words of the slot's reading, returning how many launches that took.
    ///
    /// It runs the cell transform, the spectrum batch and the finish in 5 launches. A state with the
    /// frame spectrum off, which every chroma state is, or one that holds fixed values queues
    /// nothing.
    pub(crate) fn queue_spectrum(&self, input: &Handle, slot: u32) -> u32 {
        let Some(measurement) = self.measurement.as_ref() else {
            return 0;
        };

        let Some(spectrum) = measurement.spectrum.as_ref() else {
            return 0;
        };

        let shape = self.shape;
        let cells = spectrum_cells(shape.width, shape.height);
        let lanes = spectrum_lanes(shape);
        let grid = lanes.div_ceil(SPECTRUM_CUBE_CELLS);
        let input_len = (shape.frames * shape.height * shape.width * shape.channels) as usize;
        let cells_len = (lanes * SPECTRUM_CELL_WORDS) as usize;
        let batch = &spectrum.batch;
        let batch_len = lanes as usize;
        let clear = clear_args(batch);

        unsafe {
            noise_spectrum_cells::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(SPECTRUM_CUBE_THREADS),
                BufferArg::from_raw_parts(input.clone(), input_len),
                bind(&spectrum.cells, cells_len),
                bind(batch.keys(), batch_len),
                bind(batch.tags(), batch_len),
                clear.histogram,
                clear.state,
                slot,
                shape.width,
                shape.height,
                shape.channels,
            );
        }

        let passes = batch.queue(&self.client);
        let threads = resolve_cube_threads(&self.client);
        let spectrum_args = batch_args(batch);
        let readings_len = (shape.frames * READING_WORDS) as usize;

        unsafe {
            noise_spectrum_finish::launch_unchecked(
                &self.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(threads),
                bind(&spectrum.cells, cells_len),
                spectrum_args.histogram,
                spectrum_args.state,
                spectrum_args.queries,
                spectrum_args.tag_ranges,
                bind(&measurement.readings, readings_len),
                slot,
                cells,
                threads,
            );
        }

        passes + 2
    }

    /// Queues the temporal statistics of `slot` against `neighbour` shifted along `motion`.
    ///
    /// It overwrites the records of `slot` and runs no Immerkær pass. A state that holds fixed
    /// values or keeps no temporal stats queues nothing.
    pub(crate) fn queue_compensated_stats(
        &self,
        input: &Handle,
        slot: u32,
        neighbour: u32,
        motion: StatsMotion<'_>,
    ) -> Result<(), anyhow::Error> {
        let Some(measurement) = self.measurement.as_ref() else {
            return Ok(());
        };

        let Some(stats_buf) = measurement.stats.as_ref() else {
            return Ok(());
        };

        self.queue_temporal_stats(input, stats_buf, slot, neighbour, Some(motion))
    }

    /// Clears the temporal statistics of `slot` when word `cut_word` of `pair_stats` flags the pair
    /// they measured as straddling a scene cut, so the frame keeps no temporal sample.
    ///
    /// A state that holds fixed values or keeps no temporal stats queues nothing.
    pub(crate) fn queue_cut_gate(&self, slot: u32, pair_stats: &Handle, cut_word: u32) {
        let Some(measurement) = self.measurement.as_ref() else {
            return;
        };

        let Some(stats_buf) = measurement.stats.as_ref() else {
            return;
        };

        let shape = self.shape;
        let records = temporal_stats_slot_view(
            stats_buf,
            shape.width,
            shape.height,
            shape.channels,
            shape.frames,
            slot,
            shape.align,
        );
        let records_len = temporal_stats_slot_len(shape.width, shape.height, shape.channels);

        zero_temporal_stats_on_cut(&self.client, records, records_len as u32, pair_stats, cut_word);
    }

    fn queue_temporal_stats(
        &self,
        input: &Handle,
        stats_buf: &Handle,
        slot: u32,
        slot_prev: u32,
        motion: Option<StatsMotion<'_>>,
    ) -> Result<(), anyhow::Error> {
        let shape = self.shape;
        let stats_ctx = TemporalStatsCtx {
            width: shape.width,
            height: shape.height,
            channels: shape.channels,
            frame_count: shape.frames,
            slot_new: slot,
            slot_prev,
            input_buf: input,
            stats_buf,
            align: shape.align,
            motion,
        };
        let luma_fields = self.settings.reading.luma_fields;

        run_temporal_noise_stats(&self.client, &stats_ctx, luma_fields)
            .context("temporal noise stats dispatch failed")
    }

    fn queue_immerkaer(&self, input: &Handle, slot: u32) -> Result<(), anyhow::Error> {
        let measurement = self.measurement();
        let shape = self.shape;
        let partials_slot = self.partials_slot(slot);

        let noise_ctx = NoiseCtx {
            width: shape.width,
            height: shape.height,
            channels: shape.channels,
            frame_count: shape.frames,
            frame: slot,
            slot,
            input_buf: input,
            partials_buf: &partials_slot,
            results_buf: &measurement.results,
        };

        run_noise_estimate(&self.client, &noise_ctx).context("noise estimate dispatch failed")
    }
}

impl NoiseState {
    /// Queues the reading of the stats in `slot` into the slot's reading words, returning how many
    /// launches that took.
    ///
    /// With temporal stats that is block derive, the immerkaer batch, block accept, the sample batch
    /// and the finish, 9 launches. The luma quarter fields add curve bins and the curve batch before
    /// the finish, 13 launches. Without temporal stats it is block derive, the immerkaer batch and
    /// the finish, 5 launches. A state that holds fixed values queues nothing.
    pub(crate) fn queue_reading(&self, slot: u32) -> Result<u32, anyhow::Error> {
        let stages = [
            self.queue_block_derive(slot),
            self.queue_immerkaer_batch(),
            self.queue_block_accept(slot),
            self.queue_sample_batch(),
            self.queue_curve_bins(slot),
            self.queue_curve_batch(),
            self.queue_sample_finish(slot),
        ];

        Ok(stages.iter().sum())
    }

    /// Queues the Immerkær cube lanes, with temporal stats every block's derived values, and the
    /// clear of every batch.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_block_derive(&self, slot: u32) -> u32 {
        let Some(measurement) = self.measurement.as_ref() else {
            return 0;
        };

        let shape = self.shape;
        let cubes = cube_count(shape);
        let blocks = if shape.temporal { block_count(shape) } else { 0 };
        let threads = cubes.max(blocks);
        let grid = threads.div_ceil(NOISE_BLOCK_1D);
        let batch = &measurement.immerkaer_batch;
        let batch_len = batch.len() as usize;
        let (partials, partials_words) = self.partials_view(slot);
        let block_args = self.block_args(slot, &partials, partials_words);
        let immerkaer_clear = clear_args(batch);
        let sample = self.sample_batch().unwrap_or(batch);
        let sample_clear = clear_args(sample);
        let curve = measurement.curve.as_ref().unwrap_or(batch);
        let curve_clear = clear_args(curve);
        let scale = immerkaer_sigma_scale();

        // A batch the reading leaves out is never touched, so the immerkaer batch stands in for it.
        unsafe {
            noise_block_derive::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(NOISE_BLOCK_1D),
                BufferArg::from_raw_parts(partials, partials_words),
                block_args.records,
                block_args.values,
                block_args.flags,
                bind(batch.keys(), batch_len),
                bind(batch.tags(), batch_len),
                immerkaer_clear.histogram,
                immerkaer_clear.state,
                sample_clear.histogram,
                sample_clear.state,
                curve_clear.histogram,
                curve_clear.state,
                scale,
                shape.width,
                shape.height,
                shape.channels,
                shape.temporal,
                measurement.curve.is_some(),
                batch.tag_count(),
                batch.query_count(),
            );
        }

        1
    }

    /// Queues the immerkaer batch's three histogram passes.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_immerkaer_batch(&self) -> u32 {
        let Some(measurement) = self.measurement.as_ref() else {
            return 0;
        };

        measurement.immerkaer_batch.queue(&self.client)
    }

    /// Queues the outlier ceiling and the sample batch's lanes, with temporal stats.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_block_accept(&self, slot: u32) -> u32 {
        let Some(measurement) = self.measurement.as_ref() else {
            return 0;
        };

        let Some(sample) = measurement.sample.as_ref() else {
            return 0;
        };

        let shape = self.shape;
        let blocks = block_count(shape);
        let grid = blocks.div_ceil(SELECT_CUBE_THREADS);
        let reference = &measurement.immerkaer_batch;
        let reference_args = batch_args(reference);
        let (records, records_len) = self.records_view(slot).expect("a sample implies temporal stats");
        let values_len = (blocks * BLOCK_FIELDS) as usize;
        let batch_len = sample.batch.len() as usize;
        let luma_fields = self.settings.reading.luma_fields;

        unsafe {
            noise_block_accept::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(SELECT_CUBE_THREADS),
                BufferArg::from_raw_parts(records, records_len),
                bind(&sample.block_values, values_len),
                bind(&sample.block_flags, blocks as usize),
                reference_args.histogram,
                reference_args.state,
                reference_args.queries,
                reference_args.tag_ranges,
                bind(sample.batch.keys(), batch_len),
                bind(sample.batch.tags(), batch_len),
                shape.width,
                shape.height,
                shape.channels,
                luma_fields,
                reference.tag_count(),
                reference.query_count(),
            );
        }

        1
    }

    /// Queues the sample batch's three histogram passes, with temporal stats.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_sample_batch(&self) -> u32 {
        let Some(measurement) = self.measurement.as_ref() else {
            return 0;
        };

        let Some(sample) = measurement.sample.as_ref() else {
            return 0;
        };

        sample.batch.queue(&self.client)
    }

    /// Queues the curve batch's quarter lanes, with a curve batch.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_curve_bins(&self, slot: u32) -> u32 {
        let Some(measurement) = self.measurement.as_ref() else {
            return 0;
        };

        let (Some(sample), Some(curve)) = (measurement.sample.as_ref(), measurement.curve.as_ref()) else {
            return 0;
        };

        let shape = self.shape;
        let blocks = block_count(shape);
        let quarters = curve.len();
        let grid = quarters.div_ceil(SELECT_CUBE_THREADS);
        let sample_args = batch_args(&sample.batch);
        let (records, records_len) = self.records_view(slot).expect("a curve implies temporal stats");
        let curve_len = quarters as usize;

        unsafe {
            noise_curve_bins::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(SELECT_CUBE_THREADS),
                BufferArg::from_raw_parts(records, records_len),
                bind(&sample.block_flags, blocks as usize),
                sample_args.histogram,
                sample_args.state,
                sample_args.queries,
                sample_args.tag_ranges,
                bind(curve.keys(), curve_len),
                bind(curve.tags(), curve_len),
                shape.width,
                shape.height,
                shape.channels,
            );
        }

        1
    }

    /// Queues the curve batch's three histogram passes, with a curve batch.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_curve_batch(&self) -> u32 {
        let Some(measurement) = self.measurement.as_ref() else {
            return 0;
        };

        let Some(curve) = measurement.curve.as_ref() else {
            return 0;
        };

        curve.queue(&self.client)
    }

    /// Queues the finish, which writes the reading of `slot`.
    ///
    /// A state that holds fixed values queues nothing.
    pub(crate) fn queue_sample_finish(&self, slot: u32) -> u32 {
        let Some(measurement) = self.measurement.as_ref() else {
            return 0;
        };

        let shape = self.shape;
        let threads = resolve_cube_threads(&self.client);
        let immerkaer = &measurement.immerkaer_batch;
        let sample = self.sample_batch().unwrap_or(immerkaer);
        let curve = measurement.curve.as_ref().unwrap_or(immerkaer);
        let immerkaer_args = batch_args(immerkaer);
        let sample_args = batch_args(sample);
        let curve_args = batch_args(curve);
        let blocks = block_count(shape) as f32;
        let readings_len = (shape.frames * READING_WORDS) as usize;

        // A batch the reading leaves out is never touched, so the immerkaer batch stands in for it.
        unsafe {
            noise_sample_finish::launch_unchecked(
                &self.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(threads),
                immerkaer_args.histogram,
                immerkaer_args.state,
                immerkaer_args.queries,
                immerkaer_args.tag_ranges,
                sample_args.histogram,
                sample_args.state,
                sample_args.queries,
                sample_args.tag_ranges,
                curve_args.histogram,
                curve_args.state,
                curve_args.queries,
                curve_args.tag_ranges,
                bind(&measurement.readings, readings_len),
                slot,
                blocks,
                measurement.min_accepted,
                immerkaer.tag_count(),
                immerkaer.query_count(),
                shape.channels,
                shape.temporal,
                measurement.curve.is_some(),
                threads,
            );
        }

        1
    }

    /// The curve batch's histogram and state with their lengths in words, empty without a curve.
    pub(crate) fn curve_batch_buffers(&self) -> Vec<(Handle, u32)> {
        let measurement = self.measurement();
        let Some(curve) = measurement.curve.as_ref() else {
            return Vec::new();
        };

        vec![
            (curve.histogram().clone(), curve.histogram_len()),
            (curve.state().clone(), curve.state_len()),
        ]
    }

    fn sample_batch(&self) -> Option<&SelectBatch> {
        let sample = self.measurement().sample.as_ref();
        sample.map(|sample| &sample.batch)
    }

    /// The records of `slot` with their length in words.
    pub(super) fn records_view(&self, slot: u32) -> Option<(Handle, usize)> {
        let measurement = self.measurement();
        let shape = self.shape;
        let stats_buf = measurement.stats.as_ref()?;
        let records = temporal_stats_slot_view(
            stats_buf,
            shape.width,
            shape.height,
            shape.channels,
            shape.frames,
            slot,
            shape.align,
        );
        let records_len = temporal_stats_slot_len(shape.width, shape.height, shape.channels);

        Some((records, records_len))
    }

    /// The partials of `slot` with their length in words.
    fn partials_view(&self, slot: u32) -> (Handle, usize) {
        let measurement = self.measurement();
        let shape = self.shape;
        let partials = noise_partials_slot_view(
            &measurement.partials,
            shape.width,
            shape.height,
            shape.frames,
            slot,
            shape.align,
        );
        let partials_words = partials_len(shape.width, shape.height);

        (partials, partials_words)
    }

    /// Block derive's record, value and flag bindings.
    ///
    /// Without temporal stats the kernel never touches them, so the partials of `slot` stand in.
    fn block_args(&self, slot: u32, partials: &Handle, partials_words: usize) -> BlockArgs {
        let measurement = self.measurement();
        let records = self.records_view(slot);
        let (Some((records, records_len)), Some(sample)) = (records, measurement.sample.as_ref()) else {
            return BlockArgs {
                records: bind(partials, partials_words),
                values: bind(partials, partials_words),
                flags: bind(partials, partials_words),
            };
        };

        let blocks = block_count(self.shape);
        let values_len = (blocks * BLOCK_FIELDS) as usize;

        BlockArgs {
            records: bind(&records, records_len),
            values: bind(&sample.block_values, values_len),
            flags: bind(&sample.block_flags, blocks as usize),
        }
    }
}

/// The per-block bindings of block derive.
struct BlockArgs {
    records: BufferArg,
    values: BufferArg,
    flags: BufferArg,
}

/// The bindings block derive clears a select batch through.
struct ClearArgs {
    histogram: BufferArg,
    state: BufferArg,
}

fn clear_args(batch: &SelectBatch) -> ClearArgs {
    let histogram_len = batch.histogram_len() as usize;
    let state_len = batch.state_len() as usize;

    ClearArgs {
        histogram: bind(batch.histogram(), histogram_len),
        state: bind(batch.state(), state_len),
    }
}
