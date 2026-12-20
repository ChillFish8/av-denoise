#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::collections::VecDeque;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::sync::{Arc, Once};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use anyhow::{Context, ensure};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::cells::{cell_readings_len, chroma_clip_limits, clip_limits, stack_lags};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::fit::{LUMA_KNOTS, SceneFit};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::kernels::{
    CellSampling,
    CellStack,
    PassRing,
    StackMember,
    run_cell_colour_with_luma,
    run_map_predict_at,
    run_scene_cells_sampled,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::map::coefficient_words;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::prefetch::{
    ChannelJob,
    PrefetchJob,
    PrefetchWorker,
    PrefetchedFit,
    WindowFit,
    fit_channel_window,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::window::{CellHistory, CutHistory, window_sample_slices, window_samples};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, MirroredBuffer, PendingBatchRead, WORD_BYTES};
use crate::motion::chroma_map::Subsampling;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::constants::STATS_CUT;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::grid::PassGrid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::params::FINE;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::ring::PAIR_STATS_WORDS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::colour_blocks::ColourSource;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::{FrameGeometry, NOISE_WINDOW_RADIUS};

/// How a scene reading is sized.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SceneShape {
    pub width: u32,
    pub height: u32,
    /// Number of interleaved channels in each plane buffer (1 for luma, 2 for chroma).
    pub channels: u32,
    /// Chroma subsampling shift relative to the motion pass grid.
    pub subsampling: Subsampling,
    /// How many frames either side of a centre the pass ring holds lags for.
    pub reach: u32,
    /// How many later frames are read before the fold of a frame, at most.
    pub delay: u32,
    /// The bit depth of the frames, which sets the clip limits.
    pub bit_depth: u32,
    /// Whether the frames use the full code range, which sets the clip limits.
    pub full_range: bool,
}

/// One frame's plane buffer, kept for the stacks that read it.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct PlaneSlot {
    frame: Option<u64>,
    plane: GpuBuffer,
}

/// One frame's per-channel cell readings and the stats of the pair ending at it.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct ReadingSlot {
    frame: Option<u64>,
    readings: Vec<GpuBuffer>,
    pair_stats: GpuBuffer,
}

/// One queued frame's in-flight async readback of cell readings and pair stats.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct PendingFrameRead {
    frame: u64,
    channels: usize,
    has_readings: bool,
    has_pair_stats: bool,
    batch: PendingBatchRead,
    _readings: Vec<GpuBuffer>,
    _pair_stats: GpuBuffer,
}

/// The window a fit read, the frame sigmas, and the 5-knot curves it gave.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
struct FittedCentre {
    centre: u64,
    /// The last frame of the window.
    last: u64,
    sigmas: [f32; 2],
    curves: [[f32; 5]; 2],
}

/// Evaluates each channel fit at the five luma knots, normalised so 1 is 255 codes.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn fit_curves(fits: &[SceneFit]) -> [[f32; 5]; 2] {
    let mut curves = [[0.0_f32; 5]; 2];
    for (channel, fit) in fits.iter().enumerate().take(2) {
        for (knot_index, &luma) in LUMA_KNOTS.iter().enumerate() {
            let level = fit.predict(luma as f32, 0.0, 0.0, 0.0);
            curves[channel][knot_index] = level.max(0.0).sqrt() / 255.0;
        }
    }

    curves
}

/// Warns, once per process, that a window held no cell with a level to read.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn warn_unreadable_window() {
    static WARNED: Once = Once::new();

    WARNED.call_once(|| {
        tracing::warn!(
            "the scene noise reading found no grain to measure, as on a single frame or a held \
             clip, so it cleans at the lowest strength. Pin `sigma` to set the strength"
        );
    });
}

/// What one fit gave, kept when tracing.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg_attr(
    not(any(test, feature = "bench-api")),
    expect(dead_code, reason = "read only by tests and benches")
)]
pub(crate) struct FitTrace {
    pub centre: u64,
    /// Channel 0's frame sigma, normalised so 1 is 255 codes.
    pub sigma: f32,
    /// Per-channel frame sigmas, normalised so 1 is 255 codes.
    #[cfg_attr(not(test), expect(dead_code, reason = "read by multi-channel tests"))]
    pub sigmas: [f32; 2],
    /// The map the fit predicted, `None` when the reading writes no map.
    pub map: Option<GpuBuffer>,
}

/// The fits and cut flags a reading took since its trace started.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Default)]
pub(crate) struct SceneTrace {
    pub fits: Vec<FitTrace>,
    /// Each pair's cut flag as the history took it, by the pair's later frame.
    pub cuts: Vec<(u64, bool)>,
}

/// The tracked cell readings, scene fits and noise map of one stream.
///
/// Each frame's cells are read once the motion pass holds its stack and copied back asynchronously
/// before its window is fitted. The fit of a centre reads every frame within [NOISE_WINDOW_RADIUS]
/// of it that shares its scene, so it is a pure function of the frames in its window.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct SceneReading {
    shape: SceneShape,
    limits: (f32, f32),
    planes: Vec<PlaneSlot>,
    slots: Vec<ReadingSlot>,
    cells: Vec<CellHistory>,
    cuts: CutHistory,
    history_frames: usize,
    colour: Option<ColourSource>,
    coefficients: Vec<Option<MirroredBuffer>>,
    /// The map of the last fitted centre, one level per cell per channel in 8-bit codes.
    map: GpuBuffer,
    /// Whether each fit predicts a map, which only a consumer of the map needs.
    writes_map: bool,
    /// The last frame sigmas, normalised, in two device words.
    sigma: MirroredBuffer,
    trace: Option<SceneTrace>,
    /// Queued frame readbacks still in flight on the device.
    pending_reads: VecDeque<PendingFrameRead>,
    /// The highest frame index whose cell readings have been recorded on the host.
    highest_recorded: Option<u64>,
    /// The persistent worker that runs prefetched fits.
    prefetch_worker: Option<PrefetchWorker>,
    /// The fit of the next centre, started on the prefetch worker.
    prefetched: Option<PrefetchedFit>,
    /// The window of the last fit and the frame sigmas it gave.
    fitted: Option<FittedCentre>,
    #[cfg(test)]
    prefetch_hits: u64,
    #[cfg(test)]
    stale_prefetch_discards: u64,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl SceneReading {
    /// A reading of `shape` frames.
    pub(crate) fn new(client: &GpuClient, shape: SceneShape) -> Result<Self, GpuError> {
        assert!(
            shape.channels == 1 || shape.channels == 2,
            "scene reading supports 1 or 2 channels, got {}",
            shape.channels
        );

        let channels = shape.channels as usize;
        let pixels = u64::from(shape.width) * u64::from(shape.height);
        let plane_bytes = (pixels * u64::from(shape.channels) * WORD_BYTES).max(WORD_BYTES);
        let readings_len = cell_readings_len(shape.width, shape.height) as u64;
        let readings_bytes = (readings_len * WORD_BYTES).max(WORD_BYTES);
        let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;

        // The stacks at a stream's start reach `2 * reach` frames ahead of the centre.
        let plane_count = 2 * shape.reach + 2;
        let mut planes = Vec::with_capacity(plane_count as usize);
        for _ in 0..plane_count {
            let plane = client.alloc(plane_bytes)?;
            planes.push(PlaneSlot { frame: None, plane });
        }

        let slot_count = shape.delay + 1;
        let mut slots = Vec::with_capacity(slot_count as usize);
        for _ in 0..slot_count {
            let mut readings = Vec::with_capacity(channels);
            for _ in 0..channels {
                let buffer = client.alloc(readings_bytes)?;
                readings.push(buffer);
            }
            let pair_stats = client.alloc(stats_bytes)?;
            slots.push(ReadingSlot {
                frame: None,
                readings,
                pair_stats,
            });
        }

        let history_frames = (NOISE_WINDOW_RADIUS + shape.delay + 1) as usize;
        let cells = channel_histories(shape, history_frames);
        let cuts = CutHistory::new(history_frames);
        let limits = scene_limits(shape);
        let map = nan_cell_map(client, shape.width, shape.height, shape.channels)?;
        let sigma_words = [0.0_f32; 2];
        let sigma_bytes = bytemuck::cast_slice(&sigma_words);
        let sigma = MirroredBuffer::new(client, sigma_bytes)?;
        let mut coefficients = Vec::with_capacity(channels);
        for _ in 0..channels {
            coefficients.push(None);
        }

        Ok(Self {
            shape,
            limits,
            planes,
            slots,
            cells,
            cuts,
            history_frames,
            colour: None,
            coefficients,
            map,
            writes_map: false,
            sigma,
            trace: None,
            pending_reads: VecDeque::new(),
            highest_recorded: None,
            prefetch_worker: None,
            prefetched: None,
            fitted: None,
            #[cfg(test)]
            prefetch_hits: 0,
            #[cfg(test)]
            stale_prefetch_discards: 0,
        })
    }

    /// Makes each fit predict the noise map, before the first push.
    pub(crate) fn write_map(&mut self) {
        self.writes_map = true;
    }

    /// Reads each frame's colour means from the block means `source` holds, before the first push.
    pub(crate) fn read_colour(&mut self, source: ColourSource) {
        self.colour = Some(source);
    }

    /// Sets the chroma subsampling shift relative to the motion pass grid.
    pub(crate) fn set_subsampling(&mut self, subsampling: Subsampling) {
        self.shape.subsampling = subsampling;
    }

    /// Sets the bit depth of the frames, which sets the clip limits.
    pub(crate) fn set_bit_depth(&mut self, bit_depth: u32) {
        self.shape.bit_depth = bit_depth;
        self.limits = scene_limits(self.shape);
    }

    /// Sets whether the frames use the full code range, which sets the clip limits.
    pub(crate) fn set_full_range(&mut self, full_range: bool) {
        self.shape.full_range = full_range;
        self.limits = scene_limits(self.shape);
    }

    /// The levels below and above which a cell counts as clipped, in the 8-bit codes cells use.
    #[cfg(test)]
    pub(crate) fn limits(&self) -> (f32, f32) {
        self.limits
    }

    /// The centre and last frame of the fit running on a worker, and the worker, `None` without
    /// one.
    #[cfg(test)]
    pub(crate) fn prefetched_for_test(&self) -> Option<(u64, u64, std::thread::ThreadId)> {
        let prefetched = self.prefetched.as_ref()?;

        Some((prefetched.centre, prefetched.last, prefetched.thread_id))
    }

    #[cfg(test)]
    pub(crate) fn drain_ready_for_test(&mut self) -> Result<(), GpuError> {
        self.drain_ready_reads()?;
        self.maybe_prefetch_steady_state();

        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn prefetch_hits_for_test(&self) -> u64 {
        self.prefetch_hits
    }

    #[cfg(test)]
    pub(crate) fn stale_prefetch_discards_for_test(&self) -> u64 {
        self.stale_prefetch_discards
    }

    #[cfg(test)]
    pub(crate) fn pending_reads_len_for_test(&self) -> usize {
        self.pending_reads.len()
    }

    /// Keeps a [SceneTrace] of every fit and cut flag from now on.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn start_trace(&mut self) {
        self.trace = Some(SceneTrace::default());
    }

    /// What was traced since [Self::start_trace], emptying the trace.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn take_trace(&mut self) -> SceneTrace {
        let _ = self.drain_all_reads();
        let trace = self.trace.as_mut().map(std::mem::take);
        trace.unwrap_or_default()
    }

    /// The noise map of the last fitted centre, which holds no value before the first fit.
    pub(crate) fn map(&self) -> &GpuBuffer {
        &self.map
    }

    /// The last frame sigmas in two device words, normalised so 1 is 255 codes.
    #[cfg(test)]
    pub(crate) fn sigma_buffer(&self) -> &GpuBuffer {
        self.sigma.buffer()
    }

    /// The last fitted centre's normalised frame sigmas and 5-knot luma curves.
    pub(crate) fn last_reading(&self) -> Option<([f32; 2], [[f32; 5]; 2])> {
        self.fitted.map(|fitted| (fitted.sigmas, fitted.curves))
    }

    /// Forgets every frame, so frame indices may name new pictures.
    pub(crate) fn reset(&mut self) {
        for plane in &mut self.planes {
            plane.frame = None;
        }

        for slot in &mut self.slots {
            slot.frame = None;
        }

        self.join_prefetched();
        self.pending_reads.clear();
        self.highest_recorded = None;
        self.fitted = None;
        self.cells = channel_histories(self.shape, self.history_frames);
        self.cuts = CutHistory::new(self.history_frames);

        #[cfg(test)]
        {
            self.prefetch_hits = 0;
            self.stale_prefetch_discards = 0;
        }
    }

    /// Copies stream frame `frame`'s interleaved plane from `source` at element `offset`.
    pub(crate) fn store_plane(
        &mut self,
        client: &GpuClient,
        source: &GpuBuffer,
        offset: u32,
        frame: u64,
    ) -> Result<(), GpuError> {
        let pixels = u64::from(self.shape.width) * u64::from(self.shape.height);
        let plane_bytes = pixels * u64::from(self.shape.channels) * WORD_BYTES;
        let src_byte_offset = u64::from(offset) * WORD_BYTES;
        let index = (frame % self.planes.len() as u64) as usize;
        let slot = &mut self.planes[index];
        let source_range = source.range(src_byte_offset, plane_bytes);
        let target_range = slot.plane.range(0, plane_bytes);
        client.copy_range(source_range, target_range)?;

        slot.frame = Some(frame);

        Ok(())
    }

    fn plane(&self, frame: u64) -> Option<&GpuBuffer> {
        let index = (frame % self.planes.len() as u64) as usize;
        let slot = &self.planes[index];

        (slot.frame == Some(frame)).then_some(&slot.plane)
    }

    fn reading_slot(&self, frame: u64) -> usize {
        (frame % self.slots.len() as u64) as usize
    }

    /// Reads the cells of stream frame `frame` and queues an async readback of its summary.
    ///
    /// The frame's pass sits in `ring` slot `centre_slot` and holds the lags in `held`. Its stack
    /// takes the four held lags nearest it whose planes are kept. `pair_stats`, when the pass
    /// holds the pair from the frame before, holds that pair's stats words. With a colour source,
    /// a frame whose block means are no longer held is an error.
    pub(crate) fn queue_frame(
        &mut self,
        client: &GpuClient,
        ring: &PassRing<'_>,
        centre_slot: u32,
        frame: u64,
        held: &[i32],
        pair_stats: Option<BufferRange<'_>>,
    ) -> Result<(), anyhow::Error> {
        let grid_width = self.shape.width << self.shape.subsampling.shift_x;
        let grid_height = self.shape.height << self.shape.subsampling.shift_y;
        let vector_grid = PassGrid::for_level(grid_width, grid_height, &FINE);

        self.queue_frame_with_grid(client, ring, &vector_grid, centre_slot, frame, held, pair_stats)
    }

    /// Reads the cells of stream frame `frame` against an explicit motion `vector_grid`.
    #[expect(
        clippy::too_many_arguments,
        reason = "queuing a frame passes device, ring, grid, slot, frame, lags and stats"
    )]
    pub(crate) fn queue_frame_with_grid(
        &mut self,
        client: &GpuClient,
        ring: &PassRing<'_>,
        vector_grid: &PassGrid,
        centre_slot: u32,
        frame: u64,
        held: &[i32],
        pair_stats: Option<BufferRange<'_>>,
    ) -> Result<(), anyhow::Error> {
        self.drain_ready_reads()?;

        let centre = self
            .plane(frame)
            .with_context(|| format!("the plane of stream frame {frame} is not kept"))?
            .clone();

        let kept: Vec<i32> = held
            .iter()
            .copied()
            .filter(|lag| {
                let member = frame as i64 + i64::from(*lag);
                member >= 0 && self.plane(member as u64).is_some()
            })
            .collect();
        let lags = stack_lags(&kept);
        let planes: Vec<GpuBuffer> = lags
            .iter()
            .map(|lag| {
                let member = (frame as i64 + i64::from(*lag)) as u64;
                let plane = self.plane(member).expect("a kept lag's plane is held");
                plane.clone()
            })
            .collect();
        let members: Vec<StackMember<'_>> = lags
            .iter()
            .zip(&planes)
            .map(|(lag, plane)| StackMember { lag: *lag, plane })
            .collect();

        let index = self.reading_slot(frame);
        let readings = self.slots[index].readings.clone();
        let frame_geometry = FrameGeometry {
            width: self.shape.width,
            height: self.shape.height,
        };
        let stack = CellStack {
            frame: frame_geometry,
            centre: &centre,
            members: &members,
        };
        let channels = self.shape.channels;
        let write_luma = channels > 1;

        for channel in 0..channels {
            let sampling = CellSampling {
                shift_x: self.shape.subsampling.shift_x,
                shift_y: self.shape.subsampling.shift_y,
                channel_stride: channels,
                channel_offset: channel,
            };
            let channel_readings = &readings[channel as usize];
            run_scene_cells_sampled(
                client,
                ring,
                centre_slot,
                &stack,
                vector_grid,
                sampling,
                channel_readings,
            )?;

            if let Some(source) = self.colour.as_ref() {
                let frame_index = frame as u32;
                let means = source.held_means(frame_index)?;
                run_cell_colour_with_luma(client, &means, channel_readings, frame_geometry, write_luma)?;
            }
        }

        let slot_stats = self.slots[index].pair_stats.clone();
        if let Some(stats) = pair_stats {
            let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
            let target = slot_stats.range(0, stats_bytes);
            client.copy_range(stats, target)?;
        }

        self.slots[index].frame = Some(frame);

        let readings_len = cell_readings_len(self.shape.width, self.shape.height);
        let has_readings = readings_len > 0;
        let has_pair_stats = pair_stats.is_some();
        let channel_count = channels as usize;

        let mut ranges: Vec<BufferRange<'_>> = Vec::with_capacity(channel_count + 1);
        if has_readings {
            for channel_readings in &readings {
                ranges.push(channel_readings.whole());
            }
        }
        if has_pair_stats {
            ranges.push(slot_stats.whole());
        }

        if !ranges.is_empty() {
            let batch = client.read_async_batch(&ranges)?;
            let pending = PendingFrameRead {
                frame,
                channels: channel_count,
                has_readings,
                has_pair_stats,
                batch,
                _readings: readings,
                _pair_stats: slot_stats,
            };
            self.pending_reads.push_back(pending);
        } else {
            let empty: Vec<Arc<[f32]>> = (0..channel_count).map(|_| Arc::from([])).collect();
            self.take_frame(frame, empty, None);
        }

        self.maybe_prefetch_steady_state();

        Ok(())
    }

    fn finish_pending_read(&mut self, pending: PendingFrameRead) -> Result<(), GpuError> {
        let PendingFrameRead {
            frame,
            channels,
            has_readings,
            has_pair_stats,
            batch,
            ..
        } = pending;

        let (host_readings, cut) = batch.finish_with(|slices| {
            let mut cursor = 0usize;
            let mut host_readings = Vec::with_capacity(channels);
            if has_readings {
                for _ in 0..channels {
                    let reading_words: &[f32] = bytemuck::cast_slice(slices[cursor]);
                    cursor += 1;
                    host_readings.push(Arc::from(reading_words));
                }
            } else {
                for _ in 0..channels {
                    host_readings.push(Arc::from([]));
                }
            }

            let cut = if has_pair_stats {
                let stats_words: &[u32] = bytemuck::cast_slice(slices[cursor]);
                let is_cut = stats_words[STATS_CUT as usize] != 0;
                Some(is_cut)
            } else {
                None
            };

            (host_readings, cut)
        })?;

        self.take_frame(frame, host_readings, cut);

        Ok(())
    }

    fn drain_ready_reads(&mut self) -> Result<(), GpuError> {
        while let Some(front) = self.pending_reads.front() {
            if !front.batch.is_ready()? {
                break;
            }

            let pending = self.pending_reads.pop_front().expect("pending read front exists");
            self.finish_pending_read(pending)?;
        }

        Ok(())
    }

    fn drain_reads_through(&mut self, last: u64) -> Result<(), GpuError> {
        let Some(end) = self
            .pending_reads
            .iter()
            .rposition(|pending| pending.frame <= last)
        else {
            return Ok(());
        };

        for _ in 0..=end {
            let pending = self
                .pending_reads
                .pop_front()
                .expect("pending read within bounds exists");
            self.finish_pending_read(pending)?;
        }

        Ok(())
    }

    #[cfg(any(test, feature = "bench-api"))]
    fn drain_all_reads(&mut self) -> Result<(), GpuError> {
        while let Some(pending) = self.pending_reads.pop_front() {
            self.finish_pending_read(pending)?;
        }

        Ok(())
    }

    /// Records stream frame `frame`'s per-channel cell `readings` and the `cut` flag of the pair
    /// ending at it.
    fn take_frame(&mut self, frame: u64, readings: Vec<Arc<[f32]>>, cut: Option<bool>) {
        for (history, channel_readings) in self.cells.iter_mut().zip(readings) {
            history.record(frame, channel_readings);
        }

        let highest = self
            .highest_recorded
            .map_or(frame, |previous| previous.max(frame));
        self.highest_recorded = Some(highest);

        let Some(cut) = cut else {
            return;
        };

        self.cuts.record(frame, cut);
        if let Some(trace) = self.trace.as_mut() {
            trace.cuts.push((frame, cut));
        }
    }

    /// Records stream frame `frame` as if its channel 0 cells read `readings`, on host and device.
    #[cfg(test)]
    pub(crate) fn record_for_test(
        &mut self,
        client: &GpuClient,
        frame: u64,
        readings: &[f32],
        cut: Option<bool>,
    ) -> Result<(), GpuError> {
        self.record_channels_for_test(client, frame, &[readings], cut)
    }

    /// Records stream frame `frame` as if its per-channel cells read `channel_readings`.
    #[cfg(test)]
    pub(crate) fn record_channels_for_test(
        &mut self,
        client: &GpuClient,
        frame: u64,
        channel_readings: &[&[f32]],
        cut: Option<bool>,
    ) -> Result<(), GpuError> {
        assert_eq!(channel_readings.len(), self.shape.channels as usize);
        let index = self.reading_slot(frame);
        let slot = &mut self.slots[index];
        for (channel, values) in channel_readings.iter().enumerate() {
            slot.readings[channel] = client.upload(values)?;
        }
        slot.frame = Some(frame);

        let host_readings: Vec<Arc<[f32]>> =
            channel_readings.iter().map(|values| Arc::from(*values)).collect();
        self.take_frame(frame, host_readings, cut);

        Ok(())
    }

    /// Fits the scene of stream frame `centre`, predicts its map and returns its frame sigmas,
    /// normalised so 1 is 255 codes.
    ///
    /// Returns `[sigma_y, 0.0]` for single-channel luma readings and `[sigma_cb, sigma_cr]` for
    /// 2-channel chroma readings. `newest` is the last frame the window may reach. Every frame
    /// within the window's radius up to it must have been queued, so a missing frame only ever
    /// marks the stream's edge. A centre fitted again over the same window keeps its last fit,
    /// sigmas and map.
    pub(crate) fn fit_centre(
        &mut self,
        client: &GpuClient,
        centre: u64,
        newest: u64,
    ) -> Result<[f32; 2], anyhow::Error> {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let last = newest.min(centre + radius);
        self.drain_reads_through(last)?;
        self.drain_ready_reads()?;
        self.check_window(centre, last)?;

        let refit = self
            .fitted
            .filter(|fitted| fitted.centre == centre && fitted.last == last);
        if let Some(fitted) = refit {
            let prefetch_newest = self.highest_recorded.unwrap_or(0).min(newest);
            self.prefetch(centre + 1, prefetch_newest)?;
            return Ok(fitted.sigmas);
        }

        let prefetched = self.prefetched.take();
        let fitted = match prefetched {
            Some(prefetched) if prefetched.centre == centre && prefetched.last == last => {
                #[cfg(test)]
                {
                    self.prefetch_hits += 1;
                }
                let worker = self
                    .prefetch_worker
                    .as_ref()
                    .expect("prefetch worker exists while a fit is in flight");
                worker.wait(prefetched.centre)?
            },
            Some(stale) => {
                #[cfg(test)]
                {
                    self.stale_prefetch_discards += 1;
                }
                if let Some(worker) = self.prefetch_worker.as_ref() {
                    let _ = worker.wait(stale.centre);
                }
                self.fit_now(centre)
            },
            None => self.fit_now(centre),
        };
        let WindowFit {
            fits,
            sigmas,
            readable,
        } = fitted;
        if !readable {
            warn_unreadable_window();
        }

        let sigma_bytes = bytemuck::cast_slice(&sigmas);
        self.sigma.update(client, sigma_bytes)?;

        let map = if self.writes_map {
            let map = self.predict_map(client, &fits, centre)?;
            Some(map)
        } else {
            None
        };

        if let Some(trace) = self.trace.as_mut() {
            let entry = FitTrace {
                centre,
                sigma: sigmas[0],
                sigmas,
                map,
            };
            trace.fits.push(entry);
        }

        let curves = fit_curves(&fits);
        self.fitted = Some(FittedCentre {
            centre,
            last,
            sigmas,
            curves,
        });
        let prefetch_newest = self.highest_recorded.unwrap_or(0).min(newest);
        self.prefetch(centre + 1, prefetch_newest)?;

        Ok(sigmas)
    }

    /// Checks every frame of the window of `centre` up to `last` has its cell readings.
    fn check_window(&self, centre: u64, last: u64) -> Result<(), anyhow::Error> {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let first = centre.saturating_sub(radius);

        for frame in first..=last {
            let recorded = self.cells.iter().all(|history| history.readings(frame).is_some());
            ensure!(
                recorded,
                "stream frame {frame} has no cell readings for the window of {centre}"
            );
        }

        Ok(())
    }

    /// Whether every frame of the window of `centre` up to `last` has its cell readings.
    fn has_window(&self, centre: u64, last: u64) -> bool {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let first = centre.saturating_sub(radius);

        (first..=last).all(|frame| self.cells.iter().all(|history| history.readings(frame).is_some()))
    }

    /// Starts a steady-state prefetch for the next centre once its full window is recorded.
    fn maybe_prefetch_steady_state(&mut self) {
        if self.prefetched.is_some() {
            return;
        }

        let Some(newest_recorded) = self.highest_recorded else {
            return;
        };

        let candidate = self.fitted.map_or(0, |fitted| fitted.centre + 1);
        let needed_last = candidate + u64::from(NOISE_WINDOW_RADIUS);
        if needed_last > newest_recorded {
            return;
        }

        let already_fitted = self
            .fitted
            .is_some_and(|fitted| fitted.centre == candidate && fitted.last == needed_last);
        if already_fitted {
            return;
        }

        if !self.has_window(candidate, needed_last) {
            return;
        }

        let _ = self.prefetch(candidate, newest_recorded);
    }

    /// Fits the window of `centre` on this thread.
    fn fit_now(&self, centre: u64) -> WindowFit {
        if self.cells.len() == 2 {
            let cuts = &self.cuts;
            let limits = self.limits;
            let first_history = &self.cells[0];
            let second_history = &self.cells[1];
            let (first, second) = std::thread::scope(|scope| {
                let second_handle =
                    scope.spawn(move || fit_channel_now(centre, second_history, cuts, limits));
                let first = fit_channel_now(centre, first_history, cuts, limits);
                let second = second_handle.join().expect("chroma channel fit thread panicked");

                (first, second)
            });

            return WindowFit {
                fits: vec![first.0, second.0],
                sigmas: [first.1, second.1],
                readable: first.2 || second.2,
            };
        }

        let mut fits = Vec::with_capacity(self.cells.len());
        let mut sigmas = [0.0_f32; 2];
        let mut readable = false;

        for (channel, history) in self.cells.iter().enumerate() {
            let (fit, sigma, channel_readable) = fit_channel_now(centre, history, &self.cuts, self.limits);
            fits.push(fit);
            sigmas[channel] = sigma;
            readable |= channel_readable;
        }

        WindowFit {
            fits,
            sigmas,
            readable,
        }
    }

    /// Starts fitting the window of `centre` on a worker thread, when every frame of its full
    /// window up to `newest` is already queued.
    ///
    /// The fit then runs while the device works through the next push. A fit of the same window
    /// already running is kept.
    fn prefetch(&mut self, centre: u64, newest: u64) -> Result<(), anyhow::Error> {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let last = centre + radius;
        if last > newest {
            return Ok(());
        }

        let running = self
            .prefetched
            .as_ref()
            .is_some_and(|fit| fit.centre == centre && fit.last == last);
        if running {
            return Ok(());
        }

        self.check_window(centre, last)?;
        if self.prefetched.is_some() {
            #[cfg(test)]
            {
                self.stale_prefetch_discards += 1;
            }
            self.join_prefetched();
        }

        let mut channel_jobs = Vec::with_capacity(self.cells.len());
        for history in &self.cells {
            let sample_frames = window_sample_slices(centre, history, &self.cuts, NOISE_WINDOW_RADIUS);
            let readings = history.readings_arc(centre).expect("the centre is recorded");
            channel_jobs.push(ChannelJob {
                sample_frames,
                readings,
            });
        }

        let limits = self.limits;
        let worker = self.prefetch_worker.get_or_insert_with(PrefetchWorker::spawn);
        #[cfg(test)]
        let thread_id = worker.thread_id;
        let job = PrefetchJob {
            channels: channel_jobs,
            limits,
        };
        worker.submit(job);

        self.prefetched = Some(PrefetchedFit {
            centre,
            last,
            #[cfg(test)]
            thread_id,
        });

        Ok(())
    }

    /// Predicts the map of `centre` from `fits`, reusing `self.map` when untraced.
    fn predict_map(
        &mut self,
        client: &GpuClient,
        fits: &[SceneFit],
        centre: u64,
    ) -> Result<GpuBuffer, anyhow::Error> {
        let index = self.reading_slot(centre);
        let slot_frame = self.slots[index].frame;
        ensure!(
            slot_frame == Some(centre),
            "the cell readings of stream frame {centre} are no longer on the device"
        );

        let cells = cell_map_len(self.shape.width, self.shape.height) as u32;
        let map = if self.trace.is_some() {
            let total_cells = u64::from(cells) * u64::from(self.shape.channels);
            let map_bytes = (total_cells * WORD_BYTES).max(WORD_BYTES);
            client.alloc(map_bytes)?
        } else {
            self.map.clone()
        };

        let frame_geometry = FrameGeometry {
            width: self.shape.width,
            height: self.shape.height,
        };
        for (channel, fit) in fits.iter().enumerate() {
            let words = coefficient_words(fit);
            let bytes = bytemuck::cast_slice(&words);
            match self.coefficients[channel].as_mut() {
                Some(coefficients) => coefficients.update(client, bytes)?,
                None => self.coefficients[channel] = Some(MirroredBuffer::new(client, bytes)?),
            }

            let coefficients = self.coefficients[channel]
                .as_ref()
                .expect("the coefficients were just written");
            let readings = &self.slots[index].readings[channel];
            let map_offset = channel as u32 * cells;
            run_map_predict_at(
                client,
                readings,
                coefficients.buffer(),
                &map,
                map_offset,
                frame_geometry,
            )?;
        }

        if self.trace.is_some() {
            self.map = map.clone();
        }

        Ok(map)
    }

    fn join_prefetched(&mut self) {
        if let Some(prefetched) = self.prefetched.take()
            && let Some(worker) = self.prefetch_worker.as_ref()
        {
            let _ = worker.wait(prefetched.centre);
        }
    }
}

/// Fits one channel's window around `centre` on the calling thread.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn fit_channel_now(
    centre: u64,
    history: &CellHistory,
    cuts: &CutHistory,
    limits: (f32, f32),
) -> (SceneFit, f32, bool) {
    let samples = window_samples(centre, history, cuts, NOISE_WINDOW_RADIUS);
    let centre_readings = history.readings(centre).expect("the centre is recorded");

    fit_channel_window(&samples, centre_readings, limits)
}

/// The clip limits of `shape`, using chroma limits for 2-channel readings.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn scene_limits(shape: SceneShape) -> (f32, f32) {
    if shape.channels > 1 {
        chroma_clip_limits(shape.bit_depth, shape.full_range)
    } else {
        clip_limits(shape.bit_depth, shape.full_range)
    }
}

/// Empty per-channel cell histories of `shape` frames that keep `frames` frames.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn channel_histories(shape: SceneShape, frames: usize) -> Vec<CellHistory> {
    let columns = shape.width.div_ceil(CELL_SIZE);
    let rows = shape.height.div_ceil(CELL_SIZE);
    let channels = shape.channels as usize;

    (0..channels)
        .map(|_| CellHistory::new(columns, rows, frames))
        .collect()
}

/// A cell map filled with `NaN`, one entry per cell per channel of a `width` by `height` frame.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn nan_cell_map(client: &GpuClient, width: u32, height: u32, channels: u32) -> Result<GpuBuffer, GpuError> {
    let cells = (cell_map_len(width, height) * channels as usize).max(1);
    let values = vec![f32::NAN; cells];

    client.upload(&values)
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl Drop for SceneReading {
    fn drop(&mut self) {
        self.join_prefetched();
    }
}
