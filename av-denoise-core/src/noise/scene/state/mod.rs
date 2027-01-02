#[cfg(any(feature = "vulkan", feature = "metal"))]
mod fitting;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::collections::VecDeque;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::sync::mpsc;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use anyhow::Context;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(in crate::noise::scene) use self::fitting::warn_unreadable_window_once;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use self::fitting::{nan_cell_map, scene_limits};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::cells::cell_fields::{CB, CR, FIELDS, LUMA};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::cells::{cell_readings_len, stack_lags};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::kernels::{
    CellSampling,
    CellStack,
    PassRing,
    StackMember,
    run_cell_colour_with_luma,
    run_scene_cells_sampled,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::map::fitted_cell;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::prefetch::{PrefetchWorker, PrefetchedFit, RawChannelFrame, WorkerCmd};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::window::sampled_cells;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::geometry::CELL_SIZE;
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
#[derive(Default)]
struct PlaneSlot {
    frame: Option<u64>,
    plane: Option<GpuBuffer>,
    offset: u64,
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
    persist_sigmas: [f32; 2],
    curves: [[f32; 5]; 2],
    calm_weight: f32,
}

/// What one fit gave, kept when tracing.
#[cfg(all(any(feature = "vulkan", feature = "metal"), any(test, feature = "bench-api")))]
pub(crate) struct FitTrace {
    pub centre: u64,
    /// Channel 0's frame sigma, normalised so 1 is 255 codes.
    pub sigma: f32,
    /// Per-channel frame sigmas, normalised so 1 is 255 codes.
    #[cfg(test)]
    pub sigmas: [f32; 2],
    /// The map the fit predicted, `None` when the reading writes no map.
    pub map: Option<GpuBuffer>,
}

/// The fits and cut flags a reading took since its trace started.
#[cfg(all(any(feature = "vulkan", feature = "metal"), any(test, feature = "bench-api")))]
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
    /// Precomputed sorted cell indices sampled from every frame for window fitting.
    sampled_indices: Vec<usize>,
    /// Ring of recorded stream frame indices, indexed by `frame % recorded.len()`.
    recorded: Vec<Option<u64>>,
    colour: Option<ColourSource>,
    coefficients: Vec<Option<MirroredBuffer>>,
    /// The map of the last fitted centre, one level per cell per channel in 8-bit codes.
    map: GpuBuffer,
    /// Whether each fit predicts a map, which only a consumer of the map needs.
    writes_map: bool,
    /// Whether to apply the downward-safe `32x32` Empirical-Bayes local refinement pass.
    local_eb_map: bool,
    /// Lazy scratch buffer for `32x32` super-block Empirical-Bayes refinement.
    eb_scratch: Option<GpuBuffer>,
    /// The last frame sigmas, normalised, in two device words.
    sigma: MirroredBuffer,
    #[cfg(any(test, feature = "bench-api"))]
    trace: Option<SceneTrace>,
    /// Queued frame readbacks still in flight on the device.
    pending_reads: VecDeque<PendingFrameRead>,
    /// The highest frame index whose cell readings have been recorded on the host.
    highest_recorded: Option<u64>,
    /// The final stream frame index once the caller has signalled end-of-stream.
    stream_ended_at: Option<u64>,
    /// The persistent worker owning cell histories, cuts, calibrators, and window fits.
    prefetch_worker: PrefetchWorker,
    /// Recycled channel-frame buffers returned by the prefetch worker after ingest.
    recycle_rx: mpsc::Receiver<RawChannelFrame>,
    /// The fit of the next centre, started on the prefetch worker.
    prefetched: Option<PrefetchedFit>,
    /// The window of the last fit and the frame sigmas it gave.
    fitted: Option<FittedCentre>,
    prefetch_hits: u64,
    prefetch_misses: u64,
    stale_prefetch_discards: u64,
    lifetime_prefetch_hits: u64,
    lifetime_prefetch_misses: u64,
    lifetime_stale_prefetch_discards: u64,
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
        let readings_len = cell_readings_len(shape.width, shape.height) as u64;
        let readings_bytes = (readings_len * WORD_BYTES).max(WORD_BYTES);
        let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;

        // The stacks at a stream's start reach `2 * reach` frames ahead of the centre.
        let plane_count = 2 * shape.reach + 2;
        let planes = (0..plane_count).map(|_| PlaneSlot::default()).collect();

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
        let columns = shape.width.div_ceil(CELL_SIZE);
        let rows = shape.height.div_ceil(CELL_SIZE);
        let sampled_indices = sampled_cells(columns, rows);
        let recorded = vec![None; history_frames];
        let (recycle_tx, recycle_rx) = mpsc::sync_channel(history_frames * channels + channels);
        let prefetch_worker = PrefetchWorker::spawn(columns, rows, history_frames, channels, recycle_tx);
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
            sampled_indices,
            recorded,
            colour: None,
            coefficients,
            map,
            writes_map: false,
            local_eb_map: false,
            eb_scratch: None,
            sigma,
            #[cfg(any(test, feature = "bench-api"))]
            trace: None,
            pending_reads: VecDeque::new(),
            highest_recorded: None,
            stream_ended_at: None,
            prefetch_worker,
            recycle_rx,
            prefetched: None,
            fitted: None,
            prefetch_hits: 0,
            prefetch_misses: 0,
            stale_prefetch_discards: 0,
            lifetime_prefetch_hits: 0,
            lifetime_prefetch_misses: 0,
            lifetime_stale_prefetch_discards: 0,
        })
    }

    /// Makes each fit predict the noise map, before the first push.
    pub(crate) fn write_map(&mut self) {
        self.writes_map = true;
    }

    /// Enables or disables downward-safe `32x32` Empirical-Bayes local map refinement.
    pub(crate) fn set_local_eb_map(&mut self, enabled: bool) {
        self.local_eb_map = enabled;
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

    /// The last fitted centre's normalised frame sigmas, 5-knot luma curves, and calm weight.
    pub(crate) fn last_reading(&self) -> Option<([f32; 2], [[f32; 5]; 2], f32)> {
        self.fitted
            .map(|fitted| (fitted.sigmas, fitted.curves, fitted.calm_weight))
    }

    /// The last fitted centre's CPU-only persistence/spatial `sigma_hint` per channel.
    pub(crate) fn last_persist_sigmas(&self) -> Option<[f32; 2]> {
        self.fitted.map(|fitted| fitted.persist_sigmas)
    }

    /// Marks `final_frame` as the last frame of the current stream so tail windows can prefetch.
    pub(crate) fn mark_stream_ended(&mut self, final_frame: u64) {
        self.stream_ended_at = Some(final_frame);
        self.maybe_prefetch_steady_state();
    }

    /// Drains any completed async readbacks and starts a steady-state prefetch if ready.
    pub(crate) fn poll_ready_and_prefetch(&mut self) -> Result<(), GpuError> {
        self.drain_ready_reads()?;
        self.maybe_prefetch_steady_state();

        Ok(())
    }

    /// Forgets every frame, so frame indices may name new pictures.
    pub(crate) fn reset(&mut self) {
        self.join_prefetched();

        for plane in &mut self.planes {
            plane.frame = None;
        }

        for slot in &mut self.slots {
            slot.frame = None;
        }

        self.pending_reads.clear();
        self.recorded.fill(None);
        self.highest_recorded = None;
        self.stream_ended_at = None;
        self.fitted = None;
        self.prefetch_worker.send(WorkerCmd::Reset);

        self.lifetime_prefetch_hits += self.prefetch_hits;
        self.lifetime_prefetch_misses += self.prefetch_misses;
        self.lifetime_stale_prefetch_discards += self.stale_prefetch_discards;
        self.prefetch_hits = 0;
        self.prefetch_misses = 0;
        self.stale_prefetch_discards = 0;
    }

    fn reading_slot(&self, frame: u64) -> usize {
        (frame % self.slots.len() as u64) as usize
    }

    fn plane_bytes(&self) -> u64 {
        let pixels = u64::from(self.shape.width) * u64::from(self.shape.height);
        (pixels * u64::from(self.shape.channels) * WORD_BYTES).max(WORD_BYTES)
    }

    /// Retains frame `frame` of a cyclic look-ahead buffer starting at `offset` words.
    ///
    /// Copies the plane into slot storage when the source ring wraps too early or the binding
    /// stride would be unaligned.
    pub(crate) fn store_plane(
        &mut self,
        client: &GpuClient,
        source: &GpuBuffer,
        offset: u32,
        frame: u64,
    ) -> Result<(), GpuError> {
        let bytes = self.plane_bytes();
        let start = u64::from(offset) * WORD_BYTES;
        let depth = self.planes.len() as u64;
        let slot = &mut self.planes[(frame % depth) as usize];
        let alignment = client.properties().storage_offset_alignment;
        let frames = source.bytes() / bytes;

        // Check the entire stride so an odd-sized ring never alternates between borrowed and
        // allocated storage as a slot wraps.
        if frames >= depth && bytes.is_multiple_of(alignment) && start == (frame % frames) * bytes {
            slot.plane = Some(source.clone());
            slot.offset = start;
        } else {
            if slot.plane.as_ref().is_none_or(|buffer| buffer.bytes() != bytes) {
                slot.plane = Some(client.alloc(bytes)?);
            }

            let target = slot.plane.as_ref().expect("the slot has its own plane");
            client.copy_range(source.range(start, bytes), target.whole())?;
            slot.offset = 0;
        }

        slot.frame = Some(frame);

        Ok(())
    }

    pub(super) fn plane(&self, frame: u64) -> Option<BufferRange<'_>> {
        let index = (frame % self.planes.len() as u64) as usize;
        let slot = &self.planes[index];
        if slot.frame != Some(frame) {
            return None;
        }

        Some(slot.plane.as_ref()?.range(slot.offset, self.plane_bytes()))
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
            .with_context(|| format!("the plane of stream frame {frame} is not kept"))?;

        let kept: Vec<i32> = held
            .iter()
            .copied()
            .filter(|lag| {
                let member = frame as i64 + i64::from(*lag);
                member >= 0 && self.plane(member as u64).is_some()
            })
            .collect();
        let lags = stack_lags(&kept);
        let members: Vec<StackMember<'_>> = lags
            .into_iter()
            .map(|lag| {
                let member = (frame as i64 + i64::from(lag)) as u64;
                let plane = self.plane(member).expect("a kept lag's plane is held");
                StackMember { lag, plane }
            })
            .collect();

        let index = self.reading_slot(frame);
        let readings = self.slots[index].readings.clone();
        let frame_geometry = FrameGeometry {
            width: self.shape.width,
            height: self.shape.height,
        };
        let stack = CellStack {
            frame: frame_geometry,
            centre,
            members: &members,
        };
        let channels = self.shape.channels;
        let write_luma = channels > 1;

        if channels == 2 {
            let sampling = CellSampling {
                shift_x: self.shape.subsampling.shift_x,
                shift_y: self.shape.subsampling.shift_y,
                channel_stride: 2,
                channel_offset: 0,
            };
            super::kernels::run_scene_cells_sampled_c2(
                client,
                ring,
                centre_slot,
                &stack,
                vector_grid,
                sampling,
                &readings[0],
                &readings[1],
            )?;

            if let Some(source) = self.colour.as_ref() {
                let frame_index = frame as u32;
                let means = source.held_means(frame_index)?;
                super::kernels::run_cell_colour_with_luma_c2(
                    client,
                    &means,
                    &readings[0],
                    &readings[1],
                    frame_geometry,
                    write_luma,
                )?;
            }
        } else {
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
            let batch = client.read_async_batch_deferred(&ranges)?;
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
            let empty: Vec<RawChannelFrame> = (0..channel_count)
                .map(|_| RawChannelFrame {
                    raw_sampled: Vec::new(),
                    sigma_cells: Vec::new(),
                })
                .collect();
            self.take_frame(frame, empty, None);
        }

        self.maybe_prefetch_steady_state();

        Ok(())
    }

    pub(super) fn has_frame(&self, frame: u64) -> bool {
        let slot = (frame % self.recorded.len() as u64) as usize;
        self.recorded[slot] == Some(frame)
    }

    fn extract_raw_channel_frame(&self, reading_words: &[f32], limits: (f32, f32)) -> RawChannelFrame {
        let fields = FIELDS as usize;
        let mut frame = self.recycle_rx.try_recv().unwrap_or_else(|_| RawChannelFrame {
            raw_sampled: Vec::new(),
            sigma_cells: Vec::new(),
        });
        frame.raw_sampled.clear();
        frame.sigma_cells.clear();
        frame
            .raw_sampled
            .reserve(self.sampled_indices.len().saturating_mul(fields));

        let mut next_sample_pos = 0usize;
        for (cell_idx, reading) in reading_words.chunks_exact(fields).enumerate() {
            if self.sampled_indices.get(next_sample_pos) == Some(&cell_idx) {
                frame.raw_sampled.extend_from_slice(reading);
                next_sample_pos += 1;
            }

            if fitted_cell(reading, limits) {
                frame
                    .sigma_cells
                    .push([reading[LUMA as usize], reading[CB as usize], reading[CR as usize]]);
            }
        }

        if frame.sigma_cells.is_empty() && !reading_words.is_empty() {
            for reading in reading_words.chunks_exact(fields) {
                frame
                    .sigma_cells
                    .push([reading[LUMA as usize], reading[CB as usize], reading[CR as usize]]);
            }
        }

        frame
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
        let limits = self.limits;

        let (host_channels, cut) = batch.finish_with(|slices| {
            let mut cursor = 0usize;
            let mut host_channels = Vec::with_capacity(channels);
            if has_readings {
                for _ in 0..channels {
                    let reading_words: &[f32] = bytemuck::cast_slice(slices[cursor]);
                    cursor += 1;
                    let raw = self.extract_raw_channel_frame(reading_words, limits);
                    host_channels.push(raw);
                }
            } else {
                for _ in 0..channels {
                    host_channels.push(RawChannelFrame {
                        raw_sampled: Vec::new(),
                        sigma_cells: Vec::new(),
                    });
                }
            }

            let cut = if has_pair_stats {
                let stats_words: &[u32] = bytemuck::cast_slice(slices[cursor]);
                let is_cut = stats_words[STATS_CUT as usize] != 0;
                Some(is_cut)
            } else {
                None
            };

            (host_channels, cut)
        })?;

        self.take_frame(frame, host_channels, cut);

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

    /// Records stream frame `frame`'s pre-extracted channel data and the `cut` flag of the pair
    /// ending at it, forwarding ingest FIFO to the prefetch worker.
    fn take_frame(&mut self, frame: u64, channels: Vec<RawChannelFrame>, cut: Option<bool>) {
        let slot = (frame % self.recorded.len() as u64) as usize;
        self.recorded[slot] = Some(frame);

        let highest = self
            .highest_recorded
            .map_or(frame, |previous| previous.max(frame));
        self.highest_recorded = Some(highest);

        if let Some(prefetched) = self.prefetched.as_mut()
            && frame <= prefetched.last
        {
            prefetched.stale = true;
        }

        self.prefetch_worker.send(WorkerCmd::IngestFrame {
            frame,
            channels,
            cut,
            limits: self.limits,
        });

        #[cfg(any(test, feature = "bench-api"))]
        if let Some(cut) = cut
            && let Some(trace) = self.trace.as_mut()
        {
            trace.cuts.push((frame, cut));
        }
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl Drop for SceneReading {
    fn drop(&mut self) {
        self.join_prefetched();

        let prefetch_hits = self.lifetime_prefetch_hits + self.prefetch_hits;
        let prefetch_misses = self.lifetime_prefetch_misses + self.prefetch_misses;
        let stale_prefetch_discards = self.lifetime_stale_prefetch_discards + self.stale_prefetch_discards;
        let total = prefetch_hits + prefetch_misses + stale_prefetch_discards;
        if total > 0 {
            tracing::debug!(
                channels = self.shape.channels,
                prefetch_hits,
                prefetch_misses,
                stale_prefetch_discards,
                "scene fit prefetch summary"
            );
        }
    }
}

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
impl SceneReading {
    /// The levels below and above which a cell counts as clipped, in the 8-bit codes cells use.
    pub(crate) fn limits(&self) -> (f32, f32) {
        self.limits
    }

    /// The centre and last frame of the fit running on a worker, and the worker, `None` without
    /// one.
    pub(crate) fn prefetched_for_test(&self) -> Option<(u64, u64, std::thread::ThreadId)> {
        let prefetched = self.prefetched.as_ref()?;

        Some((prefetched.centre, prefetched.last, prefetched.thread_id))
    }

    pub(crate) fn prefetch_helper_thread_id_for_test(&self) -> Option<std::thread::ThreadId> {
        self.prefetch_worker.helper_thread_id
    }

    pub(crate) fn drain_ready_for_test(&mut self) -> Result<(), GpuError> {
        self.drain_ready_reads()?;
        self.maybe_prefetch_steady_state();

        Ok(())
    }

    pub(crate) fn prefetch_hits_for_test(&self) -> u64 {
        self.prefetch_hits
    }

    pub(crate) fn lifetime_prefetch_hits_for_test(&self) -> u64 {
        self.lifetime_prefetch_hits + self.prefetch_hits
    }

    pub(crate) fn stale_prefetch_discards_for_test(&self) -> u64 {
        self.stale_prefetch_discards
    }

    pub(crate) fn pending_reads_len_for_test(&self) -> usize {
        self.pending_reads.len()
    }

    /// The last frame sigmas in two device words, normalised so 1 is 255 codes.
    pub(crate) fn sigma_buffer(&self) -> &GpuBuffer {
        self.sigma.buffer()
    }

    /// Records stream frame `frame` as if its channel 0 cells read `readings`, on host and device.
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

        let host_channels: Vec<RawChannelFrame> = channel_readings
            .iter()
            .map(|values| self.extract_raw_channel_frame(values, self.limits))
            .collect();
        self.take_frame(frame, host_channels, cut);

        Ok(())
    }
}
