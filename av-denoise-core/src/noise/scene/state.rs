#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::collections::VecDeque;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::sync::{Arc, Once, mpsc};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::thread::JoinHandle;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
use std::thread::ThreadId;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use anyhow::{Context, ensure};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::cells::{cell_readings_len, clip_limits, stack_lags};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::fit::{CellSample, SceneFit, fit_scene};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::kernels::{CellStack, PassRing, StackMember, run_cell_colour, run_map_predict, run_scene_cells};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::map::{coefficient_words, frame_sigma};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::window::{CellHistory, CutHistory, window_sample_slices, window_samples};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, MirroredBuffer, PendingBatchRead, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::constants::STATS_CUT;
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
    /// How many frames either side of a centre the pass ring holds lags for.
    pub reach: u32,
    /// How many later frames are read before the fold of a frame, at most.
    pub delay: u32,
    /// The bit depth of the frames, which sets the clip limits.
    pub bit_depth: u32,
    /// Whether the frames use the full code range, which sets the clip limits.
    pub full_range: bool,
}

/// One frame's luma plane, kept for the stacks that read it.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct PlaneSlot {
    frame: Option<u64>,
    plane: GpuBuffer,
}

/// One frame's cell readings and the stats of the pair ending at it.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct ReadingSlot {
    frame: Option<u64>,
    readings: GpuBuffer,
    pair_stats: GpuBuffer,
}

/// One queued frame's in-flight async readback of cell readings and pair stats.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct PendingFrameRead {
    frame: u64,
    has_readings: bool,
    has_pair_stats: bool,
    batch: PendingBatchRead,
    _readings: GpuBuffer,
    _pair_stats: GpuBuffer,
}

/// Inputs of one prefetched window fit.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct PrefetchJob {
    sample_frames: Vec<Arc<[CellSample]>>,
    readings: Arc<[f32]>,
    limits: (f32, f32),
}

/// Persistent worker thread that runs prefetched window fits.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct PrefetchWorker {
    sender: Option<mpsc::Sender<PrefetchJob>>,
    receiver: mpsc::Receiver<WindowFit>,
    handle: Option<JoinHandle<()>>,
    #[cfg(test)]
    thread_id: ThreadId,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl PrefetchWorker {
    fn spawn() -> Self {
        let (job_tx, job_rx) = mpsc::channel::<PrefetchJob>();
        let (result_tx, result_rx) = mpsc::channel::<WindowFit>();
        let handle = std::thread::Builder::new()
            .name("scene-prefetch".to_string())
            .spawn(move || {
                let mut scratch_samples: Vec<CellSample> = Vec::new();
                while let Ok(job) = job_rx.recv() {
                    scratch_samples.clear();
                    let total: usize = job.sample_frames.iter().map(|slice| slice.len()).sum();
                    scratch_samples.reserve(total);
                    for frame_samples in &job.sample_frames {
                        scratch_samples.extend_from_slice(frame_samples);
                    }

                    let fitted = fit_window(&scratch_samples, &job.readings, job.limits);
                    if result_tx.send(fitted).is_err() {
                        break;
                    }
                }
            })
            .expect("scene prefetch worker spawns");
        #[cfg(test)]
        let thread_id = handle.thread().id();

        Self {
            sender: Some(job_tx),
            receiver: result_rx,
            handle: Some(handle),
            #[cfg(test)]
            thread_id,
        }
    }

    fn submit(&self, job: PrefetchJob) {
        if let Some(sender) = self.sender.as_ref() {
            let _ = sender.send(job);
        }
    }

    fn wait(&self, centre: u64) -> Result<WindowFit, anyhow::Error> {
        let message = format!("the scene fit of stream frame {centre} panicked");
        let received = self.receiver.recv();

        received.map_err(|_| anyhow::anyhow!(message))
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl Drop for PrefetchWorker {
    fn drop(&mut self) {
        drop(self.sender.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// A fit running on the prefetch worker ahead of its fold.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct PrefetchedFit {
    centre: u64,
    /// The last frame of the window it reads.
    last: u64,
    #[cfg(test)]
    thread_id: ThreadId,
}

/// The window a fit read and the frame sigma it gave.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
struct FittedCentre {
    centre: u64,
    /// The last frame of the window.
    last: u64,
    sigma: f32,
}

/// What the fit of one window gave.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct WindowFit {
    fit: SceneFit,
    /// The frame sigma of the window's centre, normalised so 1 is 255 codes.
    sigma: f32,
    /// Whether any cell of the window read a level.
    readable: bool,
}

/// The scene fit of a window's `samples` and the frame sigma of its centre's `readings`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn fit_window(samples: &[CellSample], readings: &[f32], limits: (f32, f32)) -> WindowFit {
    let fit = fit_scene(samples, limits);
    let sigma = frame_sigma(&fit, readings, limits);
    let readable = samples.iter().any(|sample| sample.level.is_finite());

    WindowFit { fit, sigma, readable }
}

/// Warns, once per process, that a window held no cell with a level to read.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn warn_unreadable_window() {
    static WARNED: Once = Once::new();

    WARNED.call_once(|| {
        tracing::warn!(
            "the luma noise reading found no grain to measure, as on a single frame or a held \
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
    /// The frame sigma, normalised so 1 is 255 codes.
    pub sigma: f32,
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

/// The tracked cell readings, scene fits and luma map of one stream.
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
    cells: CellHistory,
    cuts: CutHistory,
    history_frames: usize,
    colour: Option<ColourSource>,
    coefficients: Option<MirroredBuffer>,
    /// The map of the last fitted centre, one level per cell in 8-bit codes.
    map: GpuBuffer,
    /// Whether each fit predicts a map, which only a consumer of the map needs.
    writes_map: bool,
    /// The last frame sigma, normalised, in one device word.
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
    /// The window of the last fit and the frame sigma it gave.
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
        let pixels = u64::from(shape.width) * u64::from(shape.height);
        let plane_bytes = (pixels * WORD_BYTES).max(WORD_BYTES);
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
            let readings = client.alloc(readings_bytes)?;
            let pair_stats = client.alloc(stats_bytes)?;
            slots.push(ReadingSlot {
                frame: None,
                readings,
                pair_stats,
            });
        }

        let history_frames = (NOISE_WINDOW_RADIUS + shape.delay + 1) as usize;
        let cells = cell_history(shape, history_frames);
        let cuts = CutHistory::new(history_frames);
        let limits = clip_limits(shape.bit_depth, shape.full_range);
        let map = nan_cell_map(client, shape.width, shape.height)?;
        let sigma_words = [0.0_f32];
        let sigma_bytes = bytemuck::cast_slice(&sigma_words);
        let sigma = MirroredBuffer::new(client, sigma_bytes)?;

        Ok(Self {
            shape,
            limits,
            planes,
            slots,
            cells,
            cuts,
            history_frames,
            colour: None,
            coefficients: None,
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

    /// Makes each fit predict the luma map, before the first push.
    pub(crate) fn write_map(&mut self) {
        self.writes_map = true;
    }

    /// Reads each frame's Cb and Cr from the block means `source` holds, before the first push.
    pub(crate) fn read_colour(&mut self, source: ColourSource) {
        self.colour = Some(source);
    }

    /// Sets the bit depth of the frames, which sets the clip limits.
    pub(crate) fn set_bit_depth(&mut self, bit_depth: u32) {
        self.shape.bit_depth = bit_depth;
        self.limits = clip_limits(bit_depth, self.shape.full_range);
    }

    /// Sets whether the frames use the full code range, which sets the clip limits.
    pub(crate) fn set_full_range(&mut self, full_range: bool) {
        self.shape.full_range = full_range;
        self.limits = clip_limits(self.shape.bit_depth, full_range);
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

    /// The luma map of the last fitted centre, which holds no value before the first fit.
    pub(crate) fn map(&self) -> &GpuBuffer {
        &self.map
    }

    /// The last frame sigma in one device word, normalised so 1 is 255 codes.
    pub(crate) fn sigma_buffer(&self) -> &GpuBuffer {
        self.sigma.buffer()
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
        self.cells = cell_history(self.shape, self.history_frames);
        self.cuts = CutHistory::new(self.history_frames);

        #[cfg(test)]
        {
            self.prefetch_hits = 0;
            self.stale_prefetch_discards = 0;
        }
    }

    /// Copies stream frame `frame`'s luma plane from `source` at element `offset`.
    pub(crate) fn store_plane(
        &mut self,
        client: &GpuClient,
        source: &GpuBuffer,
        offset: u32,
        frame: u64,
    ) -> Result<(), GpuError> {
        let pixels = u64::from(self.shape.width) * u64::from(self.shape.height);
        let plane_bytes = pixels * WORD_BYTES;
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
        run_scene_cells(client, ring, centre_slot, &stack, &readings)?;

        if let Some(source) = self.colour.as_ref() {
            let frame_index = frame as u32;
            let means = source.held_means(frame_index)?;
            run_cell_colour(client, &means, &readings, frame_geometry)?;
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

        if has_readings && has_pair_stats {
            let ranges = [readings.whole(), slot_stats.whole()];
            let batch = client.read_async_batch(&ranges)?;
            let pending = PendingFrameRead {
                frame,
                has_readings,
                has_pair_stats,
                batch,
                _readings: readings,
                _pair_stats: slot_stats,
            };
            self.pending_reads.push_back(pending);
        } else if has_readings {
            let ranges = [readings.whole()];
            let batch = client.read_async_batch(&ranges)?;
            let pending = PendingFrameRead {
                frame,
                has_readings,
                has_pair_stats,
                batch,
                _readings: readings,
                _pair_stats: slot_stats,
            };
            self.pending_reads.push_back(pending);
        } else if has_pair_stats {
            let ranges = [slot_stats.whole()];
            let batch = client.read_async_batch(&ranges)?;
            let pending = PendingFrameRead {
                frame,
                has_readings,
                has_pair_stats,
                batch,
                _readings: readings,
                _pair_stats: slot_stats,
            };
            self.pending_reads.push_back(pending);
        } else {
            self.take_frame(frame, Vec::new(), None);
        }

        self.maybe_prefetch_steady_state();

        Ok(())
    }

    fn finish_pending_read(&mut self, pending: PendingFrameRead) -> Result<(), GpuError> {
        let PendingFrameRead {
            frame,
            has_readings,
            has_pair_stats,
            batch,
            ..
        } = pending;

        let (host_readings, cut) = batch.finish_with(|slices| {
            let mut cursor = 0usize;
            let host_readings: Arc<[f32]> = if has_readings {
                let reading_words: &[f32] = bytemuck::cast_slice(slices[cursor]);
                cursor += 1;
                Arc::from(reading_words)
            } else {
                Arc::from([])
            };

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

    /// Records stream frame `frame`'s cell `readings` and the `cut` flag of the pair ending at it.
    fn take_frame(&mut self, frame: u64, readings: impl Into<Arc<[f32]>>, cut: Option<bool>) {
        self.cells.record(frame, readings);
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

    /// Records stream frame `frame` as if its cells read `readings`, on the host and the device.
    #[cfg(test)]
    pub(crate) fn record_for_test(
        &mut self,
        client: &GpuClient,
        frame: u64,
        readings: &[f32],
        cut: Option<bool>,
    ) -> Result<(), GpuError> {
        let index = self.reading_slot(frame);
        let slot = &mut self.slots[index];
        slot.readings = client.upload(readings)?;
        slot.frame = Some(frame);

        let host_readings = readings.to_vec();
        self.take_frame(frame, host_readings, cut);

        Ok(())
    }

    /// Fits the scene of stream frame `centre`, predicts its map and returns its frame sigma,
    /// normalised so 1 is 255 codes.
    ///
    /// `newest` is the last frame the window may reach. Every frame within the window's radius up
    /// to it must have been queued, so a missing frame only ever marks the stream's edge. A centre
    /// fitted again over the same window keeps its last fit, sigma and map.
    pub(crate) fn fit_centre(
        &mut self,
        client: &GpuClient,
        centre: u64,
        newest: u64,
    ) -> Result<f32, anyhow::Error> {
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
            return Ok(fitted.sigma);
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
        let WindowFit { fit, sigma, readable } = fitted;
        if !readable {
            warn_unreadable_window();
        }

        let sigma_words = [sigma];
        let sigma_bytes = bytemuck::cast_slice(&sigma_words);
        self.sigma.update(client, sigma_bytes)?;

        let map = if self.writes_map {
            let map = self.predict_map(client, &fit, centre)?;
            Some(map)
        } else {
            None
        };

        if let Some(trace) = self.trace.as_mut() {
            let entry = FitTrace { centre, sigma, map };
            trace.fits.push(entry);
        }

        self.fitted = Some(FittedCentre { centre, last, sigma });
        let prefetch_newest = self.highest_recorded.unwrap_or(0).min(newest);
        self.prefetch(centre + 1, prefetch_newest)?;

        Ok(sigma)
    }

    /// Checks every frame of the window of `centre` up to `last` has its cell readings.
    fn check_window(&self, centre: u64, last: u64) -> Result<(), anyhow::Error> {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let first = centre.saturating_sub(radius);

        for frame in first..=last {
            let recorded = self.cells.readings(frame).is_some();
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

        (first..=last).all(|frame| self.cells.readings(frame).is_some())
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
        let samples = window_samples(centre, &self.cells, &self.cuts, NOISE_WINDOW_RADIUS);
        let centre_readings = self.cells.readings(centre).expect("the centre is recorded");

        fit_window(&samples, centre_readings, self.limits)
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

        let sample_frames = window_sample_slices(centre, &self.cells, &self.cuts, NOISE_WINDOW_RADIUS);
        let readings = self.cells.readings_arc(centre).expect("the centre is recorded");
        let limits = self.limits;
        let worker = self.prefetch_worker.get_or_insert_with(PrefetchWorker::spawn);
        #[cfg(test)]
        let thread_id = worker.thread_id;
        let job = PrefetchJob {
            sample_frames,
            readings,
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

    /// Predicts the map of `centre` from `fit`, reusing `self.map` when untraced.
    fn predict_map(
        &mut self,
        client: &GpuClient,
        fit: &SceneFit,
        centre: u64,
    ) -> Result<GpuBuffer, anyhow::Error> {
        let index = self.reading_slot(centre);
        let slot = &self.slots[index];
        ensure!(
            slot.frame == Some(centre),
            "the cell readings of stream frame {centre} are no longer on the device"
        );

        let words = coefficient_words(fit);
        let bytes = bytemuck::cast_slice(&words);
        match self.coefficients.as_mut() {
            Some(coefficients) => coefficients.update(client, bytes)?,
            None => self.coefficients = Some(MirroredBuffer::new(client, bytes)?),
        }

        let coefficients = self
            .coefficients
            .as_ref()
            .expect("the coefficients were just written");
        let map = if self.trace.is_some() {
            let cells = cell_map_len(self.shape.width, self.shape.height) as u64;
            let map_bytes = (cells * WORD_BYTES).max(WORD_BYTES);
            client.alloc(map_bytes)?
        } else {
            self.map.clone()
        };
        let frame_geometry = FrameGeometry {
            width: self.shape.width,
            height: self.shape.height,
        };
        run_map_predict(
            client,
            &slot.readings,
            coefficients.buffer(),
            &map,
            frame_geometry,
        )?;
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

/// An empty cell history of `shape` frames that keeps `frames` frames.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn cell_history(shape: SceneShape, frames: usize) -> CellHistory {
    let columns = shape.width.div_ceil(CELL_SIZE);
    let rows = shape.height.div_ceil(CELL_SIZE);

    CellHistory::new(columns, rows, frames)
}

/// A cell map filled with `NaN`, one entry per cell of a `width` by `height` frame.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn nan_cell_map(client: &GpuClient, width: u32, height: u32) -> Result<GpuBuffer, GpuError> {
    let cells = cell_map_len(width, height).max(1);
    let values = vec![f32::NAN; cells];

    client.upload(&values)
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl Drop for SceneReading {
    fn drop(&mut self) {
        self.join_prefetched();
    }
}
