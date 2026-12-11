#![expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Once;
use std::task::{Context, Poll, Waker};
use std::thread::JoinHandle;

use anyhow::{Context as _, ensure};
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::{Handle, ServerError};

use super::cells::{
    CellStack,
    MemberTables,
    StackMember,
    cell_readings_len,
    clip_limits,
    run_cell_colour,
    run_scene_cells,
    stack_lags,
};
use super::fit::{CellSample, SceneFit, fit_scene};
use super::map::{coefficient_words, frame_sigma, run_map_predict};
use super::window::{CellHistory, CutHistory, window_samples};
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::engine::{BLOCK_1D, MAX_GRID_1D, copy_words_into};
use crate::motion::pass::kernels::STATS_CUT;
use crate::motion::pass::ring::{PAIR_STATS_WORDS, PassRing};
use crate::nlmeans::kernels::gpu_copy;
use crate::nlmeans::mirror::MirroredBuffer;
use crate::noise::NOISE_WINDOW_RADIUS;
use crate::noise::colour::ColourSource;

fn cubecl_nan_cell_map(client: &Client, width: u32, height: u32) -> Handle {
    let len = cell_map_len(width, height);
    let cells = vec![f32::NAN; len];
    let bytes = f32::as_bytes(&cells);

    client.create_from_slice(bytes)
}

/// The buffers a readback gives.
type ReadResult = Result<Vec<Bytes>, ServerError>;

/// A readback of one frame's cell readings and pair stats.
type ReadFuture = Pin<Box<dyn Future<Output = ReadResult> + Send>>;

/// A readback that was issued as it was queued.
enum PendingRead {
    Done(ReadResult),
    Waiting(ReadFuture),
}

impl PendingRead {
    /// Issues the readback of `handles` on `client` at once.
    ///
    /// The read is only issued on its first poll, so it is polled once here.
    fn start(client: &Client, handles: Vec<Handle>) -> Self {
        let client = client.clone();
        let read = async move { client.read_async(handles).await };
        let mut future: ReadFuture = Box::pin(read);
        let mut context = Context::from_waker(Waker::noop());

        match future.as_mut().poll(&mut context) {
            Poll::Ready(result) => Self::Done(result),
            Poll::Pending => Self::Waiting(future),
        }
    }

    fn wait(self) -> ReadResult {
        match self {
            Self::Done(result) => result,
            Self::Waiting(future) => cubecl::future::block_on(future),
        }
    }
}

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
struct PlaneSlot {
    frame: Option<u64>,
    plane: Handle,
}

/// One frame's cell readings and the stats of the pair ending at it.
struct ReadingSlot {
    frame: Option<u64>,
    readings: Handle,
    pair_stats: Handle,
}

/// A frame whose readback is in flight.
struct PendingFrame {
    frame: u64,
    /// Whether the pass holds the pair ending at the frame.
    has_pair: bool,
    read: PendingRead,
}

/// A fit running on a worker thread ahead of its fold.
struct PrefetchedFit {
    centre: u64,
    /// The last frame of the window it reads.
    last: u64,
    worker: JoinHandle<WindowFit>,
}

impl PrefetchedFit {
    fn join(self) -> Result<WindowFit, anyhow::Error> {
        let message = format!("the scene fit of stream frame {} panicked", self.centre);
        let joined = self.worker.join();

        joined.map_err(|_| anyhow::anyhow!(message))
    }
}

/// The window a fit read and the frame sigma it gave.
#[derive(Debug, Clone, Copy)]
struct FittedCentre {
    centre: u64,
    /// The last frame of the window.
    last: u64,
    sigma: f32,
}

/// What the fit of one window gave.
struct WindowFit {
    fit: SceneFit,
    /// The frame sigma of the window's centre, normalised so 1 is 255 codes.
    sigma: f32,
    /// Whether any cell of the window read a level.
    readable: bool,
}

/// The scene fit of a window's `samples` and the frame sigma of its centre's `readings`.
fn fit_window(samples: &[CellSample], readings: &[f32], limits: (f32, f32)) -> WindowFit {
    let fit = fit_scene(samples, limits);
    let sigma = frame_sigma(&fit, readings, limits);
    let readable = samples.iter().any(|sample| sample.level.is_finite());

    WindowFit { fit, sigma, readable }
}

/// Warns, once per process, that a window held no cell with a level to read.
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
#[cfg_attr(not(test), expect(dead_code, reason = "legacy CubeCL removed in Wave 4"))]
pub(crate) struct FitTrace {
    pub centre: u64,
    /// The frame sigma, normalised so 1 is 255 codes.
    pub sigma: f32,
    /// The map the fit predicted, `None` when the reading writes no map.
    pub map: Option<Handle>,
}

/// The fits and cut flags a reading took since its trace started.
#[derive(Default)]
pub(crate) struct SceneTrace {
    pub fits: Vec<FitTrace>,
    /// Each pair's cut flag as the history took it, by the pair's later frame.
    pub cuts: Vec<(u64, bool)>,
}

/// The tracked cell readings, scene fits and luma map of one stream.
///
/// Each frame's cells are read once the motion pass holds its stack, and read back to the host.
/// The fit of a centre reads every frame within [NOISE_WINDOW_RADIUS] of it that shares its scene,
/// so it is a pure function of the frames in its window.
pub(crate) struct SceneReading {
    shape: SceneShape,
    limits: (f32, f32),
    planes: Vec<PlaneSlot>,
    slots: Vec<ReadingSlot>,
    tables: MemberTables,
    cells: CellHistory,
    cuts: CutHistory,
    history_frames: usize,
    pending: VecDeque<PendingFrame>,
    colour: Option<ColourSource>,
    coefficients: Option<MirroredBuffer>,
    /// The map of the last fitted centre, one level per cell in 8-bit codes.
    map: Handle,
    /// Whether each fit predicts a map, which only a consumer of the map needs.
    writes_map: bool,
    /// The last frame sigma, normalised, in one device word.
    sigma: MirroredBuffer,
    trace: Option<SceneTrace>,
    /// The fit of the next centre, started on a worker after the last fold.
    prefetched: Option<PrefetchedFit>,
    /// The window of the last fit and the frame sigma it gave.
    fitted: Option<FittedCentre>,
}

impl SceneReading {
    /// A reading of `shape` frames whose pass ring holds `ring_slots` centre slots.
    pub(crate) fn new(client: &Client, shape: SceneShape, ring_slots: u32) -> Self {
        let pixels = (shape.width * shape.height) as usize;
        let plane_bytes = pixels * size_of::<f32>();
        let readings_bytes = cell_readings_len(shape.width, shape.height) * size_of::<f32>();
        let stats_bytes = PAIR_STATS_WORDS as usize * size_of::<u32>();

        // The stacks at a stream's start reach `2 * reach` frames ahead of the centre.
        let plane_count = 2 * shape.reach + 2;
        let planes = (0..plane_count)
            .map(|_| PlaneSlot {
                frame: None,
                plane: client.empty(plane_bytes),
            })
            .collect();

        let slot_count = shape.delay + 1;
        let slots = (0..slot_count)
            .map(|_| ReadingSlot {
                frame: None,
                readings: client.empty(readings_bytes),
                pair_stats: client.empty(stats_bytes),
            })
            .collect();

        let history_frames = (NOISE_WINDOW_RADIUS + shape.delay + 1) as usize;
        let cells = cell_history(shape, history_frames);
        let cuts = CutHistory::new(history_frames);
        let limits = clip_limits(shape.bit_depth, shape.full_range);
        let map = cubecl_nan_cell_map(client, shape.width, shape.height);
        let sigma_words = [0.0f32];
        let sigma_bytes = f32::as_bytes(&sigma_words);
        let sigma = MirroredBuffer::new(client, sigma_bytes);

        Self {
            shape,
            limits,
            planes,
            slots,
            tables: MemberTables::new(ring_slots),
            cells,
            cuts,
            history_frames,
            pending: VecDeque::new(),
            colour: None,
            coefficients: None,
            map,
            writes_map: false,
            sigma,
            trace: None,
            prefetched: None,
            fitted: None,
        }
    }

    /// Makes each fit predict the luma map, before the first push.
    #[cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]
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
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn limits(&self) -> (f32, f32) {
        self.limits
    }

    /// The centre and last frame of the fit running on a worker, and the worker, `None` without one.
    #[cfg(test)]
    pub(crate) fn prefetched_for_test(&self) -> Option<(u64, u64, std::thread::ThreadId)> {
        let prefetched = self.prefetched.as_ref()?;
        let worker = prefetched.worker.thread().id();

        Some((prefetched.centre, prefetched.last, worker))
    }

    /// Keeps a [SceneTrace] of every fit and cut flag from now on.
    #[cfg_attr(not(test), expect(dead_code, reason = "legacy CubeCL removed in Wave 4"))]
    pub(crate) fn start_trace(&mut self) {
        self.trace = Some(SceneTrace::default());
    }

    /// What was traced since [Self::start_trace], emptying the trace.
    #[cfg_attr(not(test), expect(dead_code, reason = "legacy CubeCL removed in Wave 4"))]
    pub(crate) fn take_trace(&mut self) -> SceneTrace {
        let trace = self.trace.as_mut().map(std::mem::take);
        trace.unwrap_or_default()
    }

    /// The luma map of the last fitted centre, which holds no value before the first fit.
    #[cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]
    pub(crate) fn map(&self) -> &Handle {
        &self.map
    }

    /// The last frame sigma in one device word, normalised so 1 is 255 codes.
    #[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
    pub(crate) fn sigma_handle(&self) -> &Handle {
        self.sigma.handle()
    }

    /// Forgets every frame, so frame indices may name new pictures.
    pub(crate) fn reset(&mut self) {
        for plane in &mut self.planes {
            plane.frame = None;
        }

        for slot in &mut self.slots {
            slot.frame = None;
        }

        self.drain_pending();
        self.prefetched = None;
        self.fitted = None;
        self.cells = cell_history(self.shape, self.history_frames);
        self.cuts = CutHistory::new(self.history_frames);
    }

    /// Copies stream frame `frame`'s luma plane from `source`, which holds `source_len` values, at
    /// element `offset`.
    pub(crate) fn store_plane(
        &mut self,
        client: &Client,
        source: &Handle,
        source_len: usize,
        offset: u32,
        frame: u64,
    ) {
        let pixels = self.shape.width * self.shape.height;
        let index = (frame % self.planes.len() as u64) as usize;
        let slot = &mut self.planes[index];
        let grid = pixels.div_ceil(BLOCK_1D).min(MAX_GRID_1D);
        let total_threads = grid * BLOCK_1D;

        unsafe {
            let source_arg = BufferArg::from_raw_parts(source.clone(), source_len);
            let target_arg = BufferArg::from_raw_parts(slot.plane.clone(), pixels as usize);

            gpu_copy::launch_unchecked(
                client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(BLOCK_1D),
                source_arg,
                target_arg,
                offset,
                0,
                pixels,
                total_threads,
            );
        }

        slot.frame = Some(frame);
    }

    fn plane(&self, frame: u64) -> Option<&Handle> {
        let index = (frame % self.planes.len() as u64) as usize;
        let slot = &self.planes[index];

        (slot.frame == Some(frame)).then_some(&slot.plane)
    }

    fn reading_slot(&self, frame: u64) -> usize {
        (frame % self.slots.len() as u64) as usize
    }

    /// Reads the cells of stream frame `frame` and starts reading them back.
    ///
    /// The frame's pass sits in `ring` slot `centre_slot` and holds the lags in `held`. Its stack
    /// takes the four held lags nearest it whose planes are kept. `pair_stats`, when the pass holds
    /// the pair from the frame before, holds that pair's stats words. With a colour source, a frame
    /// whose block means are no longer held is an error.
    pub(crate) fn queue_frame(
        &mut self,
        client: &Client,
        ring: &PassRing,
        centre_slot: u32,
        frame: u64,
        held: &[i32],
        pair_stats: Option<&Handle>,
    ) -> Result<(), anyhow::Error> {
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
        let planes: Vec<Handle> = lags
            .iter()
            .map(|lag| {
                let member = (frame as i64 + i64::from(*lag)) as u64;
                let plane = self.plane(member).expect("a kept lag's plane is held");
                plane.clone()
            })
            .collect();
        let members: Vec<StackMember> = lags
            .iter()
            .zip(&planes)
            .map(|(lag, plane)| StackMember { lag: *lag, plane })
            .collect();

        let index = self.reading_slot(frame);
        let readings = self.slots[index].readings.clone();
        let stack = CellStack {
            width: self.shape.width,
            height: self.shape.height,
            centre: &centre,
            members: &members,
        };
        run_scene_cells(client, ring, centre_slot, &stack, &mut self.tables, &readings)?;

        if let Some(source) = self.colour.as_ref() {
            let frame_index = frame as u32;
            let means = source.held_means(frame_index)?;
            run_cell_colour(client, &means, &readings, self.shape.width, self.shape.height);
        }

        let slot_stats = self.slots[index].pair_stats.clone();
        if let Some(stats) = pair_stats {
            let words = PAIR_STATS_WORDS as usize;
            copy_words_into(client, stats, &slot_stats, words);
        }

        let read = PendingRead::start(client, vec![readings, slot_stats]);
        let pending = PendingFrame {
            frame,
            has_pair: pair_stats.is_some(),
            read,
        };

        self.slots[index].frame = Some(frame);
        self.pending.push_back(pending);

        Ok(())
    }

    /// Waits out every readback in flight and drops what it read.
    ///
    /// A readback dropped before it completes leaves its staging buffer mapped, which fails the
    /// next submit that reuses it.
    fn drain_pending(&mut self) {
        for pending in self.pending.drain(..) {
            let _ = pending.read.wait();
        }
    }

    /// Takes the readbacks of every frame up to `last` into the histories.
    fn resolve_through(&mut self, last: u64) -> Result<(), anyhow::Error> {
        while let Some(pending) = self.pending.front() {
            if pending.frame > last {
                return Ok(());
            }

            let pending = self.pending.pop_front().expect("the front frame is pending");
            let buffers = pending.read.wait()?;
            let readings = f32::from_bytes(&buffers[0]).to_vec();
            let stats = u32::from_bytes(&buffers[1]);
            let cut = pending.has_pair.then(|| stats[STATS_CUT as usize] != 0);

            self.take_frame(pending.frame, readings, cut);
        }

        Ok(())
    }

    /// Records stream frame `frame`'s cell `readings` and the `cut` flag of the pair ending at it.
    fn take_frame(&mut self, frame: u64, readings: Vec<f32>, cut: Option<bool>) {
        self.cells.record(frame, readings);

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
        client: &Client,
        frame: u64,
        readings: &[f32],
        cut: Option<bool>,
    ) {
        let index = self.reading_slot(frame);
        let bytes = f32::as_bytes(readings);
        let slot = &mut self.slots[index];
        slot.readings = client.create_from_slice(bytes);
        slot.frame = Some(frame);

        let host_readings = readings.to_vec();
        self.take_frame(frame, host_readings, cut);
    }

    /// Fits the scene of stream frame `centre`, predicts its map and returns its frame sigma,
    /// normalised so 1 is 255 codes.
    ///
    /// `newest` is the last frame the window may reach. Every frame within the window's radius up
    /// to it must have been queued, so a missing frame only ever marks the stream's edge. A centre
    /// fitted again over the same window keeps its last fit, sigma and map.
    pub(crate) fn fit_centre(
        &mut self,
        client: &Client,
        centre: u64,
        newest: u64,
    ) -> Result<f32, anyhow::Error> {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let last = newest.min(centre + radius);
        self.resolve_through(last)?;
        self.check_window(centre, last)?;

        let refit = self
            .fitted
            .filter(|fitted| fitted.centre == centre && fitted.last == last);
        if let Some(fitted) = refit {
            self.prefetch(centre + 1, newest)?;
            return Ok(fitted.sigma);
        }

        let prefetched = self.prefetched.take();
        let matching = prefetched.filter(|fit| fit.centre == centre && fit.last == last);
        let fitted = match matching {
            Some(prefetched) => prefetched.join()?,
            None => self.fit_now(centre),
        };
        let WindowFit { fit, sigma, readable } = fitted;
        if !readable {
            warn_unreadable_window();
        }

        let sigma_words = [sigma];
        let sigma_bytes = f32::as_bytes(&sigma_words);
        self.sigma.update(client, sigma_bytes);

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
        self.prefetch(centre + 1, newest)?;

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

        self.resolve_through(last)?;
        self.check_window(centre, last)?;

        let samples = window_samples(centre, &self.cells, &self.cuts, NOISE_WINDOW_RADIUS);
        let centre_readings = self.cells.readings(centre).expect("the centre is recorded");
        let readings = centre_readings.to_vec();
        let limits = self.limits;
        let worker = std::thread::spawn(move || fit_window(&samples, &readings, limits));

        self.prefetched = Some(PrefetchedFit { centre, last, worker });

        Ok(())
    }

    /// Predicts the map of `centre` from `fit` into a fresh map buffer.
    fn predict_map(&mut self, client: &Client, fit: &SceneFit, centre: u64) -> Result<Handle, anyhow::Error> {
        let index = self.reading_slot(centre);
        let slot = &self.slots[index];
        ensure!(
            slot.frame == Some(centre),
            "the cell readings of stream frame {centre} are no longer on the device"
        );

        let words = coefficient_words(fit);
        let bytes = f32::as_bytes(&words);
        match self.coefficients.as_mut() {
            Some(coefficients) => coefficients.update(client, bytes),
            None => self.coefficients = Some(MirroredBuffer::new(client, bytes)),
        }

        let coefficients = self
            .coefficients
            .as_ref()
            .expect("the coefficients were just written");
        let cells = cell_map_len(self.shape.width, self.shape.height);
        let map = client.empty(cells * size_of::<f32>());
        let width = self.shape.width;
        let height = self.shape.height;
        run_map_predict(client, &slot.readings, coefficients.handle(), &map, width, height);
        self.map = map.clone();

        Ok(map)
    }
}

/// An empty cell history of `shape` frames that keeps `frames` frames.
fn cell_history(shape: SceneShape, frames: usize) -> CellHistory {
    let columns = shape.width.div_ceil(CELL_SIZE);
    let rows = shape.height.div_ceil(CELL_SIZE);

    CellHistory::new(columns, rows, frames)
}

impl Drop for SceneReading {
    fn drop(&mut self) {
        self.drain_pending();
    }
}
