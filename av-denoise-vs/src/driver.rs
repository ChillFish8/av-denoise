use std::ops::Range;
use std::sync::Mutex;

use anyhow::{Error, Result, anyhow, bail};
use av_denoise::tune::{SearchMode, TuneOutcome, TuneRequest, is_tuned};
use av_denoise::{
    FrameLayout,
    MAX_PENDING,
    PlanarDenoiser,
    PlaneOptions,
    Planes,
    ReseedWindow,
    push_needs_retry,
};

use crate::avds::{AvdsCollector, AvdsConfig};
use crate::frames::clipped_window_range;
use crate::stream::{OutputBuffer, Outstanding, Plan, Step, StreamGeometry, StreamPlanner, lookback_for};

/// How many emitted frames to accumulate before draining GPU grain chunks to disk.
const AVDS_DRAIN_INTERVAL: usize = 96;

/// The running pipeline, the planner tracking it, and the outputs no request has taken yet.
struct State {
    denoiser: PlanarDenoiser,
    planner: StreamPlanner,
    buffer: OutputBuffer<Planes>,
    /// Set when this configuration has no stored tuning result, so the first request tunes.
    tuning_pending: bool,
    avds: Option<AvdsCollector>,
    stream_origin: Option<usize>,
    stream_valid_from: usize,
    emitted_since_drain: usize,
}

/// The shape of the clip a [StreamDriver] renders.
#[derive(Debug, Clone, Copy)]
pub struct ClipShape {
    pub layout: FrameLayout,
    pub frames: usize,
    /// The worker threads that request frames at once.
    pub threads: usize,
}

/// Renders any output frame of a clip from one [PlanarDenoiser] stream shared by every request.
///
/// VapourSynth may request frames from several threads and in any order. The driver catches the
/// stream up, rebuilds it at the requested frame, or serves a buffered output, as its planner decides.
pub struct StreamDriver {
    geometry: StreamGeometry,
    /// Requests [StreamDriver::register] has taken, kept apart from [State] so registering one never
    /// waits on GPU work.
    outstanding: Mutex<Outstanding>,
    state: Mutex<State>,
}

impl StreamDriver {
    /// Builds the denoiser `options` describe for a clip of `shape`.
    pub fn new(options: &PlaneOptions, shape: ClipShape) -> Result<Self, Error> {
        Self::new_with_avds(options, shape, None)
    }

    /// Builds the denoiser `options` describe for a clip of `shape`, optionally exporting grain
    /// measurements to `avds`.
    pub fn new_with_avds(
        options: &PlaneOptions,
        shape: ClipShape,
        avds: Option<AvdsConfig>,
    ) -> Result<Self, Error> {
        let avds = avds
            .map(|config| AvdsCollector::new(&config.path, &config.meta, shape.frames))
            .transpose()?;

        let settled_tuning = options.tuning.after_tuning();
        let settled_options = PlaneOptions {
            tuning: settled_tuning,
            ..options.clone()
        };

        let tuning_pending = !is_tuned(options, shape.layout);
        if tuning_pending {
            tracing::warn!(
                "no tuning results are stored for this device, so av-denoise tunes once before the first \
                 frame. Run `av-denoise tune` with the same options beforehand to avoid the wait"
            );
        }

        let build_options = if tuning_pending { options } else { &settled_options };
        let denoiser = PlanarDenoiser::create(build_options, shape.layout)?;
        let span = denoiser.window_span();

        let lookback = lookback_for(shape.threads);
        let last_frame = shape.frames.saturating_sub(1);
        let geometry = StreamGeometry {
            span,
            lookback,
            lead: MAX_PENDING,
            last_frame,
        };

        let planner = StreamPlanner::new(geometry);
        let state = State {
            denoiser,
            planner,
            buffer: OutputBuffer::new(),
            tuning_pending,
            avds,
            stream_origin: None,
            stream_valid_from: 0,
            emitted_since_drain: 0,
        };

        Ok(Self {
            geometry,
            outstanding: Mutex::new(Outstanding::default()),
            state: Mutex::new(state),
        })
    }

    pub fn geometry(&self) -> StreamGeometry {
        self.geometry
    }

    /// How many outputs are currently in flight in the denoiser.
    #[doc(hidden)]
    pub fn in_flight_count(&self) -> usize {
        let state = self.state.lock().expect("denoiser mutex poisoned");
        state.planner.in_flight()
    }

    /// Marks output `n` as requested, before its frame is rendered.
    pub fn register(&self, n: usize) {
        let mut outstanding = self.outstanding.lock().expect("outstanding mutex poisoned");
        outstanding.register(n);
    }

    /// Marks output `n` as served or failed.
    pub fn finish(&self, n: usize) {
        let mut outstanding = self.outstanding.lock().expect("outstanding mutex poisoned");
        outstanding.finish(n);
    }

    /// Renders output frame `n`, reading source frames through `fetch`.
    ///
    /// Any error leaves the stream dead, so the next request rebuilds it.
    pub fn render(&self, n: usize, fetch: impl Fn(usize) -> Result<Planes, Error>) -> Result<Planes, Error> {
        let mut state = self.state.lock().expect("denoiser mutex poisoned");

        let result = self.render_locked(&mut state, n, &fetch);
        if result.is_err() {
            handle_render_error(&mut state);
        }

        result
    }

    fn render_locked(
        &self,
        state: &mut State,
        n: usize,
        fetch: &impl Fn(usize) -> Result<Planes, Error>,
    ) -> Result<Planes, Error> {
        if state.tuning_pending {
            let tuned = self.tune_on(state, n, fetch);
            state.planner.kill();
            state.stream_origin = None;
            state.emitted_since_drain = 0;
            tuned?;
        }

        let buffered = state.buffer.contains(n);
        let plan = {
            let outstanding = self.outstanding.lock().expect("outstanding mutex poisoned");
            state.planner.plan(n, buffered, &outstanding)
        };

        match plan {
            Plan::Serve => {},
            Plan::Advance { steps } => {
                self.run_steps(state, steps, fetch)?;
            },
            Plan::Reseed { start, steps } => {
                self.reseed_at(state, start, fetch)?;
                self.run_steps(state, steps, fetch)?;
            },
        }

        receive_until(state, n)?;

        let denoised = state
            .buffer
            .take(n)
            .ok_or_else(|| anyhow!("output frame {n} was never produced"))?;

        let capacity = self.geometry.buffer_capacity();
        state.buffer.evict_to(capacity);

        finish_served_frame(state, n)?;

        Ok(denoised)
    }

    /// Tunes the denoiser on the frames the clip holds for request `n`, once.
    ///
    /// The frames the request already asked for are the tuning frames, looped as needed. A skipped
    /// pass never fails the request, but a denoiser that cannot be rebuilt after tuning does.
    fn tune_on(
        &self,
        state: &mut State,
        n: usize,
        fetch: &impl Fn(usize) -> Result<Planes, Error>,
    ) -> Result<(), Error> {
        state.tuning_pending = false;

        let range = self.geometry.request_range(n);
        let indices: Vec<usize> = range.collect();
        let fetched = fetch_all(&indices, fetch);
        let window = match fetched {
            Ok(window) => window,
            Err(error) => {
                tracing::warn!(%error, "cannot fetch frames to tune on, using the untuned kernels");
                return Ok(());
            },
        };

        let request = TuneRequest {
            force: false,
            mode: SearchMode::Families,
            ..TuneRequest::default()
        };
        let report = state.denoiser.tune(&window, &request)?;

        match report.outcome {
            TuneOutcome::Tuned => tracing::warn!(
                keys = report.tuned_keys,
                partial_keys = report.partial_keys,
                "av-denoise finished tuning"
            ),
            TuneOutcome::AlreadyTuned => {},
            TuneOutcome::Skipped(reason) => tracing::info!(%reason, "av-denoise did not tune"),
        }

        Ok(())
    }

    /// Rebuilds the stream so it has produced output `start`, buffering it and any clip-end tail.
    fn reseed_at(
        &self,
        state: &mut State,
        start: usize,
        fetch: &impl Fn(usize) -> Result<Planes, Error>,
    ) -> Result<(), Error> {
        if state.stream_origin.is_some() {
            drain_or_discard_avds(state)?;
            state.stream_origin = None;
        }

        let span = self.geometry.span;
        let last_frame = self.geometry.last_frame;

        let range = clipped_window_range(start, span.behind, span.ahead, last_frame);
        let first_index = *range.start();
        let last_index = *range.end();
        let indices: Vec<usize> = range.collect();
        let window = fetch_all(&indices, fetch)?;

        let at_clip_start = first_index == 0;
        let at_clip_end = last_index == last_frame;
        if !at_clip_start && !at_clip_end {
            let denoised = state.denoiser.reseed(&window)?;
            state.buffer.insert(start, denoised);
            state.planner.reseeded(start);
            state.stream_origin = Some(first_index);
            state.stream_valid_from = start;
            state.emitted_since_drain += 1;
            return Ok(());
        }

        let request = ReseedWindow {
            frames: &window,
            target: start - first_index,
            at_clip_start,
            at_clip_end,
        };

        let outputs = state.denoiser.reseed_window(request)?;
        for (offset, denoised) in outputs.into_iter().enumerate() {
            state.buffer.insert(start + offset, denoised);
        }

        state.planner.reseeded(start);
        state.stream_origin = Some(first_index);
        state.stream_valid_from = if at_clip_start { 0 } else { start };

        if at_clip_end {
            drain_or_discard_avds(state)?;
            state.stream_origin = None;
        } else {
            state.emitted_since_drain += 1;
        }

        Ok(())
    }

    /// Runs each step in order, buffering every output the stream hands back along the way.
    fn run_steps(
        &self,
        state: &mut State,
        steps: Range<usize>,
        fetch: &impl Fn(usize) -> Result<Planes, Error>,
    ) -> Result<(), Error> {
        for step in steps {
            match self.geometry.step(step) {
                Step::Push(source) => {
                    let planes = fetch(source)?;
                    push_with_drain(state, &planes)?;
                },
                Step::Flush => {
                    flush_into_buffer(state)?;
                },
            }
        }

        Ok(())
    }
}

fn fetch_all(
    indices: &[usize],
    fetch: &impl Fn(usize) -> Result<Planes, Error>,
) -> Result<Vec<Planes>, Error> {
    indices.iter().map(|&index| fetch(index)).collect()
}

/// Pushes one frame, first receiving one output into the buffer when the queue is full.
fn push_with_drain(state: &mut State, planes: &Planes) -> Result<(), Error> {
    let first_attempt = state.denoiser.push(planes);
    if push_needs_retry(first_attempt)? {
        receive_one(state)?;
        state.denoiser.push(planes)?;
    }

    state.planner.pushed();
    Ok(())
}

/// Receives the oldest in-flight output into the buffer.
fn receive_one(state: &mut State) -> Result<(), Error> {
    let index = state
        .planner
        .received()
        .ok_or_else(|| anyhow!("no output is in flight to receive"))?;

    receive_output(state, index)
}

/// Receives in-flight outputs into the buffer until `target` is ready, leaving later frames in
/// flight so CPU and GPU stay overlapped across sequential requests.
fn receive_until(state: &mut State, target: usize) -> Result<(), Error> {
    while !state.buffer.contains(target) {
        receive_one(state)?;
    }

    Ok(())
}

fn receive_output(state: &mut State, index: usize) -> Result<(), Error> {
    let received = state.denoiser.recv()?;
    let denoised = received.ok_or_else(|| anyhow!("the stream yielded nothing for output {index}"))?;
    state.buffer.insert(index, denoised);
    state.emitted_since_drain += 1;
    Ok(())
}

/// Flushes the stream's in-flight and tail outputs into the buffer. The stream ends.
fn flush_into_buffer(state: &mut State) -> Result<(), Error> {
    let mut outputs = Vec::new();
    state.denoiser.flush(|planes| outputs.push(planes))?;

    let indices = state.planner.flushed();
    if outputs.len() != indices.len() {
        bail!(
            "the clip's final flush produced {} frames, expected {}",
            outputs.len(),
            indices.len()
        );
    }

    for (index, denoised) in indices.zip(outputs) {
        state.buffer.insert(index, denoised);
    }

    drain_or_discard_avds(state)?;
    state.stream_origin = None;

    Ok(())
}

fn drain_or_discard_avds(state: &mut State) -> Result<(), Error> {
    let Some(avds) = state.avds.as_mut() else {
        state.emitted_since_drain = 0;
        return Ok(());
    };

    if avds.is_active() {
        if let Some(origin) = state.stream_origin {
            let chunks = state.denoiser.drain_indexed_grain_chunks()?;
            avds.record_chunks(origin, state.stream_valid_from, chunks)?;
        } else {
            state.denoiser.discard_grain_chunks();
        }
    } else {
        state.denoiser.discard_grain_chunks();
    }

    state.emitted_since_drain = 0;
    Ok(())
}

fn finish_served_frame(state: &mut State, frame: usize) -> Result<(), Error> {
    let Some(avds) = state.avds.as_mut() else {
        return Ok(());
    };

    avds.mark_served(frame);

    if avds.is_active() {
        let need_final_drain = avds.all_served() && !avds.all_measured();
        let need_periodic_drain =
            state.stream_origin.is_some() && state.emitted_since_drain >= AVDS_DRAIN_INTERVAL;

        if need_final_drain || need_periodic_drain {
            drain_or_discard_avds(state)?;
        }

        let avds = state.avds.as_mut().expect("avds collector present");
        if avds.is_ready_to_finalize() {
            avds.finalize()?;
        } else if avds.all_served() {
            avds.abort();
            bail!("avds export could not complete because grain measurements were lost for served frames");
        }
    } else if state.emitted_since_drain >= AVDS_DRAIN_INTERVAL {
        drain_or_discard_avds(state)?;
    }

    Ok(())
}

fn handle_render_error(state: &mut State) {
    let active_avds = state.avds.as_ref().is_some_and(AvdsCollector::is_active);
    if active_avds && state.stream_origin.is_some() {
        if let Err(error) = drain_or_discard_avds(state) {
            tracing::warn!(%error, "unable to rescue grain chunks after render error");
            state.denoiser.discard_grain_chunks();
            state.buffer.clear();
        }
    } else {
        state.denoiser.discard_grain_chunks();
    }

    state.planner.kill();
    state.stream_origin = None;
    state.emitted_since_drain = 0;
}
