use std::collections::HashMap;
use std::fs::File;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::thread;

use anyhow::Context;
use av_denoise::grain::{DiffBitDepth, DiffFrameFormat, DiffFrameView, TargetUnitWindow, UnitMeasurement};
use av_denoise::{
    Depth,
    FrameLayout,
    GrainChunk,
    IndexedGrainChunk,
    PlanarDenoiser,
    PlaneOptions,
    Planes,
    SharedDevice,
};
use av1_fgs::{FrameGrainMap, IvfIndex, slice_and_rewrite_ivf, slice_ivf_raw};

use crate::pipeline::bestsource::BestSourceReader;
use crate::pipeline::worker::{WorkerPlacement, WorkerSettings};
use crate::progress::ApplyProgressBar;

pub(crate) fn diff_frame_format(
    layout: FrameLayout,
    color_range: bool,
    measure_chroma: bool,
) -> Result<DiffFrameFormat, anyhow::Error> {
    let depth = match layout.depth {
        Depth::Eight => DiffBitDepth::Eight,
        Depth::Ten => DiffBitDepth::Ten,
        Depth::Twelve => DiffBitDepth::Twelve,
        other => anyhow::bail!("unsupported AV1 decoded bit depth for direct-diff measurement: {other:?}"),
    };

    Ok(DiffFrameFormat {
        width: layout.width,
        height: layout.height,
        depth,
        full_range: color_range,
        measure_chroma,
    })
}

pub(super) fn planes_to_diff_view(planes: &Planes, keep_chroma: bool) -> DiffFrameView<'_> {
    DiffFrameView {
        y: &planes.y,
        chroma: keep_chroma.then_some((&planes.u, &planes.v)),
    }
}

pub(super) struct CachedBaseFrame {
    y: Vec<u8>,
    chroma: Option<(Vec<u8>, Vec<u8>)>,
}

impl CachedBaseFrame {
    /// Moves plane buffers from `planes` without cloning, dropping chroma when disabled.
    pub(super) fn from_planes(planes: Planes, keep_chroma: bool) -> Self {
        Self {
            y: planes.y,
            chroma: keep_chroma.then_some((planes.u, planes.v)),
        }
    }

    pub(super) fn as_view(&self) -> DiffFrameView<'_> {
        DiffFrameView {
            y: &self.y,
            chroma: self.chroma.as_ref().map(|(u, v)| (u.as_slice(), v.as_slice())),
        }
    }

    fn byte_len(&self) -> usize {
        self.y.len()
            + self
                .chroma
                .as_ref()
                .map_or(0, |(u, v)| u.len().saturating_add(v.len()))
    }
}

pub(crate) struct BaseWindowCache {
    budget_bytes: usize,
    used_bytes: usize,
    reserved_bytes: usize,
    pub(super) entries: HashMap<usize, Vec<CachedBaseFrame>>,
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) pass_hits: u64,
    pub(super) pass_misses: u64,
}

impl BaseWindowCache {
    pub(crate) fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            reserved_bytes: 0,
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
            pass_hits: 0,
            pass_misses: 0,
        }
    }

    pub(super) fn contains(&self, unit_id: usize) -> bool {
        self.entries.contains_key(&unit_id)
    }

    pub(super) fn reset_pass_stats(&mut self) {
        self.pass_hits = 0;
        self.pass_misses = 0;
    }

    pub(super) fn remaining_bytes(&self) -> usize {
        self.budget_bytes
            .saturating_sub(self.used_bytes.saturating_add(self.reserved_bytes))
    }

    pub(super) fn record_lookup(&mut self, hit: bool) {
        if hit {
            self.hits += 1;
            self.pass_hits += 1;
        } else {
            self.misses += 1;
            self.pass_misses += 1;
        }
    }

    pub(super) fn frame_byte_len(format: DiffFrameFormat) -> usize {
        let chroma_bytes = if format.measure_chroma {
            format.chroma_byte_len().saturating_mul(2)
        } else {
            0
        };

        format.luma_byte_len().saturating_add(chroma_bytes)
    }

    pub(super) fn can_fit(&self, window_bytes: usize) -> bool {
        self.used_bytes
            .saturating_add(self.reserved_bytes)
            .saturating_add(window_bytes)
            <= self.budget_bytes
    }

    fn try_reserve(&mut self, window_bytes: usize) -> bool {
        if self.can_fit(window_bytes) {
            self.reserved_bytes = self.reserved_bytes.saturating_add(window_bytes);
            true
        } else {
            false
        }
    }

    fn commit_reserved(&mut self, unit_id: usize, frames: Vec<CachedBaseFrame>, reserved_bytes: usize) {
        self.reserved_bytes = self.reserved_bytes.saturating_sub(reserved_bytes);
        let bytes: usize = frames.iter().map(CachedBaseFrame::byte_len).sum();
        if let Some(old) = self.entries.insert(unit_id, frames) {
            let old_bytes: usize = old.iter().map(CachedBaseFrame::byte_len).sum();
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
    }

    fn release_reserved(&mut self, reserved_bytes: usize) {
        self.reserved_bytes = self.reserved_bytes.saturating_sub(reserved_bytes);
    }

    pub(super) fn insert_if_fits(&mut self, unit_id: usize, frames: Vec<CachedBaseFrame>) -> bool {
        let bytes: usize = frames.iter().map(CachedBaseFrame::byte_len).sum();
        if !self.can_fit(bytes) {
            return false;
        }

        if let Some(old) = self.entries.insert(unit_id, frames) {
            let old_bytes: usize = old.iter().map(CachedBaseFrame::byte_len).sum();
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
        }

        self.used_bytes = self.used_bytes.saturating_add(bytes);
        true
    }

    pub(super) fn retain_active(&mut self, active_unit_ids: &[usize]) {
        self.entries.retain(|unit_id, frames| {
            let keep = active_unit_ids.contains(unit_id);
            if !keep {
                let bytes: usize = frames.iter().map(CachedBaseFrame::byte_len).sum();
                self.used_bytes = self.used_bytes.saturating_sub(bytes);
            }

            keep
        });
    }
}

fn accumulate_luma_histogram(planes: &Planes, depth: Depth, hist: &mut [u64; 256]) {
    match depth {
        Depth::Eight => {
            for &sample in &planes.y {
                hist[usize::from(sample)] += 1;
            }
        },
        Depth::Ten | Depth::Twelve => {
            let shift = depth.bits() - 8;
            for pair in planes.y.as_chunks::<2>().0 {
                let value = u16::from_le_bytes(*pair);
                let bin = ((value >> shift) as usize).min(255);
                hist[bin] += 1;
            }
        },
        Depth::Sixteen | Depth::Float => {},
    }
}

/// Maximum number of Pass-0 windows accumulated before one batched grain-chunk drain.
const PASS0_DRAIN_BATCH_WINDOWS: usize = 8;

/// Caps in-flight unretired staging uploads per worker (critical on Metal where each frame plane
/// allocates a fresh staging buffer until GPU completion).
const PASS0_MAX_BATCH_UPLOAD_BYTES: usize = 256 * 1024 * 1024;

pub(super) fn pass0_drain_batch_windows(
    ordered: &[(TargetUnitWindow, RangeInclusive<u64>)],
    layout: FrameLayout,
) -> usize {
    let frame_wire_bytes = layout.luma_bytes() + 2 * layout.chroma_bytes();
    let max_window_frames = ordered
        .iter()
        .map(|(_, range)| (*range.end() - *range.start() + 1) as usize)
        .max()
        .unwrap_or(1);
    let window_upload_bytes = max_window_frames.saturating_mul(frame_wire_bytes).max(1);

    PASS0_DRAIN_BATCH_WINDOWS.min((PASS0_MAX_BATCH_UPLOAD_BYTES / window_upload_bytes).max(1))
}

fn push_and_flush_window_discard(
    denoiser: &mut PlanarDenoiser,
    frames: &[Planes],
) -> Result<(), anyhow::Error> {
    for planes in frames {
        denoiser.push_discard(planes)?;
    }

    denoiser.flush_discard()
}

fn split_indexed_chunks_by_stream(
    chunks: Vec<IndexedGrainChunk>,
    expected_streams: usize,
    plane_label: &str,
) -> Result<Vec<Vec<GrainChunk>>, anyhow::Error> {
    let mut groups: Vec<Vec<GrainChunk>> = Vec::with_capacity(expected_streams);
    for entry in chunks {
        if entry.first_stream_frame == 0 {
            groups.push(Vec::new());
        }

        let group = groups.last_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "batched Pass-0 {plane_label} drain started at non-zero stream frame {}",
                entry.first_stream_frame
            )
        })?;
        group.push(entry.chunk);
    }

    if groups.len() != expected_streams {
        anyhow::bail!(
            "batched Pass-0 {plane_label} drain returned {} stream groups for {expected_streams} pending windows",
            groups.len()
        );
    }

    Ok(groups)
}

fn drain_batched_measurements(
    denoiser: &mut PlanarDenoiser,
    pending_units: &mut Vec<(usize, [u64; 256])>,
    keep_chroma: bool,
) -> Result<Vec<UnitMeasurement>, anyhow::Error> {
    if pending_units.is_empty() {
        return Ok(Vec::new());
    }

    let units = std::mem::take(pending_units);
    let drained = denoiser.drain_indexed_grain_chunks()?;
    let luma_groups = split_indexed_chunks_by_stream(drained.luma, units.len(), "luma")?;
    let chroma_groups = if keep_chroma {
        split_indexed_chunks_by_stream(drained.chroma, units.len(), "chroma")?
    } else {
        vec![Vec::new(); units.len()]
    };

    let measurements = units
        .into_iter()
        .zip(luma_groups)
        .zip(chroma_groups)
        .map(
            |(((unit_id, luma_histogram), luma_chunks), chroma_chunks)| UnitMeasurement {
                unit_id,
                luma_chunks,
                chroma_chunks,
                luma_histogram,
            },
        )
        .collect();

    Ok(measurements)
}

pub(super) fn build_base_ivf(
    input: &Path,
    index: &IvfIndex,
    windows: &[TargetUnitWindow],
    dest_path: &Path,
    progress: Option<&ApplyProgressBar>,
) -> anyhow::Result<(PathBuf, HashMap<usize, RangeInclusive<u64>>, u64)> {
    let mut base_ranges: HashMap<usize, RangeInclusive<u64>> = HashMap::with_capacity(windows.len());
    let window_ranges: Vec<RangeInclusive<u64>> = windows
        .iter()
        .map(|window| window.window_first..=window.window_last)
        .collect();

    if index.sequence().film_grain_params_present {
        if let Some(bar) = progress {
            bar.set_spinner("stripping existing FGS");
        }
        let base_file = File::create(dest_path)
            .with_context(|| format!("unable to create temp base IVF at {}", dest_path.display()))?;
        let zero_map = FrameGrainMap::new(index.display_frame_count() as usize);
        let (_, sliced_map) = slice_and_rewrite_ivf(input, base_file, index, &window_ranges, &zero_map)?;
        for (window, range) in windows.iter().zip(sliced_map.window_ranges) {
            base_ranges.insert(window.unit_id, range);
        }

        return Ok((dest_path.to_path_buf(), base_ranges, sliced_map.total_frames));
    }

    if index.selected_gop_frames(&window_ranges) < index.display_frame_count() {
        if let Some(bar) = progress {
            bar.set_spinner("slicing base IVF");
        }
        let base_file = File::create(dest_path)
            .with_context(|| format!("unable to create temp base IVF at {}", dest_path.display()))?;
        let (_, sliced_map) = slice_ivf_raw(input, base_file, index, &window_ranges)?;
        for (window, range) in windows.iter().zip(sliced_map.window_ranges) {
            base_ranges.insert(window.unit_id, range);
        }

        return Ok((dest_path.to_path_buf(), base_ranges, sliced_map.total_frames));
    }

    for window in windows {
        base_ranges.insert(window.unit_id, window.window_first..=window.window_last);
    }

    Ok((input.to_path_buf(), base_ranges, index.display_frame_count()))
}

struct WindowJob {
    unit_id: usize,
    frames: Vec<Planes>,
    luma_histogram: [u64; 256],
    keep_for_cache: bool,
    keep_chroma: bool,
    reserved_bytes: usize,
    batch_windows: usize,
}

enum WorkerEvent {
    Cached {
        unit_id: usize,
        frames: Vec<CachedBaseFrame>,
        reserved_bytes: usize,
    },
    Measurements(Vec<UnitMeasurement>),
    Error {
        err: anyhow::Error,
        reserved_bytes: usize,
    },
}

struct MeasureWorker {
    worker_id: usize,
    opts: PlaneOptions,
    layout: FrameLayout,
    shared: SharedDevice,
    placement: WorkerPlacement,
    job_rx: crossbeam_channel::Receiver<WindowJob>,
    res_tx: crossbeam_channel::Sender<WorkerEvent>,
    denoiser: Option<PlanarDenoiser>,
    pending_units: Vec<(usize, [u64; 256])>,
    keep_chroma: bool,
}

impl MeasureWorker {
    fn ensure_denoiser(&mut self) -> Result<&mut PlanarDenoiser, anyhow::Error> {
        if self.denoiser.is_none() {
            let created = match self.placement {
                WorkerPlacement::SharedDevice => {
                    PlanarDenoiser::create_on_lane(&self.opts, self.layout, &self.shared, self.worker_id)
                },
                WorkerPlacement::SharedQueuesOrOwnDevice => PlanarDenoiser::create_on_lane_or_own(
                    &self.opts,
                    self.layout,
                    &self.shared,
                    self.worker_id,
                ),
            }?;
            self.denoiser = Some(created);
        }

        Ok(self.denoiser.as_mut().expect("denoiser initialized"))
    }

    fn flush_pending(&mut self) -> bool {
        if self.pending_units.is_empty() {
            return true;
        }

        let Some(denoiser) = self.denoiser.as_mut() else {
            return true;
        };

        let drained = drain_batched_measurements(denoiser, &mut self.pending_units, self.keep_chroma);
        let event = match drained {
            Ok(batch) => WorkerEvent::Measurements(batch),
            Err(err) => WorkerEvent::Error {
                err,
                reserved_bytes: 0,
            },
        };

        self.res_tx.send(event).is_ok()
    }

    fn run(mut self) {
        while let Ok(job) = self.job_rx.recv() {
            self.keep_chroma = job.keep_chroma;

            let push_outcome = self
                .ensure_denoiser()
                .and_then(|denoiser| push_and_flush_window_discard(denoiser, &job.frames));
            if let Err(err) = push_outcome {
                drop(job.frames);
                if self
                    .res_tx
                    .send(WorkerEvent::Error {
                        err,
                        reserved_bytes: job.reserved_bytes,
                    })
                    .is_err()
                {
                    return;
                }
                continue;
            }

            if job.keep_for_cache {
                let cached: Vec<CachedBaseFrame> = job
                    .frames
                    .into_iter()
                    .map(|planes| CachedBaseFrame::from_planes(planes, job.keep_chroma))
                    .collect();
                let sent = self.res_tx.send(WorkerEvent::Cached {
                    unit_id: job.unit_id,
                    frames: cached,
                    reserved_bytes: job.reserved_bytes,
                });
                if sent.is_err() {
                    return;
                }
            } else {
                drop(job.frames);
            }

            self.pending_units.push((job.unit_id, job.luma_histogram));
            if self.pending_units.len() >= job.batch_windows && !self.flush_pending() {
                return;
            }
        }

        let _ = self.flush_pending();
    }
}

pub(crate) struct MeasureRunner(MeasureRunnerInner);

enum MeasureRunnerInner {
    Single(Box<PlanarDenoiser>),
    Pool {
        tx: Option<crossbeam_channel::Sender<WindowJob>>,
        rx: crossbeam_channel::Receiver<WorkerEvent>,
        handles: Vec<thread::JoinHandle<()>>,
    },
}

impl MeasureRunner {
    pub(crate) fn new(
        opts: &PlaneOptions,
        layout: FrameLayout,
        workers: usize,
        shared_device: bool,
    ) -> Result<Self, anyhow::Error> {
        let settings = WorkerSettings::for_run(workers, false, shared_device);
        let lanes = if opts.deterministic { 1 } else { workers };
        let shared = SharedDevice::new(lanes);

        if workers <= 1 {
            let denoiser = PlanarDenoiser::create_on_lane(opts, layout, &shared, 0)?;
            return Ok(Self(MeasureRunnerInner::Single(Box::new(denoiser))));
        }

        let (job_tx, job_rx) = crossbeam_channel::bounded::<WindowJob>(0);
        let (res_tx, res_rx) = crossbeam_channel::unbounded::<WorkerEvent>();
        let mut handles = Vec::with_capacity(workers);

        for worker_id in 0..workers {
            let worker = MeasureWorker {
                worker_id,
                opts: opts.clone(),
                layout,
                shared: shared.clone(),
                placement: settings.placement,
                job_rx: job_rx.clone(),
                res_tx: res_tx.clone(),
                denoiser: None,
                pending_units: Vec::new(),
                keep_chroma: false,
            };
            let handle = thread::spawn(move || worker.run());
            handles.push(handle);
        }

        Ok(Self(MeasureRunnerInner::Pool {
            tx: Some(job_tx),
            rx: res_rx,
            handles,
        }))
    }

    pub(crate) fn measure_base_pass(
        &mut self,
        base_reader: &mut BestSourceReader,
        ivf_layout: FrameLayout,
        ordered: &[(TargetUnitWindow, RangeInclusive<u64>)],
        diff_format: DiffFrameFormat,
        base_cache: &mut BaseWindowCache,
        progress: &ApplyProgressBar,
    ) -> Result<Vec<UnitMeasurement>, anyhow::Error> {
        let active_count = ordered.len();
        let keep_chroma = diff_format.measure_chroma;
        let frame_bytes = BaseWindowCache::frame_byte_len(diff_format);
        let batch_windows = pass0_drain_batch_windows(ordered, ivf_layout);

        match &mut self.0 {
            MeasureRunnerInner::Single(denoiser) => {
                let mut measurements = Vec::with_capacity(active_count);
                let mut pending_units = Vec::with_capacity(batch_windows);
                for (scene_idx, (window, base_range)) in ordered.iter().enumerate() {
                    progress.set_base_scene(scene_idx + 1, active_count);
                    let len = (*base_range.end() - *base_range.start() + 1) as usize;
                    let mut frames = Vec::with_capacity(len);
                    let mut hist = [0u64; 256];
                    for frame_idx in *base_range.start()..=*base_range.end() {
                        let planes = base_reader.read_planes_at(frame_idx as i64, ivf_layout)?;
                        accumulate_luma_histogram(&planes, ivf_layout.depth, &mut hist);
                        frames.push(planes);
                        progress.inc_frame();
                    }

                    push_and_flush_window_discard(denoiser, &frames)?;

                    let window_bytes = len.saturating_mul(frame_bytes);
                    if base_cache.can_fit(window_bytes) {
                        let cached: Vec<CachedBaseFrame> = frames
                            .into_iter()
                            .map(|planes| CachedBaseFrame::from_planes(planes, keep_chroma))
                            .collect();
                        base_cache.insert_if_fits(window.unit_id, cached);
                    } else {
                        drop(frames);
                    }

                    pending_units.push((window.unit_id, hist));
                    if pending_units.len() >= batch_windows {
                        let batch = drain_batched_measurements(denoiser, &mut pending_units, keep_chroma)?;
                        measurements.extend(batch);
                    }
                }

                if !pending_units.is_empty() {
                    let batch = drain_batched_measurements(denoiser, &mut pending_units, keep_chroma)?;
                    measurements.extend(batch);
                }

                Ok(measurements)
            },
            MeasureRunnerInner::Pool { tx, rx, .. } => {
                let sender = tx.as_ref().expect("worker pool is active");
                for (scene_idx, (window, base_range)) in ordered.iter().enumerate() {
                    progress.set_base_scene(scene_idx + 1, active_count);
                    let len = (*base_range.end() - *base_range.start() + 1) as usize;
                    let mut frames = Vec::with_capacity(len);
                    let mut hist = [0u64; 256];
                    for frame_idx in *base_range.start()..=*base_range.end() {
                        let planes = base_reader.read_planes_at(frame_idx as i64, ivf_layout)?;
                        accumulate_luma_histogram(&planes, ivf_layout.depth, &mut hist);
                        frames.push(planes);
                        progress.inc_frame();
                    }
                    let window_bytes = len.saturating_mul(frame_bytes);
                    let keep_for_cache = base_cache.try_reserve(window_bytes);
                    let reserved_bytes = if keep_for_cache { window_bytes } else { 0 };
                    if sender
                        .send(WindowJob {
                            unit_id: window.unit_id,
                            frames,
                            luma_histogram: hist,
                            keep_for_cache,
                            keep_chroma,
                            reserved_bytes,
                            batch_windows,
                        })
                        .is_err()
                    {
                        base_cache.release_reserved(reserved_bytes);
                        anyhow::bail!("closed-loop measurement worker disconnected");
                    }
                }

                // Close the job channel so workers flush their final partial batches and exit.
                drop(tx.take());

                let mut measurements = Vec::with_capacity(active_count);
                let mut first_err: Option<anyhow::Error> = None;
                while let Ok(event) = rx.recv() {
                    match event {
                        WorkerEvent::Cached {
                            unit_id,
                            frames,
                            reserved_bytes,
                        } => {
                            base_cache.commit_reserved(unit_id, frames, reserved_bytes);
                        },
                        WorkerEvent::Measurements(batch) => {
                            measurements.extend(batch);
                        },
                        WorkerEvent::Error { err, reserved_bytes } => {
                            base_cache.release_reserved(reserved_bytes);
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        },
                    }
                }

                if let Some(err) = first_err {
                    return Err(err);
                }

                if measurements.len() != active_count {
                    anyhow::bail!(
                        "Pass-0 measurement pool returned {} measurements for {active_count} active windows",
                        measurements.len()
                    );
                }

                Ok(measurements)
            },
        }
    }

    pub(crate) fn shutdown(mut self) -> Result<(), anyhow::Error> {
        if let MeasureRunnerInner::Pool { tx, handles, .. } = &mut self.0 {
            drop(tx.take());
            for handle in handles.drain(..) {
                handle
                    .join()
                    .map_err(|panic| anyhow::anyhow!("measurement worker panicked: {panic:?}"))?;
            }
        }

        Ok(())
    }
}

impl Drop for MeasureRunner {
    fn drop(&mut self) {
        if let MeasureRunnerInner::Pool { tx, handles, .. } = &mut self.0 {
            drop(tx.take());
            for handle in handles.drain(..) {
                let _ = handle.join();
            }
        }
    }
}
