use std::collections::HashMap;
use std::fs::File;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::thread;

use anyhow::Context;
use av_denoise::grain::{DiffBitDepth, DiffFrameFormat, DiffFrameView, TargetUnitWindow, UnitMeasurement};
use av_denoise::{Depth, FrameLayout, PlanarDenoiser, PlaneOptions, Planes, SharedDevice, push_needs_retry};
use av1_fgs::{FrameGrainMap, IvfIndex, slice_and_rewrite_ivf, slice_ivf_raw};

use crate::pipeline::bestsource::BestSourceReader;
use crate::pipeline::worker::{WorkerPlacement, WorkerSettings};
use crate::progress::ApplyProgressBar;

pub(super) fn diff_frame_format(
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

pub(super) struct BaseWindowCache {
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
    pub(super) fn new(budget_bytes: usize) -> Self {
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

fn measure_window_on_denoiser(
    denoiser: &mut PlanarDenoiser,
    frames: &[Planes],
    unit_id: usize,
    luma_histogram: [u64; 256],
) -> Result<UnitMeasurement, anyhow::Error> {
    for planes in frames {
        let push_result = denoiser.push(planes);
        if push_needs_retry(push_result)? {
            let _ = denoiser.recv()?;
            denoiser.push(planes)?;
        }
    }

    denoiser.flush(|_| {})?;
    let drained = denoiser.drain_grain_chunks()?;

    Ok(UnitMeasurement {
        unit_id,
        luma_chunks: drained.luma,
        chroma_chunks: drained.chroma,
        luma_histogram,
    })
}

fn wrap_measurement_outcome(
    outcome: Result<UnitMeasurement, anyhow::Error>,
    frames: Vec<Planes>,
    keep_for_cache: bool,
    keep_chroma: bool,
    reserved_bytes: usize,
) -> WorkerOutcome {
    match outcome {
        Ok(measurement) => {
            let cached = if keep_for_cache {
                let moved: Vec<CachedBaseFrame> = frames
                    .into_iter()
                    .map(|planes| CachedBaseFrame::from_planes(planes, keep_chroma))
                    .collect();
                Some((moved, reserved_bytes))
            } else {
                drop(frames);
                None
            };

            Ok((measurement, cached))
        },
        Err(err) => {
            drop(frames);
            Err((err, reserved_bytes))
        },
    }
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
}

type WorkerOutcome = Result<(UnitMeasurement, Option<(Vec<CachedBaseFrame>, usize)>), (anyhow::Error, usize)>;

pub(super) struct MeasureRunner(MeasureRunnerInner);

enum MeasureRunnerInner {
    Single(Box<PlanarDenoiser>),
    Pool {
        tx: Option<crossbeam_channel::Sender<WindowJob>>,
        rx: crossbeam_channel::Receiver<WorkerOutcome>,
        handles: Vec<thread::JoinHandle<()>>,
    },
}

impl MeasureRunner {
    pub(super) fn new(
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
        let (res_tx, res_rx) = crossbeam_channel::unbounded::<WorkerOutcome>();
        let mut handles = Vec::with_capacity(workers);

        for worker_id in 0..workers {
            let opts = opts.clone();
            let shared = shared.clone();
            let job_rx = job_rx.clone();
            let res_tx = res_tx.clone();
            let placement = settings.placement;

            let handle = thread::spawn(move || {
                let mut denoiser_slot: Option<PlanarDenoiser> = None;
                while let Ok(job) = job_rx.recv() {
                    if denoiser_slot.is_none() {
                        let created = match placement {
                            WorkerPlacement::SharedDevice => {
                                PlanarDenoiser::create_on_lane(&opts, layout, &shared, worker_id)
                            },
                            WorkerPlacement::SharedQueuesOrOwnDevice => {
                                PlanarDenoiser::create_on_lane_or_own(&opts, layout, &shared, worker_id)
                            },
                        };

                        match created {
                            Ok(denoiser) => denoiser_slot = Some(denoiser),
                            Err(err) => {
                                let _ = res_tx.send(Err((err, job.reserved_bytes)));
                                continue;
                            },
                        }
                    }
                    let denoiser = denoiser_slot.as_mut().expect("denoiser initialized");
                    let outcome =
                        measure_window_on_denoiser(denoiser, &job.frames, job.unit_id, job.luma_histogram);
                    let wrapped = wrap_measurement_outcome(
                        outcome,
                        job.frames,
                        job.keep_for_cache,
                        job.keep_chroma,
                        job.reserved_bytes,
                    );
                    if res_tx.send(wrapped).is_err() {
                        break;
                    }
                }
            });
            handles.push(handle);
        }

        Ok(Self(MeasureRunnerInner::Pool {
            tx: Some(job_tx),
            rx: res_rx,
            handles,
        }))
    }

    pub(super) fn measure_base_pass(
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

        match &mut self.0 {
            MeasureRunnerInner::Single(denoiser) => {
                let mut measurements = Vec::with_capacity(active_count);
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
                    let measurement = measure_window_on_denoiser(denoiser, &frames, window.unit_id, hist)?;
                    let window_bytes = len.saturating_mul(frame_bytes);
                    if base_cache.can_fit(window_bytes) {
                        let cached: Vec<CachedBaseFrame> = frames
                            .into_iter()
                            .map(|planes| CachedBaseFrame::from_planes(planes, keep_chroma))
                            .collect();
                        base_cache.insert_if_fits(window.unit_id, cached);
                    }
                    measurements.push(measurement);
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
                        })
                        .is_err()
                    {
                        base_cache.release_reserved(reserved_bytes);
                        anyhow::bail!("closed-loop measurement worker disconnected");
                    }
                }

                let mut measurements = Vec::with_capacity(active_count);
                let mut first_err: Option<anyhow::Error> = None;
                for _ in 0..active_count {
                    match rx
                        .recv()
                        .map_err(|_| anyhow::anyhow!("closed-loop measurement worker disconnected"))?
                    {
                        Ok((measurement, cached)) => {
                            if let Some((frames, reserved)) = cached {
                                base_cache.commit_reserved(measurement.unit_id, frames, reserved);
                            }
                            measurements.push(measurement);
                        },
                        Err((err, reserved)) => {
                            base_cache.release_reserved(reserved);
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        },
                    }
                }

                if let Some(err) = first_err {
                    return Err(err);
                }

                Ok(measurements)
            },
        }
    }

    pub(super) fn shutdown(mut self) -> Result<(), anyhow::Error> {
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
