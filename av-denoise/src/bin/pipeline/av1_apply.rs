use std::collections::HashMap;
use std::fs::File;
use std::io::IsTerminal;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::thread;

use anyhow::Context;
use av_denoise::avds::{
    AV1_CHROMA_TABLE_GROUPS,
    AV1_TABLE_GROUPS,
    AvdsFrame,
    AvdsGroup,
    AvdsMeta,
    chroma_unavailable,
    read_avds_groups,
    scenes_from_rows,
};
use av_denoise::grain::{
    ClosedLoopFitter,
    DiffBitDepth,
    DiffFrameFormat,
    DiffFrameView,
    DiffWindowAccumulator,
    FittedEntry,
    TargetUnitWindow,
    UnitMeasurement,
    format_table,
};
use av_denoise::tune::{SearchMode, TuneRequest, is_tuned, tune_planes, tuning_frame_count};
use av_denoise::{
    Algorithm,
    ChannelIntent,
    DenoisingMode,
    Depth,
    FrameLayout,
    GrainMode,
    Nl4dOptions,
    PlanarDenoiser,
    PlaneOptions,
    Planes,
    SharedDevice,
    push_needs_retry,
    selected_device_memory_bytes,
};
use av1_fgs::{
    ChromaGrainParams,
    FilmGrainParams,
    FrameGrainMap,
    Subsampling as Av1Subsampling,
    rewrite_ivf,
    scan_ivf,
    slice_and_rewrite_ivf,
};
use avtbx_bestsource::IndexCache;

use super::bestsource::{BestSourceReader, open_bestsource};
use super::resolve_workers;
use super::staged_file::StagedFile;
use super::tune::worker_options;
use super::worker::{WorkerPlacement, WorkerSettings};
use crate::cli::{Args, Av1ApplyArgs, log_runs, seed_scorer};
use crate::progress::{ApplyProgressBar, ProgressVisibility, TuneProgressBar};

/// Default RAM budget for cached grain-free base windows (`1 GiB`).
const DEFAULT_BASE_CACHE_BYTES: usize = 1024 * 1024 * 1024;

/// Converts one core `FittedEntry` into `av1-fgs`'s bitstream `FilmGrainParams`.
///
/// Returns `None` (`apply_grain = 0`) when `zero_strength` is true or all enabled planes have
/// all-zero scaling points.
pub(crate) fn fitted_entry_to_av1_params(
    entry: &FittedEntry,
    zero_strength: bool,
) -> Option<FilmGrainParams> {
    if zero_strength || entry.points.is_empty() || entry.points.len() > 14 {
        return None;
    }

    let luma_points = entry.points.clone();
    let luma_ar_coeffs = coeffs_to_i8(&entry.ar_coeffs).to_vec();
    let chroma = entry.chroma.as_ref().and_then(|[cb, cr]| {
        if cb.points.len() > 10 || cr.points.len() > 10 {
            return None;
        }

        let mut cb_ar_coeffs = coeffs_to_i8(&cb.ar_coeffs).to_vec();
        cb_ar_coeffs.push(0);
        let mut cr_ar_coeffs = coeffs_to_i8(&cr.ar_coeffs).to_vec();
        cr_ar_coeffs.push(0);

        Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: cb.points.clone(),
            cr_points: cr.points.clone(),
            cb_ar_coeffs,
            cr_ar_coeffs,
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
        })
    });

    let params = FilmGrainParams {
        seed: entry.seed,
        ar_coeff_lag: 3,
        ar_shift: entry.ar_shift as u8,
        scaling_shift: entry.scaling_shift as u8,
        grain_scale_shift: entry.grain_scale_shift as u8,
        overlap_flag: true,
        luma_points,
        luma_ar_coeffs,
        chroma,
    };

    if params.is_zero() { None } else { Some(params) }
}

fn coeffs_to_i8(coeffs: &[i32; 24]) -> [i8; 24] {
    coeffs.map(|coeff| coeff.clamp(-128, 127) as i8)
}

fn build_frame_grain_map(entries: &[FittedEntry], frame_count: u64, zero_strength: bool) -> FrameGrainMap {
    let mut per_frame = vec![None; frame_count as usize];
    for entry in entries {
        let params = fitted_entry_to_av1_params(entry, zero_strength);
        let start = entry.first_frame.min(frame_count) as usize;
        let end = (entry.last_frame + 1).min(frame_count) as usize;
        for slot in &mut per_frame[start..end] {
            *slot = params.clone();
        }
    }

    FrameGrainMap::from_vec(per_frame)
}

fn diff_frame_format(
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

fn planes_to_diff_view(planes: &Planes, keep_chroma: bool) -> DiffFrameView<'_> {
    DiffFrameView {
        y: &planes.y,
        chroma: keep_chroma.then_some((&planes.u, &planes.v)),
    }
}

struct CachedBaseFrame {
    y: Vec<u8>,
    chroma: Option<(Vec<u8>, Vec<u8>)>,
}

impl CachedBaseFrame {
    /// Moves plane buffers from `planes` without cloning, dropping chroma when disabled.
    fn from_planes(planes: Planes, keep_chroma: bool) -> Self {
        Self {
            y: planes.y,
            chroma: keep_chroma.then_some((planes.u, planes.v)),
        }
    }

    fn as_view(&self) -> DiffFrameView<'_> {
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

struct BaseWindowCache {
    budget_bytes: usize,
    used_bytes: usize,
    reserved_bytes: usize,
    entries: HashMap<usize, Vec<CachedBaseFrame>>,
    hits: u64,
    misses: u64,
}

impl BaseWindowCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            reserved_bytes: 0,
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    fn frame_byte_len(format: DiffFrameFormat) -> usize {
        let chroma_bytes = if format.measure_chroma {
            format.chroma_byte_len().saturating_mul(2)
        } else {
            0
        };

        format.luma_byte_len().saturating_add(chroma_bytes)
    }

    fn can_fit(&self, window_bytes: usize) -> bool {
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

    fn insert_if_fits(&mut self, unit_id: usize, frames: Vec<CachedBaseFrame>) -> bool {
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

    fn get(&mut self, unit_id: usize) -> Option<&[CachedBaseFrame]> {
        if let Some(frames) = self.entries.get(&unit_id) {
            self.hits += 1;
            Some(frames.as_slice())
        } else {
            self.misses += 1;
            None
        }
    }

    fn retain_active(&mut self, active_unit_ids: &[usize]) {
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

fn prepare_base_ivf(
    args: &Av1ApplyArgs,
    index: &av1_fgs::IvfIndex,
    initial_windows: &[TargetUnitWindow],
    temp_dir: &tempfile::TempDir,
    progress: &ApplyProgressBar,
) -> anyhow::Result<(PathBuf, HashMap<usize, RangeInclusive<u64>>)> {
    let mut base_ranges: HashMap<usize, RangeInclusive<u64>> = HashMap::with_capacity(initial_windows.len());
    if !index.sequence().film_grain_params_present {
        for window in initial_windows {
            base_ranges.insert(window.unit_id, window.window_first..=window.window_last);
        }

        return Ok((args.input.clone(), base_ranges));
    }

    progress.set_spinner("stripping existing FGS");
    let base_ivf = temp_dir.path().join("base.ivf");
    let base_file = File::create(&base_ivf)
        .with_context(|| format!("unable to create temp base IVF at {}", base_ivf.display()))?;
    let window_ranges: Vec<RangeInclusive<u64>> = initial_windows
        .iter()
        .map(|window| window.window_first..=window.window_last)
        .collect();
    let zero_map = FrameGrainMap::new(index.display_frame_count() as usize);
    let (_, sliced_map) = slice_and_rewrite_ivf(&args.input, base_file, index, &window_ranges, &zero_map)?;
    for (window, range) in initial_windows.iter().zip(sliced_map.window_ranges) {
        base_ranges.insert(window.unit_id, range);
    }

    Ok((base_ivf, base_ranges))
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

enum MeasureRunner {
    Single(Box<PlanarDenoiser>),
    Pool {
        tx: Option<crossbeam_channel::Sender<WindowJob>>,
        rx: crossbeam_channel::Receiver<WorkerOutcome>,
        handles: Vec<thread::JoinHandle<()>>,
    },
}

impl MeasureRunner {
    fn new(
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
            return Ok(Self::Single(Box::new(denoiser)));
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

        Ok(Self::Pool {
            tx: Some(job_tx),
            rx: res_rx,
            handles,
        })
    }

    fn measure_base_pass(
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

        match self {
            Self::Single(denoiser) => {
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
            Self::Pool { tx, rx, .. } => {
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

    fn shutdown(mut self) -> Result<(), anyhow::Error> {
        if let Self::Pool { tx, handles, .. } = &mut self {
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
        if let Self::Pool { tx, handles, .. } = self {
            drop(tx.take());
            for handle in handles.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

fn read_avds_file(path: &Path, groups: &[AvdsGroup]) -> Result<(AvdsMeta, Vec<AvdsFrame>), anyhow::Error> {
    let shown = path.display();
    let file = File::open(path).with_context(|| format!("unable to open the grain data file at {shown}"))?;
    read_avds_groups(file, groups).with_context(|| format!("unable to read the grain data file at {shown}"))
}

/// Runs `av-denoise synthesize av1-apply`.
pub fn run_av1_apply(args: &Av1ApplyArgs, globals: &Args) -> Result<(), anyhow::Error> {
    run_av1_apply_with_cache_budget(args, globals, DEFAULT_BASE_CACHE_BYTES)
}

pub(crate) fn run_av1_apply_with_cache_budget(
    args: &Av1ApplyArgs,
    globals: &Args,
    cache_budget_bytes: usize,
) -> Result<(), anyhow::Error> {
    if args.workers == Some(0) {
        anyhow::bail!("--workers must be at least 1");
    }

    let mut fit_options = args.fit.fit_options()?;
    let visibility = ProgressVisibility::resolve(globals.progress, std::io::stderr().is_terminal());
    let progress = ApplyProgressBar::new(visibility.synthesizing);

    // Scan input IVF first so invalid bitstreams fail before opening `.avds` or GPU.
    progress.set_spinner("scanning input IVF");
    let index = scan_ivf(&args.input)?;

    // Stage output files immediately so unwritable paths fail fast.
    let staged_output = StagedFile::create(&args.output, "AV1 IVF")?;
    let staged_table = args
        .export_table
        .as_deref()
        .map(|path| StagedFile::create(path, "grain table"))
        .transpose()?;

    // Validate 4:0:0 grayscale constraint when closed-loop measurement is requested.
    if index.sequence().subsampling == Av1Subsampling::Yuv400 && args.passes > 0 {
        anyhow::bail!(
            "closed-loop av1-apply (--passes > 0) does not support 4:0:0 grayscale streams; \
             re-run with --passes 0 for open-loop bitstream apply"
        );
    }

    // Read and validate `.avds` against the scanned IVF.
    let groups: &[AvdsGroup] = if fit_options.chroma {
        &AV1_CHROMA_TABLE_GROUPS
    } else {
        &AV1_TABLE_GROUPS
    };
    let (meta, rows) = read_avds_file(&args.avds, groups)?;

    let (rate_num, rate_den) = meta.frame_rate;
    if rate_num == 0 || rate_den == 0 {
        anyhow::bail!("the grain data file's frame rate {rate_num}/{rate_den} is not valid");
    }

    let has_table = rows.iter().any(|row| row.table.is_some());
    if !rows.is_empty() && !has_table {
        anyhow::bail!("the grain data file holds no luma table measurements");
    }

    if index.display_frame_count() != meta.frames {
        anyhow::bail!(
            "frame count mismatch: IVF has {} display frames, but .avds has {} frames",
            index.display_frame_count(),
            meta.frames
        );
    }

    if (index.display_width(), index.display_height()) != (meta.width, meta.height) {
        anyhow::bail!(
            "display resolution mismatch: IVF is {}x{}, but .avds is {}x{}",
            index.display_width(),
            index.display_height(),
            meta.width,
            meta.height
        );
    }

    let bit_depth = fit_options.bit_depth.or(meta.bit_depth);
    if let Some(depth) = bit_depth
        && !(1..=16).contains(&depth)
    {
        anyhow::bail!("the bit depth {depth} is not between 1 and 16");
    }

    if fit_options.chroma {
        if let Some(reason) = chroma_unavailable(&meta, &rows) {
            tracing::warn!("chroma grain is not written, {reason}");
            fit_options = fit_options.with_chroma(false);
        } else if index.sequence().subsampling != Av1Subsampling::Yuv420 {
            tracing::warn!(
                subsampling = ?index.sequence().subsampling,
                "chroma grain is not written, input AV1 stream is not 4:2:0"
            );
            fit_options = fit_options.with_chroma(false);
        }
    }

    let scenes = scenes_from_rows(rows);
    let depth_options = match bit_depth {
        Some(depth) => fit_options.with_bit_depth(depth),
        None => fit_options,
    };
    let refine_opts = args.refine_options();
    let run_closed_loop = args.passes > 0 && depth_options.strength > 0.0;

    // Build initial safeguarded open-loop candidate parameters and SNR windows.
    progress.set_spinner("preparing initial grain");
    let mut scorer = seed_scorer(globals);
    let mut fitter = ClosedLoopFitter::new_with_progress(
        &scenes,
        &depth_options,
        &refine_opts,
        scorer.as_mut(),
        &mut |done, total| progress.update_initial_grain(done, total),
    )?;
    if index.reused_show_existing() > 0 && fitter.runs().iter().any(|run| run.mode == GrainMode::Fresh) {
        tracing::warn!(
            reused = index.reused_show_existing(),
            "input AV1 stream displays the same invisible reference frame more than once in a fresh grain run"
        );
    }

    let mut initial_windows = fitter.active_windows();
    initial_windows.sort_by_key(|window| window.window_first);

    // Optional Pass 0 base scan (nl4d once) + fast direct-diff Passes 1..=N (zero nl4d).
    let mut last_summary = None;
    if run_closed_loop && !initial_windows.is_empty() {
        let mut temp_builder = tempfile::Builder::new();
        temp_builder.prefix("av1-apply-");
        let temp_dir = match &args.temp_dir {
            Some(base) => temp_builder.tempdir_in(base),
            None => temp_builder.tempdir(),
        }
        .context("unable to create temporary directory for closed-loop pass IVFs")?;

        // Obtain guaranteed grain-free base video, stripping stale FGS if present.
        let (base_ivf_path, base_ranges) =
            prepare_base_ivf(args, &index, &initial_windows, &temp_dir, &progress)?;

        let (mut base_reader, base_info) = open_bestsource(&base_ivf_path, IndexCache::Disabled, false)?;
        let ivf_layout = base_info.layout;
        let diff_format = diff_frame_format(ivf_layout, index.sequence().color_range, depth_options.chroma)?;
        let mut base_cache = BaseWindowCache::new(cache_budget_bytes);

        // Pass 0: one-time nl4d base scan (skipped completely when --skip-base-scan is set).
        if !args.skip_base_scan {
            let nl4d_options = Nl4dOptions {
                grain_data: true,
                ..Nl4dOptions::default()
            };
            let intent = if depth_options.chroma {
                ChannelIntent::LumaChroma
            } else {
                ChannelIntent::Luma
            };
            let plane_opts = PlaneOptions {
                accelerators: globals.accelerators.clone(),
                device: globals.device,
                intent,
                mode: DenoisingMode::Temporal {
                    radius: nl4d_options.temporal_radius,
                },
                algorithm: Algorithm::Nl4d(nl4d_options),
                luma_strength: None,
                chroma_strength: None,
                luma_lambda_ht: None,
                chroma_lambda_ht: None,
                luma_sigma_scale: None,
                chroma_sigma_scale: None,
                luma_lambda_ht_scale: None,
                chroma_lambda_ht_scale: None,
                tuning: args.tuning_mode(),
                deterministic: args.deterministic,
            };

            if !is_tuned(&plane_opts, ivf_layout) {
                progress.finish();
                let available_frames = base_info
                    .estimated_frames
                    .unwrap_or(index.display_frame_count() as usize);
                let needed = tuning_frame_count(&plane_opts, ivf_layout).min(available_frames);
                let mut tune_frames = Vec::with_capacity(needed);
                for frame_idx in 0..needed {
                    tune_frames.push(base_reader.read_planes_at(frame_idx as i64, ivf_layout)?);
                }

                if !tune_frames.is_empty() {
                    let tune_bar = TuneProgressBar::new(visibility.tuning);
                    let request = TuneRequest {
                        force: false,
                        mode: SearchMode::Families,
                        progress: Some(tune_bar.callback()),
                    };
                    let _ = tune_planes(&plane_opts, ivf_layout, &tune_frames, &request);
                    tune_bar.finish();
                }
            }

            let device_mem = selected_device_memory_bytes(&globals.accelerators, &globals.device);
            let workers = resolve_workers(ivf_layout, device_mem, args.workers);
            let worker_planes = worker_options(&plane_opts);
            let mut runner = MeasureRunner::new(&worker_planes, ivf_layout, workers, args.shared_device)?;

            let mut pass0_ordered: Vec<(TargetUnitWindow, RangeInclusive<u64>)> = initial_windows
                .iter()
                .map(|window| (*window, base_ranges[&window.unit_id].clone()))
                .collect();
            pass0_ordered.sort_by_key(|(_, range)| *range.start());

            let total_base_frames: u64 = pass0_ordered
                .iter()
                .map(|(_, range)| *range.end() - *range.start() + 1)
                .sum();
            progress.start_base_scan(pass0_ordered.len(), total_base_frames);

            let base_measurements = runner.measure_base_pass(
                &mut base_reader,
                ivf_layout,
                &pass0_ordered,
                diff_format,
                &mut base_cache,
                &progress,
            )?;
            // Free all denoiser GPU VRAM immediately before Pass 1.
            runner.shutdown()?;

            let base_summary = fitter.apply_base_measurements(&base_measurements);
            progress.finish_base_scan();

            let still_active: Vec<usize> = fitter
                .active_windows()
                .iter()
                .map(|window| window.unit_id)
                .collect();
            base_cache.retain_active(&still_active);

            tracing::info!(
                pass = 0,
                converged = base_summary.converged_units,
                total = base_summary.total_units,
                cached_windows = base_cache.entries.len(),
                median_error = format_args!("{:.4}", base_summary.median_error),
                max_error = format_args!("{:.4}", base_summary.max_error),
                "base grain scan complete"
            );
            last_summary = Some(base_summary);
        }

        // Passes 1..=N: pure-CPU direct-diff r_fgs = decoded_with_fgs - decoded_without_fgs.
        let total_units = initial_windows.len();
        let pass_ivf = temp_dir.path().join("pass.ivf");
        if !fitter.active_windows().is_empty() {
            progress.start_passes(u64::from(args.passes));
        }

        let frame_bytes = BaseWindowCache::frame_byte_len(diff_format);
        for pass in 1..=args.passes {
            let active = fitter.active_windows();
            if active.is_empty() {
                break;
            }

            let entries = fitter.current_entries();
            let grain_map = build_frame_grain_map(&entries, index.display_frame_count(), false);
            let window_ranges: Vec<RangeInclusive<u64>> = active
                .iter()
                .map(|window| window.window_first..=window.window_last)
                .collect();

            let temp_file = File::create(&pass_ivf)
                .with_context(|| format!("unable to create temp IVF at {}", pass_ivf.display()))?;
            let (_, sliced_map) =
                slice_and_rewrite_ivf(&args.input, temp_file, &index, &window_ranges, &grain_map)?;

            let mut ordered: Vec<(TargetUnitWindow, RangeInclusive<u64>)> =
                active.into_iter().zip(sliced_map.window_ranges).collect();
            ordered.sort_by_key(|(_, range)| *range.start());

            let total_frames: u64 = ordered
                .iter()
                .map(|(_, range)| *range.end() - *range.start() + 1)
                .sum();
            progress.start_pass(
                u64::from(pass),
                u64::from(args.passes),
                ordered.len(),
                total_units,
                total_frames,
            );

            let (mut fgs_reader, _) = open_bestsource(&pass_ivf, IndexCache::Disabled, false)?;
            let mut diff_measurements = Vec::with_capacity(ordered.len());

            for (scene_idx, (window, fgs_range)) in ordered.iter().enumerate() {
                progress.set_scene(scene_idx + 1, ordered.len());
                let margins = fitter.diff_margins(window.unit_id);
                let mut acc = DiffWindowAccumulator::new(window.unit_id, diff_format, margins);

                if let Some(cached_frames) = base_cache.get(window.unit_id) {
                    for (cached, fgs_idx) in cached_frames.iter().zip(*fgs_range.start()..=*fgs_range.end()) {
                        let fgs_planes = fgs_reader.read_planes_at(fgs_idx as i64, ivf_layout)?;
                        let fgs_view = planes_to_diff_view(&fgs_planes, diff_format.measure_chroma);
                        acc.push_frame(&cached.as_view(), &fgs_view)?;
                        progress.inc_frame();
                    }
                } else {
                    let base_range = &base_ranges[&window.unit_id];
                    let window_len = (*base_range.end() - *base_range.start() + 1) as usize;
                    let window_bytes = window_len.saturating_mul(frame_bytes);
                    let mut to_cache = (pass < args.passes && base_cache.can_fit(window_bytes))
                        .then(|| Vec::with_capacity(window_len));

                    for (base_idx, fgs_idx) in
                        (*base_range.start()..=*base_range.end()).zip(*fgs_range.start()..=*fgs_range.end())
                    {
                        let base_planes = base_reader.read_planes_at(base_idx as i64, ivf_layout)?;
                        let fgs_planes = fgs_reader.read_planes_at(fgs_idx as i64, ivf_layout)?;
                        let cached = CachedBaseFrame::from_planes(base_planes, diff_format.measure_chroma);
                        let fgs_view = planes_to_diff_view(&fgs_planes, diff_format.measure_chroma);
                        acc.push_frame(&cached.as_view(), &fgs_view)?;
                        if let Some(buf) = &mut to_cache {
                            buf.push(cached);
                        }
                        progress.inc_frame();
                    }

                    if let Some(buf) = to_cache {
                        base_cache.insert_if_fits(window.unit_id, buf);
                    }
                }

                diff_measurements.push(acc.finish());
            }
            drop(fgs_reader);

            let summary = fitter.apply_diff_pass_measurements(pass, &diff_measurements, scorer.as_mut())?;
            let still_active: Vec<usize> = fitter
                .active_windows()
                .iter()
                .map(|window| window.unit_id)
                .collect();
            base_cache.retain_active(&still_active);
            progress.finish_pass(u64::from(pass));

            tracing::info!(
                pass,
                active = summary.active_units,
                converged = summary.converged_units,
                total = summary.total_units,
                cache_hits = base_cache.hits,
                cache_misses = base_cache.misses,
                median_error = format_args!("{:.4}", summary.median_error),
                max_error = format_args!("{:.4}", summary.max_error),
                "closed-loop direct-diff pass complete"
            );
            last_summary = Some(summary);
        }
    }

    // Finalize and rewrite full output IVF (and optional filmgrn1 table).
    let (final_entries, runs) = fitter.finalize();
    progress.set_spinner("writing output IVF");

    let zero_strength = depth_options.strength == 0.0;
    let final_map = build_frame_grain_map(&final_entries, index.display_frame_count(), zero_strength);
    let out_file = staged_output.writer()?;
    let (out_file, _) = rewrite_ivf(&args.input, out_file, &index, &final_map)?;
    staged_output.finish(&out_file)?;

    if let Some(staged_table) = staged_table {
        let table_text = format_table(&final_entries, meta.frame_rate);
        staged_table.commit(table_text.as_bytes())?;
    }

    progress.finish();
    log_runs(&runs);
    if let Some(summary) = last_summary {
        tracing::info!(
            converged = summary.converged_units,
            total = summary.total_units,
            median_error = format_args!("{:.4}", summary.median_error),
            max_error = format_args!("{:.4}", summary.max_error),
            "av1-apply finished"
        );
    }

    Ok(())
}
