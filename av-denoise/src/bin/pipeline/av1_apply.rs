use std::fs::File;
use std::io::IsTerminal;
use std::ops::RangeInclusive;
use std::path::Path;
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
use av_denoise::grain::{ClosedLoopFitter, FittedEntry, TargetUnitWindow, UnitMeasurement, format_table};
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

use super::bestsource::open_bestsource;
use super::resolve_workers;
use super::staged_file::StagedFile;
use super::tune::worker_options;
use super::worker::{WorkerPlacement, WorkerSettings};
use crate::cli::{Args, Av1ApplyArgs, log_runs, seed_scorer};
use crate::progress::{ApplyProgressBar, ProgressVisibility, TuneProgressBar};

/// Converts one core `FittedEntry` into `av1-fgs`'s bitstream `FilmGrainParams`.
///
/// Returns `None` (`apply_grain = 0`) when `zero_strength` is true or all enabled planes have
/// all-zero scaling points.
pub(crate) fn fitted_entry_to_av1_params(
    entry: &FittedEntry,
    zero_strength: bool,
) -> Option<FilmGrainParams> {
    if zero_strength {
        return None;
    }

    let luma_points = points_to_array(&entry.points)?;
    let luma_ar_coeffs = coeffs_to_i8(&entry.ar_coeffs);
    let chroma = entry.chroma.as_ref().and_then(|[cb, cr]| {
        let cb_points = points_to_array(&cb.points)?;
        let cr_points = points_to_array(&cr.points)?;
        Some(ChromaGrainParams {
            cb_points,
            cr_points,
            cb_ar_coeffs: coeffs_to_i8(&cb.ar_coeffs),
            cr_ar_coeffs: coeffs_to_i8(&cr.ar_coeffs),
        })
    });

    let params = FilmGrainParams {
        seed: entry.seed,
        ar_shift: entry.ar_shift as u8,
        scaling_shift: entry.scaling_shift as u8,
        grain_scale_shift: entry.grain_scale_shift as u8,
        luma_points,
        luma_ar_coeffs,
        chroma,
    };

    if params.is_zero() { None } else { Some(params) }
}

fn points_to_array(points: &[(u8, u8)]) -> Option<[(u8, u8); 5]> {
    if points.len() != 5 {
        return None;
    }
    let mut out = [(0u8, 0u8); 5];
    out.copy_from_slice(points);
    Some(out)
}

fn coeffs_to_i8(coeffs: &[i32; 24]) -> [i8; 24] {
    coeffs.map(|c| c.clamp(-128, 127) as i8)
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

struct WindowJob {
    unit_id: usize,
    frames: Vec<Planes>,
    luma_histogram: [u64; 256],
}

enum MeasureRunner {
    Single(Box<PlanarDenoiser>),
    Pool {
        tx: Option<crossbeam_channel::Sender<WindowJob>>,
        rx: crossbeam_channel::Receiver<Result<UnitMeasurement, anyhow::Error>>,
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
        let (res_tx, res_rx) = crossbeam_channel::unbounded::<Result<UnitMeasurement, anyhow::Error>>();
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
                                let _ = res_tx.send(Err(err));
                                continue;
                            },
                        }
                    }
                    let denoiser = denoiser_slot.as_mut().expect("denoiser initialized");
                    let outcome =
                        measure_window_on_denoiser(denoiser, &job.frames, job.unit_id, job.luma_histogram);
                    if res_tx.send(outcome).is_err() {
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

    fn measure_pass(
        &mut self,
        temp_ivf: &Path,
        ivf_layout: FrameLayout,
        ordered: &[(TargetUnitWindow, RangeInclusive<u64>)],
        progress: &ApplyProgressBar,
    ) -> Result<Vec<UnitMeasurement>, anyhow::Error> {
        let (mut reader, _) = open_bestsource(temp_ivf, IndexCache::Disabled, false)?;
        let active_count = ordered.len();

        match self {
            Self::Single(denoiser) => {
                let mut measurements = Vec::with_capacity(active_count);
                for (scene_idx, (window, sliced_range)) in ordered.iter().enumerate() {
                    progress.set_scene(scene_idx + 1, active_count);
                    let len = (*sliced_range.end() - *sliced_range.start() + 1) as usize;
                    let mut frames = Vec::with_capacity(len);
                    let mut hist = [0u64; 256];
                    for temp_idx in *sliced_range.start()..=*sliced_range.end() {
                        let planes = reader.read_planes_at(temp_idx as i64, ivf_layout)?;
                        accumulate_luma_histogram(&planes, ivf_layout.depth, &mut hist);
                        frames.push(planes);
                        progress.inc_frame();
                    }
                    let m = measure_window_on_denoiser(denoiser, &frames, window.unit_id, hist)?;
                    measurements.push(m);
                }
                Ok(measurements)
            },
            Self::Pool { tx, rx, .. } => {
                let sender = tx.as_ref().expect("worker pool is active");
                for (scene_idx, (window, sliced_range)) in ordered.iter().enumerate() {
                    progress.set_scene(scene_idx + 1, active_count);
                    let len = (*sliced_range.end() - *sliced_range.start() + 1) as usize;
                    let mut frames = Vec::with_capacity(len);
                    let mut hist = [0u64; 256];
                    for temp_idx in *sliced_range.start()..=*sliced_range.end() {
                        let planes = reader.read_planes_at(temp_idx as i64, ivf_layout)?;
                        accumulate_luma_histogram(&planes, ivf_layout.depth, &mut hist);
                        frames.push(planes);
                        progress.inc_frame();
                    }
                    sender
                        .send(WindowJob {
                            unit_id: window.unit_id,
                            frames,
                            luma_histogram: hist,
                        })
                        .map_err(|_| anyhow::anyhow!("closed-loop measurement worker disconnected"))?;
                }

                let mut measurements = Vec::with_capacity(active_count);
                for _ in 0..active_count {
                    let result = rx
                        .recv()
                        .map_err(|_| anyhow::anyhow!("closed-loop measurement worker disconnected"))??;
                    measurements.push(result);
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
    if args.workers == Some(0) {
        anyhow::bail!("--workers must be at least 1");
    }

    let mut fit_options = args.fit.fit_options()?;
    let visibility = ProgressVisibility::resolve(globals.progress, std::io::stderr().is_terminal());
    let progress = ApplyProgressBar::new(visibility.synthesizing);

    // 1. Scan input IVF first so invalid bitstreams fail before opening `.avds` or GPU.
    progress.set_spinner("scanning input IVF");
    let index = scan_ivf(&args.input)?;

    // 2. Stage output files immediately so unwritable paths fail fast.
    let staged_output = StagedFile::create(&args.output, "AV1 IVF")?;
    let staged_table = args
        .export_table
        .as_deref()
        .map(|path| StagedFile::create(path, "grain table"))
        .transpose()?;

    // 3. Validate 4:0:0 grayscale constraint when closed-loop GPU measurement is requested.
    if index.sequence().subsampling == Av1Subsampling::Yuv400 && args.passes > 0 {
        anyhow::bail!(
            "closed-loop av1-apply (--passes > 0) does not support 4:0:0 grayscale streams; \
             re-run with --passes 0 for open-loop bitstream apply"
        );
    }

    // 4. Read and validate `.avds` against the scanned IVF.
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

    // 5. Pre-loop GPU init & kernel tuning before Pass 0 / ApplyProgressBar.
    let mut scorer = seed_scorer(globals);

    let loop_setup = if run_closed_loop {
        let (mut input_reader, input_info) = open_bestsource(&args.input, IndexCache::Disabled, false)?;
        let ivf_layout = input_info.layout;
        let device_mem = selected_device_memory_bytes(&globals.accelerators, &globals.device);
        let workers = resolve_workers(ivf_layout, device_mem, args.workers);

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
            let needed =
                tuning_frame_count(&plane_opts, ivf_layout).min(index.display_frame_count() as usize);
            let mut tune_frames = Vec::with_capacity(needed);
            for frame_idx in 0..needed {
                tune_frames.push(input_reader.read_planes_at(frame_idx as i64, ivf_layout)?);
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
        drop(input_reader);

        Some((ivf_layout, workers, worker_options(&plane_opts)))
    } else {
        None
    };

    // 6. Pass 0: build safeguarded open-loop candidate parameters.
    let mut fitter = ClosedLoopFitter::new(&scenes, &depth_options, &refine_opts, scorer.as_mut())?;
    if index.reused_show_existing() > 0 && fitter.runs().iter().any(|run| run.mode == GrainMode::Fresh) {
        tracing::warn!(
            reused = index.reused_show_existing(),
            "input AV1 stream displays the same invisible reference frame more than once in a fresh grain run"
        );
    }

    // 7. Closed-loop refinement passes.
    let mut last_summary = None;
    if let Some((ivf_layout, workers, worker_planes)) = loop_setup {
        let mut temp_builder = tempfile::Builder::new();
        temp_builder.prefix("av1-apply-");
        let temp_dir = match &args.temp_dir {
            Some(base) => temp_builder.tempdir_in(base),
            None => temp_builder.tempdir(),
        }
        .context("unable to create temporary directory for closed-loop pass IVFs")?;
        let temp_ivf = temp_dir.path().join("pass.ivf");

        let mut runner = MeasureRunner::new(&worker_planes, ivf_layout, workers, args.shared_device)?;
        let total_units = fitter.active_windows().len();
        progress.start_passes(u64::from(args.passes));

        for pass in 1..=args.passes {
            let active = fitter.active_windows();
            if active.is_empty() {
                break;
            }

            let entries = fitter.current_entries();
            let grain_map = build_frame_grain_map(&entries, index.display_frame_count(), false);
            let window_ranges: Vec<RangeInclusive<u64>> =
                active.iter().map(|w| w.window_first..=w.window_last).collect();

            let temp_file = File::create(&temp_ivf)
                .with_context(|| format!("unable to create temp IVF at {}", temp_ivf.display()))?;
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

            let measurements = runner.measure_pass(&temp_ivf, ivf_layout, &ordered, &progress)?;
            let summary = fitter.apply_pass_measurements(pass, &measurements, scorer.as_mut())?;
            progress.finish_pass(u64::from(pass));

            tracing::info!(
                pass,
                active = summary.active_units,
                converged = summary.converged_units,
                total = summary.total_units,
                median_error = format_args!("{:.4}", summary.median_error),
                max_error = format_args!("{:.4}", summary.max_error),
                "closed-loop pass complete"
            );
            last_summary = Some(summary);
        }

        runner.shutdown()?;
    }

    // 8. Finalize and rewrite full output IVF (and optional filmgrn1 table).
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
