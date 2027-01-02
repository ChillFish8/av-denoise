mod measure;
mod table;

use std::fs::File;
use std::io::IsTerminal;
use std::ops::RangeInclusive;
use std::path::Path;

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
    DiffWindowAccumulator,
    FittedEntry,
    TargetUnitWindow,
    format_table,
};
use av_denoise::tune::{SearchMode, TuneRequest, is_tuned, tune_planes, tuning_frame_count};
use av_denoise::{
    Algorithm,
    ChannelIntent,
    DenoisingMode,
    GrainMode,
    Nl4dOptions,
    PlaneOptions,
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

use self::measure::{
    BaseWindowCache,
    CachedBaseFrame,
    MeasureRunner,
    build_base_ivf,
    diff_frame_format,
    planes_to_diff_view,
};
use crate::cli::{Args, Av1ApplyArgs, log_runs, seed_scorer};
use crate::pipeline::bestsource::open_bestsource;
use crate::pipeline::resolve_workers;
use crate::pipeline::staged_file::StagedFile;
use crate::pipeline::tune::worker_options;
use crate::progress::{ApplyProgressBar, ProgressVisibility, TuneProgressBar};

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

fn read_avds_file(path: &Path, groups: &[AvdsGroup]) -> Result<(AvdsMeta, Vec<AvdsFrame>), anyhow::Error> {
    let shown = path.display();
    let file = File::open(path).with_context(|| format!("unable to open the grain data file at {shown}"))?;
    read_avds_groups(file, groups).with_context(|| format!("unable to read the grain data file at {shown}"))
}

/// Runs `av-denoise synthesize av1-apply`.
pub fn run_av1_apply(args: &Av1ApplyArgs, globals: &Args) -> Result<(), anyhow::Error> {
    match (&args.table, &args.avds) {
        (Some(_), Some(_)) => anyhow::bail!("--avds and --table cannot be used together"),
        (None, None) => anyhow::bail!("either --avds or --table must be provided"),
        (Some(table_path), None) => table::run_av1_apply_table(args, table_path, globals),
        (None, Some(_)) => run_av1_apply_with_cache_budget(args, globals, args.base_cache_bytes()),
    }
}

pub(crate) fn run_av1_apply_with_cache_budget(
    args: &Av1ApplyArgs,
    globals: &Args,
    cache_budget_bytes: usize,
) -> Result<(), anyhow::Error> {
    let avds_path = args
        .avds
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--avds path is required for closed-loop av1-apply"))?;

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
    let (meta, rows) = read_avds_file(avds_path, groups)?;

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

        // Obtain compact grain-free base video, stripping stale FGS or slicing clean GOPs.
        let base_ivf_dest = temp_dir.path().join("base.ivf");
        let (base_ivf_path, mut base_ranges, mut current_base_ivf_frames) = build_base_ivf(
            &args.input,
            &index,
            &initial_windows,
            &base_ivf_dest,
            Some(&progress),
        )?;

        let (initial_base_reader, base_info) = open_bestsource(&base_ivf_path, IndexCache::Disabled, false)?;
        let mut base_reader = Some(initial_base_reader);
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
                luma_wiener: None,
                chroma_wiener: None,
                luma_stabilize: None,
                chroma_stabilize: None,
                luma_stabilize_smoothing: None,
                chroma_stabilize_smoothing: None,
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
                let reader = base_reader.as_mut().expect("base reader open for tuning");
                for frame_idx in 0..needed {
                    tune_frames.push(reader.read_planes_at(frame_idx as i64, ivf_layout)?);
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
                base_reader.as_mut().expect("base reader open for Pass 0"),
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
            base_cache.reset_pass_stats();

            if pass >= 2 {
                let uncached_windows: Vec<TargetUnitWindow> = active
                    .iter()
                    .copied()
                    .filter(|window| !base_cache.contains(window.unit_id))
                    .collect();
                if uncached_windows.is_empty() {
                    base_reader = None;
                } else {
                    let uncached_ranges: Vec<RangeInclusive<u64>> = uncached_windows
                        .iter()
                        .map(|window| window.window_first..=window.window_last)
                        .collect();
                    let needed_frames = index.selected_gop_frames(&uncached_ranges);
                    let missing_from_base = uncached_windows
                        .iter()
                        .any(|window| !base_ranges.contains_key(&window.unit_id));
                    if base_reader.is_none()
                        || missing_from_base
                        || needed_frames.saturating_mul(2) < current_base_ivf_frames
                    {
                        drop(base_reader.take());
                        let (new_path, new_ranges, new_frames) =
                            build_base_ivf(&args.input, &index, &uncached_windows, &base_ivf_dest, None)?;
                        base_ranges = new_ranges;
                        current_base_ivf_frames = new_frames;
                        let (new_reader, _) = open_bestsource(&new_path, IndexCache::Disabled, false)?;
                        base_reader = Some(new_reader);
                    }
                }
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

                    let reader = base_reader
                        .as_mut()
                        .expect("base reader open for uncached window");
                    for (base_idx, fgs_idx) in
                        (*base_range.start()..=*base_range.end()).zip(*fgs_range.start()..=*fgs_range.end())
                    {
                        let base_planes = reader.read_planes_at(base_idx as i64, ivf_layout)?;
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
                cache_hits = base_cache.pass_hits,
                cache_misses = base_cache.pass_misses,
                cached_windows = base_cache.entries.len(),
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
