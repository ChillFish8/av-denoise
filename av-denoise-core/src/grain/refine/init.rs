use std::collections::HashMap;

use super::spectrum::{hv_ratio_from_spectrum, normalized_ar_spectrum};
use super::update::{curve_targets, scale_curve};
use super::{
    ClosedLoopFitter,
    FrozenGroupKey,
    FrozenRunSnapshot,
    FrozenRunState,
    RefineOptions,
    TargetUnit,
    UnitSnapshot,
};
use crate::grain::chroma::{ChromaParts, ChromaTexture, chroma_parts, chroma_texture_of};
use crate::grain::chunk::TableSums;
use crate::grain::consts::{
    AR_COEFFS,
    AUTOCOV_LEN,
    BUCKETS_PER_GROUP,
    CHROMA_PLANES,
    CURVE_KNOTS,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    STRENGTH_GROUPS,
};
use crate::grain::curve_guard::guarded_curve_median;
use crate::grain::fit::{bucket_edges, undo_mean_removal};
use crate::grain::guard::{ReconciledAr, reconcile_ar_and_shift, solve_safe_luma_ar};
use crate::grain::modes::{GrainMode, GrainRun, grain_runs};
use crate::grain::repeat::{ChromaTemplateCache, SeedScorer, SeedScores};
use crate::grain::seeds::{FGSE_SEEDS, SeedSigmas};
use crate::grain::segment::{BAND_HIGH, BAND_LOW, SceneGrain, pooled_record, segment_scene, slice_median};
use crate::grain::table::FitOptions;
use crate::grain::template::ChromaPlane;

struct InitPart {
    first_frame: u64,
    last_frame: u64,
    scene: usize,
    table: TableSums,
    sigmas: Vec<f64>,
    strength: Option<[f64; CURVE_KNOTS]>,
    luma_weights: Option<[f64; AR_COEFFS]>,
    chroma: [ChromaParts; CHROMA_PLANES],
}

struct RunPooledWeights {
    luma: Option<[f64; AR_COEFFS]>,
    chroma: [Option<ChromaTexture>; CHROMA_PLANES],
}

impl ClosedLoopFitter {
    /// Builds Pass-0 safeguarded open-loop parameters and SNR-guided measurement windows for every
    /// scene/run target unit.
    pub fn new(
        scenes: &[SceneGrain],
        options: &FitOptions,
        refine: &RefineOptions,
        scorer: &mut dyn SeedScorer,
    ) -> Result<Self, anyhow::Error> {
        Self::new_with_progress(scenes, options, refine, scorer, &mut |_, _| {})
    }

    /// Builds Pass-0 safeguarded open-loop parameters and SNR-guided measurement windows for every
    /// scene/run target unit, reporting `(done, total)` progress across frozen-run and fresh-segment
    /// seed-scoring steps.
    pub fn new_with_progress(
        scenes: &[SceneGrain],
        options: &FitOptions,
        refine: &RefineOptions,
        scorer: &mut dyn SeedScorer,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Self, anyhow::Error> {
        let mut sorted: Vec<&SceneGrain> = scenes.iter().collect();
        sorted.sort_by_key(|scene| scene.first_frame);

        let clamped = options.clamped();
        let runs = grain_runs(scenes, &clamped)?;
        let edges = bucket_edges();
        let parts = init_parts(&sorted, &clamped, &edges);

        // Precompute per-frame flat-pixel counts for SNR-guided window selection.
        let frame_flat_pixels = build_frame_flat_pixels(&sorted, &parts, &edges);

        // Collect ordered, deduplicated frozen `(run_id, scene)` groups in part/frame order.
        let mut frozen_groups: Vec<FrozenGroupKey> = Vec::new();
        for part in &parts {
            for (_, _, frozen_run_id) in split_by_runs(part.first_frame, part.last_frame, &runs) {
                if let Some(run_id) = frozen_run_id {
                    let key = (run_id, part.scene);
                    if !frozen_groups.contains(&key) {
                        frozen_groups.push(key);
                    }
                }
            }
        }

        let fresh_pieces_count: usize = (0..parts.len())
            .filter(|&index| {
                borrow_part(&parts, index, |part| part.strength).is_some()
                    && borrow_part(&parts, index, |part| part.luma_weights).is_some()
            })
            .map(|index| {
                let part = &parts[index];
                split_by_runs(part.first_frame, part.last_frame, &runs)
                    .into_iter()
                    .filter(|&(_, _, frozen_run_id)| frozen_run_id.is_none())
                    .count()
            })
            .sum();
        let total = frozen_groups.len() + fresh_pieces_count;
        let mut done = 0usize;
        on_progress(0, total);

        let mut scores = SeedScores::new();
        let mut chroma_cache = ChromaTemplateCache::new();
        let mut frozen_runs: HashMap<FrozenGroupKey, FrozenRunState> = HashMap::new();
        let mut taken_frozen_seeds: Vec<u16> = Vec::new();
        let mut last_frozen_seed: Option<u16> = None;

        // Precompute run-wide pooled fallback weights once per frozen run.
        let mut run_pooled: HashMap<usize, RunPooledWeights> = HashMap::new();
        for (run_id, run) in runs.iter().enumerate() {
            if run.mode == GrainMode::Frozen {
                run_pooled.insert(run_id, pool_run_weights(&parts, run, &clamped, &edges));
            }
        }

        // Build per-`(run_id, scene)` reconciled AR & seed for every frozen scene group.
        for &(run_id, scene) in &frozen_groups {
            let run = &runs[run_id];
            if let Some(state) = build_frozen_run_state(
                &parts,
                run,
                scene,
                run_pooled.get(&run_id),
                &clamped,
                &edges,
                &mut taken_frozen_seeds,
                &mut last_frozen_seed,
                &mut scores,
                &mut chroma_cache,
                scorer,
            )? {
                frozen_runs.insert((run_id, scene), state);
            }
            done += 1;
            on_progress(done, total);
        }

        let mut units = Vec::new();
        for index in 0..parts.len() {
            let Some(strength) = borrow_part(&parts, index, |part| part.strength) else {
                continue;
            };
            let part = &parts[index];
            for (piece_first, piece_last, piece_frozen_run) in
                split_by_runs(part.first_frame, part.last_frame, &runs)
            {
                let frozen_run_id = piece_frozen_run.map(|run_id| (run_id, part.scene));
                let target_luma = scale_curve(&strength, clamped.strength);
                let target_chroma = if clamped.chroma {
                    match (
                        borrow_part(&parts, index, |part| part.chroma[0].target),
                        borrow_part(&parts, index, |part| part.chroma[1].target),
                    ) {
                        (Some(cb), Some(cr)) => Some([
                            scale_curve(&cb, clamped.strength),
                            scale_curve(&cr, clamped.strength),
                        ]),
                        _ => None,
                    }
                } else {
                    None
                };

                let (
                    ar_coeffs,
                    luma_weights,
                    chroma_coeffs,
                    chroma_weights,
                    ar_shift,
                    grain_scale_shift,
                    fresh_pool,
                    target_luma_spec,
                    target_chroma_spec,
                ) = if let Some(run_id) = frozen_run_id {
                    let Some(run_state) = frozen_runs.get(&run_id) else {
                        continue;
                    };
                    let has_chroma = target_chroma.is_some() && run_state.chroma_coeffs.is_some();
                    (
                        run_state.ar_coeffs,
                        run_state.luma_weights,
                        if has_chroma { run_state.chroma_coeffs } else { None },
                        if has_chroma {
                            run_state.chroma_weights
                        } else {
                            None
                        },
                        run_state.ar_shift,
                        run_state.grain_scale_shift,
                        Vec::new(),
                        run_state.target_luma_spec.clone(),
                        if has_chroma {
                            run_state.target_chroma_spec.clone()
                        } else {
                            None
                        },
                    )
                } else {
                    let Some(raw_luma_w) = borrow_part(&parts, index, |part| part.luma_weights) else {
                        continue;
                    };
                    let luma_t = curve_targets(&target_luma);
                    let reconciled = if let Some([cb_c, cr_c]) = target_chroma
                        && let Some(cb_tex) = borrow_part(&parts, index, |part| part.chroma[0].texture)
                        && let Some(cr_tex) = borrow_part(&parts, index, |part| part.chroma[1].texture)
                    {
                        let cb_t = curve_targets(&cb_c);
                        let cr_t = curve_targets(&cr_c);
                        reconcile_ar_and_shift(
                            &raw_luma_w,
                            &luma_t,
                            Some([(&cb_tex.weights, &cb_t), (&cr_tex.weights, &cr_t)]),
                        )
                    } else {
                        reconcile_ar_and_shift(&raw_luma_w, &luma_t, None)
                    };

                    let (c_coeffs, c_weights, c_spec) = match reconciled.chroma {
                        Some([(cb_c, cb_w), (cr_c, cr_w)]) if target_chroma.is_some() => (
                            Some([cb_c, cr_c]),
                            Some([cb_w, cr_w]),
                            Some([normalized_ar_spectrum(&cb_w), normalized_ar_spectrum(&cr_w)]),
                        ),
                        _ => (None, None, None),
                    };
                    let chroma_mask = chroma_pass_mask(
                        c_coeffs.as_ref(),
                        reconciled.ar_shift,
                        reconciled.grain_scale_shift,
                        &mut chroma_cache,
                    );
                    let pool = scores.vetted_fresh_pool(
                        &reconciled.luma_coeffs,
                        reconciled.ar_shift,
                        reconciled.grain_scale_shift,
                        chroma_mask.as_ref().map(|m| m.as_slice()),
                        scorer,
                    )?;
                    done += 1;
                    on_progress(done, total);
                    let luma_spec = normalized_ar_spectrum(&reconciled.luma_weights);

                    (
                        reconciled.luma_coeffs,
                        reconciled.luma_weights,
                        c_coeffs,
                        c_weights,
                        reconciled.ar_shift,
                        reconciled.grain_scale_shift,
                        pool,
                        luma_spec,
                        c_spec,
                    )
                };

                let (window_first, window_last) =
                    select_snr_window(piece_first, piece_last, refine.window_frames, &frame_flat_pixels);
                let unit_id = units.len();
                let cmd_chroma = if chroma_coeffs.is_some() {
                    target_chroma
                } else {
                    None
                };
                let initial_snap = UnitSnapshot {
                    cmd_luma: target_luma,
                    cmd_chroma,
                    luma_weights,
                    chroma_weights,
                    ar_coeffs,
                    chroma_coeffs,
                    ar_shift,
                    grain_scale_shift,
                    fresh_pool: fresh_pool.clone(),
                };

                units.push(TargetUnit {
                    unit_id,
                    first_frame: piece_first,
                    last_frame: piece_last,
                    window_first,
                    window_last,
                    frozen_run_id,
                    target_luma,
                    target_chroma: cmd_chroma,
                    target_luma_spec,
                    target_chroma_spec,
                    base_luma: [0.0; CURVE_KNOTS],
                    base_luma_autocov: [0.0; LAG_COUNT],
                    base_chroma: None,
                    base_chroma_autocov: None,
                    cmd_luma: target_luma,
                    cmd_chroma,
                    luma_weights,
                    chroma_weights,
                    ar_coeffs,
                    chroma_coeffs,
                    ar_shift,
                    grain_scale_shift,
                    fresh_pool,
                    converged: false,
                    step_scale: 1.0,
                    prev_eff_luma: None,
                    prev_meas_luma: None,
                    prev_eff_chroma: None,
                    prev_meas_chroma: None,
                    prev_cmd_luma_spec: None,
                    prev_cmd_chroma_spec: None,
                    latest_luma_table: None,
                    latest_luma_sigmas: Vec::new(),
                    latest_chroma_tables: None,
                    latest_chroma_sigmas: [Vec::new(), Vec::new()],
                    latest_luma_autocov: None,
                    latest_chroma_autocov: [None, None],
                    latest_error: None,
                    best_error: f64::INFINITY,
                    best_state: initial_snap,
                });
            }
        }

        debug_assert_eq!(done, total);

        Ok(Self {
            runs,
            units,
            frozen_runs,
            refine: *refine,
            edges,
            scores,
            chroma_cache,
            sigmas: SeedSigmas::new(),
        })
    }
}

fn init_parts(scenes: &[&SceneGrain], options: &FitOptions, edges: &[f32]) -> Vec<InitPart> {
    let mut parts = Vec::new();
    for (scene_idx, scene) in scenes.iter().enumerate() {
        for segment in segment_scene(scene) {
            let strength = guarded_curve_median(&segment.curves, &segment.sigmas);
            let median = slice_median(&segment.sigmas);
            let luma_weights = median.and_then(|med| {
                let rec = pooled_record(&segment.table, med, edges)?;
                let corrected = undo_mean_removal(&rec);
                solve_safe_luma_ar(&corrected, options.fine_noise)
            });
            let chroma = if options.chroma {
                let covered = scene
                    .chroma_chunks
                    .get(segment.chunks.clone())
                    .unwrap_or_default();
                chroma_parts(covered, edges)
            } else {
                Default::default()
            };
            parts.push(InitPart {
                first_frame: segment.first_frame,
                last_frame: segment.last_frame,
                scene: scene_idx,
                table: segment.table,
                sigmas: segment.sigmas,
                strength,
                luma_weights,
                chroma,
            });
        }
    }
    parts
}

fn borrow_part<T>(parts: &[InitPart], index: usize, value: impl Fn(&InitPart) -> Option<T>) -> Option<T> {
    if let Some(own) = value(&parts[index]) {
        return Some(own);
    }
    let scene = parts[index].scene;
    for same_scene_only in [true, false] {
        for distance in 1..parts.len() {
            for candidate in [index.checked_sub(distance), index.checked_add(distance)]
                .into_iter()
                .flatten()
            {
                let Some(part) = parts.get(candidate) else {
                    continue;
                };
                if same_scene_only && part.scene != scene {
                    continue;
                }
                if let Some(found) = value(part) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn split_by_runs(first_frame: u64, last_frame: u64, runs: &[GrainRun]) -> Vec<(u64, u64, Option<usize>)> {
    runs.iter()
        .enumerate()
        .filter(|(_, run)| run.first_frame <= last_frame && run.last_frame >= first_frame)
        .map(|(run_id, run)| {
            let frozen = (run.mode == GrainMode::Frozen).then_some(run_id);
            (
                run.first_frame.max(first_frame),
                run.last_frame.min(last_frame),
                frozen,
            )
        })
        .collect()
}

fn pool_run_weights(
    parts: &[InitPart],
    run: &GrainRun,
    options: &FitOptions,
    edges: &[f32],
) -> RunPooledWeights {
    let in_run = |p: &InitPart| p.first_frame <= run.last_frame && p.last_frame >= run.first_frame;
    let mut luma = TableSums::zeroed();
    let mut luma_sigmas = Vec::new();
    let mut chroma_sums = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_sigmas: [Vec<f64>; CHROMA_PLANES] = [Vec::new(), Vec::new()];

    for part in parts.iter().filter(|p| in_run(p)) {
        luma.add(&part.table);
        luma_sigmas.extend_from_slice(&part.sigmas);
        for (slot, plane) in part.chroma.iter().enumerate() {
            chroma_sums[slot].add(&plane.table);
            chroma_sigmas[slot].extend_from_slice(&plane.sigmas);
        }
    }

    let pooled_luma_w = slice_median(&luma_sigmas).and_then(|med| {
        let rec = pooled_record(&luma, med, edges)?;
        let corrected = undo_mean_removal(&rec);
        solve_safe_luma_ar(&corrected, options.fine_noise)
    });
    let cb = slice_median(&chroma_sigmas[0]).and_then(|med| chroma_texture_of(&chroma_sums[0], med, edges));
    let cr = slice_median(&chroma_sigmas[1]).and_then(|med| chroma_texture_of(&chroma_sums[1], med, edges));

    RunPooledWeights {
        luma: pooled_luma_w,
        chroma: [cb, cr],
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "initializes one frozen (run, scene) group's AR weights, reconciled shift, and initial calmest seed"
)]
fn build_frozen_run_state(
    parts: &[InitPart],
    run: &GrainRun,
    scene: usize,
    run_pooled: Option<&RunPooledWeights>,
    options: &FitOptions,
    edges: &[f32],
    taken: &mut Vec<u16>,
    last_seed: &mut Option<u16>,
    scores: &mut SeedScores,
    chroma_cache: &mut ChromaTemplateCache,
    scorer: &mut dyn SeedScorer,
) -> Result<Option<FrozenRunState>, anyhow::Error> {
    let in_group =
        |p: &InitPart| p.scene == scene && p.first_frame <= run.last_frame && p.last_frame >= run.first_frame;
    let mut luma = TableSums::zeroed();
    let mut luma_sigmas = Vec::new();
    let mut chroma_sums = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_sigmas: [Vec<f64>; CHROMA_PLANES] = [Vec::new(), Vec::new()];
    let mut max_luma = [0.0f64; CURVE_KNOTS];
    let mut max_cb = [0.0f64; CURVE_KNOTS];
    let mut max_cr = [0.0f64; CURVE_KNOTS];
    let mut has_chroma_targets = false;

    for (index, part) in parts.iter().enumerate() {
        if !in_group(part) {
            continue;
        }
        luma.add(&part.table);
        luma_sigmas.extend_from_slice(&part.sigmas);
        for (slot, plane) in part.chroma.iter().enumerate() {
            chroma_sums[slot].add(&plane.table);
            chroma_sigmas[slot].extend_from_slice(&plane.sigmas);
        }
        if let Some(curve) = borrow_part(parts, index, |part| part.strength) {
            for (slot, &v) in max_luma.iter_mut().zip(&curve) {
                *slot = slot.max(v);
            }
        }
        if options.chroma
            && let Some(cb) = borrow_part(parts, index, |part| part.chroma[0].target)
            && let Some(cr) = borrow_part(parts, index, |part| part.chroma[1].target)
        {
            has_chroma_targets = true;
            for (slot, &v) in max_cb.iter_mut().zip(&cb) {
                *slot = slot.max(v);
            }
            for (slot, &v) in max_cr.iter_mut().zip(&cr) {
                *slot = slot.max(v);
            }
        }
    }

    let first_part = parts.iter().position(in_group);
    let scene_luma_w = slice_median(&luma_sigmas).and_then(|med| {
        let rec = pooled_record(&luma, med, edges)?;
        let corrected = undo_mean_removal(&rec);
        solve_safe_luma_ar(&corrected, options.fine_noise)
    });
    let luma_w = scene_luma_w
        .or_else(|| run_pooled.and_then(|rp| rp.luma))
        .or_else(|| first_part.and_then(|first| borrow_part(parts, first, |part| part.luma_weights)));
    let Some(luma_w) = luma_w else {
        return Ok(None);
    };

    let cb_tex = slice_median(&chroma_sigmas[0])
        .and_then(|med| chroma_texture_of(&chroma_sums[0], med, edges))
        .or_else(|| run_pooled.and_then(|rp| rp.chroma[0]))
        .or_else(|| first_part.and_then(|f| borrow_part(parts, f, |part| part.chroma[0].texture)));
    let cr_tex = slice_median(&chroma_sigmas[1])
        .and_then(|med| chroma_texture_of(&chroma_sums[1], med, edges))
        .or_else(|| run_pooled.and_then(|rp| rp.chroma[1]))
        .or_else(|| first_part.and_then(|f| borrow_part(parts, f, |part| part.chroma[1].texture)));

    let luma_t = curve_targets(&scale_curve(&max_luma, options.strength));
    let reconciled: ReconciledAr = if options.chroma
        && has_chroma_targets
        && let (Some(cb), Some(cr)) = (cb_tex, cr_tex)
    {
        let cb_t = curve_targets(&scale_curve(&max_cb, options.strength));
        let cr_t = curve_targets(&scale_curve(&max_cr, options.strength));
        reconcile_ar_and_shift(
            &luma_w,
            &luma_t,
            Some([(&cb.weights, &cb_t), (&cr.weights, &cr_t)]),
        )
    } else {
        reconcile_ar_and_shift(&luma_w, &luma_t, None)
    };

    let (chroma_coeffs, chroma_weights, target_chroma_spec) = match reconciled.chroma {
        Some([(cb_c, cb_w), (cr_c, cr_w)]) => (
            Some([cb_c, cr_c]),
            Some([cb_w, cr_w]),
            Some([normalized_ar_spectrum(&cb_w), normalized_ar_spectrum(&cr_w)]),
        ),
        None => (None, None, None),
    };

    let mask = chroma_pass_mask(
        chroma_coeffs.as_ref(),
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        chroma_cache,
    );
    let seed = if let Some(seed) = scores.calmest(
        &reconciled.luma_coeffs,
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        taken,
        mask.as_ref().map(|m| m.as_slice()),
        scorer,
    )? {
        seed
    } else {
        taken.clear();
        if let Some(prev) = *last_seed {
            taken.push(prev);
        }
        match scores.calmest(
            &reconciled.luma_coeffs,
            reconciled.ar_shift,
            reconciled.grain_scale_shift,
            taken,
            mask.as_ref().map(|m| m.as_slice()),
            scorer,
        )? {
            Some(seed) => seed,
            None => scores
                .calmest(
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    &[],
                    mask.as_ref().map(|m| m.as_slice()),
                    scorer,
                )?
                .expect("FGSE_SEEDS is non-empty"),
        }
    };
    taken.push(seed);
    *last_seed = Some(seed);

    let target_luma_spec = normalized_ar_spectrum(&reconciled.luma_weights);
    let target_luma_hv_ratio = hv_ratio_from_spectrum(&target_luma_spec);

    let initial_snapshot = FrozenRunSnapshot {
        ar_coeffs: reconciled.luma_coeffs,
        chroma_coeffs,
        ar_shift: reconciled.ar_shift,
        grain_scale_shift: reconciled.grain_scale_shift,
        seed,
    };

    Ok(Some(FrozenRunState {
        ar_coeffs: reconciled.luma_coeffs,
        luma_weights: reconciled.luma_weights,
        chroma_coeffs,
        chroma_weights,
        ar_shift: reconciled.ar_shift,
        grain_scale_shift: reconciled.grain_scale_shift,
        seed,
        blacklisted_seeds: Vec::new(),
        target_luma_spec,
        target_luma_hv_ratio,
        target_chroma_spec,
        best_run_error: f64::INFINITY,
        best_state: initial_snapshot,
    }))
}

pub(super) fn chroma_pass_mask(
    chroma_coeffs: Option<&[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    ar_shift: u32,
    grain_scale_shift: u32,
    cache: &mut ChromaTemplateCache,
) -> Option<[bool; FGSE_SEEDS.len()]> {
    let [cb, cr] = chroma_coeffs?;
    let cb_mask = *cache.pass_mask(cb, ar_shift, grain_scale_shift, ChromaPlane::Cb);
    let cr_mask = *cache.pass_mask(cr, ar_shift, grain_scale_shift, ChromaPlane::Cr);
    let mut combined = [false; FGSE_SEEDS.len()];
    for i in 0..FGSE_SEEDS.len() {
        combined[i] = cb_mask[i] && cr_mask[i];
    }
    Some(combined)
}

fn build_frame_flat_pixels(scenes: &[&SceneGrain], parts: &[InitPart], edges: &[f32]) -> HashMap<u64, f64> {
    let mut out = HashMap::new();
    for scene in scenes {
        let mut frame = scene.first_frame;
        for chunk in &scene.chunks {
            let (tables, _) = chunk.frame_tables.as_chunks::<FRAME_TABLE_LEN>();
            for frame_table in tables {
                let median = parts
                    .iter()
                    .find(|part| part.first_frame <= frame && part.last_frame >= frame)
                    .and_then(|p| slice_median(&p.sigmas));
                let mut px = 0.0f64;
                let (records, _) = frame_table.as_chunks::<AUTOCOV_LEN>();
                for (group, record) in records.iter().enumerate().take(STRENGTH_GROUPS) {
                    let include = match median {
                        Some(med) if med.is_finite() && med > 0.0 => {
                            let group_low = edges[group * BUCKETS_PER_GROUP] as f64;
                            let group_high = edges[(group + 1) * BUCKETS_PER_GROUP] as f64;
                            group_high >= BAND_LOW * med && group_low <= BAND_HIGH * med
                        },
                        _ => true,
                    };
                    if include {
                        px += f64::from(record[LAG_COUNT]);
                    }
                }
                out.insert(frame, px);
                frame += 1;
            }
            if tables.is_empty() {
                frame += u64::from(chunk.frames);
            }
        }
    }
    out
}

fn select_snr_window(
    first_frame: u64,
    last_frame: u64,
    window_frames: u32,
    flat_pixels: &HashMap<u64, f64>,
) -> (u64, u64) {
    let len = (last_frame - first_frame + 1) as usize;
    let w = (window_frames as usize).min(len).max(1);
    if w >= len {
        return (first_frame, last_frame);
    }

    let (min_start, max_start) = if len >= w + 4 {
        (2usize, len - w - 2)
    } else {
        (0usize, len - w)
    };
    let mid = (len - w) / 2;

    let mut best_start = min_start;
    let mut best_sum = f64::NEG_INFINITY;
    for start in min_start..=max_start {
        let mut sum = 0.0f64;
        for offset in 0..w {
            sum += flat_pixels
                .get(&(first_frame + (start + offset) as u64))
                .copied()
                .unwrap_or(0.0);
        }
        let better = sum > best_sum + 1e-9
            || ((sum - best_sum).abs() <= 1e-9 && start.abs_diff(mid) < best_start.abs_diff(mid));
        if better {
            best_sum = sum;
            best_start = start;
        }
    }

    let w_first = first_frame + best_start as u64;
    let w_last = w_first + w as u64 - 1;
    (w_first, w_last)
}
