use std::collections::HashMap;
use std::sync::Mutex;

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
use crate::grain::chroma::{ChromaParts, ChromaTexture, chroma_parts_with_calm, chroma_texture_with_source};
use crate::grain::chunk::TableSums;
use crate::grain::consts::{
    AR_COEFFS,
    AUTOCOV_LEN,
    BUCKETS_PER_GROUP,
    CHROMA_PLANES,
    CURVE_KNOTS,
    FRAME_RECORD_LEN,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    PERSIST_RECOVER_MAX_P1,
    STRENGTH_GROUPS,
};
use crate::grain::fit::bucket_edges;
use crate::grain::guard::{ReconciledAr, reconcile_ar_and_shift};
use crate::grain::modes::{GrainMode, GrainRun, grain_runs};
use crate::grain::repeat::{ChromaTemplateCache, SeedScorer, SeedScores};
use crate::grain::seeds::{FGSE_SEEDS, SeedSigmas};
use crate::grain::segment::{
    BAND_HIGH,
    BAND_LOW,
    SceneGrain,
    anchor_std_of,
    luma_ar_snr_hint,
    prefer_spatial_ar,
    segment_lag1_persistence,
    segment_luma_strength_with_p1,
    segment_scene,
    slice_median,
    solve_luma_weights_for_fresh,
    solve_luma_weights_with_source,
};
use crate::grain::table::FitOptions;
use crate::grain::template::ChromaPlane;

struct InitPart {
    first_frame: u64,
    last_frame: u64,
    scene: usize,
    table: TableSums,
    spatial_table: TableSums,
    lag1_persistence: Option<f64>,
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
            .filter(|&index| unit_eligible(&parts, index, clamped.chroma))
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
            if !unit_eligible(&parts, index, clamped.chroma) {
                continue;
            }
            let strength = borrow_part(&parts, index, |part| part.strength);
            let luma_absent = strength.is_none();
            let part = &parts[index];
            for (piece_first, piece_last, piece_frozen_run) in
                split_by_runs(part.first_frame, part.last_frame, &runs)
            {
                let frozen_run_id = piece_frozen_run.map(|run_id| (run_id, part.scene));
                let target_luma = strength
                    .as_ref()
                    .map_or([0.0; CURVE_KNOTS], |curve| scale_curve(curve, clamped.strength));
                let chroma_targets = [0, 1].map(|slot| {
                    clamped
                        .chroma
                        .then(|| borrow_part(&parts, index, |part| part.chroma[slot].target))
                        .flatten()
                        .map(|curve| scale_curve(&curve, clamped.strength))
                });
                let mut chroma_active = [chroma_targets[0].is_some(), chroma_targets[1].is_some()];
                let target_chroma = (chroma_active[0] || chroma_active[1]).then(|| {
                    [
                        chroma_targets[0].unwrap_or([0.0; CURVE_KNOTS]),
                        chroma_targets[1].unwrap_or([0.0; CURVE_KNOTS]),
                    ]
                });

                let Some(resolved) = resolve_unit_ar_and_pool(
                    frozen_run_id,
                    &frozen_runs,
                    &parts,
                    index,
                    luma_absent,
                    &target_luma,
                    &chroma_targets,
                    &mut chroma_active,
                    &mut chroma_cache,
                    &mut scores,
                    scorer,
                    &mut done,
                    total,
                    on_progress,
                )?
                else {
                    continue;
                };
                let ResolvedUnitAr {
                    ar_coeffs,
                    luma_weights,
                    chroma_coeffs,
                    chroma_weights,
                    ar_shift,
                    grain_scale_shift,
                    fresh_pool,
                    target_luma_spec,
                    target_chroma_spec,
                } = resolved;

                let (window_first, window_last) =
                    select_snr_window(piece_first, piece_last, refine.window_frames, &frame_flat_pixels);
                let unit_id = units.len();
                let cmd_chroma = if chroma_coeffs.is_some() && (chroma_active[0] || chroma_active[1]) {
                    target_chroma
                } else {
                    chroma_active = [false; CHROMA_PLANES];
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
                    luma_absent,
                    chroma_active,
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
            sigmas: Mutex::new(SeedSigmas::new()),
        })
    }
}

fn init_parts(scenes: &[&SceneGrain], options: &FitOptions, edges: &[f32]) -> Vec<InitPart> {
    let mut parts = Vec::new();
    for (scene_idx, scene) in scenes.iter().enumerate() {
        for segment in segment_scene(scene) {
            let p1 = segment_lag1_persistence(&scene.chunks[segment.chunks.clone()], FRAME_RECORD_LEN, 0);
            let strength = segment_luma_strength_with_p1(&segment, p1, edges);
            let snr_hint = luma_ar_snr_hint(strength.as_ref(), options.bit_depth);
            let luma_weights = solve_luma_weights_for_fresh(
                &segment.table,
                &segment.spatial_table,
                p1,
                edges,
                options.fine_noise,
                snr_hint,
            );
            let chroma = if options.chroma {
                let covered = scene
                    .chroma_chunks
                    .get(segment.chunks.clone())
                    .unwrap_or_default();
                let luma_covered = scene.chunks.get(segment.chunks.clone()).unwrap_or_default();
                chroma_parts_with_calm(covered, luma_covered, edges)
            } else {
                Default::default()
            };
            parts.push(InitPart {
                first_frame: segment.first_frame,
                last_frame: segment.last_frame,
                scene: scene_idx,
                table: segment.table,
                spatial_table: segment.spatial_table,
                lag1_persistence: p1,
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
    let mut luma_spatial = TableSums::zeroed();
    let mut luma_p1_values = Vec::new();
    let mut max_luma = [0.0_f64; CURVE_KNOTS];
    let mut has_luma_strength = false;
    let mut chroma_sums = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_spatial = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_p1_values = [Vec::new(), Vec::new()];

    for part in parts.iter().filter(|p| in_run(p)) {
        luma.add(&part.table);
        luma_spatial.add(&part.spatial_table);
        if let Some(p1) = part.lag1_persistence {
            luma_p1_values.push(p1);
        }

        if let Some(curve) = part.strength {
            has_luma_strength = true;
            for (slot, &value) in max_luma.iter_mut().zip(&curve) {
                *slot = slot.max(value);
            }
        }

        for (slot, plane) in part.chroma.iter().enumerate() {
            chroma_sums[slot].add(&plane.table);
            chroma_spatial[slot].add(&plane.spatial_table);
            if let Some(p1) = plane.lag1_persistence {
                chroma_p1_values[slot].push(p1);
            }
        }
    }

    let luma_p1 = slice_median(&luma_p1_values).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_luma = prefer_spatial_ar(&luma, &luma_spatial, luma_p1, edges);
    let snr_hint = luma_ar_snr_hint(has_luma_strength.then_some(&max_luma), options.bit_depth);
    let pooled_luma_w = solve_luma_weights_with_source(
        &luma,
        &luma_spatial,
        prefer_luma,
        edges,
        options.fine_noise,
        snr_hint,
    );

    let cb_p1 = slice_median(&chroma_p1_values[0]).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_cb = prefer_spatial_ar(&chroma_sums[0], &chroma_spatial[0], cb_p1, edges);
    let cb = chroma_texture_with_source(&chroma_sums[0], &chroma_spatial[0], prefer_cb, edges);

    let cr_p1 = slice_median(&chroma_p1_values[1]).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_cr = prefer_spatial_ar(&chroma_sums[1], &chroma_spatial[1], cr_p1, edges);
    let cr = chroma_texture_with_source(&chroma_sums[1], &chroma_spatial[1], prefer_cr, edges);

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
    let mut luma_spatial = TableSums::zeroed();
    let mut luma_p1_values = Vec::new();
    let mut chroma_sums = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_spatial = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_p1_values = [Vec::new(), Vec::new()];
    let mut max_luma = [0.0f64; CURVE_KNOTS];
    let mut max_chroma = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
    let mut has_luma_strength = false;
    let mut has_chroma_target = [false; CHROMA_PLANES];

    for (index, part) in parts.iter().enumerate() {
        if !in_group(part) {
            continue;
        }
        luma.add(&part.table);
        luma_spatial.add(&part.spatial_table);
        if let Some(p1) = part.lag1_persistence {
            luma_p1_values.push(p1);
        }

        for (slot, plane) in part.chroma.iter().enumerate() {
            chroma_sums[slot].add(&plane.table);
            chroma_spatial[slot].add(&plane.spatial_table);
            if let Some(p1) = plane.lag1_persistence {
                chroma_p1_values[slot].push(p1);
            }
        }

        if let Some(curve) = borrow_part(parts, index, |part| part.strength) {
            has_luma_strength = true;
            for (slot, &v) in max_luma.iter_mut().zip(&curve) {
                *slot = slot.max(v);
            }
        }

        if options.chroma {
            for plane_idx in 0..CHROMA_PLANES {
                if let Some(curve) = borrow_part(parts, index, |part| part.chroma[plane_idx].target) {
                    has_chroma_target[plane_idx] = true;
                    for (slot, &v) in max_chroma[plane_idx].iter_mut().zip(&curve) {
                        *slot = slot.max(v);
                    }
                }
            }
        }
    }

    if !has_luma_strength && !has_chroma_target[0] && !has_chroma_target[1] {
        return Ok(None);
    }

    let first_part = parts.iter().position(in_group);
    let luma_p1 = slice_median(&luma_p1_values).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_luma = prefer_spatial_ar(&luma, &luma_spatial, luma_p1, edges);
    let snr_hint = luma_ar_snr_hint(has_luma_strength.then_some(&max_luma), options.bit_depth);
    let scene_luma_w = solve_luma_weights_with_source(
        &luma,
        &luma_spatial,
        prefer_luma,
        edges,
        options.fine_noise,
        snr_hint,
    );
    let luma_w = if has_luma_strength {
        scene_luma_w
            .or_else(|| run_pooled.and_then(|rp| rp.luma))
            .or_else(|| first_part.and_then(|first| borrow_part(parts, first, |part| part.luma_weights)))
            .unwrap_or([0.0; AR_COEFFS])
    } else {
        [0.0; AR_COEFFS]
    };

    let cb_p1 = slice_median(&chroma_p1_values[0]).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_cb = prefer_spatial_ar(&chroma_sums[0], &chroma_spatial[0], cb_p1, edges);
    let cb_w = chroma_texture_with_source(&chroma_sums[0], &chroma_spatial[0], prefer_cb, edges)
        .or_else(|| run_pooled.and_then(|rp| rp.chroma[0]))
        .or_else(|| first_part.and_then(|f| borrow_part(parts, f, |part| part.chroma[0].texture)))
        .map_or([0.0; AR_COEFFS], |tex| tex.weights);

    let cr_p1 = slice_median(&chroma_p1_values[1]).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_cr = prefer_spatial_ar(&chroma_sums[1], &chroma_spatial[1], cr_p1, edges);
    let cr_w = chroma_texture_with_source(&chroma_sums[1], &chroma_spatial[1], prefer_cr, edges)
        .or_else(|| run_pooled.and_then(|rp| rp.chroma[1]))
        .or_else(|| first_part.and_then(|f| borrow_part(parts, f, |part| part.chroma[1].texture)))
        .map_or([0.0; AR_COEFFS], |tex| tex.weights);

    let luma_t = curve_targets(&scale_curve(&max_luma, options.strength));
    let cb_t = curve_targets(&scale_curve(&max_chroma[0], options.strength));
    let cr_t = curve_targets(&scale_curve(&max_chroma[1], options.strength));
    let chroma_active = [
        options.chroma && has_chroma_target[0],
        options.chroma && has_chroma_target[1],
    ];
    let chroma_input = [
        chroma_active[0].then_some((&cb_w, cb_t.as_slice())),
        chroma_active[1].then_some((&cr_w, cr_t.as_slice())),
    ];
    let reconciled: ReconciledAr = reconcile_ar_and_shift(&luma_w, &luma_t, chroma_input);

    let (chroma_coeffs, chroma_weights, target_chroma_spec) =
        unpack_reconciled_chroma_with_spec(reconciled.chroma);

    let mask = chroma_pass_mask(
        active_chroma_coeffs(chroma_coeffs.as_ref(), chroma_active),
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        chroma_cache,
    );
    let seed = pick_calmest_seed(
        &reconciled.luma_coeffs,
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        taken,
        last_seed,
        mask.as_ref().map(|values| values.as_slice()),
        scores,
        scorer,
    )?;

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
        chroma_active,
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

#[expect(
    clippy::too_many_arguments,
    reason = "selects the calmest available seed with reset fallback when all candidates are taken"
)]
pub(crate) fn pick_calmest_seed(
    ar_coeffs: &[i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    taken: &mut Vec<u16>,
    last_seed: &mut Option<u16>,
    chroma_pass_mask: Option<&[bool]>,
    scores: &mut SeedScores,
    scorer: &mut dyn SeedScorer,
) -> Result<u16, anyhow::Error> {
    if let Some(seed) = scores.calmest(
        ar_coeffs,
        ar_shift,
        grain_scale_shift,
        taken,
        chroma_pass_mask,
        scorer,
    )? {
        taken.push(seed);
        *last_seed = Some(seed);
        return Ok(seed);
    }

    taken.clear();
    if let Some(prev) = *last_seed {
        taken.push(prev);
    }

    let seed = if let Some(seed) = scores.calmest(
        ar_coeffs,
        ar_shift,
        grain_scale_shift,
        taken,
        chroma_pass_mask,
        scorer,
    )? {
        seed
    } else {
        scores
            .calmest(
                ar_coeffs,
                ar_shift,
                grain_scale_shift,
                &[],
                chroma_pass_mask,
                scorer,
            )?
            .expect("FGSE_SEEDS is non-empty")
    };

    taken.push(seed);
    *last_seed = Some(seed);
    Ok(seed)
}

fn unit_eligible(parts: &[InitPart], index: usize, chroma_on: bool) -> bool {
    borrow_part(parts, index, |part| part.strength).is_some()
        || (chroma_on
            && (borrow_part(parts, index, |part| part.chroma[0].target).is_some()
                || borrow_part(parts, index, |part| part.chroma[1].target).is_some()))
}

#[expect(
    clippy::type_complexity,
    reason = "internal helper unpacking reconciled chroma coefficients and weights"
)]
pub(super) fn unpack_reconciled_chroma(
    chroma: [Option<([i32; AR_COEFFS], [f64; AR_COEFFS])>; CHROMA_PLANES],
) -> (
    Option<[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    Option<[[f64; AR_COEFFS]; CHROMA_PLANES]>,
) {
    if chroma[0].is_none() && chroma[1].is_none() {
        return (None, None);
    }
    let (cb_c, cb_w) = chroma[0].unwrap_or(([0; AR_COEFFS], [0.0; AR_COEFFS]));
    let (cr_c, cr_w) = chroma[1].unwrap_or(([0; AR_COEFFS], [0.0; AR_COEFFS]));
    (Some([cb_c, cr_c]), Some([cb_w, cr_w]))
}

#[expect(
    clippy::type_complexity,
    reason = "internal helper unpacking reconciled chroma coeffs, weights, and spectra"
)]
fn unpack_reconciled_chroma_with_spec(
    chroma: [Option<([i32; AR_COEFFS], [f64; AR_COEFFS])>; CHROMA_PLANES],
) -> (
    Option<[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    Option<[[f64; AR_COEFFS]; CHROMA_PLANES]>,
    Option<[Vec<f64>; CHROMA_PLANES]>,
) {
    let (coeffs, weights) = unpack_reconciled_chroma(chroma);
    let specs = weights.map(|[cb_w, cr_w]| [normalized_ar_spectrum(&cb_w), normalized_ar_spectrum(&cr_w)]);
    (coeffs, weights, specs)
}

pub(super) fn active_chroma_coeffs(
    chroma_coeffs: Option<&[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    chroma_active: [bool; CHROMA_PLANES],
) -> [Option<&[i32; AR_COEFFS]>; CHROMA_PLANES] {
    match chroma_coeffs {
        Some(coeffs) => [
            chroma_active[0].then_some(&coeffs[0]),
            chroma_active[1].then_some(&coeffs[1]),
        ],
        None => [None, None],
    }
}

pub(super) fn chroma_pass_mask(
    chroma_coeffs: [Option<&[i32; AR_COEFFS]>; CHROMA_PLANES],
    ar_shift: u32,
    grain_scale_shift: u32,
    cache: &mut ChromaTemplateCache,
) -> Option<[bool; FGSE_SEEDS.len()]> {
    let planes = [ChromaPlane::Cb, ChromaPlane::Cr];
    let mut combined: Option<[bool; FGSE_SEEDS.len()]> = None;

    for (slot, plane) in planes.iter().enumerate() {
        let Some(coeffs) = chroma_coeffs[slot] else {
            continue;
        };
        let mask = *cache.pass_mask(coeffs, ar_shift, grain_scale_shift, *plane);
        combined = Some(match combined {
            Some(mut current) => {
                for (dst, src) in current.iter_mut().zip(mask.iter()) {
                    *dst = *dst && *src;
                }

                current
            },
            None => mask,
        });
    }

    combined
}

struct ResolvedUnitAr {
    ar_coeffs: [i32; AR_COEFFS],
    luma_weights: [f64; AR_COEFFS],
    chroma_coeffs: Option<[[i32; AR_COEFFS]; CHROMA_PLANES]>,
    chroma_weights: Option<[[f64; AR_COEFFS]; CHROMA_PLANES]>,
    ar_shift: u32,
    grain_scale_shift: u32,
    fresh_pool: Vec<u16>,
    target_luma_spec: Vec<f64>,
    target_chroma_spec: Option<[Vec<f64>; CHROMA_PLANES]>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves frozen or fresh unit AR coefficients, chroma masks, and vetted seed pools"
)]
fn resolve_unit_ar_and_pool(
    frozen_run_id: Option<FrozenGroupKey>,
    frozen_runs: &HashMap<FrozenGroupKey, FrozenRunState>,
    parts: &[InitPart],
    index: usize,
    luma_absent: bool,
    target_luma: &[f64; CURVE_KNOTS],
    chroma_targets: &[Option<[f64; CURVE_KNOTS]>; CHROMA_PLANES],
    chroma_active: &mut [bool; CHROMA_PLANES],
    chroma_cache: &mut ChromaTemplateCache,
    scores: &mut SeedScores,
    scorer: &mut dyn SeedScorer,
    done: &mut usize,
    total: usize,
    on_progress: &mut dyn FnMut(usize, usize),
) -> Result<Option<ResolvedUnitAr>, anyhow::Error> {
    if let Some(run_id) = frozen_run_id {
        let Some(run_state) = frozen_runs.get(&run_id) else {
            return Ok(None);
        };

        for (slot, active) in chroma_active.iter_mut().enumerate() {
            *active = *active && run_state.chroma_active[slot];
        }
        let has_chroma = chroma_active[0] || chroma_active[1];
        return Ok(Some(ResolvedUnitAr {
            ar_coeffs: run_state.ar_coeffs,
            luma_weights: run_state.luma_weights,
            chroma_coeffs: if has_chroma { run_state.chroma_coeffs } else { None },
            chroma_weights: if has_chroma {
                run_state.chroma_weights
            } else {
                None
            },
            ar_shift: run_state.ar_shift,
            grain_scale_shift: run_state.grain_scale_shift,
            fresh_pool: Vec::new(),
            target_luma_spec: run_state.target_luma_spec.clone(),
            target_chroma_spec: if has_chroma {
                run_state.target_chroma_spec.clone()
            } else {
                None
            },
        }));
    }

    let raw_luma_w = if luma_absent {
        [0.0; AR_COEFFS]
    } else {
        borrow_part(parts, index, |part| part.luma_weights).unwrap_or([0.0; AR_COEFFS])
    };
    let luma_targets = curve_targets(target_luma);
    let cb_weights =
        borrow_part(parts, index, |part| part.chroma[0].texture).map_or([0.0; AR_COEFFS], |tex| tex.weights);
    let cr_weights =
        borrow_part(parts, index, |part| part.chroma[1].texture).map_or([0.0; AR_COEFFS], |tex| tex.weights);
    let cb_targets = chroma_targets[0].as_ref().map(curve_targets);
    let cr_targets = chroma_targets[1].as_ref().map(curve_targets);
    let chroma_input = [
        cb_targets.as_deref().map(|targets| (&cb_weights, targets)),
        cr_targets.as_deref().map(|targets| (&cr_weights, targets)),
    ];
    let reconciled = reconcile_ar_and_shift(&raw_luma_w, &luma_targets, chroma_input);

    let (chroma_coeffs, chroma_weights, target_chroma_spec) =
        unpack_reconciled_chroma_with_spec(reconciled.chroma);
    let chroma_mask = chroma_pass_mask(
        active_chroma_coeffs(chroma_coeffs.as_ref(), *chroma_active),
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        chroma_cache,
    );
    let fresh_pool = scores.vetted_fresh_pool(
        &reconciled.luma_coeffs,
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        chroma_mask.as_ref().map(|mask| mask.as_slice()),
        scorer,
    )?;
    *done += 1;
    on_progress(*done, total);
    let target_luma_spec = normalized_ar_spectrum(&reconciled.luma_weights);

    Ok(Some(ResolvedUnitAr {
        ar_coeffs: reconciled.luma_coeffs,
        luma_weights: reconciled.luma_weights,
        chroma_coeffs,
        chroma_weights,
        ar_shift: reconciled.ar_shift,
        grain_scale_shift: reconciled.grain_scale_shift,
        fresh_pool,
        target_luma_spec,
        target_chroma_spec,
    }))
}

fn frame_table_flat_pixels(frame_table: &[f32; FRAME_TABLE_LEN], median: Option<f64>, edges: &[f32]) -> f64 {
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

    px
}

fn build_frame_flat_pixels(scenes: &[&SceneGrain], parts: &[InitPart], edges: &[f32]) -> HashMap<u64, f64> {
    let mut out = HashMap::new();
    for scene in scenes {
        let mut frame = scene.first_frame;
        for chunk in &scene.chunks {
            let (spatial_tables, _) = chunk.frame_spatial_tables.as_chunks::<FRAME_TABLE_LEN>();
            let (temporal_tables, _) = chunk.frame_tables.as_chunks::<FRAME_TABLE_LEN>();
            let chunk_part = parts
                .iter()
                .find(|part| part.first_frame <= frame && part.last_frame >= frame);
            let prefer_spatial = chunk_part.is_some_and(|part| {
                prefer_spatial_ar(&part.table, &part.spatial_table, part.lag1_persistence, edges)
            });
            let spatial_anchor = prefer_spatial
                .then(|| chunk_part.and_then(|part| anchor_std_of(&part.spatial_table, edges)))
                .flatten();
            let use_spatial = spatial_tables.len() == chunk.frames as usize && spatial_anchor.is_some();
            let (tables, median) = if use_spatial {
                (spatial_tables, spatial_anchor)
            } else {
                let temporal_anchor = chunk_part.and_then(|part| anchor_std_of(&part.table, edges));
                (temporal_tables, temporal_anchor)
            };

            for frame_table in tables {
                out.insert(frame, frame_table_flat_pixels(frame_table, median, edges));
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
