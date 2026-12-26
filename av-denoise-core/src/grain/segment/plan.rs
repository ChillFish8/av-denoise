use std::collections::HashMap;

use super::{
    EntryPlan,
    FittedEntry,
    Parts,
    Piece,
    PlaneEntry,
    RunPooledTextures,
    RunTexture,
    SceneGrain,
    Segment,
    Texture,
    luma_ar_snr_hint,
    prefer_spatial_ar,
    slice_median,
    solve_texture_with_source,
};
use crate::grain::chroma::{
    ChromaFit,
    ChromaParts,
    ChromaTexture,
    chroma_parts_with_calm,
    chroma_scaling_with_coeffs,
    chroma_texture_with_source,
};
use crate::grain::chunk::TableSums;
use crate::grain::consts::{AR_COEFFS, CHROMA_PLANES, CURVE_KNOTS, CURVE_LUMA_KNOTS, PERSIST_RECOVER_MAX_P1};
use crate::grain::fit::{finest_scaling_shift, scaling_peak, scaling_points, scaling_points_at};
use crate::grain::guard::reconcile_ar_and_shift;
use crate::grain::modes::{GrainMode, GrainRun};
use crate::grain::repeat::{SeedScorer, SeedScores};
use crate::grain::seeds::SeedSigmas;
use crate::grain::table::FitOptions;
use crate::grain::template::{ChromaPlane, TemplatePlane};

/// Each frozen `(run_id, scene)` group's pooled textures and reconciled AR.
pub(super) fn frozen_group_textures(
    parts: &[Parts],
    runs: &[GrainRun],
    options: &FitOptions,
    edges: &[f32],
) -> HashMap<(usize, usize), RunTexture> {
    let mut groups = HashMap::new();
    for (run_id, run) in runs.iter().enumerate() {
        if run.mode != GrainMode::Frozen {
            continue;
        }
        let run_pooled = pool_run_textures(parts, run, options, edges);
        let mut scenes = Vec::new();
        for part in parts {
            if part.first_frame <= run.last_frame
                && part.last_frame >= run.first_frame
                && !scenes.contains(&part.scene)
            {
                scenes.push(part.scene);
            }
        }
        for scene in scenes {
            let texture = frozen_scene_texture(parts, run, scene, &run_pooled, options, edges);
            groups.insert((run_id, scene), texture);
        }
    }
    groups
}

/// Pooled textures across all parts overlapping `run`, used as fallback for short scenes.
fn pool_run_textures(
    parts: &[Parts],
    run: &GrainRun,
    options: &FitOptions,
    edges: &[f32],
) -> RunPooledTextures {
    let in_run = |part: &Parts| part.first_frame <= run.last_frame && part.last_frame >= run.first_frame;
    let mut luma = TableSums::zeroed();
    let mut luma_spatial = TableSums::zeroed();
    let mut luma_p1_values = Vec::new();
    let mut max_luma = [0.0_f64; CURVE_KNOTS];
    let mut has_luma_strength = false;
    let mut chroma = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_spatial = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_p1_values = [Vec::new(), Vec::new()];
    for part in parts.iter().filter(|part| in_run(part)) {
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
            chroma[slot].add(&plane.table);
            chroma_spatial[slot].add(&plane.spatial_table);
            if let Some(p1) = plane.lag1_persistence {
                chroma_p1_values[slot].push(p1);
            }
        }
    }

    let luma_p1 = slice_median(&luma_p1_values).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_luma = prefer_spatial_ar(&luma, &luma_spatial, luma_p1, edges);
    let snr_hint = luma_ar_snr_hint(has_luma_strength.then_some(&max_luma), options.bit_depth);
    let luma_texture = solve_texture_with_source(
        &luma,
        &luma_spatial,
        prefer_luma,
        edges,
        options.fine_noise,
        snr_hint,
    );

    let cb_p1 = slice_median(&chroma_p1_values[0]).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_cb = prefer_spatial_ar(&chroma[0], &chroma_spatial[0], cb_p1, edges);
    let cb = chroma_texture_with_source(&chroma[0], &chroma_spatial[0], prefer_cb, edges);

    let cr_p1 = slice_median(&chroma_p1_values[1]).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_cr = prefer_spatial_ar(&chroma[1], &chroma_spatial[1], cr_p1, edges);
    let cr = chroma_texture_with_source(&chroma[1], &chroma_spatial[1], prefer_cr, edges);

    RunPooledTextures {
        luma: luma_texture,
        chroma: [cb, cr],
    }
}

/// The textures of `scene` inside frozen `run`, solved from that scene's parts overlapping `run`.
///
/// Falls back to `run_pooled` when the scene has fewer than [MIN_AR_PIXELS] pixels or no valid AR
/// solution, and then borrows as the scene's first part in the run would.
fn frozen_scene_texture(
    parts: &[Parts],
    run: &GrainRun,
    scene: usize,
    run_pooled: &RunPooledTextures,
    options: &FitOptions,
    edges: &[f32],
) -> RunTexture {
    let in_group = |part: &Parts| {
        part.scene == scene && part.first_frame <= run.last_frame && part.last_frame >= run.first_frame
    };
    let mut luma = TableSums::zeroed();
    let mut luma_spatial = TableSums::zeroed();
    let mut luma_p1_values = Vec::new();
    let mut chroma = [TableSums::zeroed(), TableSums::zeroed()];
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
            chroma[slot].add(&plane.table);
            chroma_spatial[slot].add(&plane.spatial_table);
            if let Some(p1) = plane.lag1_persistence {
                chroma_p1_values[slot].push(p1);
            }
        }
        if let Some(curve) = borrow(parts, index, |part| part.strength) {
            has_luma_strength = true;
            for (slot, &value) in max_luma.iter_mut().zip(&curve) {
                *slot = slot.max(value);
            }
        }
        if options.chroma {
            for plane_idx in 0..CHROMA_PLANES {
                if let Some(curve) = borrow(parts, index, |part| part.chroma[plane_idx].target) {
                    has_chroma_target[plane_idx] = true;
                    for (slot, &value) in max_chroma[plane_idx].iter_mut().zip(&curve) {
                        *slot = slot.max(value);
                    }
                }
            }
        }
    }

    let first_part = parts.iter().position(in_group);
    let luma_p1 = slice_median(&luma_p1_values).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_luma = prefer_spatial_ar(&luma, &luma_spatial, luma_p1, edges);
    let snr_hint = luma_ar_snr_hint(has_luma_strength.then_some(&max_luma), options.bit_depth);
    let scene_luma = solve_texture_with_source(
        &luma,
        &luma_spatial,
        prefer_luma,
        edges,
        options.fine_noise,
        snr_hint,
    );
    let luma_texture = scene_luma
        .or(run_pooled.luma)
        .or_else(|| first_part.and_then(|first| borrow(parts, first, |part| part.texture)));

    let [cb_sums, cr_sums] = &chroma;
    let [cb_spatial, cr_spatial] = &chroma_spatial;
    let cb_p1 = slice_median(&chroma_p1_values[0]).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_cb = prefer_spatial_ar(cb_sums, cb_spatial, cb_p1, edges);
    let cb = frozen_scene_plane_texture(
        parts,
        first_part,
        ChromaPlane::Cb,
        cb_sums,
        cb_spatial,
        prefer_cb,
        run_pooled.chroma[0],
        edges,
    );
    let cr_p1 = slice_median(&chroma_p1_values[1]).or(Some(PERSIST_RECOVER_MAX_P1));
    let prefer_cr = prefer_spatial_ar(cr_sums, cr_spatial, cr_p1, edges);
    let cr = frozen_scene_plane_texture(
        parts,
        first_part,
        ChromaPlane::Cr,
        cr_sums,
        cr_spatial,
        prefer_cr,
        run_pooled.chroma[1],
        edges,
    );

    let reconciled = (has_luma_strength || has_chroma_target[0] || has_chroma_target[1]).then(|| {
        let luma_w = if has_luma_strength {
            luma_texture.map_or([0.0; AR_COEFFS], |tex| tex.table_weights)
        } else {
            [0.0; AR_COEFFS]
        };
        let luma_t = luma_targets(&max_luma, options.strength);
        let chroma_tex = [cb, cr];
        let cb_w = chroma_tex[0].map_or([0.0; AR_COEFFS], |tex| tex.weights);
        let cr_w = chroma_tex[1].map_or([0.0; AR_COEFFS], |tex| tex.weights);
        let cb_t = luma_targets(&max_chroma[0], options.strength);
        let cr_t = luma_targets(&max_chroma[1], options.strength);
        let chroma_input = [
            (options.chroma && has_chroma_target[0]).then_some((&cb_w, cb_t.as_slice())),
            (options.chroma && has_chroma_target[1]).then_some((&cr_w, cr_t.as_slice())),
        ];
        reconcile_ar_and_shift(&luma_w, &luma_t, chroma_input)
    });

    RunTexture {
        luma: luma_texture,
        chroma: [cb, cr],
        reconciled,
    }
}

/// One chroma plane's texture for a frozen scene, pooled from `sums`, else `run_fallback`, else
/// borrowed as the scene's first part would.
#[expect(
    clippy::too_many_arguments,
    reason = "solves or falls back one frozen chroma plane texture with its contamination decision"
)]
fn frozen_scene_plane_texture(
    parts: &[Parts],
    first_part: Option<usize>,
    plane: ChromaPlane,
    sums: &TableSums,
    spatial_sums: &TableSums,
    prefer_spatial: bool,
    run_fallback: Option<ChromaTexture>,
    edges: &[f32],
) -> Option<ChromaTexture> {
    let slot = plane.index();
    let pooled = chroma_texture_with_source(sums, spatial_sums, prefer_spatial, edges);

    pooled
        .or(run_fallback)
        .or_else(|| first_part.and_then(|first| borrow(parts, first, |part| part.chroma[slot].texture)))
}

/// The frames `first_frame..=last_frame` cut at every run edge, in frame order.
pub(super) fn pieces_of(first_frame: u64, last_frame: u64, runs: &[GrainRun]) -> Vec<Piece> {
    let overlapping = runs
        .iter()
        .enumerate()
        .filter(|(_, run)| run.first_frame <= last_frame && run.last_frame >= first_frame);

    let mut pieces = Vec::new();
    for (run_index, run) in overlapping {
        let frozen = run.mode == GrainMode::Frozen;
        pieces.push(Piece {
            first_frame: run.first_frame.max(first_frame),
            last_frame: run.last_frame.min(last_frame),
            frozen_run: frozen.then_some(run_index),
        });
    }

    let covered: u64 = pieces
        .iter()
        .map(|piece| piece.last_frame - piece.first_frame + 1)
        .sum();
    debug_assert_eq!(
        covered,
        last_frame - first_frame + 1,
        "the runs cover every frame"
    );

    pieces
}

/// The plan of one piece of part `index`, `None` when no plane has a target.
///
/// A frozen piece takes its run's textures in place of the part's own or borrowed ones.
pub(super) fn piece_plan(
    parts: &[Parts],
    index: usize,
    strength: Option<&[f64; CURVE_KNOTS]>,
    run_texture: Option<&RunTexture>,
    options: &FitOptions,
) -> Option<EntryPlan> {
    let luma_absent = strength.is_none();
    let luma_curve = strength.copied().unwrap_or([0.0; CURVE_KNOTS]);

    if let Some(run_tex) = run_texture
        && let Some(reconciled) = run_tex.reconciled
    {
        let targets = luma_targets(&luma_curve, options.strength);
        let planes = [ChromaPlane::Cb, ChromaPlane::Cr];
        let chroma = planes.map(|plane| {
            let slot = plane.index();
            if !options.chroma {
                return None;
            }
            let (coeffs, _) = reconciled.chroma[slot]?;
            let target = borrow(parts, index, |part| part.chroma[slot].target)?;
            Some(chroma_scaling_with_coeffs(
                coeffs,
                plane,
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                &target,
                options.strength,
            ))
        });

        return Some(EntryPlan {
            ar_coeffs: reconciled.luma_coeffs,
            ar_shift: reconciled.ar_shift,
            grain_scale_shift: reconciled.grain_scale_shift,
            luma_absent,
            targets,
            chroma,
        });
    }

    let pooled_luma = run_texture.and_then(|pooled| pooled.luma);
    let texture = if luma_absent {
        Texture {
            table_weights: [0.0; AR_COEFFS],
        }
    } else {
        pooled_luma
            .or_else(|| borrow(parts, index, |part| part.texture))
            .unwrap_or(Texture {
                table_weights: [0.0; AR_COEFFS],
            })
    };

    let chroma = if options.chroma {
        let pooled_chroma = run_texture.map(|pooled| pooled.chroma);
        borrowed_chroma(parts, index, pooled_chroma)
    } else {
        [None, None]
    };

    let plan = entry_plan(&luma_curve, luma_absent, texture, chroma, options.strength);

    Some(plan)
}

/// The seed a frozen `(run_id, scene)` group holds, picked on its first entry.
///
/// The group takes the calmest seed for the plan's weights that no earlier frozen scene holds.
/// Once every listed seed is held, the taken set resets while keeping `last_seed` excluded so
/// consecutive scenes never immediately repeat the same seed.
#[expect(
    clippy::too_many_arguments,
    reason = "selects and caches one calm frozen seed per (run, scene) group"
)]
pub(super) fn frozen_group_seed(
    held: &mut HashMap<(usize, usize), u16>,
    key: (usize, usize),
    plan: &EntryPlan,
    taken: &mut Vec<u16>,
    last_seed: &mut Option<u16>,
    chroma_pass_mask: Option<&[bool]>,
    scores: &mut SeedScores,
    scorer: &mut dyn SeedScorer,
) -> Result<u16, anyhow::Error> {
    if let Some(&seed) = held.get(&key) {
        return Ok(seed);
    }

    let seed = if let Some(seed) = scores.calmest(
        &plan.ar_coeffs,
        plan.ar_shift,
        plan.grain_scale_shift,
        taken,
        chroma_pass_mask,
        scorer,
    )? {
        seed
    } else {
        taken.clear();
        if let Some(prev) = *last_seed {
            taken.push(prev);
        }
        match scores.calmest(
            &plan.ar_coeffs,
            plan.ar_shift,
            plan.grain_scale_shift,
            taken,
            chroma_pass_mask,
            scorer,
        )? {
            Some(seed) => seed,
            None => scores
                .calmest(
                    &plan.ar_coeffs,
                    plan.ar_shift,
                    plan.grain_scale_shift,
                    &[],
                    chroma_pass_mask,
                    scorer,
                )?
                .expect("the seed list has seeds"),
        }
    };

    taken.push(seed);
    *last_seed = Some(seed);
    held.insert(key, seed);

    Ok(seed)
}

/// The chroma measurements of the scene's chroma chunks the segment covers.
///
/// A scene without chroma chunks for the segment gives all of them missing.
pub(super) fn segment_chroma(
    scene: &SceneGrain,
    segment: &Segment,
    edges: &[f32],
) -> [ChromaParts; CHROMA_PLANES] {
    let covered = scene.chroma_chunks.get(segment.chunks.clone());
    let chunks = covered.unwrap_or_default();
    let luma_chunks = scene.chunks.get(segment.chunks.clone()).unwrap_or_default();

    chroma_parts_with_calm(chunks, luma_chunks, edges)
}

/// Each chroma plane's texture and target, resolved independently with white-AR fallback.
///
/// A plane with a `pooled` texture takes it in place of its own or borrowed one.
fn borrowed_chroma(
    parts: &[Parts],
    index: usize,
    pooled: Option<[Option<ChromaTexture>; CHROMA_PLANES]>,
) -> [Option<ChromaFit>; CHROMA_PLANES] {
    let [pooled_cb, pooled_cr] = pooled.unwrap_or_default();
    let cb = borrowed_plane(parts, index, ChromaPlane::Cb, pooled_cb);
    let cr = borrowed_plane(parts, index, ChromaPlane::Cr, pooled_cr);

    [cb, cr]
}

fn borrowed_plane(
    parts: &[Parts],
    index: usize,
    plane: ChromaPlane,
    pooled: Option<ChromaTexture>,
) -> Option<ChromaFit> {
    let slot = plane.index();
    let target = borrow(parts, index, |part| part.chroma[slot].target)?;
    let texture = pooled
        .or_else(|| borrow(parts, index, |part| part.chroma[slot].texture))
        .unwrap_or(ChromaTexture {
            weights: [0.0; AR_COEFFS],
        });

    Some(ChromaFit { texture, target })
}

/// The part's own value, else the nearest donor in its scene, else the nearest in any scene.
///
/// Searches outwards in both directions, and the earlier one wins a tie.
pub(super) fn borrow<T>(parts: &[Parts], index: usize, value: impl Fn(&Parts) -> Option<T>) -> Option<T> {
    if let Some(own) = value(&parts[index]) {
        return Some(own);
    }

    let scene = parts[index].scene;
    for same_scene_only in [true, false] {
        for distance in 1..parts.len() {
            let candidates = [index.checked_sub(distance), index.checked_add(distance)];
            for candidate in candidates.into_iter().flatten() {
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

/// The seed-independent values of one part's entries.
///
/// Without chroma, luma's weights are the table's own. With chroma, the AR shift is the finest that
/// fits every active plane's weights. Every active plane's targets are `dial` times the measured ones.
fn entry_plan(
    strength: &[f64; CURVE_KNOTS],
    luma_absent: bool,
    texture: Texture,
    chroma: [Option<ChromaFit>; CHROMA_PLANES],
    dial: f64,
) -> EntryPlan {
    let targets = luma_targets(strength, dial);
    let cb_targets = chroma[0].as_ref().map(|fit| luma_targets(&fit.target, dial));
    let cr_targets = chroma[1].as_ref().map(|fit| luma_targets(&fit.target, dial));
    let chroma_input = [
        chroma[0]
            .as_ref()
            .zip(cb_targets.as_deref())
            .map(|(fit, t)| (&fit.texture.weights, t)),
        chroma[1]
            .as_ref()
            .zip(cr_targets.as_deref())
            .map(|(fit, t)| (&fit.texture.weights, t)),
    ];
    let reconciled = reconcile_ar_and_shift(&texture.table_weights, &targets, chroma_input);

    let planes = [ChromaPlane::Cb, ChromaPlane::Cr];
    let chroma_out = planes.map(|plane| {
        let slot = plane.index();
        let fit = chroma[slot].as_ref()?;
        let (coeffs, _) = reconciled.chroma[slot].expect("reconcile_ar_and_shift preserves active chroma");
        Some(chroma_scaling_with_coeffs(
            coeffs,
            plane,
            reconciled.ar_shift,
            reconciled.grain_scale_shift,
            &fit.target,
            dial,
        ))
    });

    EntryPlan {
        ar_coeffs: reconciled.luma_coeffs,
        ar_shift: reconciled.ar_shift,
        grain_scale_shift: reconciled.grain_scale_shift,
        luma_absent,
        targets,
        chroma: chroma_out,
    }
}

/// The entry over `first_frame..=last_frame` whose grain the decoder draws from `seed`.
///
/// Each active plane's points scale its targets by the std of that seed's template. Without chroma,
/// luma alone picks the scaling shift. With chroma, the scaling shift is the finest that fits every
/// active plane's strongest point.
pub(super) fn seeded_entry(
    plan: &EntryPlan,
    first_frame: u64,
    last_frame: u64,
    seed: u16,
    sigmas: &mut SeedSigmas,
) -> FittedEntry {
    let luma_sigma = sigmas.sigma(
        &plan.ar_coeffs,
        plan.ar_shift,
        plan.grain_scale_shift,
        TemplatePlane::Luma,
        seed,
    );
    if plan.chroma[0].is_none() && plan.chroma[1].is_none() {
        let (points, scaling_shift) = scaling_points(&plan.targets, luma_sigma);

        return FittedEntry {
            first_frame,
            last_frame,
            seed,
            ar_coeffs: plan.ar_coeffs,
            ar_shift: plan.ar_shift,
            grain_scale_shift: plan.grain_scale_shift,
            scaling_shift,
            points,
            chroma: None,
        };
    }

    let mut peak = if plan.luma_absent {
        0.0
    } else {
        scaling_peak(&plan.targets, luma_sigma)
    };
    let plane_sigmas = plan
        .chroma
        .each_ref()
        .map(|maybe_plane| maybe_plane.as_ref().map(|plane| plane.seed_sigma(seed, sigmas)));
    for (maybe_plane, maybe_sigma) in plan.chroma.iter().zip(plane_sigmas.iter()) {
        if let (Some(plane), Some(plane_sigma)) = (maybe_plane, maybe_sigma) {
            peak = peak.max(plane.peak(*plane_sigma));
        }
    }

    let scaling_shift = finest_scaling_shift(peak);
    let points = if plan.luma_absent {
        vec![(0, 0), (255, 0)]
    } else {
        scaling_points_at(&plan.targets, luma_sigma, scaling_shift)
    };
    let cb_entry = match (&plan.chroma[0], plane_sigmas[0]) {
        (Some(cb), Some(cb_sigma)) => cb.entry_at(cb_sigma, scaling_shift),
        _ => absent_plane_entry(),
    };
    let cr_entry = match (&plan.chroma[1], plane_sigmas[1]) {
        (Some(cr), Some(cr_sigma)) => cr.entry_at(cr_sigma, scaling_shift),
        _ => absent_plane_entry(),
    };

    FittedEntry {
        first_frame,
        last_frame,
        seed,
        ar_coeffs: plan.ar_coeffs,
        ar_shift: plan.ar_shift,
        grain_scale_shift: plan.grain_scale_shift,
        scaling_shift,
        points,
        chroma: Some([cb_entry, cr_entry]),
    }
}

fn absent_plane_entry() -> PlaneEntry {
    PlaneEntry {
        ar_coeffs: [0; AR_COEFFS],
        points: vec![(0, 0), (255, 0)],
    }
}

/// Luma's strength targets at the five curve knots, as `(luma, sigma)` in normalised units.
fn luma_targets(curve: &[f64; CURVE_KNOTS], dial: f64) -> Vec<(u8, f64)> {
    CURVE_LUMA_KNOTS
        .iter()
        .zip(curve.iter())
        .map(|(&luma, &sigma)| (luma, sigma * dial))
        .collect()
}
