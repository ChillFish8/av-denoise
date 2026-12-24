use std::collections::HashMap;

use super::{
    EntryPlan,
    FittedEntry,
    Parts,
    Piece,
    RunPooledTextures,
    RunTexture,
    SceneGrain,
    Segment,
    Texture,
    slice_median,
    texture_of,
};
use crate::grain::chroma::{
    ChromaFit,
    ChromaParts,
    ChromaTexture,
    chroma_parts,
    chroma_scaling_with_coeffs,
    chroma_texture_of,
};
use crate::grain::chunk::TableSums;
use crate::grain::consts::{CHROMA_PLANES, CURVE_KNOTS, CURVE_LUMA_KNOTS};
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
    let mut luma_sigmas = Vec::new();
    let mut chroma = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_sigmas: [Vec<f64>; CHROMA_PLANES] = [Vec::new(), Vec::new()];
    for part in parts.iter().filter(|part| in_run(part)) {
        luma.add(&part.table);
        luma_sigmas.extend_from_slice(&part.sigmas);
        for (slot, plane) in part.chroma.iter().enumerate() {
            chroma[slot].add(&plane.table);
            chroma_sigmas[slot].extend_from_slice(&plane.sigmas);
        }
    }

    let luma_texture =
        slice_median(&luma_sigmas).and_then(|median| texture_of(&luma, median, edges, options.fine_noise));
    let cb = slice_median(&chroma_sigmas[0]).and_then(|median| chroma_texture_of(&chroma[0], median, edges));
    let cr = slice_median(&chroma_sigmas[1]).and_then(|median| chroma_texture_of(&chroma[1], median, edges));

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
    let mut luma_sigmas = Vec::new();
    let mut chroma = [TableSums::zeroed(), TableSums::zeroed()];
    let mut chroma_sigmas: [Vec<f64>; CHROMA_PLANES] = [Vec::new(), Vec::new()];
    for part in parts.iter().filter(|part| in_group(part)) {
        luma.add(&part.table);
        luma_sigmas.extend_from_slice(&part.sigmas);
        for (slot, plane) in part.chroma.iter().enumerate() {
            chroma[slot].add(&plane.table);
            chroma_sigmas[slot].extend_from_slice(&plane.sigmas);
        }
    }

    let first_part = parts.iter().position(in_group);
    let scene_luma =
        slice_median(&luma_sigmas).and_then(|median| texture_of(&luma, median, edges, options.fine_noise));
    let luma_texture = scene_luma
        .or(run_pooled.luma)
        .or_else(|| first_part.and_then(|first| borrow(parts, first, |part| part.texture)));

    let [cb_sums, cr_sums] = &chroma;
    let [cb_sigmas, cr_sigmas] = &chroma_sigmas;
    let cb = frozen_scene_plane_texture(
        parts,
        first_part,
        ChromaPlane::Cb,
        cb_sums,
        cb_sigmas,
        run_pooled.chroma[0],
        edges,
    );
    let cr = frozen_scene_plane_texture(
        parts,
        first_part,
        ChromaPlane::Cr,
        cr_sums,
        cr_sigmas,
        run_pooled.chroma[1],
        edges,
    );

    // Reconcile `(ar_coeffs, ar_shift, grain_scale_shift)` once for this `(run, scene)` using
    // the elementwise maximum target curve across all segments of this scene in the run.
    let reconciled = luma_texture.map(|luma_tex| {
        let mut max_luma = [0.0f64; CURVE_KNOTS];
        let mut max_cb = [0.0f64; CURVE_KNOTS];
        let mut max_cr = [0.0f64; CURVE_KNOTS];
        let mut has_chroma_targets = false;

        for (index, part) in parts.iter().enumerate() {
            if !in_group(part) {
                continue;
            }
            if let Some(curve) = borrow(parts, index, |part| part.strength) {
                for (slot, &v) in max_luma.iter_mut().zip(&curve) {
                    *slot = slot.max(v);
                }
            }
            if options.chroma
                && let Some(cb_curve) = borrow(parts, index, |part| part.chroma[0].target)
                && let Some(cr_curve) = borrow(parts, index, |part| part.chroma[1].target)
            {
                has_chroma_targets = true;
                for (slot, &v) in max_cb.iter_mut().zip(&cb_curve) {
                    *slot = slot.max(v);
                }
                for (slot, &v) in max_cr.iter_mut().zip(&cr_curve) {
                    *slot = slot.max(v);
                }
            }
        }

        let luma_t = luma_targets(&max_luma, options.strength);
        if options.chroma
            && has_chroma_targets
            && let (Some(cb_tex), Some(cr_tex)) = (cb, cr)
        {
            let cb_t = luma_targets(&max_cb, options.strength);
            let cr_t = luma_targets(&max_cr, options.strength);
            reconcile_ar_and_shift(
                &luma_tex.table_weights,
                &luma_t,
                Some([(&cb_tex.weights, &cb_t), (&cr_tex.weights, &cr_t)]),
            )
        } else {
            reconcile_ar_and_shift(&luma_tex.table_weights, &luma_t, None)
        }
    });

    RunTexture {
        luma: luma_texture,
        chroma: [cb, cr],
        reconciled,
    }
}

/// One chroma plane's texture for a frozen scene, pooled from `sums`, else `run_fallback`, else
/// borrowed as the scene's first part would.
fn frozen_scene_plane_texture(
    parts: &[Parts],
    first_part: Option<usize>,
    plane: ChromaPlane,
    sums: &TableSums,
    sigmas: &[f64],
    run_fallback: Option<ChromaTexture>,
    edges: &[f32],
) -> Option<ChromaTexture> {
    let slot = plane.index();
    let median = slice_median(sigmas);
    let pooled = median.and_then(|value| chroma_texture_of(sums, value, edges));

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

/// The plan of one piece of part `index`, `None` when no texture can be found.
///
/// A frozen piece takes its run's textures in place of the part's own or borrowed ones.
pub(super) fn piece_plan(
    parts: &[Parts],
    index: usize,
    strength: &[f64; CURVE_KNOTS],
    run_texture: Option<&RunTexture>,
    options: &FitOptions,
) -> Option<EntryPlan> {
    if let Some(run_tex) = run_texture
        && let Some(reconciled) = run_tex.reconciled
    {
        let targets = luma_targets(strength, options.strength);
        let chroma = if options.chroma
            && let Some([(cb_c, _), (cr_c, _)]) = reconciled.chroma
            && let Some(cb_target) = borrow(parts, index, |part| part.chroma[0].target)
            && let Some(cr_target) = borrow(parts, index, |part| part.chroma[1].target)
        {
            let cb = chroma_scaling_with_coeffs(
                cb_c,
                ChromaPlane::Cb,
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                &cb_target,
                options.strength,
            );
            let cr = chroma_scaling_with_coeffs(
                cr_c,
                ChromaPlane::Cr,
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                &cr_target,
                options.strength,
            );
            Some([cb, cr])
        } else {
            None
        };

        return Some(EntryPlan {
            ar_coeffs: reconciled.luma_coeffs,
            ar_shift: reconciled.ar_shift,
            grain_scale_shift: reconciled.grain_scale_shift,
            targets,
            chroma,
        });
    }

    let pooled_luma = run_texture.and_then(|pooled| pooled.luma);
    let texture = match pooled_luma {
        Some(pooled) => pooled,
        None => borrow(parts, index, |part| part.texture)?,
    };

    let chroma = if options.chroma {
        let pooled_chroma = run_texture.map(|pooled| pooled.chroma);
        borrowed_chroma(parts, index, pooled_chroma)
    } else {
        None
    };

    let plan = entry_plan(strength, texture, chroma, options.strength);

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

    chroma_parts(chunks, edges)
}

/// Both chroma planes' texture and target, each borrowed on its own, `None` when any is missing.
///
/// A plane with a `pooled` texture takes it in place of its own or borrowed one.
fn borrowed_chroma(
    parts: &[Parts],
    index: usize,
    pooled: Option<[Option<ChromaTexture>; CHROMA_PLANES]>,
) -> Option<[ChromaFit; CHROMA_PLANES]> {
    let [pooled_cb, pooled_cr] = pooled.unwrap_or_default();
    let cb = borrowed_plane(parts, index, ChromaPlane::Cb, pooled_cb)?;
    let cr = borrowed_plane(parts, index, ChromaPlane::Cr, pooled_cr)?;

    Some([cb, cr])
}

fn borrowed_plane(
    parts: &[Parts],
    index: usize,
    plane: ChromaPlane,
    pooled: Option<ChromaTexture>,
) -> Option<ChromaFit> {
    let slot = plane.index();
    let texture = match pooled {
        Some(texture) => texture,
        None => borrow(parts, index, |part| part.chroma[slot].texture)?,
    };
    let target = borrow(parts, index, |part| part.chroma[slot].target)?;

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
/// fits every plane's weights. Every plane's targets are `dial` times the measured ones.
fn entry_plan(
    strength: &[f64; CURVE_KNOTS],
    texture: Texture,
    chroma: Option<[ChromaFit; CHROMA_PLANES]>,
    dial: f64,
) -> EntryPlan {
    let targets = luma_targets(strength, dial);
    let Some([cb_fit, cr_fit]) = chroma else {
        let reconciled = reconcile_ar_and_shift(&texture.table_weights, &targets, None);
        return EntryPlan {
            ar_coeffs: reconciled.luma_coeffs,
            ar_shift: reconciled.ar_shift,
            grain_scale_shift: reconciled.grain_scale_shift,
            targets,
            chroma: None,
        };
    };

    let cb_targets = luma_targets(&cb_fit.target, dial);
    let cr_targets = luma_targets(&cr_fit.target, dial);
    let reconciled = reconcile_ar_and_shift(
        &texture.table_weights,
        &targets,
        Some([
            (&cb_fit.texture.weights, &cb_targets),
            (&cr_fit.texture.weights, &cr_targets),
        ]),
    );
    let [(cb_coeffs, _), (cr_coeffs, _)] = reconciled
        .chroma
        .expect("reconcile_ar_and_shift preserves chroma");

    let cb = chroma_scaling_with_coeffs(
        cb_coeffs,
        ChromaPlane::Cb,
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        &cb_fit.target,
        dial,
    );
    let cr = chroma_scaling_with_coeffs(
        cr_coeffs,
        ChromaPlane::Cr,
        reconciled.ar_shift,
        reconciled.grain_scale_shift,
        &cr_fit.target,
        dial,
    );

    EntryPlan {
        ar_coeffs: reconciled.luma_coeffs,
        ar_shift: reconciled.ar_shift,
        grain_scale_shift: reconciled.grain_scale_shift,
        targets,
        chroma: Some([cb, cr]),
    }
}

/// The entry over `first_frame..=last_frame` whose grain the decoder draws from `seed`.
///
/// Each plane's points scale its targets by the std of that seed's template. Without chroma, luma
/// alone picks the scaling shift. With chroma, the scaling shift is the finest that fits every
/// plane's strongest point.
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
    let Some([cb, cr]) = &plan.chroma else {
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
    };

    let cb_sigma = cb.seed_sigma(seed, sigmas);
    let cr_sigma = cr.seed_sigma(seed, sigmas);
    let luma_peak = scaling_peak(&plan.targets, luma_sigma);
    let cb_peak = cb.peak(cb_sigma);
    let cr_peak = cr.peak(cr_sigma);
    let peak = luma_peak.max(cb_peak).max(cr_peak);
    let scaling_shift = finest_scaling_shift(peak);
    let points = scaling_points_at(&plan.targets, luma_sigma, scaling_shift);
    let cb_entry = cb.entry_at(cb_sigma, scaling_shift);
    let cr_entry = cr.entry_at(cr_sigma, scaling_shift);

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

/// Luma's strength targets at the five curve knots, as `(luma, sigma)` in normalised units.
fn luma_targets(curve: &[f64; CURVE_KNOTS], dial: f64) -> Vec<(u8, f64)> {
    CURVE_LUMA_KNOTS
        .iter()
        .zip(curve.iter())
        .map(|(&luma, &sigma)| (luma, sigma * dial))
        .collect()
}
