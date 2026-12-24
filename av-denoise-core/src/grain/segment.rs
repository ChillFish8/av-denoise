use std::collections::HashMap;
use std::ops::Range;

use super::chroma::{
    ChromaFit,
    ChromaParts,
    ChromaScaling,
    ChromaTexture,
    chroma_parts,
    chroma_scaling_with_coeffs,
    chroma_texture_of,
};
use super::chunk::{GrainChunk, TableSums};
use super::consts::{
    AR_COEFFS,
    BUCKETS_PER_GROUP,
    CHROMA_PLANES,
    CURVE_KNOTS,
    CURVE_LUMA_KNOTS,
    DRIFT,
    LAG_COUNT,
    LUMA_SIGMA_LEN,
    MIN_AR_PIXELS,
    STRENGTH_GROUPS,
};
use super::curve_guard::guarded_curve_median;
use super::fit::{
    bucket_edges,
    finest_scaling_shift,
    scaling_peak,
    scaling_points,
    scaling_points_at,
    undo_mean_removal,
};
use super::guard::{ReconciledAr, reconcile_ar_and_shift, solve_safe_luma_ar};
use super::modes::{GrainMode, GrainRun};
#[cfg(test)]
use super::repeat::CpuSeedScorer;
use super::repeat::{ChromaTemplateCache, SeedScorer, SeedScores};
use super::seeds::{FGSE_SEEDS, SeedSigmas};
use super::table::FitOptions;
use super::template::{ChromaPlane, TemplatePlane, median_of};

/// The grain chunks of one scene, in frame order.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneGrain {
    /// The output index of the scene's first frame.
    pub first_frame: u64,
    /// The luma grain chunks in frame order.
    pub chunks: Vec<GrainChunk>,
    /// The chroma planes' grain chunks in frame order, empty when chroma is not measured.
    pub chroma_chunks: Vec<GrainChunk>,
}

/// A run of chunks in one scene with steady grain.
pub(crate) struct Segment {
    pub first_frame: u64,
    pub last_frame: u64,
    /// The indices of the scene's chunks the segment covers.
    pub chunks: Range<usize>,
    /// The table statistics of every chunk in the segment, summed.
    pub table: TableSums,
    /// Positive luma frame sigmas collected from the segment's chunks.
    pub sigmas: Vec<f64>,
    /// Per-frame 5-knot luma curves collected from the segment's chunks.
    pub curves: Vec<[f64; CURVE_KNOTS]>,
}

/// One table entry's parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedEntry {
    pub first_frame: u64,
    pub last_frame: u64,
    /// The seed the decoder draws every plane's grain template from.
    pub seed: u16,
    pub ar_coeffs: [i32; AR_COEFFS],
    pub ar_shift: u32,
    pub grain_scale_shift: u32,
    pub scaling_shift: u32,
    pub points: Vec<(u8, u8)>,
    /// The Cb and then the Cr plane, `None` when the entry has no chroma grain.
    pub chroma: Option<[PlaneEntry; CHROMA_PLANES]>,
}

/// One chroma plane's table values.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneEntry {
    pub ar_coeffs: [i32; AR_COEFFS],
    pub points: Vec<(u8, u8)>,
}

/// A segment's fitted texture.
#[derive(Debug, Clone, Copy)]
struct Texture {
    /// The solved weights the table's weights are rounded from.
    table_weights: [f64; AR_COEFFS],
}

/// The texture band's lower edge, as a multiple of the median frame sigma.
pub(crate) const BAND_LOW: f64 = 0.5;
/// The texture band's upper edge, as a multiple of the median frame sigma.
pub(crate) const BAND_HIGH: f64 = 2.0;
/// The largest share of the floor taken out of a texture's zero lag.
pub(crate) const MAX_FLOOR_TAKEN: f64 = 0.95;

/// A segment's own measurements, either of which may be missing.
struct Parts {
    first_frame: u64,
    last_frame: u64,
    scene: usize,
    /// The segment's summed luma table statistics.
    table: TableSums,
    /// Positive luma frame sigmas in this segment.
    sigmas: Vec<f64>,
    /// Per-knot median luma curve, `None` when the segment has no positive sigma readings.
    strength: Option<[f64; CURVE_KNOTS]>,
    texture: Option<Texture>,
    /// The Cb and then the Cr plane's own measurements, all missing when chroma is off.
    chroma: [ChromaParts; CHROMA_PLANES],
}

/// A frozen `(run_id, scene)` group's textures, pooled over every segment of that scene in the run.
///
/// A plane is `None` only when neither the scene, the enclosing run, nor any donor has a texture
/// for it. `reconciled` holds the single shared `(ar_coeffs, ar_shift, grain_scale_shift)`
/// reconciled against the elementwise max target curve across all segments of that scene in the
/// run.
struct RunTexture {
    luma: Option<Texture>,
    /// The Cb and then the Cr plane's pooled texture.
    chroma: [Option<ChromaTexture>; CHROMA_PLANES],
    /// Reconciled AR weights and `grain_scale_shift` shared by every segment in this frozen scene.
    reconciled: Option<ReconciledAr>,
}

/// Run-wide pooled textures used only as fallback when a scene inside a frozen run lacks pixels.
struct RunPooledTextures {
    luma: Option<Texture>,
    chroma: [Option<ChromaTexture>; CHROMA_PLANES],
}

/// The frames of one part that lie in one run.
struct Piece {
    first_frame: u64,
    last_frame: u64,
    /// The position of the frozen run the piece lies in, `None` for fresh frames.
    frozen_run: Option<usize>,
}

/// One part's table values that hold for every seed.
pub(crate) struct EntryPlan {
    ar_coeffs: [i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    /// Luma's whole-field strength targets, as `(luma, sigma)` with sigma in normalised units.
    targets: Vec<(u8, f64)>,
    /// The Cb and then the Cr plane, `None` when the entry has no chroma grain.
    chroma: Option<[ChromaScaling; CHROMA_PLANES]>,
}

/// Extracts positive luma frame sigmas and 5-knot curves from one luma chunk.
pub(crate) fn chunk_luma_sigmas(chunk: &GrainChunk) -> (Vec<f64>, Vec<[f64; CURVE_KNOTS]>) {
    let mut sigmas = Vec::new();
    let mut curves = Vec::new();
    let (frames, _) = chunk.frame_sigma.as_chunks::<LUMA_SIGMA_LEN>();
    for frame in frames {
        let sigma = f64::from(frame[0]);
        let mut curve = [0.0_f64; CURVE_KNOTS];
        for (slot, &value) in curve.iter_mut().zip(&frame[1..]) {
            *slot = f64::from(value);
        }

        let sigma_positive = sigma.is_finite() && sigma > 0.0;
        let curve_positive =
            curve.iter().all(|value| value.is_finite()) && curve.iter().any(|&value| value > 0.0);
        if sigma_positive {
            sigmas.push(sigma);
        }

        if sigma_positive || curve_positive {
            curves.push(curve);
        }
    }

    (sigmas, curves)
}

/// Median of a slice of values, `None` when empty.
pub(crate) fn slice_median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let mut copy = values.to_vec();
    let median = median_of(&mut copy);
    Some(median)
}

/// Per-knot median of a list of 5-knot curves, `None` when empty.
pub(crate) fn curve_median(curves: &[[f64; CURVE_KNOTS]]) -> Option<[f64; CURVE_KNOTS]> {
    if curves.is_empty() {
        return None;
    }

    let mut result = [0.0_f64; CURVE_KNOTS];
    let mut scratch = Vec::with_capacity(curves.len());
    for (knot, slot) in result.iter_mut().enumerate() {
        scratch.clear();
        for curve in curves {
            scratch.push(curve[knot]);
        }

        *slot = median_of(&mut scratch);
    }

    Some(result)
}

/// Splits a scene into segments, closing one when a chunk's grain drifts past [DRIFT].
pub(crate) fn segment_scene(scene: &SceneGrain) -> Vec<Segment> {
    let mut segments: Vec<Segment> = Vec::new();
    let mut next_frame = scene.first_frame;

    for (index, chunk) in scene.chunks.iter().enumerate() {
        let chunk_first = next_frame;
        let chunk_last = chunk_first + chunk.frames as u64 - 1;
        next_frame = chunk_last + 1;

        let table = chunk.summed_table();
        let (sigmas, curves) = chunk_luma_sigmas(chunk);
        let starts_new = match segments.last() {
            None => true,
            Some(open) => drifted(&open.sigmas, &sigmas),
        };
        if starts_new {
            segments.push(Segment {
                first_frame: chunk_first,
                last_frame: chunk_last,
                chunks: index..index + 1,
                table,
                sigmas,
                curves,
            });
            continue;
        }

        let open = segments.last_mut().expect("a segment is open");
        open.last_frame = chunk_last;
        open.chunks.end = index + 1;
        open.table.add(&table);
        open.sigmas.extend(sigmas);
        open.curves.extend(curves);
    }

    segments
}

fn drifted(open_sigmas: &[f64], chunk_sigmas: &[f64]) -> bool {
    let open_median = slice_median(open_sigmas);
    let chunk_median = slice_median(chunk_sigmas);
    let (Some(open_median), Some(chunk_median)) = (open_median, chunk_median) else {
        return false;
    };

    let ratio = chunk_median / open_median;
    !(1.0 / DRIFT..=DRIFT).contains(&ratio)
}

/// The texture solved from the strength groups near `median`.
///
/// The pooled record has its cell-mean bias undone before the solve. The table's weights are solved
/// with spectral safeguards and fine-noise backoff when `fine_noise > 0`.
fn texture_of(stats: &TableSums, median: f64, edges: &[f32], fine_noise: f64) -> Option<Texture> {
    let record = pooled_record(stats, median, edges)?;
    let corrected = undo_mean_removal(&record);
    let weights = solve_safe_luma_ar(&corrected, fine_noise)?;

    Some(Texture {
        table_weights: weights,
    })
}

/// The summed lag record of the strength groups near `median`.
///
/// A group joins when its std range overlaps the band between [BAND_LOW] and [BAND_HIGH] times the
/// median, so blocks far from the typical grain strength never shape the texture. `None` when
/// `median` is not positive or the pooled groups cover fewer than [MIN_AR_PIXELS] pixels.
pub(crate) fn pooled_record(stats: &TableSums, median: f64, edges: &[f32]) -> Option<Vec<f64>> {
    if !median.is_finite() || median <= 0.0 {
        return None;
    }

    let band_low = BAND_LOW * median;
    let band_high = BAND_HIGH * median;
    let mut record = vec![0.0f64; LAG_COUNT + 1];

    for group in 0..STRENGTH_GROUPS {
        let group_low = edges[group * BUCKETS_PER_GROUP] as f64;
        let group_high = edges[(group + 1) * BUCKETS_PER_GROUP] as f64;
        if group_high < band_low || group_low > band_high {
            continue;
        }

        for (sum, &extra) in record.iter_mut().zip(stats.group_autocov(group)) {
            *sum += extra;
        }

        record[LAG_COUNT] += stats.pixels[group];
    }

    if record[LAG_COUNT] < MIN_AR_PIXELS {
        return None;
    }

    Some(record)
}

/// Takes `fine_noise` times the floor's share of the zero lag off a corrected record.
pub(crate) fn take_out_fine_noise(corrected: &mut [f64], floor: f64, fine_noise: f64) {
    // At most [MAX_FLOOR_TAKEN] of the floor comes out, so the reduced system stays well conditioned.
    let share = fine_noise.min(MAX_FLOOR_TAKEN) * floor;
    corrected[0] -= share * corrected[0];
}

/// Fits every scene's segments, borrowing missing strength or texture, and drops what has no donor.
///
/// Each segment is cut at the edges of `runs`, which cover every frame of every scene's chunks. A
/// fresh frame gets its own entry and a vetted seed. A frozen run holds one seed and one texture
/// per plane, with one entry per segment.
#[cfg(test)]
pub(crate) fn fit_scenes(
    scenes: &[&SceneGrain],
    options: &FitOptions,
    runs: &[GrainRun],
) -> Vec<FittedEntry> {
    let mut sigmas = SeedSigmas::new();
    let mut scorer = CpuSeedScorer;

    fit_scenes_with_scorer(scenes, options, runs, &mut sigmas, &mut scorer)
        .expect("CPU seed scoring is infallible")
}

/// Fits as [fit_scenes] does, reading each seed's template strength through `sigmas`.
#[cfg(test)]
pub(crate) fn fit_scenes_with(
    scenes: &[&SceneGrain],
    options: &FitOptions,
    runs: &[GrainRun],
    sigmas: &mut SeedSigmas,
) -> Vec<FittedEntry> {
    let mut scorer = CpuSeedScorer;

    fit_scenes_with_scorer(scenes, options, runs, sigmas, &mut scorer)
        .expect("CPU seed scoring is infallible")
}

/// Fits every scene's segments using `scorer` for 512x512 FFT seed vetting and `sigmas` for
/// template-std caching.
pub(crate) fn fit_scenes_with_scorer(
    scenes: &[&SceneGrain],
    options: &FitOptions,
    runs: &[GrainRun],
    sigmas: &mut SeedSigmas,
    scorer: &mut dyn SeedScorer,
) -> Result<Vec<FittedEntry>, anyhow::Error> {
    let edges = bucket_edges();
    let parts = parts_of(scenes, options, &edges);
    let frozen_textures = frozen_group_textures(&parts, runs, options, &edges);

    let mut scores = SeedScores::new();
    let mut chroma_cache = ChromaTemplateCache::new();
    let mut frozen_seeds: HashMap<(usize, usize), u16> = HashMap::new();
    let mut taken = Vec::new();
    let mut last_frozen_seed = None;
    let mut entries = Vec::new();
    for index in 0..parts.len() {
        let Some(strength) = borrow(&parts, index, |part| part.strength) else {
            continue;
        };

        let part = &parts[index];
        let pieces = pieces_of(part.first_frame, part.last_frame, runs);
        for piece in pieces {
            let group_key = piece.frozen_run.map(|run| (run, part.scene));
            let run_texture = group_key.and_then(|key| frozen_textures.get(&key));
            let plan = piece_plan(&parts, index, &strength, run_texture, options);
            let Some(plan) = plan else {
                continue;
            };

            let chroma_mask = plan_chroma_pass_mask(&plan, &mut chroma_cache);
            let chroma_slice = chroma_mask.as_ref().map(|mask| mask.as_slice());
            match group_key {
                Some(key) => {
                    let seed = frozen_group_seed(
                        &mut frozen_seeds,
                        key,
                        &plan,
                        &mut taken,
                        &mut last_frozen_seed,
                        chroma_slice,
                        &mut scores,
                        scorer,
                    )?;
                    let entry = seeded_entry(&plan, piece.first_frame, piece.last_frame, seed, sigmas);
                    entries.push(entry);
                },
                None => {
                    let pool = scores.vetted_fresh_pool(
                        &plan.ar_coeffs,
                        plan.ar_shift,
                        plan.grain_scale_shift,
                        chroma_slice,
                        scorer,
                    )?;
                    for frame in piece.first_frame..=piece.last_frame {
                        let seed = pool[(frame as usize) % pool.len()];
                        let entry = seeded_entry(&plan, frame, frame, seed, sigmas);
                        entries.push(entry);
                    }
                },
            }
        }
    }

    Ok(entries)
}

fn plan_chroma_pass_mask(
    plan: &EntryPlan,
    chroma_cache: &mut ChromaTemplateCache,
) -> Option<[bool; FGSE_SEEDS.len()]> {
    let [cb, cr] = plan.chroma.as_ref()?;
    let cb_mask = *chroma_cache.pass_mask(
        cb.coeffs(),
        plan.ar_shift,
        plan.grain_scale_shift,
        ChromaPlane::Cb,
    );
    let cr_mask = *chroma_cache.pass_mask(
        cr.coeffs(),
        plan.ar_shift,
        plan.grain_scale_shift,
        ChromaPlane::Cr,
    );
    let mut combined = [false; FGSE_SEEDS.len()];
    for i in 0..FGSE_SEEDS.len() {
        combined[i] = cb_mask[i] && cr_mask[i];
    }
    Some(combined)
}

/// Every scene's segments with their own measurements, in frame order.
fn parts_of(scenes: &[&SceneGrain], options: &FitOptions, edges: &[f32]) -> Vec<Parts> {
    let mut parts = Vec::new();
    for (scene_index, scene) in scenes.iter().enumerate() {
        for segment in segment_scene(scene) {
            let strength = guarded_curve_median(&segment.curves, &segment.sigmas);
            let median = slice_median(&segment.sigmas);
            let texture =
                median.and_then(|value| texture_of(&segment.table, value, edges, options.fine_noise));
            let chroma = if options.chroma {
                segment_chroma(scene, &segment, edges)
            } else {
                Default::default()
            };

            parts.push(Parts {
                first_frame: segment.first_frame,
                last_frame: segment.last_frame,
                scene: scene_index,
                table: segment.table,
                sigmas: segment.sigmas,
                strength,
                texture,
                chroma,
            });
        }
    }

    parts
}

/// Each frozen `(run_id, scene)` group's pooled textures and reconciled AR.
fn frozen_group_textures(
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
            if let Some(curve) = borrow(parts, index, |p| p.strength) {
                for (slot, &v) in max_luma.iter_mut().zip(&curve) {
                    *slot = slot.max(v);
                }
            }
            if options.chroma
                && let Some(cb_curve) = borrow(parts, index, |p| p.chroma[0].target)
                && let Some(cr_curve) = borrow(parts, index, |p| p.chroma[1].target)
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
fn pieces_of(first_frame: u64, last_frame: u64, runs: &[GrainRun]) -> Vec<Piece> {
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
fn piece_plan(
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
fn frozen_group_seed(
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
fn segment_chroma(scene: &SceneGrain, segment: &Segment, edges: &[f32]) -> [ChromaParts; CHROMA_PLANES] {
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
fn borrow<T>(parts: &[Parts], index: usize, value: impl Fn(&Parts) -> Option<T>) -> Option<T> {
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
fn seeded_entry(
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
