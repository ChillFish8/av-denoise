use std::collections::HashMap;

use super::fixtures::PairStats;
use super::reference::{
    Affine,
    HostStarts,
    Plane,
    VectorField,
    host_downsample,
    host_level_search,
    host_level3_stats,
    host_quick_noise,
    host_recalculate,
    host_subpixel,
    host_unrelated_energy,
};
use crate::motion::pass::constants::UNRELATED_PART;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{COARSE, COARSE_STEP, FINE, LEVELS, LevelSpec, PassParams, V_FLOOR};

const REPEAT_QUANTILE: f32 = 0.75;
const REPEAT_SHARE: f32 = 0.25;

/// One frame's guides, one per level from the coarsest.
pub(crate) type FrameGuides = Vec<Plane>;

/// What the host pass reads for one centre.
pub(crate) struct HostWindow<'a> {
    /// The guides of each frame of the window, in frame order.
    pub guides: &'a [FrameGuides],
    /// The centre's position within the window.
    pub centre_index: usize,
    pub lags: &'a [i32],
    /// One camera model per lag, in `lags` order.
    pub lag_cameras: &'a [Affine],
    /// One camera model per adjacent pair of the window, in frame order.
    pub step_cameras: &'a [Affine],
    /// Whether level 1 also starts from the coarse level, as the pass does.
    pub coarse: bool,
}

/// What the pass writes for one lag whose frame lies in the window.
pub(crate) struct HostLag {
    pub field: VectorField,
    pub costs: Vec<f32>,
    pub offsets: Vec<[f32; 2]>,
    pub stats: PairStats,
}

/// The host pass for one centre, in lag order.
///
/// A lag whose frame lies outside the window holds `None` and reads as cut.
pub(crate) struct HostPass {
    pub lags: Vec<Option<HostLag>>,
    pub cuts: Vec<u32>,
}

/// The fine field `2 * previous - before` sampled at each level-1 block centre, rounded half up.
///
/// Without `before` the field is `2 * previous`.
pub(crate) fn host_extrapolated_seeds(
    previous: &VectorField,
    before: Option<&VectorField>,
    width: u32,
    height: u32,
) -> VectorField {
    let level = &LEVELS[0];
    let grid = PassGrid::for_level(width, height, level);
    let fine = PassGrid::for_level(width, height, &FINE);
    let inverse_step = 1.0f32 / FINE.step as f32;
    let last_x = (fine.blocks_x - 1) as f32;
    let last_y = (fine.blocks_y - 1) as f32;

    let extrapolated = |block_x: i32, block_y: i32, axis: usize| -> f32 {
        let recent = previous.at(block_x, block_y)[axis];
        let older = before.map_or(0, |field| field.at(block_x, block_y)[axis]);

        (2 * recent - older) as f32
    };

    let mut vectors = Vec::with_capacity(grid.blocks() as usize);
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            let centre_x = block_x * level.step + level.step / 2 - FINE.step / 2;
            let centre_y = block_y * level.step + level.step / 2 - FINE.step / 2;
            let position_x = (centre_x as f32 * inverse_step).clamp(0.0, last_x);
            let position_y = (centre_y as f32 * inverse_step).clamp(0.0, last_y);
            let low_x = position_x.floor();
            let low_y = position_y.floor();
            let blend_x = position_x - low_x;
            let blend_y = position_y - low_y;
            let left = low_x as i32;
            let top = low_y as i32;

            let mut seed = [0i32; 2];
            for (axis, entry) in seed.iter_mut().enumerate() {
                let top_left = extrapolated(left, top, axis);
                let top_right = extrapolated(left + 1, top, axis);
                let bottom_left = extrapolated(left, top + 1, axis);
                let bottom_right = extrapolated(left + 1, top + 1, axis);
                let upper = top_left + (top_right - top_left) * blend_x;
                let lower = bottom_left + (bottom_right - bottom_left) * blend_x;
                let value = upper + (lower - upper) * blend_y;
                *entry = (value + 0.5).floor() as i32;
            }

            vectors.push(seed);
        }
    }

    VectorField {
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        vectors,
    }
}

/// The cut flags of the centre's lags and the window's pooled quick stats.
pub(crate) struct HostCuts {
    pub lags: Vec<u32>,
    /// The median quick `v` and `area` of the pooled pairs, or `None` when none pooled.
    pub pooled: Option<(f32, f32)>,
}

/// The median of `values`, interpolated linearly between the two middle ranks.
fn host_median(values: &[f32]) -> f32 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);

    let last = sorted.len() - 1;
    let position = 0.5 * last as f32;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(last);
    let fraction = position - lower as f32;

    sorted[lower] + (sorted[upper] - sorted[lower]) * fraction
}

/// Each adjacent pair's measures that the cut kernel reads, in frame order.
pub(crate) struct HostSteps<'a> {
    /// Each pair's quick `(v, area)`.
    pub quick: &'a [(f32, f32)],
    /// Each pair's level-1 costs.
    pub costs: &'a [Vec<f32>],
    /// Each pair's level-1 unrelated energies.
    pub unrelated: &'a [Vec<f32>],
    /// Each pair's least level-1 part energies.
    pub parts: &'a [Vec<f32>],
}

/// The host twin of the cut kernel.
///
/// `frames` is the window's frame count.
pub(crate) fn host_cut_flags(
    measures: &HostSteps,
    centre_index: usize,
    frames: usize,
    lags: &[i32],
    params: &PassParams,
) -> HostCuts {
    let step_quick = measures.quick;
    let steps = step_quick.len();
    let step_quick_v: Vec<f32> = step_quick.iter().map(|quick| quick.0.max(V_FLOOR)).collect();
    let mut sorted = step_quick_v.clone();
    sorted.sort_unstable_by(f32::total_cmp);

    let position = REPEAT_QUANTILE * (steps - 1) as f32;
    let rank = position.floor() as usize;
    let limit = REPEAT_SHARE * sorted[rank];
    let repeats: Vec<bool> = step_quick_v.iter().map(|quick_v| *quick_v < limit).collect();

    let block_pixels = (LEVELS[0].block * LEVELS[0].block) as f32;
    let part_pixels = (UNRELATED_PART * UNRELATED_PART) as f32;
    let mut step_cuts = Vec::with_capacity(steps);
    for step in 0..steps {
        let earlier = (0..step).rev().find(|other| !repeats[*other]);
        let later = (step + 1..steps).find(|other| !repeats[*other]);
        let Some(reference) = earlier.or(later) else {
            step_cuts.push(false);
            continue;
        };

        let grain_threshold = params.cut_factor * step_quick_v[reference] * block_pixels;
        let part_threshold = params.cut_part_factor * step_quick_v[reference] * part_pixels;
        let costs = &measures.costs[step];
        let unrelated = &measures.unrelated[step];
        let parts = &measures.parts[step];
        let mut above = 0usize;
        let mut counted = 0usize;
        for ((cost, energy), part_energy) in costs.iter().zip(unrelated).zip(parts) {
            let counted_block = *part_energy > part_threshold;
            if !counted_block {
                continue;
            }

            let mismatch_threshold = params.cut_mismatch * energy;
            let threshold = if mismatch_threshold > grain_threshold {
                mismatch_threshold
            } else {
                grain_threshold
            };
            counted += 1;
            above += usize::from(*cost > threshold);
        }

        let share = params.cut_share * counted as f32;
        step_cuts.push(counted > 0 && above as f32 > share);
    }

    let mut pooled_v = Vec::new();
    let mut pooled_area = Vec::new();
    for (step, quick) in step_quick.iter().enumerate() {
        let low = step.min(centre_index);
        let high = (step + 1).max(centre_index);
        let separated = step_cuts[low..high].iter().any(|cut| *cut);
        if repeats[step] || separated {
            continue;
        }

        pooled_v.push(quick.0);
        pooled_area.push(quick.1);
    }

    let pooled = if pooled_v.is_empty() {
        None
    } else {
        let median_v = host_median(&pooled_v);
        let median_area = host_median(&pooled_area);
        Some((median_v, median_area))
    };

    let lag_cuts = lags
        .iter()
        .map(|lag| {
            let target = centre_index as i64 + i64::from(*lag);
            if target < 0 || target >= frames as i64 {
                return 1;
            }

            let low = target.min(centre_index as i64) as usize;
            let high = target.max(centre_index as i64) as usize;
            let crosses = step_cuts[low..high].iter().any(|cut| *cut);

            u32::from(crosses)
        })
        .collect();

    HostCuts {
        lags: lag_cuts,
        pooled,
    }
}

/// What one pair's search reads beside its guides.
#[derive(Clone, Copy)]
struct HostPair<'a> {
    seeds: Option<&'a VectorField>,
    camera: &'a Affine,
    quick: (f32, f32),
    /// The coarse level, when level 1 also starts from it.
    coarse: Option<LevelSpec>,
}

/// Searches the coarse level, when the pair has one, and level 1 of one pair, and returns the
/// level-1 field and costs.
fn host_first_levels(
    centre: &FrameGuides,
    neighbour: &FrameGuides,
    pair: HostPair,
    params: &PassParams,
) -> (VectorField, Vec<f32>) {
    let HostPair {
        seeds,
        camera,
        quick,
        coarse,
    } = pair;
    let Some(coarse_level) = coarse else {
        let starts = HostStarts::Camera { seeds, coarse: None };

        return host_level_search(
            &centre[0],
            &neighbour[0],
            starts,
            camera,
            quick.0,
            quick.1,
            &LEVELS[0],
            params,
        );
    };

    let centre_coarse = host_downsample(&centre[0]);
    let neighbour_coarse = host_downsample(&neighbour[0]);
    let (coarse, _) = host_level_search(
        &centre_coarse,
        &neighbour_coarse,
        HostStarts::Coarse,
        camera,
        quick.0,
        quick.1,
        &coarse_level,
        params,
    );

    let starts = HostStarts::Camera {
        seeds,
        coarse: Some(&coarse),
    };

    host_level_search(
        &centre[0],
        &neighbour[0],
        starts,
        camera,
        quick.0,
        quick.1,
        &LEVELS[0],
        params,
    )
}

/// Runs the first levels and levels 2 and 3 for one pair, and returns the level-3 field.
fn host_levels(
    centre: &FrameGuides,
    neighbour: &FrameGuides,
    pair: HostPair,
    params: &PassParams,
) -> VectorField {
    let HostPair { camera, quick, .. } = pair;
    let (mut parent, _) = host_first_levels(centre, neighbour, pair, params);
    for (index, level) in LEVELS.iter().enumerate().skip(1) {
        let (field, _) = host_level_search(
            &centre[index],
            &neighbour[index],
            HostStarts::Parent(&parent),
            camera,
            quick.0,
            quick.1,
            level,
            params,
        );
        parent = field;
    }

    parent
}

/// The host twin of [MotionPass::run_centre](crate::motion::pass::run::MotionPass::run_centre).
pub(crate) fn host_pass(window: &HostWindow, params: &PassParams) -> HostPass {
    let finest = LEVELS.len() - 1;
    let frames = window.guides.len();
    let centre = &window.guides[window.centre_index];
    let width = centre[0].width;
    let height = centre[0].height;

    let mut step_quick = Vec::with_capacity(frames - 1);
    let mut step_costs = Vec::with_capacity(frames - 1);
    let mut step_unrelated = Vec::with_capacity(frames - 1);
    let mut step_parts = Vec::with_capacity(frames - 1);
    for (step, camera) in window.step_cameras.iter().take(frames - 1).enumerate() {
        let older = &window.guides[step];
        let newer = &window.guides[step + 1];
        let quick = host_quick_noise(&older[finest], &newer[finest], camera, params.guide_quantile);
        let pair = HostPair {
            seeds: None,
            camera,
            quick,
            coarse: window.coarse.then_some(COARSE_STEP),
        };
        let (field, costs) = host_first_levels(older, newer, pair, params);
        let unrelated = host_unrelated_energy(&older[0], &newer[0], &field, &LEVELS[0]);
        step_quick.push(quick);
        step_costs.push(costs);
        step_unrelated.push(unrelated.energies);
        step_parts.push(unrelated.part_energies);
    }

    let measures = HostSteps {
        quick: &step_quick,
        costs: &step_costs,
        unrelated: &step_unrelated,
        parts: &step_parts,
    };
    let host_cuts = host_cut_flags(&measures, window.centre_index, frames, window.lags, params);

    let mut order: Vec<(usize, i32)> = window.lags.iter().copied().enumerate().collect();
    order.sort_by_key(|(_, lag)| (lag.unsigned_abs(), *lag));

    let mut fields: HashMap<i32, VectorField> = HashMap::new();
    let mut lags: Vec<Option<HostLag>> = window.lags.iter().map(|_| None).collect();
    for (lag_index, lag) in order {
        let target = window.centre_index as i64 + i64::from(lag);
        if target < 0 || target >= frames as i64 {
            continue;
        }

        let neighbour = &window.guides[target as usize];
        let camera = &window.lag_cameras[lag_index];
        let own_quick = host_quick_noise(&centre[finest], &neighbour[finest], camera, params.guide_quantile);
        let quick = host_cuts.pooled.unwrap_or(own_quick);

        let toward = lag.signum();
        let seeds = if lag.abs() >= 2 {
            let previous = &fields[&(lag - toward)];
            let before = fields.get(&(lag - 2 * toward));
            let seeded = host_extrapolated_seeds(previous, before, width, height);
            Some(seeded)
        } else {
            None
        };

        let pair = HostPair {
            seeds: seeds.as_ref(),
            camera,
            quick,
            coarse: window.coarse.then_some(COARSE),
        };
        let level3 = host_levels(centre, neighbour, pair, params);
        let (v, area) = host_level3_stats(&centre[finest], &neighbour[finest], &level3);
        let recalculated = host_recalculate(&centre[finest], &neighbour[finest], &level3, v, area, params);
        let field = recalculated.field;
        let offsets = host_subpixel(&centre[finest], &neighbour[finest], &field, v, params);

        let stats = PairStats {
            quick_v: quick.0,
            quick_area: quick.1,
            v,
            area,
            cut: host_cuts.lags[lag_index],
        };
        fields.insert(lag, field.clone());
        lags[lag_index] = Some(HostLag {
            field,
            costs: recalculated.costs,
            offsets,
            stats,
        });
    }

    let cuts = host_cuts.lags;
    HostPass { lags, cuts }
}
