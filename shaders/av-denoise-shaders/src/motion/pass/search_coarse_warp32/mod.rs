mod half2_dot;

use spirv_std::glam::UVec3;
use spirv_std::spirv;

use self::half2_dot::{
    exact_coarse_ssd,
    pack_f16_word,
    stage_center_and_weight_f32,
    stage_tile_f32,
    stage_tile_half2,
    tile_ssd_1_f32,
    tile_ssd_1_half2,
    tile_ssd_1_quarter_f32,
    tile_ssd_1_quarter_half2,
    tile_ssd_dot_f32_5,
    tile_ssd_dot_half2_5,
    tile_ssd_dot_half2_10,
    unpack_f16_word,
};
use super::common::{
    LevelVector,
    NO_MATCH_COST,
    PenaltyInputs,
    SubgroupInfo,
    UNSEARCHED_COST,
    UNSEARCHED_INDEX,
    clamp_position,
    scaled_camera_vector,
};
use super::search::{LevelSearchParams, SAMPLE_PIXELS, SAMPLE_SIDE};
use super::{STATS_QUICK_AREA, STATS_QUICK_V};
use crate::helpers::{
    fadd_unfused,
    ffma,
    fmax,
    fsqrt,
    plane_min_f32,
    plane_min_u32,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    sync_cube,
    udiv_unchecked,
    unroll,
    write_unchecked,
};

/// Floor on expected grain energy so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;

/// Side length of the coarse search block in pixels.
pub(super) const BLOCK_SIDE: u32 = SAMPLE_SIDE;

/// Odd-padded `Half2` row stride for the 32x32 centre block (`16` pairs + 1 pad).
pub(super) const SAMPLE_H2_STRIDE: u32 = 17;

/// Total `f32` words holding the odd-padded `Half2` 32x32 centre block.
pub(super) const SAMPLE_H2_WORDS: usize = (BLOCK_SIDE * SAMPLE_H2_STRIDE) as usize;

/// Odd-padded `f32` row stride for the 32x32 centre block (`32` pixels + 1 pad).
pub(super) const SAMPLE_F32_STRIDE: u32 = 33;

/// Total `f32` words holding the odd-padded `f32` 32x32 centre block.
pub(super) const SAMPLE_F32_WORDS: usize = (BLOCK_SIDE * SAMPLE_F32_STRIDE) as usize;

/// Maximum 32-lane warps in a 256-thread workgroup.
const WARP32_MAX_PLANES: usize = 8;

/// Shared warp reduction scratch for Warp32 coarse search.
pub(super) struct Warp32Scratch<'a> {
    pub(super) costs: &'a mut [f32; WARP32_MAX_PLANES],
    pub(super) deviations: &'a mut [u32; WARP32_MAX_PLANES],
    pub(super) indices: &'a mut [u32; WARP32_MAX_PLANES],
    pub(super) ssds: &'a mut [f32; WARP32_MAX_PLANES],
}

#[derive(Copy, Clone)]
struct BestCandidate {
    cost: f32,
    deviation: u32,
    index: u32,
}

#[derive(Copy, Clone)]
struct StartWindow {
    start: u32,
    window_x: i32,
    window_y: i32,
    side: u32,
    window: u32,
    reach: i32,
    predictor: LevelVector,
    weight: f32,
    energy: f32,
    loop_base: u32,
}

/// Splits one axis of the zero-centred window into uncovered and covered spans relative to `delta`.
#[inline(always)]
fn split_axis(delta: i32, side: u32) -> (u32, u32, u32, u32) {
    let side_i32 = side as i32;
    if (delta >= side_i32) | (delta <= -side_i32) {
        (0, side, 0, 0)
    } else if delta > 0 {
        let len = delta as u32;
        (0, len, len, side - len)
    } else if delta < 0 {
        let len = (-delta) as u32;
        let cov = side - len;
        (cov, len, 0, cov)
    } else {
        (0, 0, 0, side)
    }
}

/// Sums the first `planes` warp partial values in shared scratch.
#[inline(always)]
pub(super) fn sum_planes_w32(values: &[f32; WARP32_MAX_PLANES], planes: u32) -> f32 {
    let mut sum = read_unchecked(values, 0);
    let mut plane = 1_u32;
    while plane < planes {
        let value = read_unchecked(values, plane);
        sum += value;
        plane += 1;
    }

    sum
}

/// Sums the first `planes` bitcast `f32` warp partial values stored in a `u32` scratch array.
#[inline(always)]
fn sum_planes_bits_w32(values: &[u32; WARP32_MAX_PLANES], planes: u32) -> f32 {
    let first_bits = read_unchecked(values, 0);
    let mut sum = f32::from_bits(first_bits);
    let mut plane = 1_u32;
    while plane < planes {
        let bits = read_unchecked(values, plane);
        sum += f32::from_bits(bits);
        plane += 1;
    }

    sum
}

/// Computes the coarse deviation penalty weight from exact `f32` block energy.
#[inline(always)]
pub(super) fn compute_weight(energy_f32: f32, inputs: PenaltyInputs) -> f32 {
    let grain_energy = inputs.v * const { SAMPLE_PIXELS as f32 };
    let noise_energy = fmax(grain_energy, MIN_NOISE_ENERGY);
    let spread_sq = const { 8.0 * SAMPLE_PIXELS as f32 } * inputs.area;
    let spread = fsqrt(spread_sq);
    let damping = 1.0 + (energy_f32 / noise_energy) / inputs.ratio_knee;
    let lambda = fmax(inputs.lambda_flat / damping, inputs.lambda_min);

    lambda * inputs.v * spread
}

/// Updates `best` with one scored candidate using exact `(cost, deviation, orig_index)` tie-breaking.
#[inline(always)]
fn consider_candidate(
    best: &mut BestCandidate,
    ssd: f32,
    cand_x: i32,
    cand_y: i32,
    predictor: LevelVector,
    weight: f32,
    orig_index: u32,
) {
    let delta_x = cand_x - predictor.dx;
    let delta_y = cand_y - predictor.dy;
    let abs_dx = delta_x.abs();
    let abs_dy = delta_y.abs();
    let deviation = (abs_dx + abs_dy) as u32;
    let cost = ffma(weight, deviation as f32, ssd);
    let cheaper = cost < best.cost;
    let same_cost = cost == best.cost;
    let closer = deviation < best.deviation;
    let same_deviation = deviation == best.deviation;
    let earlier = orig_index < best.index;
    let breaks_tie = closer | (same_deviation & earlier);

    if cheaper | (same_cost & breaks_tie) {
        best.cost = cost;
        best.deviation = deviation;
        best.index = orig_index;
    }
}

/// Stages and packs the 32x32 centre block into odd-padded `Half2` shared memory.
#[expect(
    clippy::too_many_arguments,
    reason = "carries subgroup info, centre plane, shared tiles, origin, penalty and scratch"
)]
#[inline(always)]
fn stage_center_and_weight_h2<const UNITS: u32, const TILE_H2_WORDS: usize>(
    subgroup: SubgroupInfo,
    centre: &[f32],
    samples: &mut [f32; SAMPLE_H2_WORDS],
    tile_temp: &mut [f32; TILE_H2_WORDS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    inputs: PenaltyInputs,
    scratch: &mut Warp32Scratch<'_>,
) -> (f32, f32, f32) {
    let total_pixels = SAMPLE_PIXELS as u32;
    let mut local_total = 0.0_f32;
    let mut base = subgroup.unit;

    while base < total_pixels {
        let mut loaded = [0.0_f32; 4];
        unroll!(I in 0..4 => {
            let pixel = base + I * UNITS;
            let sample_x = clamp_position(origin_x + (pixel & 31) as i32, width);
            let sample_y = clamp_position(origin_y + (pixel >> 5) as i32, height);
            loaded[I as usize] = read_unchecked(centre, sample_y * width + sample_x);
        });
        unroll!(I in 0..4 => {
            let pixel = base + I * UNITS;
            let sample = loaded[I as usize];
            write_unchecked(tile_temp, pixel, sample);
            local_total += sample;
        });
        base += 4 * UNITS;
    }

    let subgroup_total = plane_sum(local_total);
    if subgroup.plane_lane == 0 {
        write_unchecked(scratch.costs, subgroup.plane, subgroup_total);
    }

    sync_cube();

    let total = sum_planes_w32(scratch.costs, subgroup.planes);
    let negative_mean = (-total) * const { 1.0 / SAMPLE_PIXELS as f32 };
    let mut local_energy_f32 = 0.0_f32;
    let mut local_energy_h2 = 0.0_f32;
    let mut pair_idx = subgroup.unit;

    while pair_idx < 512 {
        let row = pair_idx >> 4;
        let pair_x = pair_idx & 15;
        let src_idx = pair_idx * 2;
        let raw0 = read_unchecked(tile_temp, src_idx);
        let raw1 = read_unchecked(tile_temp, src_idx + 1);
        let dev0 = fadd_unfused(raw0, negative_mean);
        let dev1 = fadd_unfused(raw1, negative_mean);

        local_energy_f32 = ffma(dev0, dev0, local_energy_f32);
        local_energy_f32 = ffma(dev1, dev1, local_energy_f32);

        let packed = pack_f16_word(dev0, dev1);
        write_unchecked(samples, row * SAMPLE_H2_STRIDE + pair_x, packed);

        let (c0_h2, c1_h2) = unpack_f16_word(packed);
        local_energy_h2 = ffma(c0_h2, c0_h2, local_energy_h2);
        local_energy_h2 = ffma(c1_h2, c1_h2, local_energy_h2);

        pair_idx += UNITS;
    }

    let subgroup_energy_f32 = plane_sum(local_energy_f32);
    let subgroup_energy_h2 = plane_sum(local_energy_h2);
    if subgroup.plane_lane == 0 {
        write_unchecked(scratch.ssds, subgroup.plane, subgroup_energy_f32);
        write_unchecked(scratch.indices, subgroup.plane, subgroup_energy_h2.to_bits());
    }

    sync_cube();

    let energy_f32 = sum_planes_w32(scratch.ssds, subgroup.planes);
    let energy_h2 = sum_planes_bits_w32(scratch.indices, subgroup.planes);
    let weight = compute_weight(energy_f32, inputs);

    (weight, negative_mean, energy_h2)
}

/// Scores one `GROUP`-wide horizontal block of candidates in `Half2` shared memory.
#[inline(always)]
fn score_group_h2<const GROUP: usize, const TILE_H2_STRIDE: u32, const TILE_H2_WORDS: usize>(
    kx: u32,
    ky: u32,
    samples: &[f32; SAMPLE_H2_WORDS],
    tile: &[f32; TILE_H2_WORDS],
    ctx: StartWindow,
    best: &mut BestCandidate,
) {
    let cand_x0 = ctx.window_x + kx as i32 - ctx.reach;
    let cand_y = ctx.window_y + ky as i32 - ctx.reach;
    let row_base = ctx.start * ctx.window + ky * ctx.side + kx;

    if GROUP == 10 {
        let ssds = tile_ssd_dot_half2_10::<TILE_H2_STRIDE, TILE_H2_WORDS>(
            samples,
            tile,
            kx,
            ky,
            ctx.energy,
            ctx.loop_base,
        );
        unroll!(LANE in 0..10 => {
            consider_candidate(
                best,
                ssds[LANE as usize],
                cand_x0 + LANE as i32,
                cand_y,
                ctx.predictor,
                ctx.weight,
                row_base + LANE,
            );
        });
    } else {
        let ssds = tile_ssd_dot_half2_5::<TILE_H2_STRIDE, TILE_H2_WORDS>(
            samples,
            tile,
            kx,
            ky,
            ctx.energy,
            ctx.loop_base,
        );
        unroll!(LANE in 0..5 => {
            consider_candidate(
                best,
                ssds[LANE as usize],
                cand_x0 + LANE as i32,
                cand_y,
                ctx.predictor,
                ctx.weight,
                row_base + LANE,
            );
        });
    }
}

/// Scores one rectangular uncovered strip in `Half2` shared memory with warp-uniform tail reduction.
#[expect(
    clippy::too_many_arguments,
    reason = "carries tile arrays, start context, rectangle bounds and best state"
)]
#[inline(always)]
fn search_tile_rect_h2<
    const UNITS: u32,
    const GROUP: usize,
    const TILE_H2_STRIDE: u32,
    const TILE_H2_WORDS: usize,
>(
    unit: u32,
    samples: &[f32; SAMPLE_H2_WORDS],
    tile: &[f32; TILE_H2_WORDS],
    ctx: StartWindow,
    kx_start: u32,
    kx_len: u32,
    ky_start: u32,
    ky_len: u32,
    best: &mut BestCandidate,
) {
    if (kx_len == 0) | (ky_len == 0) {
        return;
    }

    let group = GROUP as u32;
    let groups_x = kx_len / group;
    let group_tasks = groups_x * ky_len;
    let mut task = unit;

    while task < group_tasks {
        let ky = ky_start + (task % ky_len);
        let kx = kx_start + (task / ky_len) * group;
        score_group_h2::<GROUP, TILE_H2_STRIDE, TILE_H2_WORDS>(kx, ky, samples, tile, ctx, best);
        task += UNITS;
    }

    let rem_x = kx_len % group;
    let tail_kx = kx_start + groups_x * group;
    let tail_tasks = rem_x * ky_len;

    if tail_tasks > 0 {
        if tail_tasks * 4 <= UNITS {
            let cand_idx = unit >> 2;
            let sub_lane = unit & 3;
            let active = cand_idx < tail_tasks;
            let partial = if active {
                let ky = ky_start + (cand_idx % ky_len);
                let kx = tail_kx + (cand_idx / ky_len);
                tile_ssd_1_quarter_half2::<TILE_H2_STRIDE, TILE_H2_WORDS>(
                    samples,
                    tile,
                    kx,
                    ky,
                    sub_lane,
                    ctx.loop_base,
                )
            } else {
                0.0_f32
            };
            let s1 = plane_shuffle_xor(partial, 1);
            let pair_sum = partial + s1;
            let s2 = plane_shuffle_xor(pair_sum, 2);
            let ssd = pair_sum + s2;

            if active & (sub_lane == 0) {
                let ky = ky_start + (cand_idx % ky_len);
                let kx = tail_kx + (cand_idx / ky_len);
                let cand_x = ctx.window_x + kx as i32 - ctx.reach;
                let cand_y = ctx.window_y + ky as i32 - ctx.reach;
                let orig_index = ctx.start * ctx.window + ky * ctx.side + kx;
                consider_candidate(best, ssd, cand_x, cand_y, ctx.predictor, ctx.weight, orig_index);
            }
        } else {
            let mut tail = unit;
            while tail < tail_tasks {
                let ky = ky_start + (tail % ky_len);
                let kx = tail_kx + (tail / ky_len);
                let ssd = tile_ssd_1_half2::<TILE_H2_STRIDE, TILE_H2_WORDS>(
                    samples,
                    tile,
                    kx,
                    ky,
                    ctx.loop_base,
                );
                let cand_x = ctx.window_x + kx as i32 - ctx.reach;
                let cand_y = ctx.window_y + ky as i32 - ctx.reach;
                let orig_index = ctx.start * ctx.window + ky * ctx.side + kx;
                consider_candidate(best, ssd, cand_x, cand_y, ctx.predictor, ctx.weight, orig_index);
                tail += UNITS;
            }
        }
    }
}

/// Scores one rectangular uncovered strip in `f32` shared memory with warp-uniform tail reduction.
#[expect(
    clippy::too_many_arguments,
    reason = "carries tile arrays, start context, rectangle bounds and best state"
)]
#[inline(always)]
fn search_tile_rect_f32<const UNITS: u32, const TILE_STRIDE: u32, const TILE_PIXELS: usize>(
    unit: u32,
    samples: &[f32; SAMPLE_F32_WORDS],
    tile: &[f32; TILE_PIXELS],
    ctx: StartWindow,
    kx_start: u32,
    kx_len: u32,
    ky_start: u32,
    ky_len: u32,
    best: &mut BestCandidate,
) {
    if (kx_len == 0) | (ky_len == 0) {
        return;
    }

    let group = 5_u32;
    let groups_x = kx_len / group;
    let group_tasks = groups_x * ky_len;
    let mut task = unit;

    while task < group_tasks {
        let ky = ky_start + (task % ky_len);
        let kx = kx_start + (task / ky_len) * group;
        let cand_x0 = ctx.window_x + kx as i32 - ctx.reach;
        let cand_y = ctx.window_y + ky as i32 - ctx.reach;
        let row_base = ctx.start * ctx.window + ky * ctx.side + kx;
        let ssds = tile_ssd_dot_f32_5::<TILE_STRIDE, TILE_PIXELS>(
            samples,
            tile,
            kx,
            ky,
            ctx.energy,
            ctx.loop_base,
        );
        unroll!(LANE in 0..5 => {
            consider_candidate(
                best,
                ssds[LANE as usize],
                cand_x0 + LANE as i32,
                cand_y,
                ctx.predictor,
                ctx.weight,
                row_base + LANE,
            );
        });
        task += UNITS;
    }

    let rem_x = kx_len % group;
    let tail_kx = kx_start + groups_x * group;
    let tail_tasks = rem_x * ky_len;

    if tail_tasks > 0 {
        if tail_tasks * 4 <= UNITS {
            let cand_idx = unit >> 2;
            let sub_lane = unit & 3;
            let active = cand_idx < tail_tasks;
            let partial = if active {
                let ky = ky_start + (cand_idx % ky_len);
                let kx = tail_kx + (cand_idx / ky_len);
                tile_ssd_1_quarter_f32::<TILE_STRIDE, TILE_PIXELS>(
                    samples,
                    tile,
                    kx,
                    ky,
                    sub_lane,
                    ctx.loop_base,
                )
            } else {
                0.0_f32
            };
            let s1 = plane_shuffle_xor(partial, 1);
            let pair_sum = partial + s1;
            let s2 = plane_shuffle_xor(pair_sum, 2);
            let ssd = pair_sum + s2;

            if active & (sub_lane == 0) {
                let ky = ky_start + (cand_idx % ky_len);
                let kx = tail_kx + (cand_idx / ky_len);
                let cand_x = ctx.window_x + kx as i32 - ctx.reach;
                let cand_y = ctx.window_y + ky as i32 - ctx.reach;
                let orig_index = ctx.start * ctx.window + ky * ctx.side + kx;
                consider_candidate(best, ssd, cand_x, cand_y, ctx.predictor, ctx.weight, orig_index);
            }
        } else {
            let mut tail = unit;
            while tail < tail_tasks {
                let ky = ky_start + (tail % ky_len);
                let kx = tail_kx + (tail / ky_len);
                let ssd = tile_ssd_1_f32::<TILE_STRIDE, TILE_PIXELS>(samples, tile, kx, ky, ctx.loop_base);
                let cand_x = ctx.window_x + kx as i32 - ctx.reach;
                let cand_y = ctx.window_y + ky as i32 - ctx.reach;
                let orig_index = ctx.start * ctx.window + ky * ctx.side + kx;
                consider_candidate(best, ssd, cand_x, cand_y, ctx.predictor, ctx.weight, orig_index);
                tail += UNITS;
            }
        }
    }
}

/// Reduces warp winners, re-scores the winning vector's exact `f32` SSD, and writes outputs.
#[expect(
    clippy::too_many_arguments,
    reason = "carries subgroup state, window geometry, planes, outputs and scratch"
)]
#[inline(always)]
fn reduce_planes_coarse_w32<const UNITS: u32>(
    subgroup: SubgroupInfo,
    best: BestCandidate,
    candidates: u32,
    ctx: StartWindow,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    centre: &[f32],
    neighbour: &[f32],
    block_index: u32,
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    scratch: &mut Warp32Scratch<'_>,
) {
    let plane_cost = plane_min_f32(best.cost);
    let tied_cost = best.cost == plane_cost;
    let cand_deviation = if tied_cost {
        best.deviation
    } else {
        UNSEARCHED_INDEX
    };
    let plane_deviation = plane_min_u32(cand_deviation);
    let tied_deviation = tied_cost & (best.deviation == plane_deviation);
    let cand_index = if tied_deviation {
        best.index
    } else {
        UNSEARCHED_INDEX
    };
    let plane_index = plane_min_u32(cand_index);

    if subgroup.plane_lane == 0 {
        write_unchecked(scratch.costs, subgroup.plane, plane_cost);
        write_unchecked(scratch.deviations, subgroup.plane, plane_deviation);
        write_unchecked(scratch.indices, subgroup.plane, plane_index);
    }

    sync_cube();

    let mut win_cost = read_unchecked(scratch.costs, 0);
    let mut win_deviation = read_unchecked(scratch.deviations, 0);
    let mut win_index = read_unchecked(scratch.indices, 0);
    let mut other = 1_u32;

    while other < subgroup.planes {
        let other_cost = read_unchecked(scratch.costs, other);
        let other_deviation = read_unchecked(scratch.deviations, other);
        let other_index = read_unchecked(scratch.indices, other);
        let cheaper = other_cost < win_cost;
        let same_cost = other_cost == win_cost;
        let closer = other_deviation < win_deviation;
        let same_deviation = other_deviation == win_deviation;
        let earlier = other_index < win_index;
        let breaks_tie = closer | (same_deviation & earlier);

        if cheaper | (same_cost & breaks_tie) {
            win_cost = other_cost;
            win_deviation = other_deviation;
            win_index = other_index;
        }

        other += 1;
    }

    let found = win_index < candidates;
    let vector = if found {
        let start = win_index / ctx.window;
        let offset = win_index % ctx.window;
        let window_x = if start == 0 { ctx.predictor.dx } else { 0 };
        let window_y = if start == 0 { ctx.predictor.dy } else { 0 };
        LevelVector {
            dx: window_x + (offset % ctx.side) as i32 - ctx.reach,
            dy: window_y + (offset / ctx.side) as i32 - ctx.reach,
        }
    } else {
        ctx.predictor
    };

    let local_ssd = if found {
        exact_coarse_ssd::<UNITS>(
            subgroup.unit,
            centre,
            neighbour,
            origin_x,
            origin_y,
            origin_x + vector.dx,
            origin_y + vector.dy,
            width,
            height,
        )
    } else {
        0.0_f32
    };
    let subgroup_ssd = plane_sum(local_ssd);

    if subgroup.plane_lane == 0 {
        write_unchecked(scratch.ssds, subgroup.plane, subgroup_ssd);
    }

    sync_cube();

    if subgroup.unit == 0 {
        let cost = if found {
            sum_planes_w32(scratch.ssds, subgroup.planes)
        } else {
            NO_MATCH_COST
        };
        let vector_index = block_index * 2;
        write_unchecked(out_vectors, vector_index, vector.dx);
        write_unchecked(out_vectors, vector_index + 1, vector.dy);
        write_unchecked(out_costs, block_index, cost);
    }
}

/// Runs Warp32 `Half2`-tiled coarse search with exact `f32` final re-scoring.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
fn run_coarse_w32_h2<
    const RADIUS: u32,
    const UNITS: u32,
    const GROUP: usize,
    const TILE_SIDE: u32,
    const TILE_H2_PAIRS: u32,
    const TILE_H2_STRIDE: u32,
    const TILE_H2_WORDS: usize,
>(
    block_id: UVec3,
    grid: UVec3,
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    params: &LevelSearchParams,
    centre: &[f32],
    neighbour: &[f32],
    camera: &[f32],
    guide_stats: &[f32],
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    samples: &mut [f32; SAMPLE_H2_WORDS],
    tile: &mut [f32; TILE_H2_WORDS],
    mut scratch: Warp32Scratch<'_>,
) {
    const {
        assert!(TILE_SIDE == BLOCK_SIDE + 2 * RADIUS);
        assert!(TILE_H2_PAIRS == TILE_SIDE / 2);
        assert!(TILE_H2_STRIDE == TILE_H2_PAIRS + 1);
        assert!(TILE_H2_WORDS == (TILE_SIDE * TILE_H2_STRIDE) as usize);
        assert!(TILE_H2_WORDS >= SAMPLE_PIXELS);
        assert!(GROUP == 5 || GROUP == 10);
        assert!(UNITS <= 256);
    };

    let block_x = block_id.x;
    let block_y = block_id.y;
    let width = params.width;
    let height = params.height;
    let origin_x = (block_x * 16) as i32 - 8;
    let origin_y = (block_y * 16) as i32 - 8;
    let block_index = block_y * grid.x + block_x;
    let plane = udiv_unchecked(unit, plane_dim);
    let planes = udiv_unchecked(UNITS, plane_dim);
    let subgroup = SubgroupInfo {
        unit,
        plane,
        plane_lane,
        planes,
    };

    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);
    let penalty = PenaltyInputs {
        v: quick_v * 0.2,
        area: quick_area * 0.05,
        lambda_flat: params.lambda_flat,
        ratio_knee: params.ratio_knee,
        lambda_min: params.lambda_min,
    };
    let (weight, negative_mean, energy_h2) = stage_center_and_weight_h2::<UNITS, TILE_H2_WORDS>(
        subgroup,
        centre,
        samples,
        tile,
        origin_x,
        origin_y,
        width,
        height,
        penalty,
        &mut scratch,
    );

    let camera_start =
        scaled_camera_vector::<16, 4>(camera, params.camera_index, block_x, block_y, width, height);
    let same_start = (camera_start.dx == 0) & (camera_start.dy == 0);
    let distinct = if same_start { 1_u32 } else { 2_u32 };

    let side = 2 * RADIUS + 1;
    let window = side * side;
    let reach = RADIUS as i32;
    let mut best = BestCandidate {
        cost: UNSEARCHED_COST,
        deviation: UNSEARCHED_INDEX,
        index: UNSEARCHED_INDEX,
    };

    stage_tile_half2::<TILE_SIDE, TILE_H2_PAIRS, TILE_H2_STRIDE, TILE_H2_WORDS, UNITS>(
        unit,
        neighbour,
        tile,
        origin_x + camera_start.dx - reach,
        origin_y + camera_start.dy - reach,
        width,
        height,
        negative_mean,
    );
    sync_cube();

    let start0 = StartWindow {
        start: 0,
        window_x: camera_start.dx,
        window_y: camera_start.dy,
        side,
        window,
        reach,
        predictor: camera_start,
        weight,
        energy: energy_h2,
        loop_base: params.loop_base,
    };
    let groups_x = side.div_ceil(GROUP as u32);
    let total_tasks = groups_x * side;
    let max_kx = side - (GROUP as u32);
    let mut task = unit;

    while task < total_tasks {
        let ky = task % side;
        let gx = task / side;
        let raw_kx = gx * (GROUP as u32);
        let kx = if raw_kx > max_kx { max_kx } else { raw_kx };
        score_group_h2::<GROUP, TILE_H2_STRIDE, TILE_H2_WORDS>(kx, ky, samples, tile, start0, &mut best);
        task += UNITS;
    }

    if distinct > 1 {
        let (uy_start, uy_len, cy_start, cy_len) = split_axis(camera_start.dy, side);
        let (ux_start, ux_len, _, _) = split_axis(camera_start.dx, side);
        sync_cube();
        stage_tile_half2::<TILE_SIDE, TILE_H2_PAIRS, TILE_H2_STRIDE, TILE_H2_WORDS, UNITS>(
            unit,
            neighbour,
            tile,
            origin_x - reach,
            origin_y - reach,
            width,
            height,
            negative_mean,
        );
        sync_cube();

        let start1 = StartWindow {
            start: 1,
            window_x: 0,
            window_y: 0,
            ..start0
        };
        search_tile_rect_h2::<UNITS, GROUP, TILE_H2_STRIDE, TILE_H2_WORDS>(
            unit, samples, tile, start1, 0, side, uy_start, uy_len, &mut best,
        );
        search_tile_rect_h2::<UNITS, GROUP, TILE_H2_STRIDE, TILE_H2_WORDS>(
            unit, samples, tile, start1, ux_start, ux_len, cy_start, cy_len, &mut best,
        );
    }

    reduce_planes_coarse_w32::<UNITS>(
        subgroup,
        best,
        distinct * window,
        start0,
        origin_x,
        origin_y,
        width,
        height,
        centre,
        neighbour,
        block_index,
        out_vectors,
        out_costs,
        &mut scratch,
    );
}

/// Emits one Warp32 `Half2` coarse search entry point per row.
macro_rules! coarse_w32_h2_entries {
    ($(($name:ident, $radius:literal, $units:literal, $group:literal, $tile_side:literal, $tile_pairs:literal, $tile_stride:literal, $tile_words:literal)),* $(,)?) => {
        $(
            #[expect(
                clippy::too_many_arguments,
                reason = "every argument is a binding, a builtin or a shared array"
            )]
            #[spirv(compute(threads($units)))]
            pub fn $name(
                #[spirv(workgroup_id)] block_id: UVec3,
                #[spirv(num_workgroups)] grid: UVec3,
                #[spirv(local_invocation_index)] unit: u32,
                #[spirv(subgroup_size)] plane_dim: u32,
                #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
                #[spirv(push_constant)] params: &LevelSearchParams,
                #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
                #[spirv(workgroup)] samples: &mut [f32; SAMPLE_H2_WORDS],
                #[spirv(workgroup)] tile: &mut [f32; $tile_words],
                #[spirv(workgroup)] costs: &mut [f32; WARP32_MAX_PLANES],
                #[spirv(workgroup)] deviations: &mut [u32; WARP32_MAX_PLANES],
                #[spirv(workgroup)] indices: &mut [u32; WARP32_MAX_PLANES],
                #[spirv(workgroup)] ssds: &mut [f32; WARP32_MAX_PLANES],
            ) {
                let scratch = Warp32Scratch {
                    costs,
                    deviations,
                    indices,
                    ssds,
                };
                run_coarse_w32_h2::<
                    $radius,
                    $units,
                    $group,
                    $tile_side,
                    $tile_pairs,
                    $tile_stride,
                    $tile_words,
                >(
                    block_id,
                    grid,
                    unit,
                    plane_dim,
                    plane_lane,
                    params,
                    centre,
                    neighbour,
                    camera,
                    guide_stats,
                    out_vectors,
                    out_costs,
                    samples,
                    tile,
                    scratch,
                );
            }
        )*
    };
}

coarse_w32_h2_entries!(
    (pass_level_search_coarse_w32_h2_g5_256, 24, 256, 5, 80, 40, 41, 3280),
    (pass_level_search_coarse_step_w32_h2_g5_256, 12, 256, 5, 56, 28, 29, 1624),
    (pass_level_search_coarse_w32_h2_g5_128, 24, 128, 5, 80, 40, 41, 3280),
    (pass_level_search_coarse_step_w32_h2_g5_128, 12, 128, 5, 56, 28, 29, 1624),
    (pass_level_search_coarse_w32_h2_g10_256, 24, 256, 10, 80, 40, 41, 3280),
    (pass_level_search_coarse_step_w32_h2_g10_256, 12, 256, 10, 56, 28, 29, 1624),
);

/// Searches the `radius = 24` coarse level with 128 Warp32 threads and odd-padded `f32` tiles.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[spirv(compute(threads(128)))]
pub fn pass_level_search_coarse_w32_f32_g5_128(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(num_workgroups)] grid: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &LevelSearchParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLE_F32_WORDS],
    #[spirv(workgroup)] tile: &mut [f32; 6480],
    #[spirv(workgroup)] costs: &mut [f32; WARP32_MAX_PLANES],
    #[spirv(workgroup)] deviations: &mut [u32; WARP32_MAX_PLANES],
    #[spirv(workgroup)] indices: &mut [u32; WARP32_MAX_PLANES],
    #[spirv(workgroup)] ssds: &mut [f32; WARP32_MAX_PLANES],
) {
    const RADIUS: u32 = 24;
    const UNITS: u32 = 128;
    const TILE_SIDE: u32 = 80;
    const TILE_STRIDE: u32 = 81;
    const TILE_PIXELS: usize = 6480;

    let mut scratch = Warp32Scratch {
        costs,
        deviations,
        indices,
        ssds,
    };
    let block_x = block_id.x;
    let block_y = block_id.y;
    let width = params.width;
    let height = params.height;
    let origin_x = (block_x * 16) as i32 - 8;
    let origin_y = (block_y * 16) as i32 - 8;
    let block_index = block_y * grid.x + block_x;
    let plane = udiv_unchecked(unit, plane_dim);
    let planes = udiv_unchecked(UNITS, plane_dim);
    let subgroup = SubgroupInfo {
        unit,
        plane,
        plane_lane,
        planes,
    };

    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);
    let penalty = PenaltyInputs {
        v: quick_v * 0.2,
        area: quick_area * 0.05,
        lambda_flat: params.lambda_flat,
        ratio_knee: params.ratio_knee,
        lambda_min: params.lambda_min,
    };
    let (weight, negative_mean, energy) = stage_center_and_weight_f32::<UNITS>(
        subgroup,
        centre,
        samples,
        origin_x,
        origin_y,
        width,
        height,
        penalty,
        &mut scratch,
    );

    let camera_start =
        scaled_camera_vector::<16, 4>(camera, params.camera_index, block_x, block_y, width, height);
    let same_start = (camera_start.dx == 0) & (camera_start.dy == 0);
    let distinct = if same_start { 1_u32 } else { 2_u32 };

    let side = 2 * RADIUS + 1;
    let window = side * side;
    let reach = RADIUS as i32;
    let mut best = BestCandidate {
        cost: UNSEARCHED_COST,
        deviation: UNSEARCHED_INDEX,
        index: UNSEARCHED_INDEX,
    };

    stage_tile_f32::<TILE_SIDE, TILE_STRIDE, TILE_PIXELS, UNITS>(
        unit,
        neighbour,
        tile,
        origin_x + camera_start.dx - reach,
        origin_y + camera_start.dy - reach,
        width,
        height,
        negative_mean,
    );
    sync_cube();

    let start0 = StartWindow {
        start: 0,
        window_x: camera_start.dx,
        window_y: camera_start.dy,
        side,
        window,
        reach,
        predictor: camera_start,
        weight,
        energy,
        loop_base: params.loop_base,
    };
    let groups_x = side.div_ceil(5);
    let total_tasks = groups_x * side;
    let max_kx = side - 5;
    let mut task = unit;

    while task < total_tasks {
        let ky = task % side;
        let gx = task / side;
        let raw_kx = gx * 5;
        let kx = if raw_kx > max_kx { max_kx } else { raw_kx };
        let cand_x0 = start0.window_x + kx as i32 - start0.reach;
        let cand_y = start0.window_y + ky as i32 - start0.reach;
        let row_base = ky * start0.side + kx;
        let ssds = tile_ssd_dot_f32_5::<TILE_STRIDE, TILE_PIXELS>(
            samples,
            tile,
            kx,
            ky,
            start0.energy,
            start0.loop_base,
        );
        unroll!(LANE in 0..5 => {
            consider_candidate(
                &mut best,
                ssds[LANE as usize],
                cand_x0 + LANE as i32,
                cand_y,
                start0.predictor,
                start0.weight,
                row_base + LANE,
            );
        });
        task += UNITS;
    }

    if distinct > 1 {
        let (uy_start, uy_len, cy_start, cy_len) = split_axis(camera_start.dy, side);
        let (ux_start, ux_len, _, _) = split_axis(camera_start.dx, side);
        sync_cube();
        stage_tile_f32::<TILE_SIDE, TILE_STRIDE, TILE_PIXELS, UNITS>(
            unit,
            neighbour,
            tile,
            origin_x - reach,
            origin_y - reach,
            width,
            height,
            negative_mean,
        );
        sync_cube();

        let start1 = StartWindow {
            start: 1,
            window_x: 0,
            window_y: 0,
            ..start0
        };
        search_tile_rect_f32::<UNITS, TILE_STRIDE, TILE_PIXELS>(
            unit, samples, tile, start1, 0, side, uy_start, uy_len, &mut best,
        );
        search_tile_rect_f32::<UNITS, TILE_STRIDE, TILE_PIXELS>(
            unit, samples, tile, start1, ux_start, ux_len, cy_start, cy_len, &mut best,
        );
    }

    reduce_planes_coarse_w32::<UNITS>(
        subgroup,
        best,
        distinct * window,
        start0,
        origin_x,
        origin_y,
        width,
        height,
        centre,
        neighbour,
        block_index,
        out_vectors,
        out_costs,
        &mut scratch,
    );
}
