use spirv_std::glam::UVec3;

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
const BLOCK_SIDE: u32 = SAMPLE_SIDE;

/// Units in one workgroup of `pass_level_search_coarse`.
pub(super) const COARSE_UNITS: u32 = 256;

/// Maximum subgroups a coarse workgroup can span across 16-wide Intel and 32/64-wide GPUs.
pub(super) const COARSE_MAX_PLANES: usize = (COARSE_UNITS / 16) as usize;

/// Shared subgroup reduction slots for coarse deviation weight and winner combination.
pub(super) struct CoarseScratch<'a> {
    /// Each subgroup's lowest cost or partial sum.
    pub costs: &'a mut [f32; COARSE_MAX_PLANES],
    /// Each subgroup winner's L1 distance from the predictor.
    pub deviations: &'a mut [u32; COARSE_MAX_PLANES],
    /// Each subgroup winner's candidate index.
    pub indices: &'a mut [u32; COARSE_MAX_PLANES],
    /// Each subgroup winner's SSD.
    pub ssds: &'a mut [f32; COARSE_MAX_PLANES],
}

/// Thread-local best candidate state during coarse search.
#[derive(Copy, Clone)]
struct BestCandidate {
    cost: f32,
    deviation: u32,
    index: u32,
}

/// Geometry and scoring context for one start window.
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

/// Searches the coarse level using an LDS neighbour tile and centered dot-product register blocking.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
pub(super) fn pass_level_search_coarse_tiled<
    const RADIUS: u32,
    const UNITS: u32,
    const GROUP: usize,
    const TILE_SIDE: u32,
    const TILE_STRIDE: u32,
    const TILE_PIXELS: usize,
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
    samples: &mut [f32; SAMPLE_PIXELS],
    tile: &mut [f32; TILE_PIXELS],
    scratch: CoarseScratch<'_>,
) {
    const {
        assert!(TILE_SIDE == BLOCK_SIDE + 2 * RADIUS);
        assert!(TILE_STRIDE == TILE_SIDE + 1);
        assert!(TILE_PIXELS == (TILE_SIDE * TILE_STRIDE) as usize);
        assert!(GROUP == 5 || GROUP == 10);
        assert!(UNITS <= COARSE_UNITS);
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
    let (weight, negative_mean, energy) = stage_center_and_weight::<UNITS>(
        subgroup,
        centre,
        samples,
        origin_x,
        origin_y,
        width,
        height,
        penalty,
        scratch.costs,
        scratch.ssds,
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

    stage_neighbour_tile_full::<TILE_SIDE, TILE_STRIDE, TILE_PIXELS, UNITS>(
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
    let groups_x = side.div_ceil(GROUP as u32);
    let total_tasks = groups_x * side;
    if unit < total_tasks {
        let ky = unit % side;
        let gx = unit / side;
        let raw_kx = gx * (GROUP as u32);
        let max_kx = side - (GROUP as u32);
        let kx = if raw_kx > max_kx { max_kx } else { raw_kx };
        score_group_at::<GROUP, TILE_STRIDE, TILE_PIXELS>(kx, ky, samples, tile, start0, &mut best);
    }

    if distinct > 1 {
        let (uy_start, uy_len, cy_start, cy_len) = split_axis(camera_start.dy, side);
        let (ux_start, ux_len, _, _) = split_axis(camera_start.dx, side);
        sync_cube();
        stage_start1_tile::<TILE_SIDE, TILE_STRIDE, TILE_PIXELS, UNITS>(
            unit,
            neighbour,
            tile,
            origin_x - reach,
            origin_y - reach,
            ux_start,
            ux_len,
            uy_start,
            uy_len,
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
        search_tile_rect::<UNITS, GROUP, TILE_STRIDE, TILE_PIXELS>(
            unit, samples, tile, start1, 0, side, uy_start, uy_len, &mut best,
        );
        search_tile_rect::<UNITS, GROUP, TILE_STRIDE, TILE_PIXELS>(
            unit, samples, tile, start1, ux_start, ux_len, cy_start, cy_len, &mut best,
        );
    }

    reduce_planes_coarse::<UNITS>(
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
        scratch,
    );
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

/// Scores every offset in a rectangular strip using group blocking plus 1-way tail.
#[expect(
    clippy::too_many_arguments,
    reason = "carries tile arrays, start context, rectangle bounds and best state"
)]
#[inline(always)]
fn search_tile_rect<
    const UNITS: u32,
    const GROUP: usize,
    const TILE_STRIDE: u32,
    const TILE_PIXELS: usize,
>(
    unit: u32,
    samples: &[f32; SAMPLE_PIXELS],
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

    let group = GROUP as u32;
    let groups_x = kx_len / group;
    let group_tasks = groups_x * ky_len;
    let mut task = unit;
    while task < group_tasks {
        let ky = ky_start + (task % ky_len);
        let kx = kx_start + (task / ky_len) * group;
        score_group_at::<GROUP, TILE_STRIDE, TILE_PIXELS>(kx, ky, samples, tile, ctx, best);
        task += UNITS;
    }

    let rem_x = kx_len % group;
    let tail_kx = kx_start + groups_x * group;
    let tail_tasks = rem_x * ky_len;
    if tail_tasks * 4 <= UNITS {
        let cand_idx = unit >> 2;
        let sub_lane = unit & 3;
        if cand_idx < tail_tasks {
            let ky = ky_start + (cand_idx % ky_len);
            let kx = tail_kx + (cand_idx / ky_len);
            let partial = tile_ssd_1_quarter::<TILE_STRIDE, TILE_PIXELS>(
                samples,
                tile,
                kx,
                ky,
                sub_lane,
                ctx.loop_base,
            );
            let s1 = plane_shuffle_xor(partial, 1);
            let pair_sum = partial + s1;
            let s2 = plane_shuffle_xor(pair_sum, 2);
            let ssd = pair_sum + s2;
            if sub_lane == 0 {
                let cand_x = ctx.window_x + kx as i32 - ctx.reach;
                let cand_y = ctx.window_y + ky as i32 - ctx.reach;
                let orig_index = ctx.start * ctx.window + ky * ctx.side + kx;
                consider_candidate(best, ssd, cand_x, cand_y, ctx.predictor, ctx.weight, orig_index);
            }
        }
    } else {
        let mut tail = unit;
        while tail < tail_tasks {
            let ky = ky_start + (tail % ky_len);
            let kx = tail_kx + (tail / ky_len);
            let ssd = tile_ssd_1::<TILE_STRIDE, TILE_PIXELS>(samples, tile, kx, ky, ctx.loop_base);
            let cand_x = ctx.window_x + kx as i32 - ctx.reach;
            let cand_y = ctx.window_y + ky as i32 - ctx.reach;
            let orig_index = ctx.start * ctx.window + ky * ctx.side + kx;
            consider_candidate(best, ssd, cand_x, cand_y, ctx.predictor, ctx.weight, orig_index);
            tail += UNITS;
        }
    }
}

/// Scores one `GROUP`-wide horizontal block of candidates starting at `(kx, ky)`.
#[inline(always)]
fn score_group_at<const GROUP: usize, const TILE_STRIDE: u32, const TILE_PIXELS: usize>(
    kx: u32,
    ky: u32,
    samples: &[f32; SAMPLE_PIXELS],
    tile: &[f32; TILE_PIXELS],
    ctx: StartWindow,
    best: &mut BestCandidate,
) {
    let cand_x0 = ctx.window_x + kx as i32 - ctx.reach;
    let cand_y = ctx.window_y + ky as i32 - ctx.reach;
    let row_base = ctx.start * ctx.window + ky * ctx.side + kx;

    if GROUP == 10 {
        let ssds =
            tile_ssd_dot_10::<TILE_STRIDE, TILE_PIXELS>(samples, tile, kx, ky, ctx.energy, ctx.loop_base);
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
        let ssds =
            tile_ssd_dot_5::<TILE_STRIDE, TILE_PIXELS>(samples, tile, kx, ky, ctx.energy, ctx.loop_base);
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

/// Sums the first `planes` subgroup partial values in coarse shared scratch.
#[inline(always)]
fn sum_planes_coarse(values: &[f32; COARSE_MAX_PLANES], planes: u32) -> f32 {
    let mut sum = read_unchecked(values, 0);
    let mut plane = 1_u32;
    while plane < planes {
        let value = read_unchecked(values, plane);
        sum += value;
        plane += 1;
    }

    sum
}

/// Stages and mean-centers the 32x32 centre block, returning `(weight, negative_mean, energy)`.
#[expect(
    clippy::too_many_arguments,
    reason = "carries subgroup info, centre plane, sample scratch, origin, penalty and reduction scratch"
)]
#[inline(always)]
fn stage_center_and_weight<const UNITS: u32>(
    subgroup: SubgroupInfo,
    centre: &[f32],
    samples: &mut [f32; SAMPLE_PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    inputs: PenaltyInputs,
    total_scratch: &mut [f32; COARSE_MAX_PLANES],
    energy_scratch: &mut [f32; COARSE_MAX_PLANES],
) -> (f32, f32, f32) {
    let total_pixels = SAMPLE_PIXELS as u32;
    let mut local_total = 0.0_f32;
    let mut base = subgroup.unit;
    while base < total_pixels {
        let mut loaded = [0.0_f32; 4];
        unroll!(I in 0..4 => {
            let pixel = base + I * UNITS;
            let sample_x = clamp_position(origin_x + (pixel % BLOCK_SIDE) as i32, width);
            let sample_y = clamp_position(origin_y + (pixel / BLOCK_SIDE) as i32, height);
            loaded[I as usize] = read_unchecked(centre, sample_y * width + sample_x);
        });
        unroll!(I in 0..4 => {
            let pixel = base + I * UNITS;
            let sample = loaded[I as usize];
            write_unchecked(samples, pixel, sample);
            local_total += sample;
        });
        base += 4 * UNITS;
    }

    let subgroup_total = plane_sum(local_total);
    if subgroup.plane_lane == 0 {
        write_unchecked(total_scratch, subgroup.plane, subgroup_total);
    }

    sync_cube();

    let total = sum_planes_coarse(total_scratch, subgroup.planes);
    let negative_mean = (-total) * const { 1.0 / SAMPLE_PIXELS as f32 };
    let mut local_energy = 0.0_f32;
    let mut pixel = subgroup.unit;
    while pixel < total_pixels {
        let sample = read_unchecked(samples, pixel);
        let deviation = fadd_unfused(sample, negative_mean);
        write_unchecked(samples, pixel, deviation);
        local_energy = ffma(deviation, deviation, local_energy);
        pixel += UNITS;
    }

    let subgroup_energy = plane_sum(local_energy);
    if subgroup.plane_lane == 0 {
        write_unchecked(energy_scratch, subgroup.plane, subgroup_energy);
    }

    sync_cube();

    let energy = sum_planes_coarse(energy_scratch, subgroup.planes);
    let grain_energy = inputs.v * const { SAMPLE_PIXELS as f32 };
    let noise_energy = fmax(grain_energy, MIN_NOISE_ENERGY);
    let spread_sq = const { 8.0 * SAMPLE_PIXELS as f32 } * inputs.area;
    let spread = fsqrt(spread_sq);
    let damping = 1.0 + (energy / noise_energy) / inputs.ratio_knee;
    let lambda = fmax(inputs.lambda_flat / damping, inputs.lambda_min);

    (lambda * inputs.v * spread, negative_mean, energy)
}

/// Stages the full mean-centered neighbour tile into padded shared memory.
#[expect(
    clippy::too_many_arguments,
    reason = "takes neighbour plane, tile scratch, origin, bounds and mean offset"
)]
#[inline(always)]
fn stage_neighbour_tile_full<
    const TILE_SIDE: u32,
    const TILE_STRIDE: u32,
    const TILE_PIXELS: usize,
    const UNITS: u32,
>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_PIXELS],
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
    negative_mean: f32,
) {
    let total_pixels = TILE_SIDE * TILE_SIDE;
    let side_i32 = TILE_SIDE as i32;
    let inside = (tile_origin_x >= 0)
        & (tile_origin_y >= 0)
        & (tile_origin_x + side_i32 <= width as i32)
        & (tile_origin_y + side_i32 <= height as i32);

    let mut base = unit;
    if inside {
        let base_x = tile_origin_x as u32;
        let base_y = tile_origin_y as u32;
        while base + 3 * UNITS < total_pixels {
            let mut vals = [0.0_f32; 4];
            let mut dsts = [0_u32; 4];
            unroll!(I in 0..4 => {
                let pixel = base + I * UNITS;
                let lx = pixel % TILE_SIDE;
                let ly = pixel / TILE_SIDE;
                vals[I as usize] = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
                dsts[I as usize] = ly * TILE_STRIDE + lx;
            });
            unroll!(I in 0..4 => {
                let centered = fadd_unfused(vals[I as usize], negative_mean);
                write_unchecked(tile, dsts[I as usize], centered);
            });
            base += 4 * UNITS;
        }

        while base < total_pixels {
            let lx = base % TILE_SIDE;
            let ly = base / TILE_SIDE;
            let raw = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
            let centered = fadd_unfused(raw, negative_mean);
            write_unchecked(tile, ly * TILE_STRIDE + lx, centered);
            base += UNITS;
        }
    } else {
        while base < total_pixels {
            let lx = base % TILE_SIDE;
            let ly = base / TILE_SIDE;
            let sample_x = clamp_position(tile_origin_x + lx as i32, width);
            let sample_y = clamp_position(tile_origin_y + ly as i32, height);
            let raw = read_unchecked(neighbour, sample_y * width + sample_x);
            let centered = fadd_unfused(raw, negative_mean);
            write_unchecked(tile, ly * TILE_STRIDE + lx, centered);
            base += UNITS;
        }
    }
}

/// Stages only the needed portion of the zero-centred neighbour tile for start 1.
#[expect(
    clippy::too_many_arguments,
    reason = "takes neighbour plane, tile scratch, uncovered spans, bounds and mean offset"
)]
#[inline(always)]
fn stage_start1_tile<
    const TILE_SIDE: u32,
    const TILE_STRIDE: u32,
    const TILE_PIXELS: usize,
    const UNITS: u32,
>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_PIXELS],
    tile_origin_x: i32,
    tile_origin_y: i32,
    ux_start: u32,
    ux_len: u32,
    uy_start: u32,
    uy_len: u32,
    width: u32,
    height: u32,
    negative_mean: f32,
) {
    if (uy_len == 0) & (ux_len == 1) {
        let total_pixels = BLOCK_SIDE * TILE_SIDE;
        let left = tile_origin_x + ux_start as i32;
        let inside = (left >= 0)
            & (tile_origin_y >= 0)
            & (left + BLOCK_SIDE as i32 <= width as i32)
            & (tile_origin_y + TILE_SIDE as i32 <= height as i32);
        let mut base = unit;
        if inside {
            let base_x = left as u32;
            let base_y = tile_origin_y as u32;
            while base + 3 * UNITS < total_pixels {
                let mut vals = [0.0_f32; 4];
                let mut dsts = [0_u32; 4];
                unroll!(I in 0..4 => {
                    let pixel = base + I * UNITS;
                    let lx = pixel & (BLOCK_SIDE - 1);
                    let ly = pixel >> 5;
                    vals[I as usize] = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
                    dsts[I as usize] = ly * TILE_STRIDE + (ux_start + lx);
                });
                unroll!(I in 0..4 => {
                    let centered = fadd_unfused(vals[I as usize], negative_mean);
                    write_unchecked(tile, dsts[I as usize], centered);
                });
                base += 4 * UNITS;
            }

            while base < total_pixels {
                let lx = base & (BLOCK_SIDE - 1);
                let ly = base >> 5;
                let raw = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
                let centered = fadd_unfused(raw, negative_mean);
                write_unchecked(tile, ly * TILE_STRIDE + (ux_start + lx), centered);
                base += UNITS;
            }
        } else {
            while base < total_pixels {
                let lx = base & (BLOCK_SIDE - 1);
                let ly = base >> 5;
                let sample_x = clamp_position(left + lx as i32, width);
                let sample_y = clamp_position(tile_origin_y + ly as i32, height);
                let raw = read_unchecked(neighbour, sample_y * width + sample_x);
                let centered = fadd_unfused(raw, negative_mean);
                write_unchecked(tile, ly * TILE_STRIDE + (ux_start + lx), centered);
                base += UNITS;
            }
        }
    } else if (ux_len == 0) & (uy_len <= 4) {
        let yh = uy_len + BLOCK_SIDE - 1;
        let total_pixels = TILE_SIDE * yh;
        let top = tile_origin_y + uy_start as i32;
        let mut base = unit;
        while base < total_pixels {
            let lx = base % TILE_SIDE;
            let ly = base / TILE_SIDE;
            let sample_x = clamp_position(tile_origin_x + lx as i32, width);
            let sample_y = clamp_position(top + ly as i32, height);
            let raw = read_unchecked(neighbour, sample_y * width + sample_x);
            let centered = fadd_unfused(raw, negative_mean);
            write_unchecked(tile, (uy_start + ly) * TILE_STRIDE + lx, centered);
            base += UNITS;
        }
    } else {
        stage_neighbour_tile_full::<TILE_SIDE, TILE_STRIDE, TILE_PIXELS, UNITS>(
            unit,
            neighbour,
            tile,
            tile_origin_x,
            tile_origin_y,
            width,
            height,
            negative_mean,
        );
    }
}

/// Generates a `K`-wide horizontal centered dot-product SSD kernel over shared memory.
macro_rules! define_tile_ssd_dot {
    ($name:ident, $k:literal, $km1:literal, $mid_cols:literal) => {
        #[inline(always)]
        fn $name<const TILE_STRIDE: u32, const TILE_PIXELS: usize>(
            samples: &[f32; SAMPLE_PIXELS],
            tile: &[f32; TILE_PIXELS],
            kx: u32,
            ky: u32,
            energy: f32,
            loop_base: u32,
        ) -> [f32; $k] {
            let end_row = loop_base + BLOCK_SIDE;
            let mut dot = [0.0_f32; $k];
            let mut m2_edge = [0.0_f32; $k];
            let mut mid = 0.0_f32;
            let mut row = loop_base;
            let mut sample_row = 0_u32;
            let mut tile_row = ky * TILE_STRIDE + kx;

            loop {
                let mut win = [0.0_f32; $km1];
                unroll!(I in 0..$km1 => {
                    win[I as usize] = read_unchecked(tile, tile_row + I);
                });

                let mut left_sq = 0.0_f32;
                unroll!(REV in 0..$km1 => {
                    let idx = ($km1 - 1 - REV) as usize;
                    let val = win[idx];
                    left_sq = ffma(val, val, left_sq);
                    m2_edge[idx] += left_sq;
                });

                let mut col = 0_u32;
                loop {
                    let t_new = read_unchecked(tile, tile_row + col + $km1);
                    let sample = read_unchecked(samples, sample_row + col);
                    unroll!(J in 0..$km1 => {
                        dot[J as usize] = ffma(win[J as usize], sample, dot[J as usize]);
                    });
                    dot[$km1] = ffma(t_new, sample, dot[$km1]);
                    mid = ffma(t_new, t_new, mid);
                    unroll!(J in 0..$km1 => {
                        if J + 1 < $km1 {
                            win[J as usize] = win[(J + 1) as usize];
                        } else {
                            win[J as usize] = t_new;
                        }
                    });
                    col += 1;
                    if col >= $mid_cols {
                        break;
                    }
                }

                let mut right_sq = 0.0_f32;
                unroll!(R in 0..$km1 => {
                    let t_new = read_unchecked(tile, tile_row + ($mid_cols + R + $km1));
                    let sample = read_unchecked(samples, sample_row + ($mid_cols + R));
                    unroll!(J in 0..$km1 => {
                        dot[J as usize] = ffma(win[J as usize], sample, dot[J as usize]);
                    });
                    dot[$km1] = ffma(t_new, sample, dot[$km1]);
                    right_sq = ffma(t_new, t_new, right_sq);
                    m2_edge[(R + 1) as usize] += right_sq;
                    unroll!(J in 0..$km1 => {
                        if J + 1 < $km1 {
                            win[J as usize] = win[(J + 1) as usize];
                        } else {
                            win[J as usize] = t_new;
                        }
                    });
                });

                sample_row += BLOCK_SIDE;
                tile_row += TILE_STRIDE;
                row += 1;
                if row >= end_row {
                    break;
                }
            }

            let base_energy = energy + mid;
            let mut ssds = [0.0_f32; $k];
            unroll!(K in 0..$k => {
                let raw = ffma(-2.0, dot[K as usize], base_energy + m2_edge[K as usize]);
                ssds[K as usize] = fmax(raw, 0.0);
            });

            ssds
        }
    };
}

define_tile_ssd_dot!(tile_ssd_dot_10, 10, 9, 23);
define_tile_ssd_dot!(tile_ssd_dot_5, 5, 4, 28);

/// Computes one quarter (8 rows) of a 32x32 SSD from shared memory for 4-lane cooperative scoring.
#[inline(always)]
fn tile_ssd_1_quarter<const TILE_STRIDE: u32, const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_PIXELS],
    tile: &[f32; TILE_PIXELS],
    kx: u32,
    ky: u32,
    quarter: u32,
    loop_base: u32,
) -> f32 {
    let start_row = quarter * 8;
    let end_row = loop_base + 8;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut sample_row = start_row * BLOCK_SIDE;
    let mut tile_row = (ky + start_row) * TILE_STRIDE + kx;

    loop {
        let mut col = 0_u32;
        loop {
            unroll!(LANE in 0..4 => {
                let moved = read_unchecked(tile, tile_row + col + LANE);
                let staged = read_unchecked(samples, sample_row + col + LANE);
                let diff = moved - staged;
                ssd = ffma(diff, diff, ssd);
            });
            col += 4;
            if col >= BLOCK_SIDE {
                break;
            }
        }

        sample_row += BLOCK_SIDE;
        tile_row += TILE_STRIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }

    ssd
}

/// Computes one 32x32 SSD from shared memory in exact row-major order.
#[inline(always)]
fn tile_ssd_1<const TILE_STRIDE: u32, const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_PIXELS],
    tile: &[f32; TILE_PIXELS],
    kx: u32,
    ky: u32,
    loop_base: u32,
) -> f32 {
    let end_row = loop_base + BLOCK_SIDE;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut sample_row = 0_u32;
    let mut tile_row = ky * TILE_STRIDE + kx;

    loop {
        let mut col = 0_u32;
        loop {
            unroll!(LANE in 0..4 => {
                let moved = read_unchecked(tile, tile_row + col + LANE);
                let staged = read_unchecked(samples, sample_row + col + LANE);
                let diff = moved - staged;
                ssd = ffma(diff, diff, ssd);
            });
            col += 4;
            if col >= BLOCK_SIDE {
                break;
            }
        }

        sample_row += BLOCK_SIDE;
        tile_row += TILE_STRIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }

    ssd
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

/// Computes this thread's partial exact 32x32 SSD for the winning coarse vector.
#[expect(
    clippy::too_many_arguments,
    reason = "takes both planes, both origins and plane dimensions"
)]
#[inline(always)]
fn exact_coarse_ssd<const UNITS: u32>(
    unit: u32,
    centre: &[f32],
    neighbour: &[f32],
    origin_x: i32,
    origin_y: i32,
    moved_x: i32,
    moved_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    let block_pixels = SAMPLE_PIXELS as u32;
    let block_i32 = BLOCK_SIDE as i32;
    let width_i32 = width as i32;
    let height_i32 = height as i32;
    let centre_inside = (origin_x >= 0)
        & (origin_y >= 0)
        & (origin_x + block_i32 <= width_i32)
        & (origin_y + block_i32 <= height_i32);
    let moved_inside = (moved_x >= 0)
        & (moved_y >= 0)
        & (moved_x + block_i32 <= width_i32)
        & (moved_y + block_i32 <= height_i32);
    let inside = centre_inside & moved_inside;
    let mut local_ssd = 0.0_f32;
    let mut pixel = unit;

    if inside {
        let base_cx = origin_x as u32;
        let base_cy = origin_y as u32;
        let base_mx = moved_x as u32;
        let base_my = moved_y as u32;
        while pixel < block_pixels {
            let px = pixel & (BLOCK_SIDE - 1);
            let py = pixel >> 5;
            let c = read_unchecked(centre, (base_cy + py) * width + base_cx + px);
            let m = read_unchecked(neighbour, (base_my + py) * width + base_mx + px);
            let diff = m - c;
            local_ssd = ffma(diff, diff, local_ssd);
            pixel += UNITS;
        }
    } else {
        while pixel < block_pixels {
            let px = (pixel & (BLOCK_SIDE - 1)) as i32;
            let py = (pixel >> 5) as i32;
            let cx = clamp_position(origin_x + px, width);
            let cy = clamp_position(origin_y + py, height);
            let mx = clamp_position(moved_x + px, width);
            let my = clamp_position(moved_y + py, height);
            let c = read_unchecked(centre, cy * width + cx);
            let m = read_unchecked(neighbour, my * width + mx);
            let diff = m - c;
            local_ssd = ffma(diff, diff, local_ssd);
            pixel += UNITS;
        }
    }

    local_ssd
}

/// Reduces subgroup winners, re-scores the winning vector's exact SSD, and writes outputs.
#[expect(
    clippy::too_many_arguments,
    reason = "carries subgroup state, window geometry, planes, outputs and scratch"
)]
#[inline(always)]
fn reduce_planes_coarse<const UNITS: u32>(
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
    scratch: CoarseScratch<'_>,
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
            sum_planes_coarse(scratch.ssds, subgroup.planes)
        } else {
            NO_MATCH_COST
        };
        let vector_index = block_index * 2;
        write_unchecked(out_vectors, vector_index, vector.dx);
        write_unchecked(out_vectors, vector_index + 1, vector.dy);
        write_unchecked(out_costs, block_index, cost);
    }
}
