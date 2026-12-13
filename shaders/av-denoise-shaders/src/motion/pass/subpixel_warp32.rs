use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::STATS_V;
use super::subpixel::SubpixelParams;
use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    plane_shuffle_down_f32,
    plane_shuffle_up,
    plane_sum,
    read_unchecked,
    sclamp,
    sync_cube,
    to_i32_fast,
    unroll,
    write_unchecked,
};

/// The Lucas-Kanade window of a block inside a moving region, in pixels.
const LK_WIDE: u32 = 32;

/// The Lucas-Kanade window of a block on a motion edge, in pixels.
const LK_NARROW: u32 = 16;

/// Shift for dividing by [LK_WIDE].
const WIDE_SHIFT: u32 = LK_WIDE.trailing_zeros();

/// Shift for dividing by [LK_NARROW].
const NARROW_SHIFT: u32 = LK_NARROW.trailing_zeros();

/// The side of a fine block in pixels.
const BLOCK: u32 = 8;

/// The pixels between neighbouring fine blocks.
const STEP: u32 = 4;

/// Extra samples staged on each side of the neighbour tile for bilinear offsets below 2 pixels.
const TILE_MARGIN: u32 = 2;

/// Total border added to the window side for the staged neighbour tile.
const TILE_PAD: u32 = TILE_MARGIN * 2;

/// Exclusive clip ceiling above which offsets can step past the staged neighbour tile.
const TILE_CLIP_LIMIT: f32 = 2.0;

/// Bit shift of the fixed-point reciprocals used to split linear indices without integer division.
const RECIP_SHIFT: u32 = 16;

/// Fixed-point reciprocal for dividing indices below `36 * 36` by 36.
const WIDE_TILE_RECIP: u32 = 1821;

/// Fixed-point reciprocal for dividing indices below `20 * 20` by 20.
const NARROW_TILE_RECIP: u32 = 3277;

/// Odd-padded row stride for the wide centre window in shared memory.
const CENTRE_WIDE_STRIDE: u32 = LK_WIDE + 1;

/// Odd-padded row stride for the narrow centre window in shared memory.
const CENTRE_NARROW_STRIDE: u32 = LK_NARROW + 1;

/// Shared elements reserved for the odd-padded centre tile.
const CENTRE_TILE_PIXELS: usize = (LK_WIDE * CENTRE_WIDE_STRIDE) as usize;

/// Neighbour tile side for [LK_WIDE].
const WIDE_TILE_SIDE: u32 = LK_WIDE + TILE_PAD;

/// Odd-padded row stride for the wide neighbour tile in shared memory.
const WIDE_TILE_STRIDE: u32 = WIDE_TILE_SIDE + 1;

/// Neighbour tile side for [LK_NARROW].
const NARROW_TILE_SIDE: u32 = LK_NARROW + TILE_PAD;

/// Odd-padded row stride for the narrow neighbour tile in shared memory.
const NARROW_TILE_STRIDE: u32 = NARROW_TILE_SIDE + 1;

/// Shared elements reserved for the odd-padded neighbour tile.
const NBR_TILE_PIXELS: usize = (WIDE_TILE_SIDE * WIDE_TILE_STRIDE) as usize;

/// Subgroup width required by every entry point in this module.
const WARP_SHIFT: u32 = 5;

/// Double-buffered subgroup reduction slots for two 32-lane warps.
const SUM_SLOTS: usize = 4;

const _: () = assert!(
    CENTRE_TILE_PIXELS == 1056,
    "wide centre tile uses 32 * 33 = 1056 floats"
);
const _: () = assert!(
    NBR_TILE_PIXELS == 1332,
    "wide neighbour tile uses 36 * 37 = 1332 floats"
);
const _: () = assert!(
    LK_WIDE - 2 == 30 && LK_NARROW - 2 == 14,
    "interior row counts match the static vertical strip schedule"
);
const _: () = assert!(
    ((35 * WIDE_TILE_RECIP) >> RECIP_SHIFT) == 0
        && ((36 * WIDE_TILE_RECIP) >> RECIP_SHIFT) == 1
        && (((35 * 36 - 1) * WIDE_TILE_RECIP) >> RECIP_SHIFT) == 34
        && (((35 * 36) * WIDE_TILE_RECIP) >> RECIP_SHIFT) == 35
        && (((36 * 36 - 1) * WIDE_TILE_RECIP) >> RECIP_SHIFT) == 35,
    "WIDE_TILE_RECIP is exact over 0..1296"
);
const _: () = assert!(
    ((19 * NARROW_TILE_RECIP) >> RECIP_SHIFT) == 0
        && ((20 * NARROW_TILE_RECIP) >> RECIP_SHIFT) == 1
        && (((19 * 20 - 1) * NARROW_TILE_RECIP) >> RECIP_SHIFT) == 18
        && (((19 * 20) * NARROW_TILE_RECIP) >> RECIP_SHIFT) == 19
        && (((20 * 20 - 1) * NARROW_TILE_RECIP) >> RECIP_SHIFT) == 19,
    "NARROW_TILE_RECIP is exact over 0..400"
);

/// One unit's share of a round's normal equations.
#[derive(Copy, Clone)]
struct LkPartials {
    xx: f32,
    yy: f32,
    xy: f32,
    rhs_x: f32,
    rhs_y: f32,
}

impl LkPartials {
    const ZERO: Self = Self {
        xx: 0.0,
        yy: 0.0,
        xy: 0.0,
        rhs_x: 0.0,
        rhs_y: 0.0,
    };
}

/// Pixel value and central-difference gradients at one interior pixel.
#[derive(Copy, Clone)]
struct PixelGrad {
    here: f32,
    dx: f32,
    dy: f32,
}

/// Finds each fine block's sub-pixel offset using 64 threads and dual odd-padded shared tiles.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_subpixel_t64(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &SubpixelParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_offsets: &mut [f32],
    #[spirv(workgroup)] centre_tile: &mut [f32; CENTRE_TILE_PIXELS],
    #[spirv(workgroup)] nbr_tile: &mut [f32; NBR_TILE_PIXELS],
    #[spirv(workgroup)] sum_xx: &mut [f32; SUM_SLOTS],
    #[spirv(workgroup)] sum_yy: &mut [f32; SUM_SLOTS],
    #[spirv(workgroup)] sum_xy: &mut [f32; SUM_SLOTS],
    #[spirv(workgroup)] sum_rhs_x: &mut [f32; SUM_SLOTS],
    #[spirv(workgroup)] sum_rhs_y: &mut [f32; SUM_SLOTS],
) {
    run_subpixel_multi_warp::<64, 2>(
        block_id,
        unit,
        plane_lane,
        params,
        centre,
        neighbour,
        vectors,
        guide_stats,
        out_offsets,
        centre_tile,
        nbr_tile,
        sum_xx,
        sum_yy,
        sum_xy,
        sum_rhs_x,
        sum_rhs_y,
    );
}

/// Shared staging geometry for one block's Lucas-Kanade loop.
#[derive(Copy, Clone)]
struct WindowSetup {
    moved_x: i32,
    moved_y: i32,
    bounds: (u32, i32, i32),
    use_tile: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards bindings, builtins, and shared arrays from multi-warp entry points"
)]
#[inline(always)]
fn run_subpixel_multi_warp<const UNITS: u32, const PLANES: usize>(
    block_id: UVec3,
    unit: u32,
    plane_lane: u32,
    params: &SubpixelParams,
    centre: &[f32],
    neighbour: &[f32],
    vectors: &[i32],
    guide_stats: &[f32],
    out_offsets: &mut [f32],
    centre_tile: &mut [f32; CENTRE_TILE_PIXELS],
    nbr_tile: &mut [f32; NBR_TILE_PIXELS],
    sum_xx: &mut [f32; SUM_SLOTS],
    sum_yy: &mut [f32; SUM_SLOTS],
    sum_xy: &mut [f32; SUM_SLOTS],
    sum_rhs_x: &mut [f32; SUM_SLOTS],
    sum_rhs_y: &mut [f32; SUM_SLOTS],
) {
    let (block_x, block_y, own_index, own_x, own_y) = resolve_block(block_id, params, vectors);
    let mut offset_x = 0.0_f32;
    let mut offset_y = 0.0_f32;

    if params.rounds > 0 {
        let narrow = is_motion_edge(block_x, block_y, own_x, own_y, params, vectors);
        let (final_x, final_y) = if narrow {
            run_lk_rounds::<UNITS, PLANES, true>(
                unit,
                plane_lane,
                block_x,
                block_y,
                own_x,
                own_y,
                params,
                centre,
                neighbour,
                guide_stats,
                centre_tile,
                nbr_tile,
                sum_xx,
                sum_yy,
                sum_xy,
                sum_rhs_x,
                sum_rhs_y,
            )
        } else {
            run_lk_rounds::<UNITS, PLANES, false>(
                unit,
                plane_lane,
                block_x,
                block_y,
                own_x,
                own_y,
                params,
                centre,
                neighbour,
                guide_stats,
                centre_tile,
                nbr_tile,
                sum_xx,
                sum_yy,
                sum_xy,
                sum_rhs_x,
                sum_rhs_y,
            )
        };
        offset_x = final_x;
        offset_y = final_y;
    }

    if unit == 0 {
        write_unchecked(out_offsets, own_index, offset_x);
        write_unchecked(out_offsets, own_index + 1, offset_y);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs the specialized Lucas-Kanade loop over staged shared tiles"
)]
#[inline(always)]
fn run_lk_rounds<const UNITS: u32, const PLANES: usize, const NARROW: bool>(
    unit: u32,
    plane_lane: u32,
    block_x: u32,
    block_y: u32,
    own_x: i32,
    own_y: i32,
    params: &SubpixelParams,
    centre: &[f32],
    neighbour: &[f32],
    guide_stats: &[f32],
    centre_tile: &mut [f32; CENTRE_TILE_PIXELS],
    nbr_tile: &mut [f32; NBR_TILE_PIXELS],
    sum_xx: &mut [f32; SUM_SLOTS],
    sum_yy: &mut [f32; SUM_SLOTS],
    sum_xy: &mut [f32; SUM_SLOTS],
    sum_rhs_x: &mut [f32; SUM_SLOTS],
    sum_rhs_y: &mut [f32; SUM_SLOTS],
) -> (f32, f32) {
    let window = if NARROW { LK_NARROW } else { LK_WIDE };
    let setup = stage_windows::<UNITS, NARROW>(
        unit,
        block_x,
        block_y,
        own_x,
        own_y,
        params,
        centre,
        neighbour,
        centre_tile,
        nbr_tile,
    );

    sync_cube();

    let variance = read_unchecked(guide_stats, STATS_V);
    let inner = window - 2;
    let ridge = (inner * inner) as f32 * variance;
    let clip = params.clip;
    let rounds = params.rounds;
    let subgroup = unit >> WARP_SHIFT;
    let mut offset_x = 0.0_f32;
    let mut offset_y = 0.0_f32;
    let mut round = 0_u32;

    loop {
        let partials = eval_round::<UNITS, NARROW>(
            unit,
            subgroup,
            plane_lane,
            round,
            offset_x,
            offset_y,
            &setup,
            neighbour,
            centre_tile,
            nbr_tile,
        );
        let plane_xx = plane_sum(partials.xx);
        let plane_yy = plane_sum(partials.yy);
        let plane_xy = plane_sum(partials.xy);
        let plane_rhs_x = plane_sum(partials.rhs_x);
        let plane_rhs_y = plane_sum(partials.rhs_y);
        let slot_base = (round & 1) * PLANES as u32;

        if plane_lane == 0 {
            let write_slot = slot_base + subgroup;
            write_unchecked(sum_xx, write_slot, plane_xx);
            write_unchecked(sum_yy, write_slot, plane_yy);
            write_unchecked(sum_xy, write_slot, plane_xy);
            write_unchecked(sum_rhs_x, write_slot, plane_rhs_x);
            write_unchecked(sum_rhs_y, write_slot, plane_rhs_y);
        }

        sync_cube();

        let mut raw_xx = 0.0_f32;
        let mut raw_yy = 0.0_f32;
        let mut raw_xy = 0.0_f32;
        let mut raw_rhs_x = 0.0_f32;
        let mut raw_rhs_y = 0.0_f32;
        let mut plane_index = 0_u32;

        loop {
            let read_slot = slot_base + plane_index;
            raw_xx += read_unchecked(sum_xx, read_slot);
            raw_yy += read_unchecked(sum_yy, read_slot);
            raw_xy += read_unchecked(sum_xy, read_slot);
            raw_rhs_x += read_unchecked(sum_rhs_x, read_slot);
            raw_rhs_y += read_unchecked(sum_rhs_y, read_slot);
            plane_index += 1;

            if plane_index >= PLANES as u32 {
                break;
            }
        }

        let total_xx = raw_xx * 0.0625;
        let total_yy = raw_yy * 0.0625;
        let total_xy = raw_xy * 0.0625;
        let total_rhs_x = raw_rhs_x * -0.25;
        let total_rhs_y = raw_rhs_y * -0.25;
        let (next_x, next_y) = solve_step(
            offset_x,
            offset_y,
            total_xx,
            total_yy,
            total_xy,
            total_rhs_x,
            total_rhs_y,
            ridge,
            clip,
        );
        offset_x = next_x;
        offset_y = next_y;

        round += 1;

        if round >= rounds {
            break;
        }

        if !setup.use_tile {
            sync_cube();
        }
    }

    (offset_x, offset_y)
}

#[inline(always)]
fn resolve_block(block_id: UVec3, params: &SubpixelParams, vectors: &[i32]) -> (u32, u32, u32, i32, i32) {
    let blocks_x = params.blocks_x;
    let blocks_y = params.blocks_y;
    let block_x = if params.cell_aligned != 0 {
        let doubled_x = block_id.x * 2;
        doubled_x.min(blocks_x - 1)
    } else {
        block_id.x
    };
    let block_y = if params.cell_aligned != 0 {
        let doubled_y = block_id.y * 2;
        doubled_y.min(blocks_y - 1)
    } else {
        block_id.y
    };

    let block_index = block_y * blocks_x + block_x;
    let own_index = block_index * 2;
    let own_x = read_unchecked(vectors, own_index);
    let own_y = read_unchecked(vectors, own_index + 1);

    (block_x, block_y, own_index, own_x, own_y)
}

#[inline(always)]
fn is_motion_edge(
    block_x: u32,
    block_y: u32,
    own_x: i32,
    own_y: i32,
    params: &SubpixelParams,
    vectors: &[i32],
) -> bool {
    let blocks_x = params.blocks_x;
    let last_block_x = blocks_x as i32 - 1;
    let last_block_y = params.blocks_y as i32 - 1;
    let mut largest = 0_u32;

    unroll!(NEIGHBOUR in 0..9 => {
        if NEIGHBOUR != 4 {
            let column = block_x as i32 + (NEIGHBOUR % 3) as i32 - 1;
            let row = block_y as i32 + (NEIGHBOUR / 3) as i32 - 1;
            let clamped_column = clamp_coord(column, last_block_x);
            let clamped_row = clamp_coord(row, last_block_y);
            let index = (clamped_row * blocks_x + clamped_column) * 2;
            let other_x = read_unchecked(vectors, index);
            let other_y = read_unchecked(vectors, index + 1);
            let gap_x = (other_x - own_x).unsigned_abs();
            let gap_y = (other_y - own_y).unsigned_abs();
            largest = largest.max(gap_x + gap_y);
        }
    });

    largest >= params.edge_px
}

#[expect(
    clippy::too_many_arguments,
    reason = "stages both centre and neighbour windows into shared memory before round 0"
)]
#[inline(always)]
fn stage_windows<const UNITS: u32, const NARROW: bool>(
    unit: u32,
    block_x: u32,
    block_y: u32,
    own_x: i32,
    own_y: i32,
    params: &SubpixelParams,
    centre: &[f32],
    neighbour: &[f32],
    centre_tile: &mut [f32; CENTRE_TILE_PIXELS],
    nbr_tile: &mut [f32; NBR_TILE_PIXELS],
) -> WindowSetup {
    let width = params.width;
    let last_x = width as i32 - 1;
    let last_y = params.height as i32 - 1;
    let window = if NARROW { LK_NARROW } else { LK_WIDE };
    let window_shift = if NARROW { NARROW_SHIFT } else { WIDE_SHIFT };
    let window_mask = window - 1;
    let window_pixels = window * window;
    let centre_stride = if NARROW {
        CENTRE_NARROW_STRIDE
    } else {
        CENTRE_WIDE_STRIDE
    };
    let nbr_stride = if NARROW {
        NARROW_TILE_STRIDE
    } else {
        WIDE_TILE_STRIDE
    };

    let margin = ((BLOCK - STEP) / 2) as i32;
    let pad = (window - BLOCK) as i32 / 2;
    let window_x = (block_x * STEP) as i32 - margin - pad;
    let window_y = (block_y * STEP) as i32 - margin - pad;
    let moved_x = window_x + own_x;
    let moved_y = window_y + own_y;

    let mut pixel = unit;
    loop {
        let pixel_x = pixel & window_mask;
        let pixel_y = pixel >> window_shift;
        let sample_x = clamp_coord(window_x + pixel_x as i32, last_x);
        let sample_y = clamp_coord(window_y + pixel_y as i32, last_y);
        let sample = read_unchecked(centre, sample_y * width + sample_x);
        write_unchecked(centre_tile, pixel_y * centre_stride + pixel_x, sample);
        pixel += UNITS;

        if pixel >= window_pixels {
            break;
        }
    }

    let use_tile = params.clip < TILE_CLIP_LIMIT;
    let bounds = (width, last_x, last_y);

    if use_tile {
        let tile_origin = (moved_x - TILE_MARGIN as i32, moved_y - TILE_MARGIN as i32);
        let tile_side = if NARROW { NARROW_TILE_SIDE } else { WIDE_TILE_SIDE };
        let tile_recip = if NARROW {
            NARROW_TILE_RECIP
        } else {
            WIDE_TILE_RECIP
        };
        let tile_pixels = tile_side * tile_side;
        let mut tile_index = unit;

        loop {
            let tile_y = (tile_index * tile_recip) >> RECIP_SHIFT;
            let tile_x = tile_index - tile_y * tile_side;
            let sample_x = clamp_coord(tile_origin.0 + tile_x as i32, last_x);
            let sample_y = clamp_coord(tile_origin.1 + tile_y as i32, last_y);
            let sample = read_unchecked(neighbour, sample_y * width + sample_x);
            write_unchecked(nbr_tile, tile_y * nbr_stride + tile_x, sample);
            tile_index += UNITS;

            if tile_index >= tile_pixels {
                break;
            }
        }
    }

    WindowSetup {
        moved_x,
        moved_y,
        bounds,
        use_tile,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "evaluates one Lucas-Kanade round from staged tiles or global bilinear resample"
)]
#[inline(always)]
fn eval_round<const UNITS: u32, const NARROW: bool>(
    unit: u32,
    subgroup: u32,
    plane_lane: u32,
    round: u32,
    offset_x: f32,
    offset_y: f32,
    setup: &WindowSetup,
    neighbour: &[f32],
    centre_tile: &[f32; CENTRE_TILE_PIXELS],
    nbr_tile: &mut [f32; NBR_TILE_PIXELS],
) -> LkPartials {
    let window = if NARROW { LK_NARROW } else { LK_WIDE };
    let window_shift = if NARROW { NARROW_SHIFT } else { WIDE_SHIFT };
    let window_mask = window - 1;
    let window_pixels = window * window;
    let centre_stride = if NARROW {
        CENTRE_NARROW_STRIDE
    } else {
        CENTRE_WIDE_STRIDE
    };
    let nbr_stride = if NARROW {
        NARROW_TILE_STRIDE
    } else {
        WIDE_TILE_STRIDE
    };

    if setup.use_tile && round == 0 {
        let view = (TILE_MARGIN, TILE_MARGIN, nbr_stride);
        round_partials_direct::<NARROW>(subgroup, plane_lane, centre_tile, nbr_tile, view)
    } else {
        let floor_x = ffloor(offset_x);
        let floor_y = ffloor(offset_y);
        let fraction_x = offset_x - floor_x;
        let fraction_y = offset_y - floor_y;
        let whole_offset_x = to_i32_fast(floor_x);
        let whole_offset_y = to_i32_fast(floor_y);

        if setup.use_tile {
            let base_x = (whole_offset_x + TILE_MARGIN as i32) as u32;
            let base_y = (whole_offset_y + TILE_MARGIN as i32) as u32;
            round_partials_bilinear::<NARROW>(
                subgroup,
                plane_lane,
                centre_tile,
                nbr_tile,
                base_x,
                base_y,
                fraction_x,
                fraction_y,
            )
        } else {
            let base_x = setup.moved_x + whole_offset_x;
            let base_y = setup.moved_y + whole_offset_y;
            let mut pixel = unit;

            loop {
                let pixel_x = pixel & window_mask;
                let pixel_y = pixel >> window_shift;
                let whole_x = base_x + pixel_x as i32;
                let whole_y = base_y + pixel_y as i32;
                let sample =
                    bilinear_global(neighbour, whole_x, whole_y, fraction_x, fraction_y, setup.bounds);
                write_unchecked(nbr_tile, pixel_y * centre_stride + pixel_x, sample);
                pixel += UNITS;

                if pixel >= window_pixels {
                    break;
                }
            }

            sync_cube();

            let view = (0, 0, centre_stride);
            round_partials_direct::<NARROW>(subgroup, plane_lane, centre_tile, nbr_tile, view)
        }
    }
}

#[inline(always)]
fn strip_range<const NARROW: bool>(subgroup: u32, plane_lane: u32) -> (u32, u32, u32) {
    if NARROW {
        let half = plane_lane >> NARROW_SHIFT;
        let pixel_x = plane_lane & (LK_NARROW - 1);
        let y_count = if subgroup == 0 { 4 } else { 3 };
        let y_start = if subgroup == 0 { 1 + half * 4 } else { 9 + half * 3 };

        (pixel_x, y_start, y_count)
    } else {
        let pixel_x = plane_lane;
        let y_start = 1 + subgroup * 15;

        (pixel_x, y_start, 15)
    }
}

#[inline(always)]
fn round_partials_direct<const NARROW: bool>(
    subgroup: u32,
    plane_lane: u32,
    centre_tile: &[f32; CENTRE_TILE_PIXELS],
    nbr_tile: &[f32; NBR_TILE_PIXELS],
    view: (u32, u32, u32),
) -> LkPartials {
    let (base_x, base_y, nbr_stride) = view;
    let window = if NARROW { LK_NARROW } else { LK_WIDE };
    let centre_stride = if NARROW {
        CENTRE_NARROW_STRIDE
    } else {
        CENTRE_WIDE_STRIDE
    };
    let (pixel_x, y_start, y_count) = strip_range::<NARROW>(subgroup, plane_lane);
    let is_interior_x = pixel_x > 0 && pixel_x < window - 1;
    let nbr_col = base_x + pixel_x;

    let mut centre_row_offset = (y_start - 1) * centre_stride + pixel_x;
    let mut centre_above = read_unchecked(centre_tile, centre_row_offset);
    centre_row_offset += centre_stride;
    let mut centre_here = read_unchecked(centre_tile, centre_row_offset);

    let mut nbr_row_offset = (base_y + y_start - 1) * nbr_stride + nbr_col;
    let mut nbr_above = read_unchecked(nbr_tile, nbr_row_offset);
    nbr_row_offset += nbr_stride;
    let mut nbr_here = read_unchecked(nbr_tile, nbr_row_offset);

    let mut partials = LkPartials::ZERO;
    let mut step = 0_u32;

    loop {
        centre_row_offset += centre_stride;
        let centre_below = read_unchecked(centre_tile, centre_row_offset);
        let centre_left = plane_shuffle_up(centre_here, 1);
        let centre_right = plane_shuffle_down_f32(centre_here, 1);

        nbr_row_offset += nbr_stride;
        let nbr_below = read_unchecked(nbr_tile, nbr_row_offset);
        let nbr_left = plane_shuffle_up(nbr_here, 1);
        let nbr_right = plane_shuffle_down_f32(nbr_here, 1);

        if is_interior_x {
            let target = PixelGrad {
                here: centre_here,
                dx: centre_right - centre_left,
                dy: centre_below - centre_above,
            };
            let moving = PixelGrad {
                here: nbr_here,
                dx: nbr_right - nbr_left,
                dy: nbr_below - nbr_above,
            };
            accumulate_grad(&mut partials, target, moving);
        }

        centre_above = centre_here;
        centre_here = centre_below;
        nbr_above = nbr_here;
        nbr_here = nbr_below;
        step += 1;

        if step >= y_count {
            break;
        }
    }

    partials
}

#[expect(
    clippy::too_many_arguments,
    reason = "evaluates one bilinear Lucas-Kanade round along a contiguous vertical strip"
)]
#[inline(always)]
fn round_partials_bilinear<const NARROW: bool>(
    subgroup: u32,
    plane_lane: u32,
    centre_tile: &[f32; CENTRE_TILE_PIXELS],
    nbr_tile: &[f32; NBR_TILE_PIXELS],
    base_x: u32,
    base_y: u32,
    fraction_x: f32,
    fraction_y: f32,
) -> LkPartials {
    let window = if NARROW { LK_NARROW } else { LK_WIDE };
    let centre_stride = if NARROW {
        CENTRE_NARROW_STRIDE
    } else {
        CENTRE_WIDE_STRIDE
    };
    let nbr_stride = if NARROW {
        NARROW_TILE_STRIDE
    } else {
        WIDE_TILE_STRIDE
    };
    let (pixel_x, y_start, y_count) = strip_range::<NARROW>(subgroup, plane_lane);
    let is_interior_x = pixel_x > 0 && pixel_x < window - 1;

    let mut centre_row_offset = (y_start - 1) * centre_stride + pixel_x;
    let mut centre_above = read_unchecked(centre_tile, centre_row_offset);
    centre_row_offset += centre_stride;
    let mut centre_here = read_unchecked(centre_tile, centre_row_offset);

    let mut nbr_row_base = (base_y + y_start - 1) * nbr_stride;
    let mut x_m1 = read_bilinear_value_shuffled(nbr_tile, nbr_row_base, base_x, pixel_x, fraction_x);
    nbr_row_base += nbr_stride;
    let (mut x_0, mut dx_0) =
        read_bilinear_row_shuffled::<NARROW>(nbr_tile, nbr_row_base, base_x, pixel_x, fraction_x);
    nbr_row_base += nbr_stride;
    let (mut x_1, mut dx_1) =
        read_bilinear_row_shuffled::<NARROW>(nbr_tile, nbr_row_base, base_x, pixel_x, fraction_x);

    let mut partials = LkPartials::ZERO;
    let mut step = 0_u32;

    loop {
        centre_row_offset += centre_stride;
        let centre_below = read_unchecked(centre_tile, centre_row_offset);
        let centre_left = plane_shuffle_up(centre_here, 1);
        let centre_right = plane_shuffle_down_f32(centre_here, 1);

        nbr_row_base += nbr_stride;
        let (x_2, dx_2) =
            read_bilinear_row_shuffled::<NARROW>(nbr_tile, nbr_row_base, base_x, pixel_x, fraction_x);

        if is_interior_x {
            let target = PixelGrad {
                here: centre_here,
                dx: centre_right - centre_left,
                dy: centre_below - centre_above,
            };
            let moving_here = lerp_f32(x_0, x_1, fraction_y);
            let moving_dx = lerp_f32(dx_0, dx_1, fraction_y);
            let moving_dy = lerp_f32(x_1 - x_m1, x_2 - x_0, fraction_y);
            let moving = PixelGrad {
                here: moving_here,
                dx: moving_dx,
                dy: moving_dy,
            };
            accumulate_grad(&mut partials, target, moving);
        }

        centre_above = centre_here;
        centre_here = centre_below;
        x_m1 = x_0;
        x_0 = x_1;
        dx_0 = dx_1;
        x_1 = x_2;
        dx_1 = dx_2;
        step += 1;

        if step >= y_count {
            break;
        }
    }

    partials
}

#[expect(
    clippy::too_many_arguments,
    reason = "solves the 2x2 Lucas-Kanade normal equations and clamps the updated offset"
)]
#[inline(always)]
fn solve_step(
    offset_x: f32,
    offset_y: f32,
    total_xx: f32,
    total_yy: f32,
    total_xy: f32,
    total_rhs_x: f32,
    total_rhs_y: f32,
    ridge: f32,
    clip: f32,
) -> (f32, f32) {
    let gram_xx = total_xx + ridge;
    let gram_yy = total_yy + ridge;
    let gram_xy = total_xy;
    let cross = gram_xy * gram_xy;
    let negative_cross = -cross;
    let determinant = ffma(gram_xx, gram_yy, negative_cross);

    if determinant > 0.0 {
        let cross_y = gram_xy * total_rhs_y;
        let negative_cross_y = -cross_y;
        let numerator_x = ffma(gram_yy, total_rhs_x, negative_cross_y);
        let cross_x = gram_xy * total_rhs_x;
        let negative_cross_x = -cross_x;
        let numerator_y = ffma(gram_xx, total_rhs_y, negative_cross_x);
        let step_x = numerator_x / determinant;
        let step_y = numerator_y / determinant;
        let stepped_x = offset_x + step_x;
        let stepped_y = offset_y + step_y;
        let next_x = clamp_fast(stepped_x, -clip, clip);
        let next_y = clamp_fast(stepped_y, -clip, clip);

        (next_x, next_y)
    } else {
        (offset_x, offset_y)
    }
}

#[inline(always)]
fn clamp_coord(value: i32, last: i32) -> u32 {
    let clamped = sclamp(value, 0, last);

    clamped as u32
}

#[inline(always)]
fn read_bilinear_value_shuffled(
    tile: &[f32; NBR_TILE_PIXELS],
    row_base: u32,
    base_x: u32,
    pixel_x: u32,
    fraction_x: f32,
) -> f32 {
    let here = read_unchecked(tile, row_base + base_x + pixel_x);
    let right = plane_shuffle_down_f32(here, 1);

    lerp_f32(here, right, fraction_x)
}

#[inline(always)]
fn read_bilinear_row_shuffled<const NARROW: bool>(
    tile: &[f32; NBR_TILE_PIXELS],
    row_base: u32,
    base_x: u32,
    pixel_x: u32,
    fraction_x: f32,
) -> (f32, f32) {
    let window = if NARROW { LK_NARROW } else { LK_WIDE };
    let here = read_unchecked(tile, row_base + base_x + pixel_x);
    let left = plane_shuffle_up(here, 1);
    let right = plane_shuffle_down_f32(here, 1);
    let shuffled_far = plane_shuffle_down_f32(here, 2);
    let far = if pixel_x == window - 2 {
        read_unchecked(tile, row_base + base_x + window)
    } else {
        shuffled_far
    };
    let value = lerp_f32(here, right, fraction_x);
    let dx = lerp_f32(right - left, far - here, fraction_x);

    (value, dx)
}

#[inline(always)]
fn lerp_f32(start: f32, end: f32, fraction: f32) -> f32 {
    let span = end - start;

    ffma(span, fraction, start)
}

#[inline(always)]
fn accumulate_grad(partials: &mut LkPartials, target: PixelGrad, moving: PixelGrad) {
    let grad_x = target.dx + moving.dx;
    let grad_y = target.dy + moving.dy;
    let error = moving.here - target.here;

    partials.xx = ffma(grad_x, grad_x, partials.xx);
    partials.yy = ffma(grad_y, grad_y, partials.yy);
    partials.xy = ffma(grad_x, grad_y, partials.xy);
    partials.rhs_x = ffma(grad_x, error, partials.rhs_x);
    partials.rhs_y = ffma(grad_y, error, partials.rhs_y);
}

#[inline(always)]
fn bilinear_global(
    plane: &[f32],
    whole_x: i32,
    whole_y: i32,
    fraction_x: f32,
    fraction_y: f32,
    bounds: (u32, i32, i32),
) -> f32 {
    let (width, last_x, last_y) = bounds;
    let left = clamp_coord(whole_x, last_x);
    let right = clamp_coord(whole_x + 1, last_x);
    let top_row = clamp_coord(whole_y, last_y);
    let bottom_row = clamp_coord(whole_y + 1, last_y);
    let top = top_row * width;
    let bottom = bottom_row * width;
    let top_left = read_unchecked(plane, top + left);
    let top_right = read_unchecked(plane, top + right);
    let bottom_left = read_unchecked(plane, bottom + left);
    let bottom_right = read_unchecked(plane, bottom + right);
    let upper = lerp_f32(top_left, top_right, fraction_x);
    let lower = lerp_f32(bottom_left, bottom_right, fraction_x);

    lerp_f32(upper, lower, fraction_y)
}
