use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::STATS_V;
use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    plane_sum,
    read_unchecked,
    sclamp,
    sync_cube,
    to_i32_fast,
    udiv_unchecked,
    unroll,
    write_unchecked,
};

/// Units in one workgroup of [pass_subpixel], a power of two.
const LK_UNITS: u32 = 256;

/// Most subgroups in one workgroup, sized for 16-wide subgroups.
const MAX_SUBGROUPS: usize = 16;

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

/// Largest neighbour tile side, for [LK_WIDE].
const MAX_TILE_SIDE: u32 = LK_WIDE + TILE_PAD;

/// Largest neighbour tile sample count.
const MAX_TILE_PIXELS: usize = (MAX_TILE_SIDE * MAX_TILE_SIDE) as usize;

/// Exclusive clip ceiling above which offsets can step past the staged neighbour tile.
const TILE_CLIP_LIMIT: f32 = 2.0;

/// Bit shift of the fixed-point reciprocals used to split linear indices without integer division.
const RECIP_SHIFT: u32 = 16;

/// Fixed-point reciprocal for dividing indices below `36 * 36` by 36.
const WIDE_TILE_RECIP: u32 = 1821;

/// Fixed-point reciprocal for dividing indices below `20 * 20` by 20.
const NARROW_TILE_RECIP: u32 = 3277;

/// Fixed-point reciprocal for dividing indices below `30 * 30` by 30.
const WIDE_INNER_RECIP: u32 = 2185;

/// Fixed-point reciprocal for dividing indices below `14 * 14` by 14.
const NARROW_INNER_RECIP: u32 = 4682;

const _: () = assert!(
    LK_UNITS <= MAX_SUBGROUPS as u32 * 16,
    "subgroup partial sums fit in MAX_SUBGROUPS at 16-wide subgroups"
);
const _: () = assert!(
    LK_NARROW * LK_NARROW >= LK_UNITS,
    "every unit stages at least one sample of either window"
);
const _: () = assert!(
    LK_WIDE.is_power_of_two() && LK_NARROW.is_power_of_two(),
    "both windows divide by bit shift and mask"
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
const _: () = assert!(
    ((29 * WIDE_INNER_RECIP) >> RECIP_SHIFT) == 0
        && ((30 * WIDE_INNER_RECIP) >> RECIP_SHIFT) == 1
        && (((29 * 30 - 1) * WIDE_INNER_RECIP) >> RECIP_SHIFT) == 28
        && (((29 * 30) * WIDE_INNER_RECIP) >> RECIP_SHIFT) == 29
        && (((30 * 30 - 1) * WIDE_INNER_RECIP) >> RECIP_SHIFT) == 29,
    "WIDE_INNER_RECIP is exact over 0..900"
);
const _: () = assert!(
    ((13 * NARROW_INNER_RECIP) >> RECIP_SHIFT) == 0
        && ((14 * NARROW_INNER_RECIP) >> RECIP_SHIFT) == 1
        && (((13 * 14 - 1) * NARROW_INNER_RECIP) >> RECIP_SHIFT) == 12
        && (((13 * 14) * NARROW_INNER_RECIP) >> RECIP_SHIFT) == 13
        && (((14 * 14 - 1) * NARROW_INNER_RECIP) >> RECIP_SHIFT) == 13,
    "NARROW_INNER_RECIP is exact over 0..196"
);

/// Push constants for [pass_subpixel].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SubpixelParams {
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The Lucas-Kanade rounds each block runs.
    pub rounds: u32,
    /// The L1 gap to a neighbour's vector that puts a block on a motion edge.
    pub edge_px: u32,
    /// The furthest each round's offset reaches either side of zero.
    pub clip: f32,
    /// Fine blocks along x.
    pub blocks_x: u32,
    /// Fine blocks along y.
    pub blocks_y: u32,
    /// Non-zero when workgroups run on the stride-8 cell grid.
    pub cell_aligned: u32,
}

/// One unit's share of a round's normal equations.
#[derive(Copy, Clone)]
struct LkPartials {
    /// The squared x gradients.
    xx: f32,
    /// The squared y gradients.
    yy: f32,
    /// The products of the x and y gradients.
    xy: f32,
    /// The x gradients times the negated errors.
    rhs_x: f32,
    /// The y gradients times the negated errors.
    rhs_y: f32,
}

/// Finds each fine block's sub-pixel offset from its whole-pixel vector.
///
/// One workgroup runs per fine block when `cell_aligned` is zero, or per stride-8 cell block
/// otherwise. Each block runs `rounds` Lucas-Kanade rounds over a window centred on it,
/// [LK_NARROW] wide when any of its eight neighbours' vectors differs from its own by at least
/// `edge_px` (L1) and [LK_WIDE] wide otherwise. The neighbour window is sampled bilinearly at the
/// vector plus the offset, staging a shared tile once when `clip` stays below [TILE_CLIP_LIMIT].
///
/// Gradients are the central differences of the neighbour and centre windows, averaged, over the
/// window's interior. The normal equations carry a ridge of `(window - 2)^2 * v`. Each round's
/// offset is clipped to `clip` either side of zero, and a round whose system is singular keeps the
/// offset. Samples past the guide's edges repeat the edge.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_subpixel(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &SubpixelParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_offsets: &mut [f32],
    #[spirv(workgroup)] target: &mut [f32; 1024],
    #[spirv(workgroup)] moving: &mut [f32; 1024],
    #[spirv(workgroup)] neighbour_tile: &mut [f32; MAX_TILE_PIXELS],
    #[spirv(workgroup)] sum_xx: &mut [f32; MAX_SUBGROUPS],
    #[spirv(workgroup)] sum_yy: &mut [f32; MAX_SUBGROUPS],
    #[spirv(workgroup)] sum_xy: &mut [f32; MAX_SUBGROUPS],
    #[spirv(workgroup)] sum_rhs_x: &mut [f32; MAX_SUBGROUPS],
    #[spirv(workgroup)] sum_rhs_y: &mut [f32; MAX_SUBGROUPS],
) {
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

    let width = params.width;
    let height = params.height;
    let last_x = width as i32 - 1;
    let last_y = height as i32 - 1;
    let last_block_x = blocks_x as i32 - 1;
    let last_block_y = blocks_y as i32 - 1;
    let clip = params.clip;
    let rounds = params.rounds;

    let block_index = block_y * blocks_x + block_x;
    let own_index = block_index * 2;
    let own_x = read_unchecked(vectors, own_index);
    let own_y = read_unchecked(vectors, own_index + 1);

    let mut offset_x = 0.0_f32;
    let mut offset_y = 0.0_f32;
    if rounds > 0 {
        let mut largest = 0_u32;
        unroll!(NEIGHBOUR in 0..9 => {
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
        });

        let narrow = largest >= params.edge_px;
        let window = if narrow { LK_NARROW } else { LK_WIDE };
        let window_shift = if narrow { NARROW_SHIFT } else { WIDE_SHIFT };
        let window_mask = window - 1;
        let window_pixels = window * window;
        let tile_side = window + TILE_PAD;
        let tile_pixels = tile_side * tile_side;
        let tile_recip = if narrow {
            NARROW_TILE_RECIP
        } else {
            WIDE_TILE_RECIP
        };
        let inner_recip = if narrow {
            NARROW_INNER_RECIP
        } else {
            WIDE_INNER_RECIP
        };

        let margin = ((BLOCK - STEP) / 2) as i32;
        let pad = (window - BLOCK) as i32 / 2;
        let window_x = (block_x * STEP) as i32 - margin - pad;
        let window_y = (block_y * STEP) as i32 - margin - pad;
        let moved_x = window_x + own_x;
        let moved_y = window_y + own_y;

        // Every window holds at least [LK_UNITS] samples, so each unit stages at least one.
        let mut pixel = unit;
        loop {
            let pixel_x = (pixel & window_mask) as i32;
            let pixel_y = (pixel >> window_shift) as i32;
            let sample_x = clamp_coord(window_x + pixel_x, last_x);
            let sample_y = clamp_coord(window_y + pixel_y, last_y);
            let sample = read_unchecked(centre, sample_y * width + sample_x);
            write_unchecked(target, pixel, sample);
            pixel += LK_UNITS;

            if pixel >= window_pixels {
                break;
            }
        }

        let use_tile = clip < TILE_CLIP_LIMIT;
        if use_tile {
            let tile_origin_x = moved_x - TILE_MARGIN as i32;
            let tile_origin_y = moved_y - TILE_MARGIN as i32;
            let mut tile_index = unit;
            loop {
                let tile_y = (tile_index * tile_recip) >> RECIP_SHIFT;
                let tile_x = tile_index - tile_y * tile_side;
                let sample_x = clamp_coord(tile_origin_x + tile_x as i32, last_x);
                let sample_y = clamp_coord(tile_origin_y + tile_y as i32, last_y);
                let sample = read_unchecked(neighbour, sample_y * width + sample_x);
                write_unchecked(neighbour_tile, tile_index, sample);
                tile_index += LK_UNITS;

                if tile_index >= tile_pixels {
                    break;
                }
            }
        }

        sync_cube();

        let v = read_unchecked(guide_stats, STATS_V);
        let inner = window - 2;
        let inner_pixels = inner * inner;
        let ridge = inner_pixels as f32 * v;
        let raw_planes = udiv_unchecked(LK_UNITS, plane_dim);
        let planes = raw_planes.max(1);
        let subgroup = udiv_unchecked(unit, plane_dim);

        let mut round = 0;
        loop {
            let floor_x = ffloor(offset_x);
            let floor_y = ffloor(offset_y);
            let fraction_x = offset_x - floor_x;
            let fraction_y = offset_y - floor_y;
            let whole_offset_x = to_i32_fast(floor_x);
            let whole_offset_y = to_i32_fast(floor_y);

            if use_tile {
                let tile_base_x = (whole_offset_x + TILE_MARGIN as i32) as u32;
                let tile_base_y = (whole_offset_y + TILE_MARGIN as i32) as u32;
                let mut pixel = unit;
                loop {
                    let pixel_x = pixel & window_mask;
                    let pixel_y = pixel >> window_shift;
                    let sample = bilinear_tile(
                        neighbour_tile,
                        tile_side,
                        tile_base_x + pixel_x,
                        tile_base_y + pixel_y,
                        fraction_x,
                        fraction_y,
                    );
                    write_unchecked(moving, pixel, sample);
                    pixel += LK_UNITS;

                    if pixel >= window_pixels {
                        break;
                    }
                }
            } else {
                let base_x = moved_x + whole_offset_x;
                let base_y = moved_y + whole_offset_y;
                let mut pixel = unit;
                loop {
                    let whole_x = base_x + (pixel & window_mask) as i32;
                    let whole_y = base_y + (pixel >> window_shift) as i32;
                    let sample = bilinear_global(
                        neighbour, whole_x, whole_y, fraction_x, fraction_y, width, last_x, last_y,
                    );
                    write_unchecked(moving, pixel, sample);
                    pixel += LK_UNITS;

                    if pixel >= window_pixels {
                        break;
                    }
                }
            }

            sync_cube();

            let partials = round_partials(unit, target, moving, window, inner_recip);
            let plane_xx = plane_sum(partials.xx);
            let plane_yy = plane_sum(partials.yy);
            let plane_xy = plane_sum(partials.xy);
            let plane_rhs_x = plane_sum(partials.rhs_x);
            let plane_rhs_y = plane_sum(partials.rhs_y);

            if plane_lane == 0 {
                write_unchecked(sum_xx, subgroup, plane_xx);
                write_unchecked(sum_yy, subgroup, plane_yy);
                write_unchecked(sum_xy, subgroup, plane_xy);
                write_unchecked(sum_rhs_x, subgroup, plane_rhs_x);
                write_unchecked(sum_rhs_y, subgroup, plane_rhs_y);
            }

            sync_cube();

            let mut total_xx = 0.0_f32;
            let mut total_yy = 0.0_f32;
            let mut total_xy = 0.0_f32;
            let mut total_rhs_x = 0.0_f32;
            let mut total_rhs_y = 0.0_f32;
            let mut plane_index = 0_u32;
            loop {
                total_xx += read_unchecked(sum_xx, plane_index);
                total_yy += read_unchecked(sum_yy, plane_index);
                total_xy += read_unchecked(sum_xy, plane_index);
                total_rhs_x += read_unchecked(sum_rhs_x, plane_index);
                total_rhs_y += read_unchecked(sum_rhs_y, plane_index);
                plane_index += 1;

                if plane_index >= planes {
                    break;
                }
            }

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
                offset_x = clamp_fast(stepped_x, -clip, clip);
                offset_y = clamp_fast(stepped_y, -clip, clip);
            }

            round += 1;

            if round >= rounds {
                break;
            }
        }
    }

    if unit == 0 {
        write_unchecked(out_offsets, own_index, offset_x);
        write_unchecked(out_offsets, own_index + 1, offset_y);
    }
}

/// Clamps `value` to a coordinate between 0 and `last`.
#[inline(always)]
fn clamp_coord(value: i32, last: i32) -> u32 {
    let clamped = sclamp(value, 0, last);

    clamped as u32
}

/// One unit's share of a round's normal equations, over the window interior's pixels from `unit`
/// on.
#[inline(always)]
fn round_partials(
    unit: u32,
    target: &[f32; 1024],
    moving: &[f32; 1024],
    window: u32,
    inner_recip: u32,
) -> LkPartials {
    let inner = window - 2;
    let inner_pixels = inner * inner;
    let row = window;

    let mut partials = LkPartials {
        xx: 0.0,
        yy: 0.0,
        xy: 0.0,
        rhs_x: 0.0,
        rhs_y: 0.0,
    };
    let mut interior = unit;
    if interior < inner_pixels {
        loop {
            let inner_y = (interior * inner_recip) >> RECIP_SHIFT;
            let inner_x = interior - inner_y * inner;
            let pixel_x = inner_x + 1;
            let pixel_y = inner_y + 1;
            let index = pixel_y * window + pixel_x;
            let moving_right = read_unchecked(moving, index + 1);
            let moving_left = read_unchecked(moving, index - 1);
            let target_right = read_unchecked(target, index + 1);
            let target_left = read_unchecked(target, index - 1);
            let moving_below = read_unchecked(moving, index + row);
            let moving_above = read_unchecked(moving, index - row);
            let target_below = read_unchecked(target, index + row);
            let target_above = read_unchecked(target, index - row);
            let moving_here = read_unchecked(moving, index);
            let target_here = read_unchecked(target, index);

            let moving_dx = moving_right - moving_left;
            let target_dx = target_right - target_left;
            let target_x = target_dx * 0.5;
            let moving_dy = moving_below - moving_above;
            let target_dy = target_below - target_above;
            let target_y = target_dy * 0.5;

            // Each gradient takes the moving window's half difference in one fused step.
            let summed_x = ffma(moving_dx, 0.5, target_x);
            let summed_y = ffma(moving_dy, 0.5, target_y);
            let gradient_x = summed_x * 0.5;
            let gradient_y = summed_y * 0.5;
            let error = moving_here - target_here;
            let negative_x = -gradient_x;
            let negative_y = -gradient_y;

            partials.xx = ffma(gradient_x, gradient_x, partials.xx);
            partials.yy = ffma(gradient_y, gradient_y, partials.yy);
            partials.xy = ffma(gradient_x, gradient_y, partials.xy);
            partials.rhs_x = ffma(negative_x, error, partials.rhs_x);
            partials.rhs_y = ffma(negative_y, error, partials.rhs_y);
            interior += LK_UNITS;

            if interior >= inner_pixels {
                break;
            }
        }
    }

    partials
}

/// Bilinearly interpolates `tile` at `(tile_x, tile_y)` plus a fractional offset.
#[inline(always)]
fn bilinear_tile(
    tile: &[f32; MAX_TILE_PIXELS],
    tile_side: u32,
    tile_x: u32,
    tile_y: u32,
    fraction_x: f32,
    fraction_y: f32,
) -> f32 {
    let top = tile_y * tile_side + tile_x;
    let bottom = top + tile_side;
    let top_left = read_unchecked(tile, top);
    let top_right = read_unchecked(tile, top + 1);
    let bottom_left = read_unchecked(tile, bottom);
    let bottom_right = read_unchecked(tile, bottom + 1);
    let upper_span = top_right - top_left;
    let upper = ffma(upper_span, fraction_x, top_left);
    let lower_span = bottom_right - bottom_left;
    let lower = ffma(lower_span, fraction_x, bottom_left);
    let vertical_span = lower - upper;

    ffma(vertical_span, fraction_y, upper)
}

/// The sample of `plane` at a whole pixel plus a fraction, interpolated bilinearly and clamped to
/// the plane.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "holds the plane, coordinates, fractions and precomputed bounds"
)]
fn bilinear_global(
    plane: &[f32],
    whole_x: i32,
    whole_y: i32,
    fraction_x: f32,
    fraction_y: f32,
    width: u32,
    last_x: i32,
    last_y: i32,
) -> f32 {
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
    let upper_span = top_right - top_left;
    let upper = ffma(upper_span, fraction_x, top_left);
    let lower_span = bottom_right - bottom_left;
    let lower = ffma(lower_span, fraction_x, bottom_left);
    let vertical_span = lower - upper;

    ffma(vertical_span, fraction_y, upper)
}
