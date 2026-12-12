use super::centre::{SearchCursor, SearchShape, WALK_UNIFORM, pin_self_match};
use super::distance::Search;
use super::grain_distance::grain_corrected_distance;
use super::group::{clamp_top_left, pack_pos_t};
use super::plane_ops::{shift_insert8, shift_insert8_cached};
use super::search::load_reference_column;
use super::{BASELINE_GROUPS, PATCH_SIZE, STEP, UNFILLED_DISTANCE};
use crate::helpers::{
    plane_any,
    plane_shuffle,
    plane_shuffle_xor,
    read_unchecked,
    sync_cube,
    write_unchecked,
};

/// Unique pixel columns spanned by eight horizontal references four pixels apart.
pub const STRIP_COLUMNS: u32 = (BASELINE_GROUPS - 1) * STEP + PATCH_SIZE;

/// Four-column quads spanning [STRIP_COLUMNS].
pub const STRIP_QUADS: u32 = STRIP_COLUMNS / STEP;

/// Double-buffered quad-sum floats shared across one workgroup.
pub const STRIP_QUAD_BUF_FLOATS: usize = (STRIP_QUADS * 2) as usize;

const _: () = assert!(
    STRIP_COLUMNS == 36 && STRIP_QUADS == 9 && STRIP_QUAD_BUF_FLOATS == 18,
    "strip_shared assumes 8 groups of 8x8 patches at step 4"
);

/// Whether every reference in workgroup `group_x` lies inside the horizontal interior strip.
///
/// The result is uniform across all 64 lanes of the workgroup.
#[inline(always)]
pub fn is_interior_strip(group_x: u32, spatial_radius: u32, width: u32) -> bool {
    let max_x = width - PATCH_SIZE;
    let x0 = group_x * BASELINE_GROUPS * STEP;
    let last_group_x = (group_x * BASELINE_GROUPS + (BASELINE_GROUPS - 1)) * STEP;

    (x0 >= spatial_radius) & (x0 + STRIP_COLUMNS + spatial_radius <= width) & (last_group_x <= max_x)
}

/// Scores the centre search window for eight horizontal references by sharing 36 unique column
/// partials through a double-buffered 72-byte workgroup array.
///
/// Every lane of the 64-thread workgroup must enter together when [is_interior_strip] holds.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, search cursor or frame geometry"
)]
pub fn strip_shared_centre_search<S: Search, const C: u32>(
    ring: &[f32],
    search_ring: &[S::Elem],
    quad_buf: &mut [f32; STRIP_QUAD_BUF_FLOATS],
    autocov: &[f32],
    x0: u32,
    group: u32,
    cursor: &SearchCursor,
    best_d: &mut f32,
    best_pos: &mut u32,
    shape: SearchShape,
) -> u32 {
    let thread_id = cursor.local_id;
    let active_col = thread_id < STRIP_COLUMNS;
    let quad_id = thread_id / STEP;
    let quad_leader = (thread_id & 3) == 0;

    let mut strip_current = [0.0_f32; 16];
    if active_col {
        strip_current = load_reference_column::<C>(
            ring,
            x0,
            cursor.ry,
            cursor.centre_slot,
            thread_id,
            shape.width,
            shape.height,
        );
    }
    let strip_reference = S::pack::<C>(&strip_current);

    let max_y = shape.height - PATCH_SIZE;
    let radius_i32 = shape.spatial_radius as i32;
    let top = clamp_top_left(cursor.ry as i32 - radius_i32, max_y);
    let bottom = clamp_top_left(cursor.ry as i32 + radius_i32, max_y);
    let span = 2 * shape.spatial_radius + 1;
    let uniform = shape.walk == WALK_UNIFORM;

    let mut worst = UNFILLED_DISTANCE;
    let mut iter = 0_u32;
    let mut candidate_y = top;

    if candidate_y <= bottom {
        loop {
            let dy = candidate_y as i32 - cursor.ry as i32;
            let mut dx_step = 0_u32;

            if dx_step < span {
                loop {
                    let dx = dx_step as i32 - radius_i32;
                    let bank = (iter & 1) * STRIP_QUADS;
                    let cand_x0 = (x0 as i32 + dx) as u32;

                    let mut partial = 0.0_f32;
                    if active_col {
                        partial = S::partial::<C>(
                            ring,
                            search_ring,
                            &strip_current,
                            &strip_reference,
                            cand_x0,
                            candidate_y,
                            cursor.centre_slot,
                            thread_id,
                            shape.width,
                            shape.height,
                        );
                    }

                    let xor1 = plane_shuffle_xor(partial, 1);
                    let pair_sum = partial + xor1;
                    let xor2 = plane_shuffle_xor(pair_sum, 2);
                    let quad_sum = pair_sum + xor2;

                    if active_col & quad_leader {
                        write_unchecked(quad_buf, bank + quad_id, quad_sum);
                    }
                    sync_cube();

                    let quad_low = read_unchecked(quad_buf, bank + group);
                    let quad_high = read_unchecked(quad_buf, bank + group + 1);
                    let scored = (quad_low + quad_high) * cursor.scale;

                    let corrected = if shape.grain_matching {
                        grain_corrected_distance(
                            scored,
                            dx,
                            dy,
                            autocov,
                            cursor.grain_unit,
                            cursor.grain_zero,
                        )
                    } else {
                        scored
                    };

                    let candidate_x = (cursor.rx as i32 + dx) as u32;
                    let dist =
                        pin_self_match(corrected, true, candidate_x, candidate_y, cursor.rx, cursor.ry);

                    if uniform {
                        let beats = dist < worst;
                        if plane_any(beats) {
                            let packed = pack_pos_t(candidate_x, candidate_y, 0);
                            shift_insert8(best_d, best_pos, dist, packed, cursor.sub);
                            worst = plane_shuffle(*best_d, cursor.base + 7);
                        }
                    } else {
                        let packed = pack_pos_t(candidate_x, candidate_y, 0);
                        shift_insert8_cached(
                            best_d,
                            best_pos,
                            &mut worst,
                            dist,
                            packed,
                            cursor.sub,
                            cursor.base,
                        );
                    }

                    iter += 1;
                    dx_step += 1;
                    if dx_step >= span {
                        break;
                    }
                }
            }

            candidate_y += 1;
            if candidate_y > bottom {
                break;
            }
        }
    }

    let rect_h = bottom - top + 1;
    span * rect_h
}
