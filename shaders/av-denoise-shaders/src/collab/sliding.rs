use super::centre::{SearchCursor, SearchRect, SearchShape, pin_self_match};
use super::distance::Search;
use super::grain_distance::{
    centre_grain_column,
    centre_grain_distance,
    fill_step_rows,
    step_grain_distance,
};
use super::group::pack_pos_t;
use super::plane_ops::{
    plane_ssd_reduce8,
    ranks_before,
    shift_insert8_ordered,
    shift_insert8_ordered_cached,
};
use super::{GROUP_LANES, PATCH_SIZE, UNFILLED_DISTANCE};
use crate::helpers::{plane_any, plane_shuffle, plane_shuffle_u32, unroll};

/// The scaled distance from the reference to the candidate whose eight rows `window` holds.
#[inline(always)]
fn window_distance<S: Search, const C: u32>(
    window: &[[S::Elem; 2]; 8],
    current: &[f32; 16],
    reference: &S::Reference,
    scale: f32,
) -> f32 {
    let partial = S::window_partial::<C>(window, current, reference);
    let distance = plane_ssd_reduce8(partial);

    distance * scale
}

/// Moves `window` down one row, dropping row 0 and appending `next`.
#[inline(always)]
fn slide_window<T: Copy>(window: &mut [[T; 2]; 8], next: [T; 2]) {
    unroll!(R in 0..7 => {
        window[R as usize] = window[(R + 1) as usize];
    });

    window[7] = next;
}

/// Fills `window` with the eight rows of the candidate column starting at `top`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or frame dimension"
)]
fn fill_window<S: Search, const C: u32>(
    window: &mut [[S::Elem; 2]; 8],
    ring: &[f32],
    search_ring: &[S::Elem],
    column: u32,
    top: u32,
    slot: u32,
    width: u32,
    height: u32,
) {
    unroll!(R in 0..8 => {
        window[R as usize] = S::read_pixel::<C>(ring, search_ring, column, top + R, slot, width, height);
    });
}

/// Walks the centre search rectangle column by column, keeping eight rows in registers.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or search shape"
)]
pub fn sliding_centre_walk<S: Search, const C: u32, const GROUPS: u32, const GRAIN: usize>(
    ring: &[f32],
    search_ring: &[S::Elem],
    grain_rows: &mut [f32; GRAIN],
    current: &[f32; 16],
    reference: &S::Reference,
    autocov: &[f32],
    rect: &SearchRect,
    cursor: &SearchCursor,
    best_d: &mut f32,
    best_pos: &mut u32,
    uniform: bool,
    shape: SearchShape,
) {
    if uniform {
        uniform_sliding_walk::<S, C, GROUPS, GRAIN>(
            ring,
            search_ring,
            grain_rows,
            current,
            reference,
            autocov,
            rect,
            cursor,
            best_d,
            best_pos,
            shape,
        );
    } else {
        clipped_sliding_walk::<S, C>(
            ring,
            search_ring,
            current,
            reference,
            autocov,
            rect,
            cursor,
            best_d,
            best_pos,
            shape,
        );
    }
}

/// Walks the clipped rectangle column by column, leaving each column at the bottom.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or search shape"
)]
fn clipped_sliding_walk<S: Search, const C: u32>(
    ring: &[f32],
    search_ring: &[S::Elem],
    current: &[f32; 16],
    reference: &S::Reference,
    autocov: &[f32],
    rect: &SearchRect,
    cursor: &SearchCursor,
    best_d: &mut f32,
    best_pos: &mut u32,
    shape: SearchShape,
) {
    let last_row = shape.height - 1;
    let grain_cursor = cursor.grain();
    let mut worst_d = UNFILLED_DISTANCE;
    let mut worst_pos = 0_u32;
    let mut window = [[S::Elem::default(); 2]; 8];
    let mut candidate_x = rect.left;

    if candidate_x <= rect.right {
        loop {
            let column = candidate_x + cursor.sub;
            fill_window::<S, C>(
                &mut window,
                ring,
                search_ring,
                column,
                rect.top,
                cursor.centre_slot,
                shape.width,
                shape.height,
            );

            let mut candidate_y = rect.top;

            if candidate_y <= rect.bottom {
                loop {
                    let scored = window_distance::<S, C>(&window, current, reference, cursor.scale);
                    let corrected = centre_grain_distance(
                        scored,
                        candidate_x,
                        candidate_y,
                        grain_cursor,
                        autocov,
                        shape.grain_matching,
                    );
                    let dist =
                        pin_self_match(corrected, true, candidate_x, candidate_y, cursor.rx, cursor.ry);
                    let packed = pack_pos_t(candidate_x, candidate_y, 0);
                    shift_insert8_ordered_cached(
                        best_d,
                        best_pos,
                        &mut worst_d,
                        &mut worst_pos,
                        dist,
                        packed,
                        cursor.sub,
                        cursor.base,
                    );

                    candidate_y += 1;
                    if candidate_y > rect.bottom {
                        break;
                    }

                    let wanted_row = candidate_y + PATCH_SIZE - 1;
                    let next_row = wanted_row.min(last_row);
                    let next = S::read_pixel::<C>(
                        ring,
                        search_ring,
                        column,
                        next_row,
                        cursor.centre_slot,
                        shape.width,
                        shape.height,
                    );
                    slide_window(&mut window, next);
                }
            }

            candidate_x += 1;
            if candidate_x > rect.right {
                break;
            }
        }
    }
}

/// Walks the full `2 * spatial_radius + 1` span column by column and masks out-of-bounds turns.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or search shape"
)]
fn uniform_sliding_walk<S: Search, const C: u32, const GROUPS: u32, const GRAIN: usize>(
    ring: &[f32],
    search_ring: &[S::Elem],
    grain_rows: &mut [f32; GRAIN],
    current: &[f32; 16],
    reference: &S::Reference,
    autocov: &[f32],
    rect: &SearchRect,
    cursor: &SearchCursor,
    best_d: &mut f32,
    best_pos: &mut u32,
    shape: SearchShape,
) {
    let span = 2 * shape.spatial_radius + 1;
    let last_row = shape.height - 1;
    let grain_cursor = cursor.grain();
    let workgroup_threads = GROUPS * GROUP_LANES;
    let mut worst_d = UNFILLED_DISTANCE;
    let mut worst_pos = 0_u32;
    let mut window = [[S::Elem::default(); 2]; 8];

    fill_step_rows(
        grain_rows,
        rect.top,
        rect.bottom,
        cursor.ry,
        autocov,
        shape.spatial_radius,
        shape.grain_matching,
        cursor.local_id,
        workgroup_threads,
    );

    let mut dx = 0_u32;

    if dx < span {
        loop {
            let wanted_x = rect.left + dx;
            let column_live = wanted_x <= rect.right;

            if plane_any(column_live) {
                let candidate_x = wanted_x.min(rect.right);
                let column = candidate_x + cursor.sub;
                fill_window::<S, C>(
                    &mut window,
                    ring,
                    search_ring,
                    column,
                    rect.top,
                    cursor.centre_slot,
                    shape.width,
                    shape.height,
                );

                let grain = centre_grain_column(candidate_x, grain_cursor);
                let mut dy = 0_u32;

                if dy < span {
                    loop {
                        let wanted_y = rect.top + dy;
                        let live_pos = column_live & (wanted_y <= rect.bottom);

                        if plane_any(live_pos) {
                            let candidate_y = wanted_y.min(rect.bottom);
                            let scored = window_distance::<S, C>(&window, current, reference, cursor.scale);
                            let corrected = step_grain_distance(
                                scored,
                                grain,
                                grain_rows,
                                cursor.grain_zero,
                                dy,
                                shape.grain_matching,
                            );
                            let masked = if live_pos { corrected } else { UNFILLED_DISTANCE };
                            let dist = pin_self_match(
                                masked,
                                live_pos,
                                candidate_x,
                                candidate_y,
                                cursor.rx,
                                cursor.ry,
                            );
                            let packed = pack_pos_t(candidate_x, candidate_y, 0);
                            let places = ranks_before(dist, packed, worst_d, worst_pos);

                            if plane_any(places) {
                                shift_insert8_ordered(best_d, best_pos, dist, packed, cursor.sub);
                                worst_d = plane_shuffle(*best_d, cursor.base + 7);
                                worst_pos = plane_shuffle_u32(*best_pos, cursor.base + 7);
                            }
                        }

                        dy += 1;
                        if dy >= span {
                            break;
                        }

                        let wanted_row = wanted_y + PATCH_SIZE;
                        let next_row = wanted_row.min(last_row);
                        let next = S::read_pixel::<C>(
                            ring,
                            search_ring,
                            column,
                            next_row,
                            cursor.centre_slot,
                            shape.width,
                            shape.height,
                        );
                        slide_window(&mut window, next);
                    }
                }
            }

            dx += 1;
            if dx >= span {
                break;
            }
        }
    }
}
