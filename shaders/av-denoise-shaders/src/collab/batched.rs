use super::UNFILLED_DISTANCE;
use super::centre::{SearchCursor, SearchRect, SearchShape, centre_partial, pin_self_match};
use super::distance::Search;
use super::grain_distance::centre_grain_distance;
use super::group::pack_pos_t;
use super::plane_ops::{group_any, scatter_sums8, shift_insert8};
use crate::helpers::{plane_any, plane_shuffle, plane_shuffle_u32, udiv_unchecked, unroll, urem_unchecked};

/// Candidates scored per batch, one per lane of an 8-lane group.
const BATCH: u32 = 8;

/// Walks the centre rectangle 8 candidates at a time and keeps the best eight positions.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or search shape"
)]
pub fn batched_centre_walk<
    S: Search,
    const C: u32,
    const GROUPS: u32,
    const TILE: usize,
    const TILED: bool,
>(
    ring: &[f32],
    search_ring: &[S::Elem],
    tile: &[S::Elem; TILE],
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
    let span = 2 * shape.spatial_radius + 1;
    let rect_width = rect.right - rect.left + 1;
    let rect_height = rect.bottom - rect.top + 1;
    let rect_count = rect_width * rect_height;

    let walk_width = if uniform { span } else { rect_width };
    let walk_count = if uniform { span * span } else { rect_count };
    let batches = walk_count.div_ceil(BATCH);

    let mut worst = UNFILLED_DISTANCE;
    let mut batch = 0_u32;

    if batch < batches {
        loop {
            let first = batch * BATCH;
            let own_index = first + cursor.sub;
            let own_col = urem_unchecked(own_index, walk_width);
            let own_row = udiv_unchecked(own_index, walk_width);
            let own_x = rect.left + own_col;
            let own_y = rect.top + own_row;
            let own_live = (own_index < walk_count) & (own_x <= rect.right) & (own_y <= rect.bottom);

            let needed = if uniform { plane_any(own_live) } else { true };

            if needed {
                score_batch::<S, C, GROUPS, TILE, TILED>(
                    ring,
                    search_ring,
                    tile,
                    current,
                    reference,
                    autocov,
                    rect,
                    cursor,
                    best_d,
                    best_pos,
                    &mut worst,
                    first,
                    walk_width,
                    own_x,
                    own_y,
                    own_live,
                    uniform,
                    shape,
                );
            }

            batch += 1;
            if batch >= batches {
                break;
            }
        }
    }
}

/// Scores the 8-candidate batch starting at `first` and inserts its totals in walk order.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or batch state"
)]
fn score_batch<S: Search, const C: u32, const GROUPS: u32, const TILE: usize, const TILED: bool>(
    ring: &[f32],
    search_ring: &[S::Elem],
    tile: &[S::Elem; TILE],
    current: &[f32; 16],
    reference: &S::Reference,
    autocov: &[f32],
    rect: &SearchRect,
    cursor: &SearchCursor,
    best_d: &mut f32,
    best_pos: &mut u32,
    worst: &mut f32,
    first: u32,
    walk_width: u32,
    own_x: u32,
    own_y: u32,
    own_live: bool,
    uniform: bool,
    shape: SearchShape,
) {
    let mut partials = [0.0_f32; 8];
    let mut cur_x = urem_unchecked(first, walk_width);
    let mut cur_y = udiv_unchecked(first, walk_width);

    unroll!(K in 0..8 => {
        if K != 0 {
            cur_x += 1;
            if cur_x == walk_width {
                cur_x = 0;
                cur_y += 1;
            }
        }

        let wanted_x = rect.left + cur_x;
        let wanted_y = rect.top + cur_y;
        let candidate_x = wanted_x.min(rect.right);
        let candidate_y = wanted_y.min(rect.bottom);
        partials[K as usize] = centre_partial::<S, C, GROUPS, TILE, TILED>(
            ring,
            search_ring,
            tile,
            current,
            reference,
            candidate_x,
            candidate_y,
            cursor,
            shape,
        );
    });

    let total = scatter_sums8(&partials, cursor.sub);
    let candidate_x = own_x.min(rect.right);
    let candidate_y = own_y.min(rect.bottom);
    let scored = total * cursor.scale;
    let grain_cursor = cursor.grain();
    let corrected = centre_grain_distance(
        scored,
        candidate_x,
        candidate_y,
        grain_cursor,
        autocov,
        shape.grain_matching,
    );
    let masked = if own_live { corrected } else { UNFILLED_DISTANCE };
    let dist = pin_self_match(masked, own_live, candidate_x, candidate_y, cursor.rx, cursor.ry);

    let packed = pack_pos_t(candidate_x, candidate_y, 0);
    let beats = dist < *worst;
    let voted = if uniform {
        plane_any(beats)
    } else {
        group_any(beats)
    };

    if voted {
        unroll!(K in 0..8 => {
            let candidate_d = plane_shuffle(dist, cursor.base + K);
            let candidate_pos = plane_shuffle_u32(packed, cursor.base + K);
            shift_insert8(best_d, best_pos, candidate_d, candidate_pos, cursor.sub);
        });

        *worst = plane_shuffle(*best_d, cursor.base + 7);
    }
}
