use super::batched::batched_centre_walk;
use super::distance::Search;
use super::grain_distance::{GrainCursor, centre_grain_distance};
use super::group::{clamp_top_left, pack_pos_t};
use super::plane_ops::{plane_ssd_reduce8, shift_insert8, shift_insert8_cached};
use super::sliding::sliding_centre_walk;
use super::tile::tile_partial;
use super::{PATCH_SIZE, STEP, UNFILLED_DISTANCE};
use crate::helpers::{plane_any, plane_shuffle};

/// Spec-constant code for [Walk::Clipped].
pub const WALK_CLIPPED: u32 = 0;

/// Spec-constant code for [Walk::Uniform].
pub const WALK_UNIFORM: u32 = 1;

/// Spec-constant code for [Centre::Global].
pub const CENTRE_GLOBAL: u32 = 0;

/// Spec-constant code for [Centre::Tiled].
pub const CENTRE_TILED: u32 = 1;

/// Spec-constant code for [Centre::Sliding].
pub const CENTRE_SLIDING: u32 = 2;

/// The candidate rectangle of one reference's centre search, clipped to the frame.
#[derive(Clone, Copy)]
pub struct SearchRect {
    /// Leftmost valid candidate x coordinate.
    pub left: u32,
    /// Rightmost valid candidate x coordinate.
    pub right: u32,
    /// Topmost valid candidate y coordinate.
    pub top: u32,
    /// Bottommost valid candidate y coordinate.
    pub bottom: u32,
}

/// Frame dimensions and search flags carried through the centre search helpers.
#[derive(Clone, Copy)]
pub struct SearchShape {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Centre search half-width in pixels.
    pub spatial_radius: u32,
    /// Walk encoding (`WALK_CLIPPED` or `WALK_UNIFORM`).
    pub walk: u32,
    /// Centre encoding (`CENTRE_GLOBAL`, `CENTRE_TILED` or `CENTRE_SLIDING`).
    pub centre: u32,
    /// Whether the centre walk batches 8 candidates per shuffle round.
    pub batched: bool,
    /// Whether grain matching adjusts centre candidate distances.
    pub grain_matching: bool,
}

/// One lane's position and constants in its group's centre search.
#[derive(Clone, Copy)]
pub struct SearchCursor {
    /// Reference patch top-left x coordinate.
    pub rx: u32,
    /// Reference patch top-left y coordinate.
    pub ry: u32,
    /// Workgroup centre tile top-left x coordinate.
    pub tile_x0: u32,
    /// Workgroup centre tile top-left y coordinate.
    pub tile_y0: u32,
    /// Ring slot holding the centre frame.
    pub centre_slot: u32,
    /// Lane index within its 8-lane group (`0..8`).
    pub sub: u32,
    /// First subgroup lane of this lane's 8-lane group.
    pub base: u32,
    /// Channel distance scale (3.0 luma, 1.5 chroma).
    pub scale: f32,
    /// Grain share per unit autocovariance.
    pub grain_unit: f32,
    /// Grain share at lag 0.
    pub grain_zero: f32,
    /// Local thread index within the workgroup.
    pub local_id: u32,
}

impl SearchCursor {
    /// Extracts the grain matching cursor fields.
    #[inline(always)]
    pub fn grain(&self) -> GrainCursor {
        GrainCursor {
            rx: self.rx,
            ry: self.ry,
            grain_unit: self.grain_unit,
            grain_zero: self.grain_zero,
        }
    }
}

/// Width in pixels of the centre tile for `groups` references `STEP` apart.
#[inline(always)]
pub fn tile_width(groups: u32, spatial_radius: u32) -> u32 {
    (groups - 1) * STEP + 2 * spatial_radius + PATCH_SIZE
}

/// Height in pixels of the centre tile.
#[inline(always)]
pub fn tile_height(spatial_radius: u32) -> u32 {
    2 * spatial_radius + PATCH_SIZE
}

/// Swaps `dist` for `-1e38` when `live` and the candidate is the reference itself.
#[inline(always)]
pub fn pin_self_match(dist: f32, live: bool, candidate_x: u32, candidate_y: u32, rx: u32, ry: u32) -> f32 {
    let is_self = live & (candidate_x == rx) & (candidate_y == ry);
    if is_self { -1.0e38_f32 } else { dist }
}

/// One lane's share of the distance to the centre candidate at `(x, y)`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or search shape"
)]
pub fn centre_partial<S: Search, const C: u32, const GROUPS: u32, const TILE: usize, const TILED: bool>(
    ring: &[f32],
    search_ring: &[S::Elem],
    tile: &[S::Elem; TILE],
    current: &[f32; 16],
    reference: &S::Reference,
    x: u32,
    y: u32,
    cursor: &SearchCursor,
    shape: SearchShape,
) -> f32 {
    if TILED {
        let tile_w = tile_width(GROUPS, shape.spatial_radius);
        let column = x - cursor.tile_x0 + cursor.sub;
        let row = y - cursor.tile_y0;
        tile_partial::<S, C, TILE>(tile, current, reference, column, row, tile_w)
    } else {
        S::partial::<C>(
            ring,
            search_ring,
            current,
            reference,
            x,
            y,
            cursor.centre_slot,
            cursor.sub,
            shape.width,
            shape.height,
        )
    }
}

/// The scaled distance to the centre candidate at `(x, y)`, reduced across the 8-lane group.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or search shape"
)]
pub fn centre_distance<S: Search, const C: u32, const GROUPS: u32, const TILE: usize, const TILED: bool>(
    ring: &[f32],
    search_ring: &[S::Elem],
    tile: &[S::Elem; TILE],
    current: &[f32; 16],
    reference: &S::Reference,
    x: u32,
    y: u32,
    cursor: &SearchCursor,
    shape: SearchShape,
) -> f32 {
    let partial = centre_partial::<S, C, GROUPS, TILE, TILED>(
        ring,
        search_ring,
        tile,
        current,
        reference,
        x,
        y,
        cursor,
        shape,
    );
    let distance = plane_ssd_reduce8(partial);

    distance * cursor.scale
}

/// Scores the centre frame's `spatial_radius` rectangle and keeps the best eight positions in
/// ascending order, returning the number of positions in the clipped rectangle.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or search shape"
)]
pub fn centre_search<
    S: Search,
    const C: u32,
    const GROUPS: u32,
    const TILE: usize,
    const GRAIN: usize,
    const TILED: bool,
>(
    ring: &[f32],
    search_ring: &[S::Elem],
    tile: &[S::Elem; TILE],
    grain_rows: &mut [f32; GRAIN],
    current: &[f32; 16],
    autocov: &[f32],
    cursor: &SearchCursor,
    best_d: &mut f32,
    best_pos: &mut u32,
    shape: SearchShape,
) -> u32 {
    let max_x = shape.width - PATCH_SIZE;
    let max_y = shape.height - PATCH_SIZE;
    let reference = S::pack::<C>(current);
    let radius_i32 = shape.spatial_radius as i32;

    let left = clamp_top_left(cursor.rx as i32 - radius_i32, max_x);
    let right = clamp_top_left(cursor.rx as i32 + radius_i32, max_x);
    let top = clamp_top_left(cursor.ry as i32 - radius_i32, max_y);
    let bottom = clamp_top_left(cursor.ry as i32 + radius_i32, max_y);
    let rect = SearchRect {
        left,
        right,
        top,
        bottom,
    };

    let uniform = shape.walk == WALK_UNIFORM;

    if !TILED && shape.centre == CENTRE_SLIDING {
        sliding_centre_walk::<S, C, GROUPS, GRAIN>(
            ring,
            search_ring,
            grain_rows,
            current,
            &reference,
            autocov,
            &rect,
            cursor,
            best_d,
            best_pos,
            uniform,
            shape,
        );
    } else if shape.batched {
        batched_centre_walk::<S, C, GROUPS, TILE, TILED>(
            ring,
            search_ring,
            tile,
            current,
            &reference,
            autocov,
            &rect,
            cursor,
            best_d,
            best_pos,
            uniform,
            shape,
        );
    } else if uniform {
        uniform_centre_walk::<S, C, GROUPS, TILE, TILED>(
            ring,
            search_ring,
            tile,
            current,
            &reference,
            autocov,
            &rect,
            cursor,
            best_d,
            best_pos,
            shape,
        );
    } else {
        clipped_centre_walk::<S, C, GROUPS, TILE, TILED>(
            ring,
            search_ring,
            tile,
            current,
            &reference,
            autocov,
            &rect,
            cursor,
            best_d,
            best_pos,
            shape,
        );
    }

    let rect_w = right - left + 1;
    let rect_h = bottom - top + 1;
    rect_w * rect_h
}

/// Walks the full `2 * spatial_radius + 1` span and masks positions past the clipped rectangle.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or search shape"
)]
fn uniform_centre_walk<S: Search, const C: u32, const GROUPS: u32, const TILE: usize, const TILED: bool>(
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
    shape: SearchShape,
) {
    let mut worst = UNFILLED_DISTANCE;
    let span = 2 * shape.spatial_radius + 1;
    let grain_cursor = cursor.grain();
    let mut dy = 0_u32;

    if dy < span {
        loop {
            let wanted_y = rect.top + dy;
            let y_live = wanted_y <= rect.bottom;
            let mut dx = 0_u32;

            if dx < span {
                loop {
                    let wanted_x = rect.left + dx;
                    let live_pos = (wanted_x <= rect.right) & y_live;

                    if plane_any(live_pos) {
                        let candidate_x = wanted_x.min(rect.right);
                        let candidate_y = wanted_y.min(rect.bottom);
                        let scored = centre_distance::<S, C, GROUPS, TILE, TILED>(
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
                        let corrected = centre_grain_distance(
                            scored,
                            candidate_x,
                            candidate_y,
                            grain_cursor,
                            autocov,
                            shape.grain_matching,
                        );
                        let masked = if live_pos { corrected } else { UNFILLED_DISTANCE };
                        let dist =
                            pin_self_match(masked, live_pos, candidate_x, candidate_y, cursor.rx, cursor.ry);

                        let beats = dist < worst;
                        if plane_any(beats) {
                            let packed = pack_pos_t(candidate_x, candidate_y, 0);
                            shift_insert8(best_d, best_pos, dist, packed, cursor.sub);
                            worst = plane_shuffle(*best_d, cursor.base + 7);
                        }
                    }

                    dx += 1;
                    if dx >= span {
                        break;
                    }
                }
            }

            dy += 1;
            if dy >= span {
                break;
            }
        }
    }
}

/// Walks the clipped rectangle row by row and keeps the best eight positions.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or search shape"
)]
fn clipped_centre_walk<S: Search, const C: u32, const GROUPS: u32, const TILE: usize, const TILED: bool>(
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
    shape: SearchShape,
) {
    let mut worst = UNFILLED_DISTANCE;
    let grain_cursor = cursor.grain();
    let mut candidate_y = rect.top;

    if candidate_y <= rect.bottom {
        loop {
            let mut candidate_x = rect.left;

            if candidate_x <= rect.right {
                loop {
                    let scored = centre_distance::<S, C, GROUPS, TILE, TILED>(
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
                    shift_insert8_cached(
                        best_d,
                        best_pos,
                        &mut worst,
                        dist,
                        packed,
                        cursor.sub,
                        cursor.base,
                    );

                    candidate_x += 1;
                    if candidate_x > rect.right {
                        break;
                    }
                }
            }

            candidate_y += 1;
            if candidate_y > rect.bottom {
                break;
            }
        }
    }
}
