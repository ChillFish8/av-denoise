use super::centre::{SearchCursor, SearchShape, centre_search};
use super::distance::Search;
use super::motion_members::{MotionGrid, place_motion_members};
use super::{MAX_K, UNFILLED_DISTANCE};
use crate::helpers::{plane_shuffle_u32, read_unchecked, unroll};

/// Low bits of the group word holding the member count `k_use`.
pub const GROUP_SIZE_MASK: u32 = 0xFF;

/// Flag bit in the group word set when the group forms a temporal volume grid.
pub const GROUP_USES_GRID: u32 = 1 << 8;

/// Loads column `sub` of the 8x8 patch at `(x, y)` in `slot`, all `C` channels row by row.
#[inline(always)]
pub fn load_reference_column<const C: u32>(
    ring: &[f32],
    x: u32,
    y: u32,
    slot: u32,
    sub: u32,
    width: u32,
    height: u32,
) -> [f32; 16] {
    let mut column = [0.0_f32; 16];
    let col_x = x + sub;
    let slot_base = slot * height;

    unroll!(R in 0..8 => {
        let pixel_base = ((slot_base + y + R) * width + col_x) * C;

        unroll!(CH in 0..2 => {
            if CH < C {
                let sample = read_unchecked(ring, pixel_base + CH);
                column[(R * C + CH) as usize] = sample;
            }
        });
    });

    column
}

/// Builds the temporal volume grid for `GRID` frames per volume (2 or 4).
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, search state or motion grid parameter"
)]
fn fill_volume_grid<S: Search, const C: u32, const GRID: u32>(
    ring: &[f32],
    search_ring: &[S::Elem],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    current: &[f32; 16],
    cursor: &SearchCursor,
    c_min: f32,
    width: u32,
    height: u32,
    motion: MotionGrid,
    member_pos: &mut [u32; 8],
    k_use: &mut u32,
) -> bool {
    let volumes = MAX_K / GRID;
    let tail = GRID - 1;

    let mut grid_pos = [0_u32; 8];
    let mut grid_d = [UNFILLED_DISTANCE; 8];

    unroll!(VOLUME in 0..4 => {
        if VOLUME < volumes {
            let first = VOLUME * GRID;
            let next_first = first + 1;

            let anchor_packed = member_pos[VOLUME as usize];
            let anchor_x = anchor_packed & 0x1FFF;
            let anchor_y = (anchor_packed >> 13) & 0x1FFF;

            grid_pos[first as usize] = anchor_packed;
            grid_d[first as usize] = 0.0;

            let anchor = if VOLUME == 0 {
                *current
            } else {
                load_reference_column::<C>(
                    ring,
                    anchor_x,
                    anchor_y,
                    cursor.centre_slot,
                    cursor.sub,
                    width,
                    height,
                )
            };

            place_motion_members::<S, C>(
                ring,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                &anchor,
                anchor_x,
                anchor_y,
                cursor.sub,
                cursor.scale,
                c_min,
                width,
                height,
                next_first,
                tail,
                motion,
                &mut grid_d,
                &mut grid_pos,
            );
        }
    });

    let mut use_grid = *k_use == MAX_K;

    unroll!(VOLUME in 0..4 => {
        if VOLUME < volumes {
            let last = (VOLUME * GRID + tail) as usize;
            let filled = grid_d[last] < UNFILLED_DISTANCE;
            use_grid &= filled;
        }
    });

    unroll!(M in 0..8 => {
        let index = M as usize;
        let current_word = member_pos[index];
        member_pos[index] = if use_grid { grid_pos[index] } else { current_word };
    });

    *k_use = if use_grid { MAX_K } else { *k_use };

    use_grid
}

/// Finds the collaborative group for the reference at `cursor` and writes its members to
/// `member_pos`, returning the encoded group word.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, search cursor or comptime geometry"
)]
pub fn search_group<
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
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    current: &[f32; 16],
    grain_autocov: &[f32],
    cursor: &SearchCursor,
    c_min: f32,
    grid_frames: u32,
    motion: MotionGrid,
    shape: SearchShape,
    member_pos: &mut [u32; 8],
) -> u32 {
    let mut best_d = UNFILLED_DISTANCE;
    let mut best_pos = 0_u32;

    let n_live = centre_search::<S, C, GROUPS, TILE, GRAIN, TILED>(
        ring,
        search_ring,
        tile,
        grain_rows,
        current,
        grain_autocov,
        cursor,
        &mut best_d,
        &mut best_pos,
        shape,
    );

    finish_search_group::<S, C>(
        ring,
        search_ring,
        mv_field,
        confidence,
        neighbour_slots,
        current,
        cursor,
        c_min,
        grid_frames,
        shape.width,
        shape.height,
        motion,
        n_live,
        best_pos,
        member_pos,
    )
}

/// Converts a group's centre-search winner lanes into `member_pos` and optional temporal volume
/// grid, returning the encoded group word.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, search cursor or motion grid parameter"
)]
pub fn finish_search_group<S: Search, const C: u32>(
    ring: &[f32],
    search_ring: &[S::Elem],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    current: &[f32; 16],
    cursor: &SearchCursor,
    c_min: f32,
    grid_frames: u32,
    width: u32,
    height: u32,
    motion: MotionGrid,
    n_live: u32,
    best_pos: u32,
    member_pos: &mut [u32; 8],
) -> u32 {
    let mut k_use = 1_u32;
    let mut next_k = 2_u32;

    if (next_k <= n_live) & (next_k <= MAX_K) {
        loop {
            k_use = next_k;
            next_k *= 2;
            if (next_k > n_live) | (next_k > MAX_K) {
                break;
            }
        }
    }

    unroll!(M in 0..8 => {
        member_pos[M as usize] = plane_shuffle_u32(best_pos, cursor.base + M);
    });

    let use_grid = if grid_frames == 2 {
        fill_volume_grid::<S, C, 2>(
            ring,
            search_ring,
            mv_field,
            confidence,
            neighbour_slots,
            current,
            cursor,
            c_min,
            width,
            height,
            motion,
            member_pos,
            &mut k_use,
        )
    } else {
        fill_volume_grid::<S, C, 4>(
            ring,
            search_ring,
            mv_field,
            confidence,
            neighbour_slots,
            current,
            cursor,
            c_min,
            width,
            height,
            motion,
            member_pos,
            &mut k_use,
        )
    };

    let grid_flag = if use_grid { GROUP_USES_GRID } else { 0 };
    k_use | grid_flag
}
