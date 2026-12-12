use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::block_match::{
    BlockSite,
    CentrePair,
    CoarseMatchParams,
    NO_CANDIDATE,
    SearchLevel,
    UNSEARCHED_SAD,
    stage_centre,
};
use super::candidates::{BlockVector, WindowBest, model_centre, model_displacement, predicts_motion};
use crate::helpers::{
    plane_min_f32,
    plane_min_u32,
    read_unchecked,
    sclamp,
    sync_cube,
    unroll,
    write_unchecked,
};
use crate::sized::sized_entries;

/// Planes one coarse block-match workgroup may span, covering 128 threads at a plane width of 8.
pub(crate) const COARSE_MAX_PLANES: usize = 16;

/// The block side both production coarse matchers operate on.
const COARSE_BLKSIZE: u32 = 8;

/// Maximum horizontal offsets scored per work item across the coarse entries (`deep` uses 5).
const MAX_COARSE_OFFSETS: u32 = 5;

/// Longest register row across the coarse entries (`8 + 5 - 1`).
const MAX_COARSE_ROW_SPAN: usize = (COARSE_BLKSIZE + MAX_COARSE_OFFSETS - 1) as usize;

/// Logical columns staged in the search window (`blksize + 2 * radius`, a power of two for both
/// production coarse shapes: 32 for `deep` and 16 for `refit`).
pub(crate) const fn coarse_window_cols(blksize: u32, radius: u32) -> u32 {
    blksize + 2 * radius
}

/// Odd-padded row stride for the staged coarse search window, avoiding 32-bank LDS conflicts.
///
/// Always wide enough for the last horizontal group's register row load (at most 1 column past
/// `coarse_window_cols` into the odd padding slot, whose unused offset is discarded).
pub(crate) const fn coarse_padded_stride(blksize: u32, radius: u32, offsets_per_thread: u32) -> u32 {
    let window_side = 2 * radius + 1;
    let groups_per_row = window_side.div_ceil(offsets_per_thread);
    let last_read = groups_per_row * offsets_per_thread + blksize - 1;
    let reach = coarse_window_cols(blksize, radius);
    let min_stride = if reach > last_read { reach } else { last_read };

    min_stride | 1
}

/// Element count of the odd-padded staged coarse search window.
pub(crate) const fn coarse_padded_area(blksize: u32, radius: u32, offsets_per_thread: u32) -> usize {
    let rows = blksize + 2 * radius;
    let stride = coarse_padded_stride(blksize, radius, offsets_per_thread);

    (stride * rows) as usize
}

/// Finds each block's coarse motion using horizontal register blocking, odd-padded LDS, and
/// online subgroup argmin without staging per-candidate SADs in workgroup memory.
///
/// Every candidate SAD sums its pixels in exact row-major order (`iy = 0..BLKSIZE`, `ix = 0..BLKSIZE`)
/// so tie-breaking is bit-identical to the serial scan. Tie-breaking maps the window centre to key
/// `0` and every other candidate `idx` to `idx + 1`, so the centre always wins a tie and non-centre
/// ties pick the first in row-major order.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
pub(crate) fn mc_block_match_coarse<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const SCALE: u32,
    const MODEL: bool,
    const THREADS: u32,
    const OFFSETS: u32,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    block_id: UVec3,
    grid: UVec3,
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    params: &CoarseMatchParams,
    level_width: u32,
    level_height: u32,
    level_offset: u32,
    slot_pixels: u32,
    step: u32,
    fine_blocks_x: u32,
    fine_blocks_y: u32,
    fine_step: u32,
    mv_stride: u32,
    pyramid: &[f32],
    neighbour_slots: &[u32],
    mv_field: &mut [i32],
    predictions: &[f32],
    centre_smem: &mut [f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; COARSE_MAX_PLANES],
    plane_keys: &mut [u32; COARSE_MAX_PLANES],
) {
    const {
        assert!(BLKSIZE == COARSE_BLKSIZE, "coarse matcher unrolls 8x8 blocks");
        assert!(
            OFFSETS >= 1 && OFFSETS <= MAX_COARSE_OFFSETS,
            "horizontal blocking width fits the unrolled SAD accumulators"
        );
        assert!(
            BLOCK_PIXELS == (BLKSIZE * BLKSIZE) as usize,
            "one value per block pixel"
        );
        assert!(
            WINDOW_AREA == coarse_padded_area(BLKSIZE, RADIUS, OFFSETS),
            "one value per padded window pixel"
        );
        assert!(
            THREADS as usize <= COARSE_MAX_PLANES * 8,
            "the per-plane buffers cover the workgroup at a plane width of 8"
        );
        assert!(MAX_COARSE_ROW_SPAN == 12, "row load unrolls 12 values");
        assert!(MAX_COARSE_OFFSETS == 5, "SAD loop unrolls up to 5 offsets");
    };

    let block_col = block_id.x;
    let block_row = block_id.y;
    let neighbour_index = block_id.z;

    let neighbour_slot = read_unchecked(neighbour_slots, neighbour_index);
    let mv_base = neighbour_index * mv_stride;

    let site = BlockSite {
        centre_base: level_offset + params.centre_slot * slot_pixels,
        neighbour_base: level_offset + neighbour_slot * slot_pixels,
        origin_x: block_col as i32 * step as i32,
        origin_y: block_row as i32 * step as i32,
        thread_id: unit,
    };
    let level = SearchLevel {
        width: level_width,
        height: level_height,
        plane_dim,
        plane_lane,
        inverse_candidates: 0.0,
    };

    let zero = BlockVector { dx: 0, dy: 0 };
    let mut second = zero;
    if MODEL {
        let model = model_displacement::<BLKSIZE, SCALE>(
            predictions,
            neighbour_index,
            site.origin_x,
            site.origin_y,
            level_width,
            level_height,
        );
        let moves = predicts_motion(predictions, neighbour_index);
        second = model_centre::<RADIUS>(model, zero, moves);
    }

    let centres = CentrePair { first: zero, second };
    stage_centre::<BLKSIZE, THREADS, BLOCK_PIXELS>(pyramid, centre_smem, &site, &level);

    let first = centres.first;
    let incumbent = search_window_wide::<BLKSIZE, RADIUS, THREADS, OFFSETS, BLOCK_PIXELS, WINDOW_AREA>(
        pyramid,
        &site,
        &level,
        first,
        centre_smem,
        window,
        plane_sads,
        plane_keys,
    );

    let mut best = incumbent;
    if MODEL {
        let centre = centres.second;
        let repeats_first = (centre.dx == first.dx) & (centre.dy == first.dy);

        // Every thread reads the same centre, so the branch is uniform across the workgroup.
        if !repeats_first {
            sync_cube();
            let challenger = search_window_wide::<BLKSIZE, RADIUS, THREADS, OFFSETS, BLOCK_PIXELS, WINDOW_AREA>(
                pyramid,
                &site,
                &level,
                centre,
                centre_smem,
                window,
                plane_sads,
                plane_keys,
            );
            best = select_better(best, challenger);
        }
    }

    if site.thread_id != 0 {
        return;
    }

    write_coarse_mv::<SCALE>(
        block_id,
        grid,
        step,
        fine_blocks_x,
        fine_blocks_y,
        fine_step,
        mv_base,
        best,
        mv_field,
    );
}

/// Emits one online-argmin `mc_block_match_coarse` entry per row of
/// `(suffix, threads, blksize, radius, scale, model, offsets)`.
macro_rules! coarse_wide_entries {
    (
        $((
            $suffix:ident,
            $threads:literal,
            $blksize:literal,
            $radius:literal,
            $scale:literal,
            $model:literal,
            $offsets:literal
        )),* $(,)?
    ) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                mc_block_match_coarse(
                    #[spirv(workgroup_id)] block_id: ::spirv_std::glam::UVec3,
                    #[spirv(num_workgroups)] grid: ::spirv_std::glam::UVec3,
                    #[spirv(local_invocation_index)] unit: u32,
                    #[spirv(subgroup_size)] plane_dim: u32,
                    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
                    #[spirv(push_constant)] params: &$crate::motion::block_match::CoarseMatchParams,
                    #[spirv(spec_constant(id = 0))] level_width: u32,
                    #[spirv(spec_constant(id = 1))] level_height: u32,
                    #[spirv(spec_constant(id = 2))] level_offset: u32,
                    #[spirv(spec_constant(id = 3))] slot_pixels: u32,
                    #[spirv(spec_constant(id = 4))] step: u32,
                    #[spirv(spec_constant(id = 5))] fine_blocks_x: u32,
                    #[spirv(spec_constant(id = 6))] fine_blocks_y: u32,
                    #[spirv(spec_constant(id = 7))] fine_step: u32,
                    #[spirv(spec_constant(id = 8))] mv_stride: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] pyramid: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour_slots: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mv_field: &mut [i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] predictions: &[f32],
                    #[spirv(workgroup)] centre_smem: &mut [f32; ($blksize * $blksize) as usize],
                    #[spirv(workgroup)] window: &mut [
                        f32;
                        $crate::motion::block_match_coarse::coarse_padded_area(
                            $blksize,
                            $radius,
                            $offsets,
                        )
                    ],
                    #[spirv(workgroup)] plane_sads: &mut [
                        f32;
                        $crate::motion::block_match_coarse::COARSE_MAX_PLANES
                    ],
                    #[spirv(workgroup)] plane_keys: &mut [
                        u32;
                        $crate::motion::block_match_coarse::COARSE_MAX_PLANES
                    ],
                ),
                [(
                    $suffix,
                    $threads,
                    $blksize,
                    $radius,
                    $scale,
                    $model,
                    $threads,
                    $offsets,
                    { ($blksize * $blksize) as usize },
                    {
                        $crate::motion::block_match_coarse::coarse_padded_area(
                            $blksize,
                            $radius,
                            $offsets,
                        )
                    }
                )],
            );
        )*
    };
}

coarse_wide_entries!((deep, 128, 8, 12, 4, false, 5), (refit, 64, 8, 4, 2, true, 2),);

/// Replaces `best` with `challenger` only when `challenger.sad < best.sad` (ties keep `best`).
#[inline(always)]
fn select_better(best: WindowBest, challenger: WindowBest) -> WindowBest {
    let takes_challenger = challenger.sad < best.sad;
    let sad = if takes_challenger {
        challenger.sad
    } else {
        best.sad
    };
    let dx = if takes_challenger { challenger.dx } else { best.dx };
    let dy = if takes_challenger { challenger.dy } else { best.dy };

    WindowBest {
        sad,
        mean: 0.0,
        dx,
        dy,
    }
}

/// Scores every offset around `centre` with `OFFSETS`-wide horizontal register blocking and online
/// subgroup argmin.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a position or a shared array the search reads"
)]
#[inline(always)]
fn search_window_wide<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const THREADS: u32,
    const OFFSETS: u32,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    pyramid: &[f32],
    site: &BlockSite,
    level: &SearchLevel,
    centre: BlockVector,
    centre_smem: &[f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; COARSE_MAX_PLANES],
    plane_keys: &mut [u32; COARSE_MAX_PLANES],
) -> WindowBest {
    let window_side = 2 * RADIUS + 1;
    let reach = RADIUS as i32;
    let groups_per_row = const { (2 * RADIUS + 1).div_ceil(OFFSETS) };
    let work_items = const { (2 * RADIUS + 1) * (2 * RADIUS + 1).div_ceil(OFFSETS) };
    let row_span = BLKSIZE + OFFSETS - 1;
    let stride = const { coarse_padded_stride(BLKSIZE, RADIUS, OFFSETS) };
    let centre_idx = RADIUS * window_side + RADIUS;

    let window_x0 = site.origin_x + centre.dx - reach;
    let window_y0 = site.origin_y + centre.dy - reach;
    stage_window_padded::<BLKSIZE, RADIUS, THREADS, OFFSETS, WINDOW_AREA>(
        pyramid,
        window,
        site.neighbour_base,
        window_x0,
        window_y0,
        site.thread_id,
        level,
    );

    sync_cube();

    let mut lane_sad = UNSEARCHED_SAD;
    let mut lane_key = NO_CANDIDATE;

    let mut item = site.thread_id;
    if item < work_items {
        loop {
            let dy = item / groups_per_row;
            let first_dx = (item % groups_per_row) * OFFSETS;

            let mut sads = [0.0_f32; MAX_COARSE_OFFSETS as usize];
            let mut iy = 0;
            loop {
                let row_start = (iy + dy) * stride + first_dx;
                let mut row = [0.0_f32; MAX_COARSE_ROW_SPAN];
                unroll!(I in 0..12 => {
                    if I < row_span {
                        let value = read_unchecked(window, row_start + I);
                        write_unchecked(&mut row, I, value);
                    }
                });

                let centre_row_base = iy * BLKSIZE;
                let mut centre_row = [0.0_f32; COARSE_BLKSIZE as usize];
                unroll!(IX in 0..8 => {
                    let value = read_unchecked(centre_smem, centre_row_base + IX);
                    write_unchecked(&mut centre_row, IX, value);
                });

                unroll!(IX in 0..8 => {
                    let centre_value = read_unchecked(&centre_row, IX);
                    unroll!(K in 0..5 => {
                        if K < OFFSETS {
                            let shifted = read_unchecked(&row, IX + K);
                            let diff = centre_value - shifted;
                            let magnitude = diff.abs();
                            let total = read_unchecked(&sads, K);
                            let sum = total + magnitude;
                            write_unchecked(&mut sads, K, sum);
                        }
                    });
                });

                iy += 1;

                if iy >= BLKSIZE {
                    break;
                }
            }

            unroll!(K in 0..5 => {
                if K < OFFSETS {
                    let dx = first_dx + K;
                    if dx < window_side {
                        let candidate_sad = read_unchecked(&sads, K);
                        let idx = dy * window_side + dx;
                        let tie_key = if idx == centre_idx { 0 } else { idx + 1 };
                        let lower = candidate_sad < lane_sad;
                        let lower_tie = (candidate_sad == lane_sad) & (tie_key < lane_key);
                        if lower | lower_tie {
                            lane_sad = candidate_sad;
                            lane_key = tie_key;
                        }
                    }
                }
            });

            item += THREADS;

            if item >= work_items {
                break;
            }
        }
    }

    reduce_window_best::<RADIUS, THREADS>(
        lane_sad,
        lane_key,
        centre,
        site.thread_id,
        level,
        plane_sads,
        plane_keys,
    )
}

/// Reduces per-lane `(sad, tie_key)` across the workgroup with centre-wins-tie decoding.
#[inline(always)]
fn reduce_window_best<const RADIUS: u32, const THREADS: u32>(
    lane_sad: f32,
    lane_key: u32,
    centre: BlockVector,
    thread_id: u32,
    level: &SearchLevel,
    plane_sads: &mut [f32; COARSE_MAX_PLANES],
    plane_keys: &mut [u32; COARSE_MAX_PLANES],
) -> WindowBest {
    let window_side = 2 * RADIUS + 1;
    let reach = RADIUS as i32;
    let centre_idx = RADIUS * window_side + RADIUS;

    let subgroup_sad = plane_min_f32(lane_sad);
    let tied_key = if lane_sad == subgroup_sad {
        lane_key
    } else {
        NO_CANDIDATE
    };
    let subgroup_key = plane_min_u32(tied_key);

    let planes = THREADS / level.plane_dim;
    let mut best_sad = subgroup_sad;
    let mut best_key = subgroup_key;

    if planes > 1 {
        let plane = thread_id / level.plane_dim;
        if level.plane_lane == 0 {
            write_unchecked(plane_sads, plane, subgroup_sad);
            write_unchecked(plane_keys, plane, subgroup_key);
        }

        sync_cube();

        if thread_id == 0 {
            best_sad = read_unchecked(plane_sads, 0);
            best_key = read_unchecked(plane_keys, 0);

            let mut other = 1;
            loop {
                let sad = read_unchecked(plane_sads, other);
                let key = read_unchecked(plane_keys, other);
                let lower = sad < best_sad;
                let lower_tie = (sad == best_sad) & (key < best_key);
                if lower | lower_tie {
                    best_sad = sad;
                    best_key = key;
                }

                other += 1;

                if other >= planes {
                    break;
                }
            }
        }
    }

    let mut best_dx = centre.dx;
    let mut best_dy = centre.dy;

    if (thread_id == 0) & (best_key != NO_CANDIDATE) {
        let best_idx = if best_key == 0 { centre_idx } else { best_key - 1 };
        let offset_x = (best_idx % window_side) as i32 - reach;
        let offset_y = (best_idx / window_side) as i32 - reach;
        best_dx = centre.dx + offset_x;
        best_dy = centre.dy + offset_y;
    }

    WindowBest {
        sad: best_sad,
        mean: 0.0,
        dx: best_dx,
        dy: best_dy,
    }
}

/// Stages every neighbour pixel into `window` with an odd-padded row stride to eliminate LDS bank
/// conflicts across rows.
#[inline(always)]
fn stage_window_padded<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const THREADS: u32,
    const OFFSETS: u32,
    const WINDOW_AREA: usize,
>(
    pyramid: &[f32],
    window: &mut [f32; WINDOW_AREA],
    neighbour_base: u32,
    window_x0: i32,
    window_y0: i32,
    thread_id: u32,
    level: &SearchLevel,
) {
    let cols = const { coarse_window_cols(BLKSIZE, RADIUS) };
    let stride = const { coarse_padded_stride(BLKSIZE, RADIUS, OFFSETS) };
    let rows = const { BLKSIZE + 2 * RADIUS };
    let pixels = const { coarse_window_cols(BLKSIZE, RADIUS) * (BLKSIZE + 2 * RADIUS) };
    let width = level.width as i32;
    let height = level.height as i32;
    let interior_x = (window_x0 >= 0) & (window_x0 + cols as i32 <= width);
    let interior_y = (window_y0 >= 0) & (window_y0 + rows as i32 <= height);

    let mut index = thread_id;
    if index < pixels {
        if interior_x & interior_y {
            let base = neighbour_base + (window_y0 as u32) * level.width + (window_x0 as u32);

            loop {
                let window_y = index / cols;
                let window_x = index % cols;
                let value = read_unchecked(pyramid, base + window_y * level.width + window_x);
                write_unchecked(window, window_y * stride + window_x, value);
                index += THREADS;

                if index >= pixels {
                    break;
                }
            }
        } else {
            let last_x = width - 1;
            let last_y = height - 1;

            loop {
                let window_y = index / cols;
                let window_x = index % cols;
                let source_x = sclamp(window_x0 + window_x as i32, 0, last_x) as u32;
                let source_y = sclamp(window_y0 + window_y as i32, 0, last_y) as u32;
                let pixel_index = source_y * level.width + source_x;
                let value = read_unchecked(pyramid, neighbour_base + pixel_index);
                write_unchecked(window, window_y * stride + window_x, value);
                index += THREADS;

                if index >= pixels {
                    break;
                }
            }
        }
    }
}

/// Scales the winning coarse motion vector by `SCALE` and seeds every fine block in this region.
#[expect(
    clippy::too_many_arguments,
    reason = "maps one coarse block onto its fine-grid slice"
)]
#[inline(always)]
fn write_coarse_mv<const SCALE: u32>(
    block_id: UVec3,
    grid: UVec3,
    step: u32,
    fine_blocks_x: u32,
    fine_blocks_y: u32,
    fine_step: u32,
    mv_base: u32,
    best: WindowBest,
    mv_field: &mut [i32],
) {
    let block_col = block_id.x;
    let block_row = block_id.y;
    let mvx_fine = best.dx * SCALE as i32;
    let mvy_fine = best.dy * SCALE as i32;
    let span = step * SCALE;

    let fine_col_start = (block_col * span / fine_step).min(fine_blocks_x);
    let fine_col_end = if block_col == grid.x - 1 {
        fine_blocks_x
    } else {
        ((block_col + 1) * span / fine_step).min(fine_blocks_x)
    };
    let fine_row_start = (block_row * span / fine_step).min(fine_blocks_y);
    let fine_row_end = if block_row == grid.y - 1 {
        fine_blocks_y
    } else {
        ((block_row + 1) * span / fine_step).min(fine_blocks_y)
    };

    let has_rows = fine_row_start < fine_row_end;
    let has_cols = fine_col_start < fine_col_end;
    if has_rows & has_cols {
        let mut fine_row = fine_row_start;
        loop {
            let mut fine_col = fine_col_start;
            loop {
                let index = mv_base + (fine_row * fine_blocks_x + fine_col) * 2;
                write_unchecked(mv_field, index, mvx_fine);
                write_unchecked(mv_field, index + 1, mvy_fine);
                fine_col += 1;

                if fine_col >= fine_col_end {
                    break;
                }
            }

            fine_row += 1;

            if fine_row >= fine_row_end {
                break;
            }
        }
    }
}
