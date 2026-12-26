use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::block_match::{
    BlockSite,
    CentrePair,
    FineMatchParams,
    MAX_BLKSIZE,
    MAX_ROW_SPAN,
    NO_CANDIDATE,
    OFFSETS_PER_THREAD,
    SearchLevel,
    UNSEARCHED_SAD,
    stage_centre,
    window_stride,
};
use super::candidates::{BlockVector, WindowBest, model_centre, model_displacement, predicts_motion};
use crate::helpers::{
    plane_min_f32,
    plane_min_u32,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    sclamp,
    sync_cube,
    unroll,
    write_unchecked,
};
use crate::sized::sized_entries;

/// The threads of one 64-wide fine SAD block-match workgroup.
pub(crate) const FINE_SAD_THREADS: u32 = 64;

/// Planes one 64-thread fine SAD workgroup may span, covering plane widths down to 8.
pub(crate) const FINE_MAX_PLANES: usize = 8;

/// Odd-padded row stride for the staged search window, avoiding 32-bank LDS conflicts across rows.
pub(crate) const fn padded_window_stride(blksize: u32, radius: u32) -> u32 {
    window_stride(blksize, radius) | 1
}

/// Element count of the odd-padded staged search window.
pub(crate) const fn padded_window_area(blksize: u32, radius: u32) -> usize {
    let rows = blksize + 2 * radius;
    let stride = padded_window_stride(blksize, radius);

    (stride * rows) as usize
}

/// Refines each 16x16 block's motion at full resolution using 64 threads and online window mean.
///
/// Each 3-offset candidate group splits its 16 block rows across two adjacent lanes (`2k`, `2k+1`),
/// running 8 rows per thread and combining the two halves with `plane_shuffle_xor(1)`. The winning
/// candidate and the window mean are reduced directly in registers and subgroup operations without
/// staging per-candidate SADs in workgroup memory.
///
/// Tie-breaking maps the window centre to key `0` and every other candidate `idx` to `idx + 1`, so
/// the centre always wins a tie (e.g. flat blocks) and non-centre ties pick the first in row-major
/// order.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
pub(crate) fn mc_block_match_fine<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const MODEL: bool,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    block_id: UVec3,
    grid: UVec3,
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    params: &FineMatchParams,
    width: u32,
    height: u32,
    slot_pixels: u32,
    step: u32,
    blocks_x: u32,
    mv_stride: u32,
    conf_stride: u32,
    inverse_candidates_bits: u32,
    pyramid: &[f32],
    neighbour_slots: &[u32],
    mv_field: &mut [i32],
    sad: &mut [f32],
    predictions: &[f32],
    centre_smem: &mut [f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; FINE_MAX_PLANES],
    plane_keys: &mut [u32; FINE_MAX_PLANES],
    plane_sums: &mut [f32; FINE_MAX_PLANES],
) {
    let block_col = block_id.x;
    let block_row = block_id.y;
    let neighbour_index = block_id.z;

    let neighbour_slot = read_unchecked(neighbour_slots, neighbour_index);
    let mv_base = neighbour_index * mv_stride;
    let conf_base = neighbour_index * conf_stride;
    let mv_slot = mv_base + (block_row * blocks_x + block_col) * 2;

    let seeded = params.use_seed == 1;
    let seed_dx = if seeded {
        read_unchecked(mv_field, mv_slot)
    } else {
        0
    };

    let seed_dy = if seeded {
        read_unchecked(mv_field, mv_slot + 1)
    } else {
        0
    };

    let site = BlockSite {
        centre_base: params.centre_slot * slot_pixels,
        neighbour_base: neighbour_slot * slot_pixels,
        origin_x: block_col as i32 * step as i32,
        origin_y: block_row as i32 * step as i32,
        thread_id: unit,
    };
    let inverse_candidates = f32::from_bits(inverse_candidates_bits);
    let level = SearchLevel {
        width,
        height,
        plane_dim,
        plane_lane,
        inverse_candidates,
    };

    let seed = BlockVector {
        dx: seed_dx,
        dy: seed_dy,
    };
    let mut second = seed;
    if MODEL {
        let model = model_displacement::<BLKSIZE, 1>(
            predictions,
            neighbour_index,
            site.origin_x,
            site.origin_y,
            width,
            height,
        );
        let moves = predicts_motion(predictions, neighbour_index);
        second = model_centre::<RADIUS>(model, seed, moves);
    }

    let centres = CentrePair { first: seed, second };
    let best = search_candidates_wide::<BLKSIZE, RADIUS, MODEL, BLOCK_PIXELS, WINDOW_AREA>(
        pyramid,
        &site,
        &level,
        &centres,
        centre_smem,
        window,
        plane_sads,
        plane_keys,
        plane_sums,
    );

    if site.thread_id != 0 {
        return;
    }

    write_unchecked(mv_field, mv_slot, best.dx);
    write_unchecked(mv_field, mv_slot + 1, best.dy);

    let block_slot = conf_base + block_row * blocks_x + block_col;
    let means_base = grid.z * conf_stride;
    write_unchecked(sad, block_slot, best.sad);
    write_unchecked(sad, means_base + block_slot, best.mean);
}

/// Emits one 64-thread `mc_block_match_fine` SAD entry per row of `(suffix, blksize, radius, model)`.
macro_rules! fine_sad_entries {
    ($(($suffix:ident, $blksize:literal, $radius:literal, $model:literal)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                mc_block_match_fine(
                    #[spirv(workgroup_id)] block_id: ::spirv_std::glam::UVec3,
                    #[spirv(num_workgroups)] grid: ::spirv_std::glam::UVec3,
                    #[spirv(local_invocation_index)] unit: u32,
                    #[spirv(subgroup_size)] plane_dim: u32,
                    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
                    #[spirv(push_constant)] params: &$crate::motion::block_match::FineMatchParams,
                    #[spirv(spec_constant(id = 0))] width: u32,
                    #[spirv(spec_constant(id = 1))] height: u32,
                    #[spirv(spec_constant(id = 2))] slot_pixels: u32,
                    #[spirv(spec_constant(id = 3))] step: u32,
                    #[spirv(spec_constant(id = 4))] blocks_x: u32,
                    #[spirv(spec_constant(id = 5))] mv_stride: u32,
                    #[spirv(spec_constant(id = 6))] conf_stride: u32,
                    #[spirv(spec_constant(id = 7))] inverse_candidates_bits: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] pyramid: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour_slots: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mv_field: &mut [i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sad: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] predictions: &[f32],
                    #[spirv(workgroup)] centre_smem: &mut [f32; ($blksize * $blksize) as usize],
                    #[spirv(workgroup)] window: &mut [
                        f32;
                        $crate::motion::block_match_fine::padded_window_area($blksize, $radius)
                    ],
                    #[spirv(workgroup)] plane_sads: &mut [
                        f32;
                        $crate::motion::block_match_fine::FINE_MAX_PLANES
                    ],
                    #[spirv(workgroup)] plane_keys: &mut [
                        u32;
                        $crate::motion::block_match_fine::FINE_MAX_PLANES
                    ],
                    #[spirv(workgroup)] plane_sums: &mut [
                        f32;
                        $crate::motion::block_match_fine::FINE_MAX_PLANES
                    ],
                ),
                [(
                    $suffix,
                    64,
                    $blksize,
                    $radius,
                    $model,
                    { ($blksize * $blksize) as usize },
                    { $crate::motion::block_match_fine::padded_window_area($blksize, $radius) }
                )],
            );
        )*
    };
}

fine_sad_entries!((sad, 16, 4, false), (sad_model, 16, 4, true),);

/// Searches the incumbent and optional camera-model window with 64 threads and keeps the best.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a position or a shared array the search reads"
)]
#[inline(always)]
fn search_candidates_wide<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const MODEL: bool,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    pyramid: &[f32],
    site: &BlockSite,
    level: &SearchLevel,
    centres: &CentrePair,
    centre_smem: &mut [f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; FINE_MAX_PLANES],
    plane_keys: &mut [u32; FINE_MAX_PLANES],
    plane_sums: &mut [f32; FINE_MAX_PLANES],
) -> WindowBest {
    const {
        let window_side = 2 * RADIUS + 1;
        let groups_per_row = window_side.div_ceil(OFFSETS_PER_THREAD);
        let work_items = window_side * groups_per_row;
        assert!(
            BLKSIZE.is_multiple_of(2),
            "2-lane vertical split requires an even block height"
        );
        assert!(
            work_items * 2 <= FINE_SAD_THREADS,
            "every 3-offset group fits a 2-lane vertical split in 64 threads"
        );
        assert!(
            BLOCK_PIXELS == (BLKSIZE * BLKSIZE) as usize,
            "one value per block pixel"
        );
        assert!(
            WINDOW_AREA == padded_window_area(BLKSIZE, RADIUS),
            "one value per padded window pixel"
        );
        assert!(BLKSIZE <= MAX_BLKSIZE, "a window row fits the register row");
        assert!(
            MAX_ROW_SPAN == 18,
            "the row load unrolls once per register row value"
        );
        assert!(
            MAX_BLKSIZE == 16,
            "the SAD loop unrolls once per pixel of the widest block row"
        );
        assert!(
            OFFSETS_PER_THREAD == 3,
            "the SAD loops unroll once per offset of a work item"
        );
        assert!(
            FINE_SAD_THREADS as usize <= FINE_MAX_PLANES * 8,
            "the per-plane buffers cover the workgroup at a plane width of 8"
        );
    };

    stage_centre::<BLKSIZE, FINE_SAD_THREADS, BLOCK_PIXELS>(pyramid, centre_smem, site, level);

    let first = centres.first;
    let incumbent = search_window_wide::<BLKSIZE, RADIUS, BLOCK_PIXELS, WINDOW_AREA>(
        pyramid,
        site,
        level,
        first,
        centre_smem,
        window,
        plane_sads,
        plane_keys,
        plane_sums,
    );

    let mut best = incumbent;
    if MODEL {
        let centre = centres.second;
        let repeats_first = (centre.dx == first.dx) & (centre.dy == first.dy);

        // Every thread reads the same centre, so the branch is uniform across the workgroup.
        if !repeats_first {
            sync_cube();
            let challenger = search_window_wide::<BLKSIZE, RADIUS, BLOCK_PIXELS, WINDOW_AREA>(
                pyramid,
                site,
                level,
                centre,
                centre_smem,
                window,
                plane_sads,
                plane_keys,
                plane_sums,
            );
            let takes_challenger = challenger.sad < best.sad;
            best.sad = if takes_challenger {
                challenger.sad
            } else {
                best.sad
            };
            best.mean = if takes_challenger {
                challenger.mean
            } else {
                best.mean
            };
            best.dx = if takes_challenger { challenger.dx } else { best.dx };
            best.dy = if takes_challenger { challenger.dy } else { best.dy };
        }
    }

    best
}

/// Scores every offset around `centre` with 2 lanes per 3-offset group and reduces argmin + mean
/// online via subgroup operations.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a position or a shared array the search reads"
)]
#[inline(always)]
fn search_window_wide<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    pyramid: &[f32],
    site: &BlockSite,
    level: &SearchLevel,
    centre: BlockVector,
    centre_smem: &[f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; FINE_MAX_PLANES],
    plane_keys: &mut [u32; FINE_MAX_PLANES],
    plane_sums: &mut [f32; FINE_MAX_PLANES],
) -> WindowBest {
    let window_side = 2 * RADIUS + 1;
    let reach = RADIUS as i32;
    let groups_per_row = const { (2 * RADIUS + 1).div_ceil(OFFSETS_PER_THREAD) };
    let work_items = const { (2 * RADIUS + 1) * (2 * RADIUS + 1).div_ceil(OFFSETS_PER_THREAD) };
    let row_span = BLKSIZE + OFFSETS_PER_THREAD - 1;
    let stride = const { padded_window_stride(BLKSIZE, RADIUS) };

    let window_x0 = site.origin_x + centre.dx - reach;
    let window_y0 = site.origin_y + centre.dy - reach;
    stage_window_padded::<BLKSIZE, RADIUS, WINDOW_AREA>(
        pyramid,
        window,
        site.neighbour_base,
        window_x0,
        window_y0,
        site.thread_id,
        level,
    );

    sync_cube();

    let group_id = site.thread_id >> 1;
    let half = site.thread_id & 1;
    let dy = group_id / groups_per_row;
    let first_dx = (group_id % groups_per_row) * OFFSETS_PER_THREAD;

    let mut sads = [0.0_f32; OFFSETS_PER_THREAD as usize];
    if group_id < work_items {
        let mut iy = half;
        loop {
            let row_start = (iy + dy) * stride + first_dx;
            let mut row = [0.0_f32; MAX_ROW_SPAN];
            unroll!(I in 0..18 => {
                if I < row_span {
                    let value = read_unchecked(window, row_start + I);
                    write_unchecked(&mut row, I, value);
                }
            });

            let centre_row_base = iy * BLKSIZE;
            let mut centre_row = [0.0_f32; MAX_BLKSIZE as usize];
            unroll!(IX in 0..16 => {
                if IX < BLKSIZE {
                    let value = read_unchecked(centre_smem, centre_row_base + IX);
                    write_unchecked(&mut centre_row, IX, value);
                }
            });

            unroll!(IX in 0..16 => {
                if IX < BLKSIZE {
                    let centre_value = read_unchecked(&centre_row, IX);
                    unroll!(K in 0..3 => {
                        let shifted = read_unchecked(&row, IX + K);
                        let diff = centre_value - shifted;
                        let magnitude = diff.abs();
                        let total = read_unchecked(&sads, K);
                        let sum = total + magnitude;
                        write_unchecked(&mut sads, K, sum);
                    });
                }
            });

            iy += 2;

            if iy >= BLKSIZE {
                break;
            }
        }
    }

    // Combine top and bottom 8-row halves uniformly across all 64 lanes. Adjacent lanes (2k, 2k+1)
    // always belong to the same subgroup on every subgroup width >= 2.
    unroll!(K in 0..3 => {
        let partial = read_unchecked(&sads, K);
        let peer = plane_shuffle_xor(partial, 1);
        let combined = partial + peer;
        write_unchecked(&mut sads, K, combined);
    });

    let centre_idx = RADIUS * window_side + RADIUS;
    let is_owner = (half == 0) & (group_id < work_items);
    let mut lane_sad = UNSEARCHED_SAD;
    let mut lane_key = NO_CANDIDATE;
    let mut lane_sum = 0.0_f32;

    if is_owner {
        unroll!(K in 0..3 => {
            let dx = first_dx + K;
            if dx < window_side {
                let candidate_sad = read_unchecked(&sads, K);
                lane_sum += candidate_sad;
                let idx = dy * window_side + dx;
                let tie_key = if idx == centre_idx { 0 } else { idx + 1 };
                let lower = candidate_sad < lane_sad;
                let lower_tie = (candidate_sad == lane_sad) & (tie_key < lane_key);
                if lower | lower_tie {
                    lane_sad = candidate_sad;
                    lane_key = tie_key;
                }
            }
        });
    }

    let subgroup_sad = plane_min_f32(lane_sad);
    let tied_key = if lane_sad == subgroup_sad {
        lane_key
    } else {
        NO_CANDIDATE
    };
    let subgroup_key = plane_min_u32(tied_key);
    let subgroup_sum = plane_sum(lane_sum);

    let planes = FINE_SAD_THREADS / level.plane_dim;
    let mut best_sad = subgroup_sad;
    let mut best_key = subgroup_key;
    let mut total_sad = subgroup_sum;

    if planes > 1 {
        let plane = site.thread_id / level.plane_dim;
        if level.plane_lane == 0 {
            write_unchecked(plane_sads, plane, subgroup_sad);
            write_unchecked(plane_keys, plane, subgroup_key);
            write_unchecked(plane_sums, plane, subgroup_sum);
        }

        sync_cube();

        if site.thread_id == 0 {
            best_sad = read_unchecked(plane_sads, 0);
            best_key = read_unchecked(plane_keys, 0);
            total_sad = read_unchecked(plane_sums, 0);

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

                let plane_total = read_unchecked(plane_sums, other);
                total_sad += plane_total;
                other += 1;

                if other >= planes {
                    break;
                }
            }
        }
    }

    let mut best_dx = centre.dx;
    let mut best_dy = centre.dy;
    let mut mean_sad = 0.0_f32;

    if site.thread_id == 0 {
        if best_key != NO_CANDIDATE {
            let best_idx = if best_key == 0 { centre_idx } else { best_key - 1 };
            let offset_x = (best_idx % window_side) as i32 - reach;
            let offset_y = (best_idx / window_side) as i32 - reach;
            best_dx = centre.dx + offset_x;
            best_dy = centre.dy + offset_y;
        }
        mean_sad = total_sad * level.inverse_candidates;
    }

    WindowBest {
        sad: best_sad,
        mean: mean_sad,
        dx: best_dx,
        dy: best_dy,
    }
}

/// Stages every neighbour pixel into `window` with an odd-padded row stride to eliminate LDS bank
/// conflicts across rows.
#[inline(always)]
fn stage_window_padded<const BLKSIZE: u32, const RADIUS: u32, const WINDOW_AREA: usize>(
    pyramid: &[f32],
    window: &mut [f32; WINDOW_AREA],
    neighbour_base: u32,
    window_x0: i32,
    window_y0: i32,
    thread_id: u32,
    level: &SearchLevel,
) {
    let cols = const { window_stride(BLKSIZE, RADIUS) };
    let stride = const { padded_window_stride(BLKSIZE, RADIUS) };
    let rows = const { BLKSIZE + 2 * RADIUS };
    let pixels = const { window_stride(BLKSIZE, RADIUS) * (BLKSIZE + 2 * RADIUS) };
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
                index += FINE_SAD_THREADS;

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
                index += FINE_SAD_THREADS;

                if index >= pixels {
                    break;
                }
            }
        }
    }
}
