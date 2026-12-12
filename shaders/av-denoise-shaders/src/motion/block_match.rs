use spirv_std::glam::UVec3;
use spirv_std::spirv;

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

/// The threads of one fine block-match workgroup.
pub(crate) const FINE_THREADS: u32 = 32;

/// How many horizontally adjacent candidate offsets one thread scores together.
pub(super) const OFFSETS_PER_THREAD: u32 = 3;

/// Planes one block-match workgroup may span, which covers 256 threads at a plane width of 8.
pub(crate) const ARGMIN_MAX_PLANES: usize = 32;

/// The widest block any entry matches.
pub(super) const MAX_BLKSIZE: u32 = 16;

/// The longest window row one work item holds in registers.
pub(super) const MAX_ROW_SPAN: usize = (MAX_BLKSIZE + OFFSETS_PER_THREAD - 1) as usize;

/// The index [parallel_argmin] returns when no SAD is below [UNSEARCHED_SAD].
pub(super) const NO_CANDIDATE: u32 = u32::MAX;

/// The SAD every search starts from, above any real SAD.
pub(super) const UNSEARCHED_SAD: f32 = 1.0e30;

/// The row stride of the staged search window.
///
/// It is wide enough for the last group of offsets in a row to read a full register row.
pub(super) const fn window_stride(blksize: u32, radius: u32) -> u32 {
    let window_side = 2 * radius + 1;
    let groups_per_row = window_side.div_ceil(OFFSETS_PER_THREAD);
    let last_read = groups_per_row * OFFSETS_PER_THREAD + blksize - 1;
    let reach = blksize + 2 * radius;

    if reach > last_read { reach } else { last_read }
}

/// The values of the staged search window.
pub(crate) const fn window_area(blksize: u32, radius: u32) -> usize {
    let rows = blksize + 2 * radius;
    let stride = window_stride(blksize, radius);

    (stride * rows) as usize
}

/// The candidate offsets of a window `radius` either side.
pub(crate) const fn candidate_count(radius: u32) -> usize {
    let window_side = 2 * radius + 1;

    (window_side * window_side) as usize
}

/// Push constants for the `mc_block_match_fine` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct FineMatchParams {
    /// The pyramid slot of the centre frame.
    pub centre_slot: u32,
    /// 1 when each search centres on the vector already in `mv_field`, 0 for no motion.
    pub use_seed: u32,
}

/// Push constants for the `mc_block_match_coarse` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CoarseMatchParams {
    /// The pyramid slot of the centre frame.
    pub centre_slot: u32,
}

/// Where one block sits and which frames it matches.
#[derive(Copy, Clone)]
pub(super) struct BlockSite {
    /// Where the centre frame starts in the pyramid.
    pub(super) centre_base: u32,
    /// Where the neighbour frame starts in the pyramid.
    pub(super) neighbour_base: u32,
    /// The block's left column.
    pub(super) origin_x: i32,
    /// The block's top row.
    pub(super) origin_y: i32,
    /// The thread's index in the workgroup.
    pub(super) thread_id: u32,
}

/// The level a search reads and the subgroup it runs on.
#[derive(Copy, Clone)]
pub(super) struct SearchLevel {
    /// The level's width in pixels.
    pub(super) width: u32,
    /// The level's height in pixels.
    pub(super) height: u32,
    /// The subgroup's width.
    pub(super) plane_dim: u32,
    /// The thread's lane in its subgroup.
    pub(super) plane_lane: u32,
    /// `1 / candidates`, the window mean's reciprocal.
    pub(super) inverse_candidates: f32,
}

/// The two search centres of a block, the incumbent first.
#[derive(Copy, Clone)]
pub(super) struct CentrePair {
    /// The incumbent, the seed or no motion.
    pub(super) first: BlockVector,
    /// The camera model's centre, searched only when it differs from `first`.
    pub(super) second: BlockVector,
}

/// Refines each block's motion at full resolution.
///
/// When `use_seed` is 1, the search window centres on the vector already in `mv_field`, and the
/// refined vector replaces it. Every thread scores a share of the `(2 * RADIUS + 1)^2` candidates,
/// and the lowest SAD is picked. A tie picks the first in row-major order, and the seed wins a tie
/// with that pick.
///
/// With `MODEL`, a second window centres on the camera model's prediction in `predictions`, and its
/// best replaces the seed window's only when its SAD is lower. An identity prediction, or one within
/// `RADIUS` of the seed, adds no window.
///
/// Every frame is a slot of `pyramid`, `slot_pixels` values apart. One workgroup runs per block per
/// neighbour, with the neighbour on z. Neighbour `n` matches slot `neighbour_slots[n]` against
/// `centre_slot`, and writes its field `n * mv_stride` values in.
///
/// With `WRITE_SAD`, each block also writes its winning SAD `n * conf_stride` values into `sad`.
/// After every neighbour's SADs come the window means in the same layout.
/// `inverse_candidates_bits` holds the bits of `1 / (2 * RADIUS + 1)^2`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
pub(crate) fn mc_block_match_fine<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const WRITE_SAD: bool,
    const MODEL: bool,
    const CANDIDATES: usize,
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
    sad_scratch: &mut [f32; CANDIDATES],
    centre_smem: &mut [f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; ARGMIN_MAX_PLANES],
    plane_indices: &mut [u32; ARGMIN_MAX_PLANES],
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
    let level = SearchLevel {
        width,
        height,
        plane_dim,
        plane_lane,
        inverse_candidates: f32::from_bits(inverse_candidates_bits),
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
    let best = search_candidates::<
        BLKSIZE,
        RADIUS,
        FINE_THREADS,
        MODEL,
        WRITE_SAD,
        CANDIDATES,
        BLOCK_PIXELS,
        WINDOW_AREA,
    >(
        pyramid,
        &site,
        &level,
        &centres,
        sad_scratch,
        centre_smem,
        window,
        plane_sads,
        plane_indices,
    );

    if site.thread_id != 0 {
        return;
    }

    write_unchecked(mv_field, mv_slot, best.dx);
    write_unchecked(mv_field, mv_slot + 1, best.dy);

    if WRITE_SAD {
        let block_slot = conf_base + block_row * blocks_x + block_col;
        let means_base = grid.z * conf_stride;
        write_unchecked(sad, block_slot, best.sad);
        write_unchecked(sad, means_base + block_slot, best.mean);
    }
}

/// Emits one `mc_block_match_fine` entry per row of `(suffix, blksize, radius, write_sad, model)`.
///
/// The caller imports `mc_block_match_fine` and `spirv`.
macro_rules! fine_entries {
    ($(($suffix:ident, $blksize:literal, $radius:literal, $write_sad:literal, $model:literal)),* $(,)?) => {
        $(
            $crate::sized::sized_entries!(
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
                    #[spirv(workgroup)] sad_scratch: &mut [
                        f32;
                        $crate::motion::block_match::candidate_count($radius)
                    ],
                    #[spirv(workgroup)] centre_smem: &mut [f32; ($blksize * $blksize) as usize],
                    #[spirv(workgroup)] window: &mut [
                        f32;
                        $crate::motion::block_match::window_area($blksize, $radius)
                    ],
                    #[spirv(workgroup)] plane_sads: &mut [
                        f32;
                        $crate::motion::block_match::ARGMIN_MAX_PLANES
                    ],
                    #[spirv(workgroup)] plane_indices: &mut [
                        u32;
                        $crate::motion::block_match::ARGMIN_MAX_PLANES
                    ],
                ),
                [(
                    $suffix,
                    32,
                    $blksize,
                    $radius,
                    $write_sad,
                    $model,
                    { $crate::motion::block_match::candidate_count($radius) },
                    { ($blksize * $blksize) as usize },
                    { $crate::motion::block_match::window_area($blksize, $radius) }
                )],
            );
        )*
    };
}

pub(crate) use fine_entries;

fine_entries!((refine, 8, 1, false, false));

/// Finds each block's motion on one pyramid level and seeds the fine grid with it.
///
/// Every thread scores a share of the `(2 * RADIUS + 1)^2` candidates, and the lowest SAD is picked.
/// A tie picks the first in row-major order, and the zero offset wins a tie with that pick.
///
/// With `MODEL`, a second window centres on the camera model's prediction in `predictions`, and its
/// best replaces the zero window's only when its SAD is lower. An identity prediction, or one within
/// `RADIUS` of zero, adds no window.
///
/// This level of every frame is a slot of `pyramid`, the first `level_offset` values in and
/// `slot_pixels` values apart. One workgroup runs per block per neighbour, with the neighbour on z.
/// Neighbour `n` matches slot `neighbour_slots[n]` against `centre_slot` and writes its field
/// `n * mv_stride` values in.
///
/// The winner is scaled by `SCALE`, 2 raised to the coarse level, and written to every fine block
/// inside this block's region. `step` and `fine_step` are the coarse and fine block spacings.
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
    const CANDIDATES: usize,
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
    sad_scratch: &mut [f32; CANDIDATES],
    centre_smem: &mut [f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; ARGMIN_MAX_PLANES],
    plane_indices: &mut [u32; ARGMIN_MAX_PLANES],
) {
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
    let best =
        search_candidates::<BLKSIZE, RADIUS, THREADS, MODEL, false, CANDIDATES, BLOCK_PIXELS, WINDOW_AREA>(
            pyramid,
            &site,
            &level,
            &centres,
            sad_scratch,
            centre_smem,
            window,
            plane_sads,
            plane_indices,
        );

    if site.thread_id != 0 {
        return;
    }

    // Coarse blocks map to fine blocks by position, `col * step * SCALE / fine_step`. The two block
    // counts can round differently, so the last coarse block on each axis extends to the fine
    // grid's edge and every fine block is seeded exactly once.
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

/// Emits one `mc_block_match_coarse` entry per row of
/// `(suffix, threads, blksize, radius, scale, model)`.
///
/// The caller imports `mc_block_match_coarse` and `spirv`.
macro_rules! coarse_entries {
    (
        $((
            $suffix:ident,
            $threads:literal,
            $blksize:literal,
            $radius:literal,
            $scale:literal,
            $model:literal
        )),* $(,)?
    ) => {
        $(
            $crate::sized::sized_entries!(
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
                    #[spirv(workgroup)] sad_scratch: &mut [
                        f32;
                        $crate::motion::block_match::candidate_count($radius)
                    ],
                    #[spirv(workgroup)] centre_smem: &mut [f32; ($blksize * $blksize) as usize],
                    #[spirv(workgroup)] window: &mut [
                        f32;
                        $crate::motion::block_match::window_area($blksize, $radius)
                    ],
                    #[spirv(workgroup)] plane_sads: &mut [
                        f32;
                        $crate::motion::block_match::ARGMIN_MAX_PLANES
                    ],
                    #[spirv(workgroup)] plane_indices: &mut [
                        u32;
                        $crate::motion::block_match::ARGMIN_MAX_PLANES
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
                    { $crate::motion::block_match::candidate_count($radius) },
                    { ($blksize * $blksize) as usize },
                    { $crate::motion::block_match::window_area($blksize, $radius) }
                )],
            );
        )*
    };
}

pub(crate) use coarse_entries;

coarse_entries!((deep, 128, 8, 12, 4, false), (refit, 32, 8, 4, 2, true),);

/// Searches a window around each of a block's centres and keeps the best.
///
/// The first centre is the incumbent. With `MODEL` the second replaces it only when its SAD is
/// lower, so a tie keeps the incumbent, and a second centre equal to the first is skipped. With
/// `MEASURE_MEAN`, the result also carries the winning window's mean SAD. Only thread 0's result is
/// meaningful.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a position or a shared array the search reads"
)]
#[inline(always)]
fn search_candidates<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const THREADS: u32,
    const MODEL: bool,
    const MEASURE_MEAN: bool,
    const CANDIDATES: usize,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    pyramid: &[f32],
    site: &BlockSite,
    level: &SearchLevel,
    centres: &CentrePair,
    sad_scratch: &mut [f32; CANDIDATES],
    centre_smem: &mut [f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; ARGMIN_MAX_PLANES],
    plane_indices: &mut [u32; ARGMIN_MAX_PLANES],
) -> WindowBest {
    const {
        assert!(
            CANDIDATES == candidate_count(RADIUS),
            "one SAD per candidate offset"
        );
        assert!(
            BLOCK_PIXELS == (BLKSIZE * BLKSIZE) as usize,
            "one value per block pixel"
        );
        assert!(
            WINDOW_AREA == window_area(BLKSIZE, RADIUS),
            "one value per window pixel"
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
            THREADS as usize <= ARGMIN_MAX_PLANES * 8,
            "the per-plane buffers cover the workgroup at a plane width of 8"
        );
    };

    stage_centre::<BLKSIZE, THREADS, BLOCK_PIXELS>(pyramid, centre_smem, site, level);

    let first = centres.first;
    let incumbent =
        search_window::<BLKSIZE, RADIUS, THREADS, MEASURE_MEAN, CANDIDATES, BLOCK_PIXELS, WINDOW_AREA>(
            pyramid,
            site,
            level,
            first,
            sad_scratch,
            centre_smem,
            window,
            plane_sads,
            plane_indices,
        );

    let mut best = incumbent;
    if MODEL {
        let centre = centres.second;
        let repeats_first = (centre.dx == first.dx) & (centre.dy == first.dy);

        // Every thread reads the same centre, so the branch is uniform across the workgroup.
        if !repeats_first {
            let challenger = search_window::<
                BLKSIZE,
                RADIUS,
                THREADS,
                MEASURE_MEAN,
                CANDIDATES,
                BLOCK_PIXELS,
                WINDOW_AREA,
            >(
                pyramid,
                site,
                level,
                centre,
                sad_scratch,
                centre_smem,
                window,
                plane_sads,
                plane_indices,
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

/// Loads the block's own pixels into `centre_smem`, clamped to the level.
#[inline(always)]
pub(super) fn stage_centre<const BLKSIZE: u32, const THREADS: u32, const BLOCK_PIXELS: usize>(
    pyramid: &[f32],
    centre_smem: &mut [f32; BLOCK_PIXELS],
    site: &BlockSite,
    level: &SearchLevel,
) {
    let block_pixels = BLOCK_PIXELS as u32;
    let width = level.width as i32;
    let height = level.height as i32;
    let interior_x = (site.origin_x >= 0) & (site.origin_x + BLKSIZE as i32 <= width);
    let interior_y = (site.origin_y >= 0) & (site.origin_y + BLKSIZE as i32 <= height);

    let mut index = site.thread_id;
    if index < block_pixels {
        if interior_x & interior_y {
            let base = site.centre_base + (site.origin_y as u32) * level.width + (site.origin_x as u32);

            loop {
                let pixel_y = index / BLKSIZE;
                let pixel_x = index % BLKSIZE;
                let value = read_unchecked(pyramid, base + pixel_y * level.width + pixel_x);
                write_unchecked(centre_smem, index, value);
                index += THREADS;

                if index >= block_pixels {
                    break;
                }
            }
        } else {
            let last_x = width - 1;
            let last_y = height - 1;

            loop {
                let pixel_y = index / BLKSIZE;
                let pixel_x = index % BLKSIZE;
                let clamped_x = sclamp(site.origin_x + pixel_x as i32, 0, last_x) as u32;
                let clamped_y = sclamp(site.origin_y + pixel_y as i32, 0, last_y) as u32;
                let pixel_index = clamped_y * level.width + clamped_x;
                let value = read_unchecked(pyramid, site.centre_base + pixel_index);
                write_unchecked(centre_smem, index, value);
                index += THREADS;

                if index >= block_pixels {
                    break;
                }
            }
        }
    }
}

/// Scores every offset in the window around `centre` and returns the lowest.
///
/// A tie picks the first offset in row-major order, and the centre itself wins a tie with that
/// pick. With `MEASURE_MEAN`, thread 0 also sums every offset's SAD in row-major order for the
/// window's mean. Only thread 0's result is meaningful, and every thread must call it.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a position or a shared array the search reads"
)]
#[inline(always)]
fn search_window<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const THREADS: u32,
    const MEASURE_MEAN: bool,
    const CANDIDATES: usize,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    pyramid: &[f32],
    site: &BlockSite,
    level: &SearchLevel,
    centre: BlockVector,
    sad_scratch: &mut [f32; CANDIDATES],
    centre_smem: &[f32; BLOCK_PIXELS],
    window: &mut [f32; WINDOW_AREA],
    plane_sads: &mut [f32; ARGMIN_MAX_PLANES],
    plane_indices: &mut [u32; ARGMIN_MAX_PLANES],
) -> WindowBest {
    let window_side = 2 * RADIUS + 1;
    let candidates = CANDIDATES as u32;
    let reach = RADIUS as i32;

    let window_x0 = site.origin_x + centre.dx - reach;
    let window_y0 = site.origin_y + centre.dy - reach;
    stage_window::<BLKSIZE, RADIUS, THREADS, WINDOW_AREA>(
        pyramid,
        window,
        site.neighbour_base,
        window_x0,
        window_y0,
        site.thread_id,
        level,
    );

    sync_cube();

    blocked_window_sads::<BLKSIZE, RADIUS, THREADS, CANDIDATES, BLOCK_PIXELS, WINDOW_AREA>(
        centre_smem,
        window,
        sad_scratch,
        site.thread_id,
    );

    sync_cube();

    let fills_planes = THREADS.is_multiple_of(level.plane_dim);
    let best_index = parallel_argmin::<THREADS, CANDIDATES>(
        sad_scratch,
        plane_sads,
        plane_indices,
        site.thread_id,
        level,
        fills_planes,
    );

    let mut best_sad = UNSEARCHED_SAD;
    let mut mean_sad = 0.0_f32;
    let mut best_dx = centre.dx;
    let mut best_dy = centre.dy;

    if site.thread_id == 0 {
        if fills_planes {
            let found = best_index < candidates;
            let safe_index = best_index.min(candidates - 1);
            let found_sad = read_unchecked(sad_scratch, safe_index);
            let offset_x = (safe_index % window_side) as i32 - reach;
            let offset_y = (safe_index / window_side) as i32 - reach;
            best_sad = if found { found_sad } else { UNSEARCHED_SAD };
            best_dx = if found { centre.dx + offset_x } else { centre.dx };
            best_dy = if found { centre.dy + offset_y } else { centre.dy };
        } else {
            let mut dy = 0;
            loop {
                let mut dx = 0;
                loop {
                    let candidate_sad = read_unchecked(sad_scratch, dy * window_side + dx);
                    if candidate_sad < best_sad {
                        best_sad = candidate_sad;
                        best_dx = centre.dx + (dx as i32 - reach);
                        best_dy = centre.dy + (dy as i32 - reach);
                    }

                    dx += 1;

                    if dx >= window_side {
                        break;
                    }
                }

                dy += 1;

                if dy >= window_side {
                    break;
                }
            }
        }

        // A tie resolves to the centre. On a flat block every candidate ties at zero, and any other
        // winner would warp in unpreferred pixels with a perfect confidence.
        let centre_sad = read_unchecked(sad_scratch, RADIUS * window_side + RADIUS);
        if centre_sad <= best_sad {
            best_sad = centre_sad;
            best_dx = centre.dx;
            best_dy = centre.dy;
        }

        if MEASURE_MEAN {
            let mut total = 0.0_f32;
            let mut index = 0;
            loop {
                total += read_unchecked(sad_scratch, index);
                index += 1;

                if index >= candidates {
                    break;
                }
            }

            mean_sad = total * level.inverse_candidates;
        }
    }

    WindowBest {
        sad: best_sad,
        mean: mean_sad,
        dx: best_dx,
        dy: best_dy,
    }
}

/// Stages every neighbour pixel the search reaches into `window`, clamped to the level.
///
/// The frame starts `neighbour_base` values into `pyramid`. Window row `window_y` and column
/// `window_x` hold the pixel at `(window_x0 + window_x, window_y0 + window_y)`.
#[inline(always)]
fn stage_window<const BLKSIZE: u32, const RADIUS: u32, const THREADS: u32, const WINDOW_AREA: usize>(
    pyramid: &[f32],
    window: &mut [f32; WINDOW_AREA],
    neighbour_base: u32,
    window_x0: i32,
    window_y0: i32,
    thread_id: u32,
    level: &SearchLevel,
) {
    let stride = const { window_stride(BLKSIZE, RADIUS) };
    let rows = const { BLKSIZE + 2 * RADIUS };
    let area = WINDOW_AREA as u32;
    let width = level.width as i32;
    let height = level.height as i32;
    let interior_x = (window_x0 >= 0) & (window_x0 + stride as i32 <= width);
    let interior_y = (window_y0 >= 0) & (window_y0 + rows as i32 <= height);

    let mut index = thread_id;
    if index < area {
        if interior_x & interior_y {
            let base = neighbour_base + (window_y0 as u32) * level.width + (window_x0 as u32);

            loop {
                let window_y = index / stride;
                let window_x = index % stride;
                let value = read_unchecked(pyramid, base + window_y * level.width + window_x);
                write_unchecked(window, index, value);
                index += THREADS;

                if index >= area {
                    break;
                }
            }
        } else {
            let last_x = width - 1;
            let last_y = height - 1;

            loop {
                let window_y = index / stride;
                let window_x = index % stride;
                let source_x = sclamp(window_x0 + window_x as i32, 0, last_x) as u32;
                let source_y = sclamp(window_y0 + window_y as i32, 0, last_y) as u32;
                let pixel_index = source_y * level.width + source_x;
                let value = read_unchecked(pyramid, neighbour_base + pixel_index);
                write_unchecked(window, index, value);
                index += THREADS;

                if index >= area {
                    break;
                }
            }
        }
    }
}

/// Writes the SAD of every candidate offset into `sad_scratch`, indexed `dy * window_side + dx`.
///
/// Each work item covers one candidate row and [OFFSETS_PER_THREAD] adjacent offsets along it. It
/// loads each window row into registers once and scores all of its offsets from them. Every SAD
/// sums its pixels in row-major order, one block row at a time.
#[inline(always)]
fn blocked_window_sads<
    const BLKSIZE: u32,
    const RADIUS: u32,
    const THREADS: u32,
    const CANDIDATES: usize,
    const BLOCK_PIXELS: usize,
    const WINDOW_AREA: usize,
>(
    centre_smem: &[f32; BLOCK_PIXELS],
    window: &[f32; WINDOW_AREA],
    sad_scratch: &mut [f32; CANDIDATES],
    thread_id: u32,
) {
    let window_side = 2 * RADIUS + 1;
    let groups_per_row = window_side.div_ceil(OFFSETS_PER_THREAD);
    let work_items = window_side * groups_per_row;
    let row_span = BLKSIZE + OFFSETS_PER_THREAD - 1;
    let stride = window_stride(BLKSIZE, RADIUS);

    let mut item = thread_id;
    if item < work_items {
        loop {
            let dy = item / groups_per_row;
            let first_dx = (item % groups_per_row) * OFFSETS_PER_THREAD;

            let mut sads = [0.0_f32; OFFSETS_PER_THREAD as usize];
            let mut iy = 0;
            loop {
                let row_start = (iy + dy) * stride + first_dx;
                let mut row = [0.0_f32; MAX_ROW_SPAN];
                unroll!(I in 0..18 => {
                    if I < row_span {
                        let value = read_unchecked(window, row_start + I);
                        write_unchecked(&mut row, I, value);
                    }
                });

                unroll!(IX in 0..16 => {
                    if IX < BLKSIZE {
                        let centre_value = read_unchecked(centre_smem, iy * BLKSIZE + IX);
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

                iy += 1;

                if iy >= BLKSIZE {
                    break;
                }
            }

            unroll!(K in 0..3 => {
                let dx = first_dx + K;
                if dx < window_side {
                    let total = read_unchecked(&sads, K);
                    write_unchecked(sad_scratch, dy * window_side + dx, total);
                }
            });

            item += THREADS;

            if item >= work_items {
                break;
            }
        }
    }
}

/// The index of the lowest SAD in `sad_scratch`, the lowest index on a tie.
///
/// It returns what a row-major scan with a strict `<` returns. Each lane scans every
/// `THREADS`-th candidate, each plane keeps its lowest SAD and then the lowest index holding it, and
/// every lane combines the planes' winners in plane order.
///
/// Plane reductions are only defined on whole planes, so when `fills_planes` is false it skips the
/// search and returns [NO_CANDIDATE]. Every thread of the workgroup must call it with the same
/// `fills_planes`.
#[inline(always)]
fn parallel_argmin<const THREADS: u32, const CANDIDATES: usize>(
    sad_scratch: &[f32; CANDIDATES],
    plane_sads: &mut [f32; ARGMIN_MAX_PLANES],
    plane_indices: &mut [u32; ARGMIN_MAX_PLANES],
    thread_id: u32,
    level: &SearchLevel,
    fills_planes: bool,
) -> u32 {
    let candidates = CANDIDATES as u32;

    if fills_planes {
        let mut lane_sad = UNSEARCHED_SAD;
        let mut lane_index = NO_CANDIDATE;
        let mut index = thread_id;

        if index < candidates {
            loop {
                let sad = read_unchecked(sad_scratch, index);
                if sad < lane_sad {
                    lane_sad = sad;
                    lane_index = index;
                }

                index += THREADS;

                if index >= candidates {
                    break;
                }
            }
        }

        let plane_sad = plane_min_f32(lane_sad);
        let tied_index = if lane_sad == plane_sad {
            lane_index
        } else {
            NO_CANDIDATE
        };
        let plane_index = plane_min_u32(tied_index);

        let plane = thread_id / level.plane_dim;
        if level.plane_lane == 0 {
            write_unchecked(plane_sads, plane, plane_sad);
            write_unchecked(plane_indices, plane, plane_index);
        }
    }

    sync_cube();

    let mut best_index = NO_CANDIDATE;

    if fills_planes {
        let planes = THREADS / level.plane_dim;
        let mut best_sad = read_unchecked(plane_sads, 0);
        best_index = read_unchecked(plane_indices, 0);

        if planes > 1 {
            let mut other = 1;
            loop {
                let sad = read_unchecked(plane_sads, other);
                let candidate_index = read_unchecked(plane_indices, other);
                let lower = sad < best_sad;
                let lower_tie = (sad == best_sad) & (candidate_index < best_index);
                if lower | lower_tie {
                    best_sad = sad;
                    best_index = candidate_index;
                }

                other += 1;

                if other >= planes {
                    break;
                }
            }
        }
    }

    best_index
}
