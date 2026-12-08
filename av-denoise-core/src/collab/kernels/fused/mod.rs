pub(crate) mod batched;
mod cell_map;
pub(crate) mod centre;
mod colour;
pub(crate) mod distance;
pub(crate) mod grain_distance;
pub(crate) mod grid;
pub(crate) mod motion_members;
pub(crate) mod pooled;
pub(crate) mod shape;
pub(crate) mod sliding;
mod split;
pub(crate) mod tile;
pub(crate) mod variant;

use cubecl::prelude::*;

pub(crate) use self::cell_map::cell_map_value;
use self::cell_map::mapped_luma_scale;
use self::centre::centre_search;
use self::colour::{PatchColour, patch_colour, threshold_gains};
use self::grain_distance::{grain_share_unit, lag_zero_share};
use self::grid::{grid_fwd, grid_inv};
use self::motion_members::place_motion_members;
use self::pooled::pooled_threshold;
use self::shape::{SearchCursor, SearchShape};
pub use self::split::{MEMBER_WORDS, collab_filter, collab_search};
use self::tile::load_centre_tile;
pub use self::variant::{
    Centre,
    CollabVariant,
    GROUP_LANES,
    TRANSPOSE_REGION_FLOATS,
    Walk,
    tile_height,
    tile_width,
};
use super::aggregate::scatter_patch;
use super::group::{clamp_top_left, unpack_t};
use super::plane_ops::{UNFILLED_DISTANCE, group_base, plane_ssd_reduce8, transpose8};
use super::transforms::{
    RECIPROCAL_FLOOR,
    dct8_reg_fwd,
    dct8_reg_inv,
    haar_reg_fwd_level,
    haar_reg_inv_level,
    safe_reciprocal,
};
use crate::collab::{MAX_K, MAX_TEMPORAL_RADIUS, PATCH_AREA, PATCH_SIZE, STEP};
use crate::engine::kernels::read_line;
use crate::nlmeans::kernels::helpers::channel_scale;
use crate::noise::{
    DERIVED_FLAT_CUT,
    DERIVED_SIGMA,
    DERIVED_SIGMA_SCALE,
    DERIVED_SPECTRUM,
    DERIVED_WEIGHT_SCALE,
};

/// The bits of a group word that hold the member count.
pub const GROUP_SIZE_MASK: u32 = 0xFF;

/// The group word bit set when the group is a volume grid.
pub const GROUP_USES_GRID: u32 = 0x100;

/// The patch-to-flat-cut AC ratio at and below which a luma band takes its full factor.
pub(crate) const LOCAL_RAISE_LO: f32 = 1.0;

/// The patch-to-flat-cut AC ratio at and above which a luma band keeps a factor of 1.
pub(crate) const LOCAL_RAISE_HI: f32 = 3.0;

// The widest neighbour index packed is `2 * radius`, and `pack_pos_t`'s 6-bit `t` field silently
// corrupts the word at 64 or more.
const _: () = assert!(
    2 * MAX_TEMPORAL_RADIUS < 64,
    "pack_pos_t's 6-bit t field must hold every neighbour index collab_fused packs"
);

// A lane holds one 8-value column of each of `MAX_K` members, so the group fits `PATCH_AREA`
// slots only while the group size and the patch side match. The stack transform's predicate
// ladder also names the levels 8, 4 and 2 outright.
const _: () = assert!(
    MAX_K == PATCH_SIZE && MAX_K == 8,
    "collab_fused's per-lane group array and its three-level stack transform are written for \
     MAX_K == PATCH_SIZE == 8"
);

/// Groups each reference patch with its most similar patches, hard-thresholds the group in the
/// transform domain and scatters every member back into its own frame.
///
/// A cube of `8 * variant.groups` threads owns `variant.groups` reference patches. Each 8-lane
/// group owns one, and lane `sub` owns column `sub` of every patch the group touches, so candidate
/// reads and scatter writes are coalesced and `plane_ssd_reduce8` completes each distance.
/// Candidates are read from global memory or, when tiled, from shared memory. The fixed-point
/// scatter adds integers, so the output does not depend on `variant.groups`.
///
/// Every lane must reach every barrier, since a barrier reached by only part of a workgroup is
/// undefined. The `transpose8` barriers sit in fully unrolled loops with no runtime condition around
/// them. A group past the end of a row, which every 1080p row has, works on a clamped copy of the
/// last real reference and is gated only where it writes.
///
/// The centre frame contributes the `spatial_radius` rectangle around the reference, clipped to
/// the frame, and the best eight positions are kept.
/// [pin_self_match](crate::collab::kernels::fused::centre::pin_self_match) holds the self-match in
/// slot 0. The first `MAX_K / grid_frames` positions become volume anchors. In each neighbour
/// frame an anchor's member is the anchor moved by the whole-pixel vector of its nearest motion
/// block, with no search. A block whose confidence is below `c_min` gives no member, and neither
/// does a position already in the group.
///
/// A member is a `pack_pos_t` word, and member `s * grid_frames + t` is frame `t` of volume `s`.
/// The grid is used when the spatial search held at least `MAX_K` positions, `k_max` is `MAX_K`
/// and every volume filled. Otherwise the group falls back to the single-frame group, its
/// positions rounded down to a power of two and capped at `k_max`. A block skipped by `c_min` can
/// leave a volume short of frames, which makes the group fall back, so `c_min` can change the
/// output.
///
/// For each channel, every member runs through a 2D DCT as a column pass, a transpose and a row
/// pass. A grid group then runs a Haar along time and across volumes, and a fallback group a Haar
/// across its stack. The transforms unroll fully, which keeps the whole group in registers. A
/// coefficient survives when its magnitude reaches `lambda_ht` standard deviations of its
/// propagated noise, with every member carrying `sigma[c]^2`. The group DC of the spatial DC
/// always survives, because a group's mean brightness is signal. Both transforms then invert.
///
/// With `pooled` set, `pooled_threshold` keeps a coefficient on the mean energy of itself and its
/// four frequency neighbours, against `channel_lambda * pool_ratio`.
///
/// With `colour_on` set, each chroma threshold scales by its channel's colour gain at the
/// reference's mean colour. `colour_gains` holds one log gain table per channel and `colour_means`
/// the block means of the centre frame, on the 8-bit scale `colour_scale` maps a sample onto.
///
/// `noise_map` holds one luma noise level per 8x8 cell, in 8-bit codes, row-major. Luma reads it
/// bilinearly between cell centres at the reference's centre. Where it has a value, the luma
/// threshold scales by that level over the frame's raw sigma, while the group weight keeps the
/// plain sigma. A NaN or non-positive value has no value.
///
/// `group_weight` gets `1 / sum(v_j)` over the kept coefficients, the inverse-variance weight, so
/// a group that keeps more coefficients is trusted more. It comes from channel 0 only, because
/// luma dominates and one weight per group keeps aggregation simple. The derived weight scale maps
/// it into the fixed-point band before the scatter.
///
/// `ring` holds frames in ring-slot order. `ring_scalar` is the same buffer bound as single floats.
/// `centre_slot` is the slot the pass is centred on. `neighbour_slots` maps a packed neighbour
/// index to its slot. `accum` and `wsum` hold one region per slot, so a neighbour-frame member
/// scatters into its own frame's region. `accum_scale` is the fixed-point scale of that scatter.
/// `noise` is the derived noise buffer, which gives the sigma of each channel and the weight scale.
/// `kaiser` holds
/// [kaiser_window](crate::collab::kernels::aggregate::kaiser_window)'s taps. `dct_profile` holds
/// [dct_noise_profile](crate::collab::kernels::transforms::dct_noise_profile)'s values, and
/// coefficient `(u, v)`'s variance scales by `dct_profile[u] * dct_profile[v]`.
/// `grid_frames` is the frames per volume from [grid_frames](crate::collab::grid_frames), and 1
/// compiles the grid out.
///
/// `variant` picks how the searches run, and every variant gives the same output.
/// [Walk::Uniform](crate::collab::kernels::fused::Walk::Uniform) walks both searches over fixed
/// comptime rectangles and masks the positions the clipped walk skips, so every group in a plane
/// takes the same turns. The CUDA backend lowers each group-scoped shuffle to a `__shfl_*_sync` over
/// the whole warp, so on Volta and later the clipped walk's different trip counts deadlock the warp.
/// [needs_warp_uniform_search](crate::collab::needs_warp_uniform_search) names the runtimes that
/// only run the uniform walk.
/// [Centre::Tiled](crate::collab::kernels::fused::Centre::Tiled) loads the union of the cube's
/// centre search windows into shared memory once and reads every centre candidate from it, in the
/// same order as the ring.
/// `batched` scores 8 centre candidates per round of shuffles and inserts them in walk order.
///
/// With `grain_matching` set, every centre-frame candidate distance drops the grain's expected
/// share under the autocovariance in `grain_autocov`, as
/// [grain_corrected_distance](crate::collab::kernels::fused::grain_distance::grain_corrected_distance)
/// computes it. Without it `grain_autocov` is never read.
///
/// `search_ring` is an f16 copy of `ring`, with `S` as `half::f16`, that the candidate distances
/// read when `f16_search` is set. The reference columns always come from `ring`, and the member
/// stack reads each value as a single float from `ring_scalar`. With `f16_search` unset
/// `search_ring` is never read and can be the f32 `ring`, which keeps every f16 type out of the
/// kernel.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer or comptime shape the kernel binds"
)]
pub fn collab_fused<S: Float, N: Size>(
    ring: &[Vector<f32, N>],
    ring_scalar: &[f32],
    search_ring: &[Vector<S, N>],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    noise: &[f32],
    colour_gains: &[f32],
    colour_means: &[f32],
    noise_map: &[f32],
    dct_profile: &[f32],
    kaiser: &[f32],
    grain_autocov: &[f32],
    accum: &mut [Atomic<i32>],
    wsum: &mut [Atomic<i32>],
    group_weight: &mut [f32],
    centre_slot: u32,
    c_min: f32,
    lambda_ht: f32,
    accum_scale: f32,
    colour_scale: f32,
    colour_on: u32,
    #[comptime] f16_search: bool,
    #[comptime] radius: u32,
    #[comptime] grid_frames: u32,
    #[comptime] mv_stride: u32,
    #[comptime] conf_stride: u32,
    #[comptime] blk_step: u32,
    #[comptime] blksize: u32,
    #[comptime] blocks_x: u32,
    #[comptime] blocks_y: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
    #[comptime] channels: u32,
    #[comptime] k_max: u32,
    #[comptime] spatial_radius: u32,
    #[comptime] refs_x: u32,
    pool_ratio: f32,
    #[comptime] pooled: bool,
    #[comptime] grain_matching: bool,
    #[comptime] variant: CollabVariant,
) {
    let thread_id = UNIT_POS_X;
    let group = thread_id / 8u32;
    let sub = thread_id % 8u32;
    let base = group_base();
    let groups = comptime!(variant.groups);

    let max_x = comptime!(width - PATCH_SIZE);
    let max_y = comptime!(height - PATCH_SIZE);
    let shape = comptime!(SearchShape {
        f16_search,
        spatial_radius,
        width,
        height,
        channels,
        grain_matching,
    });

    let transpose_floats = comptime!(groups * TRANSPOSE_REGION_FLOATS);
    let mut transpose_buf = Shared::<[f32]>::new_slice(transpose_floats as usize);

    let centre = comptime!(variant.centre);
    let lanes = comptime!(variant.lanes());
    let tile_len = comptime!(variant.tile_elements(spatial_radius, channels));
    let mut tile = Shared::<[S]>::new_slice(tile_len as usize);

    // A dead group works on the last real reference of the row, so every read stays inside the
    // frame and every lane reaches every barrier. `live` stops it writing.
    let ref_x_index = CUBE_POS_X * groups + group;
    let live = ref_x_index < refs_x;
    let ref_x_clamped = ref_x_index.min(refs_x - 1u32);

    let ref_x = (ref_x_clamped * STEP).min(max_x);
    let ref_y = (CUBE_POS_Y * STEP).min(max_y);

    // The tile's corner is the first reference's search window corner, so every window of the
    // cube lies inside it.
    let first_ref_x = (CUBE_POS_X * groups * STEP).min(max_x);
    let tile_x0 = clamp_top_left(first_ref_x as i32 - spatial_radius as i32, max_x);
    let tile_y0 = clamp_top_left(ref_y as i32 - spatial_radius as i32, max_y);

    if comptime!(centre == Centre::Tiled) {
        let tile_w = comptime!(tile_width(groups, spatial_radius));
        let tile_h = comptime!(tile_height(spatial_radius));
        load_centre_tile(
            ring,
            search_ring,
            &mut tile,
            tile_x0,
            tile_y0,
            centre_slot,
            tile_w,
            tile_h,
            lanes,
            shape,
        );
        sync_cube();
    }

    let current = load_reference_column(ring, ref_x, ref_y, centre_slot, sub, width, height, channels);

    // The channel scale multiplies the completed 64-pixel distance, not each squared difference.
    let scale = channel_scale(channels);
    let grain_unit = grain_share_unit(scale);
    let grain_zero = lag_zero_share(grain_autocov, grain_unit, shape);

    let cursor = SearchCursor {
        rx: ref_x,
        ry: ref_y,
        tile_x0,
        tile_y0,
        centre_slot,
        sub,
        base,
        scale,
        grain_unit,
        grain_zero,
    };
    let mut member_pos = Array::<u32>::new(MAX_K as usize);
    let group_word = search_group(
        ring,
        search_ring,
        &tile,
        mv_field,
        confidence,
        neighbour_slots,
        current.as_slice(),
        grain_autocov,
        &cursor,
        c_min,
        member_pos.as_mut_slice(),
        variant,
        radius,
        grid_frames,
        mv_stride,
        conf_stride,
        blk_step,
        blksize,
        blocks_x,
        blocks_y,
        k_max,
        shape,
    );

    let ref_idx = CUBE_POS_Y * refs_x + ref_x_clamped;
    let k_use = group_word & GROUP_SIZE_MASK;
    let use_grid = (group_word & GROUP_USES_GRID) != 0u32;
    let column_first = column_sum_of(current.as_slice(), 0u32, channels);
    let column_second = column_sum_of(current.as_slice(), 1u32, channels);
    let colour = patch_colour(ref_x, ref_y, colour_scale, colour_on, width);

    filter_group(
        ring_scalar,
        neighbour_slots,
        noise,
        colour_gains,
        colour_means,
        noise_map,
        dct_profile,
        kaiser,
        accum,
        wsum,
        group_weight,
        &mut transpose_buf,
        member_pos.as_slice(),
        k_use,
        use_grid,
        column_first,
        column_second,
        &colour,
        ref_x,
        ref_y,
        ref_idx,
        live,
        centre_slot,
        sub,
        group,
        lambda_ht,
        accum_scale,
        pool_ratio,
        grid_frames,
        width,
        height,
        channels,
        pooled,
    );
}

/// Column `sub` of the patch at `(x, y)` in frame `slot`, every channel, row by row.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer or comptime shape the load reads"
)]
pub(crate) fn load_reference_column<N: Size>(
    ring: &[Vector<f32, N>],
    x: u32,
    y: u32,
    slot: u32,
    sub: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
    #[comptime] channels: u32,
) -> Array<f32> {
    let mut column = Array::<f32>::new(comptime!(PATCH_SIZE * channels) as usize);

    #[unroll]
    for r in 0..PATCH_SIZE {
        let pixel = read_line(ring, x + sub, y + r, slot, width, height);
        #[unroll]
        for c in 0..channels {
            column[(r * channels + c) as usize] = pixel.extract(c as usize);
        }
    }

    column
}

/// The sum of channel `channel` down a column loaded by [load_reference_column], 0 for a channel
/// the column does not hold.
#[cube]
pub(crate) fn column_sum_of(column: &[f32], #[comptime] channel: u32, #[comptime] channels: u32) -> f32 {
    let mut column_sum = 0.0f32;

    if comptime!(channel < channels) {
        #[unroll]
        for r in 0..PATCH_SIZE {
            column_sum += column[(r * channels + channel) as usize];
        }
    }

    column_sum
}

/// Finds the group of the reference at the cursor and writes its members to `member_pos`.
///
/// Every lane of the group ends up holding the same members. Returns the group word, the member
/// count in the low 8 bits with [GROUP_USES_GRID] set when the group is a volume grid.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer or comptime shape the search reads"
)]
pub(crate) fn search_group<S: Float, N: Size>(
    ring: &[Vector<f32, N>],
    search_ring: &[Vector<S, N>],
    tile: &Shared<[S]>,
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    current: &[f32],
    grain_autocov: &[f32],
    cursor: &SearchCursor,
    c_min: f32,
    member_pos: &mut [u32],
    #[comptime] variant: CollabVariant,
    #[comptime] radius: u32,
    #[comptime] grid_frames: u32,
    #[comptime] mv_stride: u32,
    #[comptime] conf_stride: u32,
    #[comptime] blk_step: u32,
    #[comptime] blksize: u32,
    #[comptime] blocks_x: u32,
    #[comptime] blocks_y: u32,
    #[comptime] k_max: u32,
    #[comptime] shape: SearchShape,
) -> u32 {
    let width = comptime!(shape.width);
    let height = comptime!(shape.height);
    let channels = comptime!(shape.channels);
    let sub = cursor.sub;

    // An unplaced candidate carries `UNFILLED_DISTANCE` and the self-match carries `-1.0e38`.
    // cubecl treats consts as comptime, so the slot takes the constant through `runtime()`.
    let mut best_d = UNFILLED_DISTANCE.runtime();
    let mut best_pos = 0u32;

    let n_live = centre_search(
        ring,
        search_ring,
        tile,
        current,
        grain_autocov,
        cursor,
        &mut best_d,
        &mut best_pos,
        variant,
        shape,
    );

    let mut k_use = 1u32;
    while k_use * 2u32 <= n_live && k_use * 2u32 <= k_max {
        k_use *= 2u32;
    }

    // The single-frame group, which is also the fallback. Lane `i` holds member `i`.
    #[unroll]
    for m in 0..MAX_K {
        member_pos[m as usize] = plane_shuffle(best_pos, cursor.base + m);
    }

    let mut use_grid = false;
    if comptime!(grid_frames > 1 && k_max == MAX_K) {
        let volumes = comptime!(MAX_K / grid_frames);
        let tail = comptime!(grid_frames - 1);

        let mut grid_pos = Array::<u32>::new(MAX_K as usize);
        let mut grid_d = Array::<f32>::new(MAX_K as usize);

        #[unroll]
        for volume in 0..volumes {
            let first = comptime!(volume * grid_frames);
            let anchor_packed = member_pos[volume as usize];
            let anchor_x = anchor_packed & 0x1FFFu32;
            let anchor_y = (anchor_packed >> 13u32) & 0x1FFFu32;

            grid_pos[first as usize] = anchor_packed;
            grid_d[first as usize] = 0.0f32;
            #[unroll]
            for j in 0..tail {
                grid_pos[comptime!(first + 1 + j) as usize] = 0u32;
                grid_d[comptime!(first + 1 + j) as usize] = UNFILLED_DISTANCE;
            }

            let mut anchor = Array::<f32>::new(comptime!(PATCH_SIZE * channels) as usize);
            #[unroll]
            for r in 0..PATCH_SIZE {
                let pixel = read_line(
                    ring,
                    anchor_x + sub,
                    anchor_y + r,
                    cursor.centre_slot,
                    width,
                    height,
                );
                #[unroll]
                for c in 0..channels {
                    anchor[(r * channels + c) as usize] = pixel.extract(c as usize);
                }
            }

            place_motion_members(
                ring,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                anchor.as_slice(),
                anchor_x,
                anchor_y,
                sub,
                cursor.scale,
                c_min,
                grid_d.as_mut_slice(),
                grid_pos.as_mut_slice(),
                comptime!(first + 1),
                tail,
                radius,
                mv_stride,
                conf_stride,
                blk_step,
                blksize,
                blocks_x,
                blocks_y,
                shape,
            );
        }

        // The list is ascending, so a filled last slot means the whole volume is filled.
        use_grid = k_use == MAX_K;
        #[unroll]
        for volume in 0..volumes {
            let last = comptime!(volume * grid_frames + tail) as usize;
            use_grid = use_grid && grid_d[last] < UNFILLED_DISTANCE;
        }

        #[unroll]
        for m in 0..MAX_K {
            member_pos[m as usize] = select(use_grid, grid_pos[m as usize], member_pos[m as usize]);
        }
        k_use = select(use_grid, MAX_K, k_use);
    }

    let grid_flag = select(use_grid, GROUP_USES_GRID, 0u32);
    k_use | grid_flag
}

/// Filters the group in `member_pos` and scatters every member back into its own frame.
///
/// `column_first` and `column_second` are lane `sub`'s sums of channels 0 and 1 down the reference
/// column. The group sums them into the patch means the colour gains read.
/// `live` gates every write.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer or comptime shape the filter binds"
)]
pub(crate) fn filter_group(
    ring_scalar: &[f32],
    neighbour_slots: &[u32],
    noise: &[f32],
    colour_gains: &[f32],
    colour_means: &[f32],
    noise_map: &[f32],
    dct_profile: &[f32],
    kaiser: &[f32],
    accum: &mut [Atomic<i32>],
    wsum: &mut [Atomic<i32>],
    group_weight: &mut [f32],
    transpose_buf: &mut Shared<[f32]>,
    member_pos: &[u32],
    k_use: u32,
    use_grid: bool,
    column_first: f32,
    column_second: f32,
    colour: &PatchColour,
    ref_x: u32,
    ref_y: u32,
    ref_idx: u32,
    live: bool,
    centre_slot: u32,
    sub: u32,
    group: u32,
    lambda_ht: f32,
    accum_scale: f32,
    pool_ratio: f32,
    #[comptime] grid_frames: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
    #[comptime] channels: u32,
    #[comptime] pooled: bool,
) {
    // Lane `sub` ends up owning vertical frequency `sub`, so its half of the separable profile is
    // read once.
    let prof_sub = dct_profile[sub as usize];

    let weight_scale = noise[DERIVED_WEIGHT_SCALE as usize];

    // Each chroma gain scales its own channel's threshold, and luma scales by the noise map. Every
    // scale is exactly 1 with its input off, which leaves each threshold as it was.
    let mut first_lambda = lambda_ht;
    let mut second_lambda = lambda_ht;
    let mut raise_weight = 0.0f32;
    if comptime!(channels == 1) {
        let map_value = cell_map_value(noise_map, ref_x, ref_y, width, height);
        let derived_sigma = noise[DERIVED_SIGMA as usize];
        let sigma_scale = noise[DERIVED_SIGMA_SCALE as usize];
        let luma_scale = mapped_luma_scale(map_value, derived_sigma, sigma_scale);
        first_lambda = lambda_ht * luma_scale;

        // Every lane reaches the reductions, so the group stays converged.
        let patch_ac = reference_patch_ac(ring_scalar, ref_x, ref_y, centre_slot, sub, width, height);
        let flat_cut = noise[DERIVED_FLAT_CUT as usize];
        raise_weight = local_raise_weight(patch_ac, flat_cut);
    }

    if comptime!(channels > 1) {
        // Every lane reaches the reductions, so the group stays converged.
        let patch_first = plane_ssd_reduce8(column_first) / comptime!(PATCH_AREA as f32);
        let patch_second = plane_ssd_reduce8(column_second) / comptime!(PATCH_AREA as f32);
        let (first_gain, second_gain) =
            threshold_gains(colour_gains, colour_means, colour, patch_first, patch_second);
        first_lambda = lambda_ht * first_gain;
        second_lambda = lambda_ht * second_gain;
    }

    // Computed from channel 0 and reused by every later channel's scatter.
    let mut scaled_weight = 0.0f32;

    // The channel loop runs at runtime, which keeps one copy of the filter in the kernel. Every
    // loop inside it unrolls, and its comptime trip count keeps every lane on every barrier.
    for c in 0..channels {
        let sigma_index = DERIVED_SIGMA + c;
        let sigma_c = noise[sigma_index as usize];
        let base_sig2 = sigma_c * sigma_c;

        // Lane `sub` holds `stack[m * 8 + r]` for member `m`, row `r`, read from the member's own
        // frame.
        let mut stack = Array::<f32>::new(PATCH_AREA as usize);
        let mut member_variance = Array::<f32>::new(MAX_K as usize);
        #[unroll]
        for m in 0..MAX_K {
            let position = member_pos[m as usize];
            let member_x = position & 0x1FFFu32;
            let member_y = (position >> 13u32) & 0x1FFFu32;
            let src_slot = member_frame_slot(position, neighbour_slots, centre_slot);
            member_variance[m as usize] = base_sig2;

            // Each value reads as a single float, so the runtime channel indexes it directly.
            #[unroll]
            for r in 0..PATCH_SIZE {
                let line_index = (src_slot * height + member_y + r) * width + member_x + sub;
                let value_index = line_index * channels + c;
                stack[(m * PATCH_SIZE + r) as usize] = ring_scalar[value_index as usize];
            }
        }

        // Every member starts at the channel's variance and the ladders only average pairs, so each
        // coefficient's variance is `base_sig2` exactly and the ladders are skipped.

        // Lane `sub` comes out holding coefficient `(u = i, v = sub)` at slot `i`.
        #[unroll]
        for m in 0..MAX_K {
            let mut line = Array::<f32>::new(PATCH_SIZE as usize);
            #[unroll]
            for i in 0..PATCH_SIZE {
                line[i as usize] = stack[(m * PATCH_SIZE + i) as usize];
            }
            dct8_reg_fwd(line.as_mut_slice());
            transpose8(transpose_buf, line.as_mut_slice(), sub, group);
            dct8_reg_fwd(line.as_mut_slice());
            #[unroll]
            for i in 0..PATCH_SIZE {
                stack[(m * PATCH_SIZE + i) as usize] = line[i as usize];
            }
        }

        // A lane owns every member at each of its positions, so nothing crosses lanes here.
        if comptime!(grid_frames > 1) {
            if use_grid {
                grid_fwd(stack.as_mut_slice(), grid_frames);
            } else {
                stack_haar_fwd(stack.as_mut_slice(), k_use);
            }
        } else {
            stack_haar_fwd(stack.as_mut_slice(), k_use);
        }

        let channel_lambda = select(c == 0u32, first_lambda, second_lambda);
        // Lane `sub` holds band `i + sub` at slot `i`, so its factors are the 8 words from band
        // `sub`, each raised to the patch's raise weight. Word 0 is always 1, which keeps the
        // spatial DC at its plain threshold. Chroma reads no factors.
        let mut retained_v = 0.0f32;
        if comptime!(pooled) {
            let threshold = channel_lambda * pool_ratio;
            if comptime!(channels == 1) {
                let mut band = Array::<f32>::new(PATCH_SIZE as usize);
                #[unroll]
                for i in 0..PATCH_SIZE {
                    let band_index = DERIVED_SPECTRUM + i + sub;
                    let factor = noise[band_index as usize];
                    band[i as usize] = f32::powf(factor, raise_weight);
                }

                retained_v = pooled_threshold(
                    stack.as_mut_slice(),
                    member_variance.as_slice(),
                    dct_profile,
                    band.as_slice(),
                    prof_sub,
                    sub,
                    k_use,
                    threshold,
                    channel_lambda,
                    true,
                );
            } else {
                // The unbanded threshold never reads its band slice, so the profile stands in.
                retained_v = pooled_threshold(
                    stack.as_mut_slice(),
                    member_variance.as_slice(),
                    dct_profile,
                    dct_profile,
                    prof_sub,
                    sub,
                    k_use,
                    threshold,
                    channel_lambda,
                    false,
                );
            }
        } else {
            #[unroll]
            for i in 0..PATCH_SIZE {
                let factor = dct_profile[i as usize] * prof_sub;
                let band_index = comptime!(DERIVED_SPECTRUM + i);
                let slot_lambda = if comptime!(channels == 1) {
                    let band_factor = noise[(band_index + sub) as usize];
                    let local_factor = f32::powf(band_factor, raise_weight);
                    channel_lambda * local_factor
                } else {
                    channel_lambda
                };

                #[unroll]
                for j in 0..MAX_K {
                    if j < k_use {
                        let coeff_variance = member_variance[j as usize] * factor;
                        let slot = (j * PATCH_SIZE + i) as usize;
                        let mut keep = f32::abs(stack[slot]) >= slot_lambda * f32::sqrt(coeff_variance);
                        #[expect(
                            clippy::collapsible_if,
                            reason = "the outer condition of the group-DC exception is comptime, so \
                                      nesting elides the inner test in 63 of the 64 unrolled \
                                      positions rather than emitting it and ANDing a constant \
                                      false into it"
                        )]
                        if comptime!(j == 0u32 && i == 0u32) {
                            if sub == 0u32 {
                                keep = true;
                            }
                        }
                        if keep {
                            retained_v += coeff_variance;
                        } else {
                            stack[slot] = 0.0f32;
                        }
                    }
                }
            }
        }

        // The scatter needs the weight, so the reduction runs before the inverse transforms. It
        // runs for every channel so every lane reaches its shuffles, and only channel 0 keeps it.
        let sum = plane_ssd_reduce8(retained_v);
        let weight = safe_reciprocal(sum, RECIPROCAL_FLOOR);
        let first_channel = c == 0u32;
        if live && sub == 0u32 && first_channel {
            group_weight[ref_idx as usize] = weight;
        }

        scaled_weight = select(first_channel, weight * weight_scale, scaled_weight);

        // The inverse runs in the opposite order, which leaves the lane holding a column again so
        // the scatter is coalesced.
        if comptime!(grid_frames > 1) {
            if use_grid {
                grid_inv(stack.as_mut_slice(), grid_frames);
            } else {
                stack_haar_inv(stack.as_mut_slice(), k_use);
            }
        } else {
            stack_haar_inv(stack.as_mut_slice(), k_use);
        }

        #[unroll]
        for m in 0..MAX_K {
            let mut line = Array::<f32>::new(PATCH_SIZE as usize);
            #[unroll]
            for i in 0..PATCH_SIZE {
                line[i as usize] = stack[(m * PATCH_SIZE + i) as usize];
            }
            dct8_reg_inv(line.as_mut_slice());
            transpose8(transpose_buf, line.as_mut_slice(), sub, group);
            dct8_reg_inv(line.as_mut_slice());
            #[unroll]
            for i in 0..PATCH_SIZE {
                stack[(m * PATCH_SIZE + i) as usize] = line[i as usize];
            }
        }

        // Every member is written back into its own frame's region, so neighbour-frame members
        // feed the cross-frame ring.
        #[unroll]
        for m in 0..MAX_K {
            if live && m < k_use {
                let position = member_pos[m as usize];
                let member_x = position & 0x1FFFu32;
                let member_y = (position >> 13u32) & 0x1FFFu32;
                let dst_slot = member_frame_slot(position, neighbour_slots, centre_slot);
                #[unroll]
                for r in 0..PATCH_SIZE {
                    scatter_patch(
                        accum,
                        wsum,
                        kaiser,
                        stack[(m * PATCH_SIZE + r) as usize],
                        scaled_weight,
                        member_x,
                        member_y,
                        r * PATCH_SIZE + sub,
                        first_channel && comptime!(r == 0u32),
                        c,
                        width,
                        channels,
                        dst_slot,
                        comptime!(width * height),
                        accum_scale,
                    );
                }
            }
        }
    }
}

/// The AC energy of the reference patch at `ref_x, ref_y` on the centre frame.
///
/// It is the sum of squared deviations from the patch mean. Lane `sub` reads column `sub` and
/// every lane gets the group's total.
#[cube]
fn reference_patch_ac(
    ring_scalar: &[f32],
    ref_x: u32,
    ref_y: u32,
    centre_slot: u32,
    sub: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
) -> f32 {
    let mut column = Array::<f32>::new(PATCH_SIZE as usize);
    let mut column_sum = 0.0f32;
    #[unroll]
    for r in 0..PATCH_SIZE {
        let line_index = (centre_slot * height + ref_y + r) * width + ref_x + sub;
        let value = ring_scalar[line_index as usize];
        column[r as usize] = value;
        column_sum += value;
    }

    let patch_sum = plane_ssd_reduce8(column_sum);
    let patch_mean = patch_sum / comptime!(PATCH_AREA as f32);

    let mut column_energy = 0.0f32;
    #[unroll]
    for r in 0..PATCH_SIZE {
        let centred = column[r as usize] - patch_mean;
        column_energy += centred * centred;
    }

    plane_ssd_reduce8(column_energy)
}

/// The power a patch raises each luma band factor to.
///
/// It is 1 for a patch at or below [LOCAL_RAISE_LO] times the frame's flat cut, and falls linearly
/// to 0 at [LOCAL_RAISE_HI] times it. A frame with no flat cut gives 0.
#[cube]
fn local_raise_weight(patch_ac: f32, flat_cut: f32) -> f32 {
    let safe_cut = f32::max(flat_cut, 1.0e-20f32);
    let ratio = patch_ac / safe_cut;
    let span = comptime!(LOCAL_RAISE_HI - LOCAL_RAISE_LO);
    let blend = (LOCAL_RAISE_HI - ratio) / span;
    let weight = f32::clamp(blend, 0.0f32, 1.0f32);

    select(flat_cut > 0.0f32, weight, 0.0f32)
}

/// The ring slot of the frame a packed member position lies in.
///
/// Recomputed where it is used rather than held in an array across the filter, which keeps eight
/// more registers free through the transforms (the filter runs at SIMD8 and spills on Intel).
#[cube]
fn member_frame_slot(position: u32, neighbour_slots: &[u32], centre_slot: u32) -> u32 {
    let neighbour_field = unpack_t(position);
    let mut slot = centre_slot;
    if neighbour_field > 0u32 {
        slot = neighbour_slots[(neighbour_field - 1u32) as usize];
    }
    slot
}

/// The stack Haar for a single-frame group of `k_use` members.
#[cube]
fn stack_haar_fwd(stack: &mut [f32], k_use: u32) {
    if k_use >= 8u32 {
        haar_reg_fwd_level(stack, 8u32);
    }
    if k_use >= 4u32 {
        haar_reg_fwd_level(stack, 4u32);
    }
    if k_use >= 2u32 {
        haar_reg_fwd_level(stack, 2u32);
    }
}

/// The inverse of `stack_haar_fwd`.
#[cube]
fn stack_haar_inv(stack: &mut [f32], k_use: u32) {
    if k_use >= 2u32 {
        haar_reg_inv_level(stack, 2u32);
    }
    if k_use >= 4u32 {
        haar_reg_inv_level(stack, 4u32);
    }
    if k_use >= 8u32 {
        haar_reg_inv_level(stack, 8u32);
    }
}
