#![cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::MotionCtx;
use super::global::AFFINE_WORDS;
use super::kernels::{BLOCK_MATCH_THREADS, coarse_match_threads, mc_block_match_coarse, mc_block_match_fine};
use super::pyramid::{level_dims, pyramid_level_offset, pyramid_pixels_per_frame, pyramid_slot_pixels};

/// The frames and fields one block-match launch covers.
///
/// Every frame is a slot of `pyramid`. Neighbour `n` matches slot `neighbour_slots[n]` against
/// `centre_slot` and writes its vectors `n` motion-field strides into `mv_field`, as [MotionCtx]
/// lays them out.
///
/// With `predictions`, every block also searches around its neighbour's camera model prediction,
/// [AFFINE_WORDS] words per neighbour. With `sad`, the fine pass writes each block's winning SAD
/// in the confidence layout, then each block's window mean SAD in the same layout after it.
pub(crate) struct MatchTargets<'a> {
    pub pyramid: &'a Handle,
    /// Frame slots the pyramid holds.
    pub frame_count: u32,
    pub centre_slot: u32,
    /// One `u32` ring slot per neighbour.
    pub neighbour_slots: &'a Handle,
    pub neighbours: u32,
    pub mv_field: &'a Handle,
    /// `i32` values `mv_field` holds.
    pub mv_len: usize,
    pub predictions: Option<&'a Handle>,
    /// Holds twice `neighbours` confidence strides of `f32` when set.
    pub sad: Option<&'a Handle>,
}

/// The smallest pyramid level the coarse pass searches, and how its blocks map onto the fine grid.
pub(crate) struct CoarseLevel {
    /// The level's width in pixels.
    pub width: u32,
    /// The level's height in pixels.
    pub height: u32,
    /// Where the level starts in the pyramid, in values.
    pub level_offset: u32,
    /// The values between frame slots on the level.
    pub slot_pixels: u32,
    /// 2 raised to the level.
    pub scale: u32,
    /// The side of one coarse block in pixels.
    pub blksize: u32,
    /// The pixels between coarse blocks.
    pub step: u32,
    /// Coarse blocks along x.
    pub blocks_x: u32,
    /// Coarse blocks along y.
    pub blocks_y: u32,
}

/// The coarse level of a search over `frame_count` pyramid slots, or `None` with a single level.
pub(crate) fn coarse_level(
    motion_ctx: &MotionCtx,
    width: u32,
    height: u32,
    frame_count: u32,
) -> Option<CoarseLevel> {
    if motion_ctx.pyramid_levels <= 1 {
        return None;
    }

    let level = motion_ctx.pyramid_levels - 1;
    let (level_width, level_height) = level_dims(width, height, level);
    let level_offset = pyramid_level_offset(width, height, frame_count, level, motion_ctx.align);
    let slot_pixels = pyramid_slot_pixels(width, height, level, motion_ctx.align);
    let scale = 1u32 << level;
    // A coarse block covers the same content as a fine block scaled down by `scale`.
    let content_blksize = (motion_ctx.blksize / scale).max(2);
    let blksize = content_blksize * motion_ctx.coarse_block_factor;
    let step = (motion_ctx.step / scale).max(1);

    Some(CoarseLevel {
        width: level_width,
        height: level_height,
        level_offset,
        slot_pixels,
        scale,
        blksize,
        step,
        blocks_x: level_width.div_ceil(step).max(1),
        blocks_y: level_height.div_ceil(step).max(1),
    })
}

/// Estimates how each neighbour frame moved relative to the centre frame.
///
/// A coarse pass on the smallest pyramid level seeds a fine pass at full resolution, which writes
/// each neighbour's `mv_field` slice. Both passes search around the camera model's prediction too
/// when `targets` carries one, and keep their existing seed unless the prediction scores a lower
/// SAD.
pub(crate) fn run_block_search(
    client: &Client,
    motion_ctx: &MotionCtx,
    width: u32,
    height: u32,
    targets: &MatchTargets<'_>,
) {
    let pyramid_pixels = pyramid_pixels_per_frame(width, height, motion_ctx.pyramid_levels, motion_ctx.align);
    let pyramid_len = pyramid_pixels * targets.frame_count as usize;
    let slots_len = targets.neighbours as usize;
    let mv_stride = motion_ctx.mv_stride();
    let coarse = coarse_level(motion_ctx, width, height, targets.frame_count);
    let seeded = coarse.is_some();

    if let Some(coarse) = coarse {
        let grid = CubeCount::new_3d(coarse.blocks_x, coarse.blocks_y, targets.neighbours);
        // One cube per image block, with its threads sharing the scoring work.
        let threads = coarse_match_threads(motion_ctx.coarse_search_radius);
        let dim = CubeDim::new_1d(threads);
        let pyramid = targets.pyramid.clone();
        let neighbour_slots = targets.neighbour_slots.clone();
        let mv_field = targets.mv_field.clone();
        let (predictions, predictions_len) = prediction_binding(targets, pyramid_len);
        let model_candidate = targets.predictions.is_some();

        unsafe {
            let pyramid_arg = BufferArg::from_raw_parts(pyramid, pyramid_len);
            let neighbour_slots_arg = BufferArg::from_raw_parts(neighbour_slots, slots_len);
            let mv_field_arg = BufferArg::from_raw_parts(mv_field, targets.mv_len);
            let predictions_arg = BufferArg::from_raw_parts(predictions, predictions_len);

            mc_block_match_coarse::launch_unchecked(
                client,
                grid,
                dim,
                pyramid_arg,
                neighbour_slots_arg,
                mv_field_arg,
                predictions_arg,
                targets.centre_slot,
                model_candidate,
                coarse.width,
                coarse.height,
                coarse.level_offset,
                coarse.slot_pixels,
                coarse.blksize,
                coarse.step,
                motion_ctx.coarse_search_radius,
                coarse.scale,
                motion_ctx.blocks_x,
                motion_ctx.blocks_y,
                motion_ctx.step,
                mv_stride,
            );
        }
    }

    // A single level has no coarse seed, and the fine pass then treats the seed as zero.
    let use_seed = u32::from(seeded);
    let search_radius = motion_ctx.search_radius;
    launch_fine(
        client,
        motion_ctx,
        width,
        height,
        targets,
        search_radius,
        use_seed,
    );
}

/// Refines the seed already sitting in each neighbour's `mv_field` slice.
///
/// It searches `refine_radius` around the seed at full resolution and writes the corrected vector
/// back.
pub(crate) fn run_seeded_refine(
    client: &Client,
    motion_ctx: &MotionCtx,
    width: u32,
    height: u32,
    targets: &MatchTargets<'_>,
    refine_radius: u32,
) {
    launch_fine(client, motion_ctx, width, height, targets, refine_radius, 1u32);
}

/// Launches the fine block match at pyramid level 0 over every neighbour in `targets`.
fn launch_fine(
    client: &Client,
    motion_ctx: &MotionCtx,
    width: u32,
    height: u32,
    targets: &MatchTargets<'_>,
    search_radius: u32,
    use_seed: u32,
) {
    let pyramid_pixels = pyramid_pixels_per_frame(width, height, motion_ctx.pyramid_levels, motion_ctx.align);
    let pyramid_len = pyramid_pixels * targets.frame_count as usize;
    let slots_len = targets.neighbours as usize;
    let (fine_width, fine_height) = level_dims(width, height, 0);
    let slot_pixels = pyramid_slot_pixels(width, height, 0, motion_ctx.align);
    let mv_stride = motion_ctx.mv_stride();
    let conf_stride = motion_ctx.conf_stride();
    let grid = CubeCount::new_3d(motion_ctx.blocks_x, motion_ctx.blocks_y, targets.neighbours);
    let dim = CubeDim::new_1d(BLOCK_MATCH_THREADS);
    let pyramid = targets.pyramid.clone();
    let neighbour_slots = targets.neighbour_slots.clone();
    let mv_field = targets.mv_field.clone();
    let (predictions, predictions_len) = prediction_binding(targets, pyramid_len);
    let model_candidate = targets.predictions.is_some();
    let write_sad = targets.sad.is_some();
    // An unwritten SAD output binds the pyramid, which the kernel then never indexes.
    let (sad, sad_len) = match targets.sad {
        Some(handle) => (handle.clone(), (2 * targets.neighbours * conf_stride) as usize),
        None => (targets.pyramid.clone(), pyramid_len),
    };

    unsafe {
        let pyramid_arg = BufferArg::from_raw_parts(pyramid, pyramid_len);
        let neighbour_slots_arg = BufferArg::from_raw_parts(neighbour_slots, slots_len);
        let mv_field_arg = BufferArg::from_raw_parts(mv_field, targets.mv_len);
        let sad_arg = BufferArg::from_raw_parts(sad, sad_len);
        let predictions_arg = BufferArg::from_raw_parts(predictions, predictions_len);

        mc_block_match_fine::launch_unchecked(
            client,
            grid,
            dim,
            pyramid_arg,
            neighbour_slots_arg,
            mv_field_arg,
            sad_arg,
            predictions_arg,
            targets.centre_slot,
            write_sad,
            model_candidate,
            fine_width,
            fine_height,
            slot_pixels,
            motion_ctx.blksize,
            motion_ctx.step,
            search_radius,
            use_seed,
            motion_ctx.blocks_x,
            mv_stride,
            conf_stride,
        );
    }
}

/// The predictions buffer and its length, or the pyramid as a placeholder without one.
fn prediction_binding(targets: &MatchTargets<'_>, pyramid_len: usize) -> (Handle, usize) {
    match targets.predictions {
        Some(handle) => {
            let words = targets.neighbours * AFFINE_WORDS;
            (handle.clone(), words as usize)
        },
        None => (targets.pyramid.clone(), pyramid_len),
    }
}
