use cubecl::prelude::*;
use cubecl::server::Handle;

use super::runner::{CubeclRunner, MatchRunner, SearchJob};
use super::{frame_shifted_by, shift_clamped};
use crate::engine::align::StorageAlign;
use crate::motion::{MatchTargets, MotionCtx, pyramid_pixels_per_frame, run_block_search, run_pyramid_build};
use crate::tune::gpu::{read_i32, zeroed_words};
use crate::tune::tests::fixtures::{noisy_copy, noisy_field_over, upload};
use crate::tune::tests::runtime::test_client;

const BLKSIZE: u32 = 16;
const OVERLAP: u32 = 8;
const SEARCH_RADIUS: u32 = 4;

/// The side of the square frame [check_level0_at_one_level] searches.
pub(crate) const LEVEL0_CHECK_SIDE: u32 = 64;

/// A block search of `blksize` blocks overlapping by `overlap` over a `width` by `height` frame.
fn search_ctx(
    blksize: u32,
    overlap: u32,
    search_radius: u32,
    pyramid_levels: u32,
    width: u32,
    height: u32,
) -> MotionCtx {
    let align = StorageAlign::new(32);
    let step = blksize - overlap;

    MotionCtx::new(blksize, step, search_radius, pyramid_levels, width, height, align)
}

/// Builds a frame from two independent halves, each shifted within its own half.
///
/// Clamping per half keeps a block deep inside one half from ever depending on the other.
fn split_half_frame(
    width: u32,
    height: u32,
    half: u32,
    left: &[f32],
    right: &[f32],
    left_shift: i32,
    right_shift: i32,
) -> Vec<f32> {
    let mut frame = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            if x < half {
                let left_x = shift_clamped(x as i32, left_shift, half as i32) as u32;
                frame[index] = left[(y * half + left_x) as usize];
            } else {
                let right_x = shift_clamped((x - half) as i32, right_shift, half as i32) as u32;
                frame[index] = right[(y * half + right_x) as usize];
            }
        }
    }
    frame
}

/// Builds the pyramids of `base` and `neighbour` and returns the field the block search of `ctx`
/// matches `base` against `neighbour` with.
fn block_search_field(ctx: &MotionCtx, width: u32, height: u32, base: &[f32], neighbour: &[f32]) -> Vec<i32> {
    let client = test_client();
    let mut frames = base.to_vec();
    frames.extend_from_slice(neighbour);
    let pyramid = build_two_frame_pyramid(&client, ctx, width, height, &frames);

    search_pyramid(&client, ctx, width, height, &pyramid)
}

/// Builds both slots of the pyramid of the two-frame luma ring `frames`.
fn build_two_frame_pyramid(
    client: &Client,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    frames: &[f32],
) -> Handle {
    let ring = upload(client, frames);
    let pyramid_pixels = pyramid_pixels_per_frame(width, height, ctx.pyramid_levels, ctx.align);
    let pyramid = client.empty(2 * pyramid_pixels * size_of::<f32>());

    for slot in 0..2 {
        let built = run_pyramid_build(client, ctx, width, height, 2, slot, &ring, &pyramid, 1);
        built.expect("the pyramid builds");
    }

    pyramid
}

/// The field the block search of `ctx` matches pyramid slot 0 against slot 1 with.
fn search_pyramid(client: &Client, ctx: &MotionCtx, width: u32, height: u32, pyramid: &Handle) -> Vec<i32> {
    let neighbour_table = [1u32];
    let neighbour_bytes = u32::as_bytes(&neighbour_table);
    let neighbour_slots = client.create_from_slice(neighbour_bytes);
    let mv_len = ctx.mv_stride() as usize;
    let mv_field = zeroed_words(client, mv_len);
    let targets = MatchTargets {
        pyramid,
        frame_count: 2,
        centre_slot: 0,
        neighbour_slots: &neighbour_slots,
        neighbours: 1,
        mv_field: &mv_field,
        mv_len,
        predictions: None,
        sad: None,
    };
    run_block_search(client, ctx, width, height, &targets);

    read_i32(client, &mv_field, mv_len).expect("the field reads back")
}

/// At this geometry the coarse and fine grids have the same block count, so seeding must map by
/// position rather than by doubling the index.
///
/// Each half moves by its own amount, and a block seeded from the wrong half lands outside the
/// fine search window. Both shifts are multiples of the pyramid scale, so the coarse level sees an
/// exact half-size copy. Left-half blocks always seed from left-half blocks here, so only the right
/// half shows the defect.
#[test]
fn coarse_seeding_handles_equal_grids() {
    let width = 128u32;
    let height = 64u32;
    let half = 64u32;

    let motion_ctx = search_ctx(8, 4, 3, 2, width, height);

    // Recomputes the coarse grid width to confirm this geometry gives equal grids.
    let coarse_scale = 1u32 << (motion_ctx.pyramid_levels - 1);
    let coarse_step = (motion_ctx.step / coarse_scale).max(1);
    let coarse_width = width / coarse_scale;
    let coarse_blocks_x = coarse_width.div_ceil(coarse_step).max(1);
    assert_eq!(
        coarse_blocks_x, motion_ctx.blocks_x,
        "test premise: this geometry must give equal coarse/fine grids"
    );

    let left = noisy_copy(half, 0.5, 0.2, 201);
    let right = noisy_copy(half, 0.5, 0.2, 202);
    let left_shift = 4i32;
    let right_shift = -4i32;

    let base = split_half_frame(width, height, half, &left, &right, 0, 0);
    let shifted = split_half_frame(width, height, half, &left, &right, left_shift, right_shift);

    let data = block_search_field(&motion_ctx, width, height, &base, &shifted);

    // Deep inside each half, clear of the boundary at x=64 and the frame edges by well over
    // `search_radius + blksize` (11).
    let block_y = 4u32;
    let left_block_x = 8u32;
    let right_block_x = 24u32;
    let left_index = ((block_y * motion_ctx.blocks_x + left_block_x) * 2) as usize;
    let right_index = ((block_y * motion_ctx.blocks_x + right_block_x) * 2) as usize;

    assert_eq!(
        (data[left_index], data[left_index + 1]),
        (left_shift, 0),
        "left-half block should recover the left half's own motion ({left_shift}, 0), got ({}, {})",
        data[left_index],
        data[left_index + 1],
    );
    assert_eq!(
        (data[right_index], data[right_index + 1]),
        (right_shift, 0),
        "right-half block should recover the right half's own motion ({right_shift}, 0), got \
         ({}, {}); a wrong value here means it was seeded from the wrong (left-half) coarse block",
        data[right_index],
        data[right_index + 1],
    );
}

/// At a step of 1 the coarse step floors to 1, giving a genuine 2:1 fine to coarse grid.
///
/// Position-based seeding must then reduce to plain index doubling, both for uniform motion and
/// for halves moving in opposite directions.
#[test]
fn coarse_seeding_still_correct_at_half_grid() {
    let width = 48u32;
    let height = 16u32;
    let half = 24u32;

    let motion_ctx = search_ctx(4, 3, 2, 2, width, height);

    let coarse_scale = 1u32 << (motion_ctx.pyramid_levels - 1);
    let coarse_step = (motion_ctx.step / coarse_scale).max(1);
    let coarse_width = width / coarse_scale;
    let coarse_height = height / coarse_scale;
    let coarse_blocks_x = coarse_width.div_ceil(coarse_step).max(1);
    let coarse_blocks_y = coarse_height.div_ceil(coarse_step).max(1);
    assert_eq!(
        motion_ctx.step, 1,
        "test premise: step must floor-clamp coarse_step to 1"
    );
    assert_eq!(
        motion_ctx.blocks_x,
        2 * coarse_blocks_x,
        "test premise: this geometry must give a genuine 2:1 fine:coarse ratio in x"
    );
    assert_eq!(
        motion_ctx.blocks_y,
        2 * coarse_blocks_y,
        "test premise: this geometry must give a genuine 2:1 fine:coarse ratio in y"
    );

    let left = noisy_copy(half, 0.5, 0.2, 301);
    let right = noisy_copy(half, 0.5, 0.2, 302);

    // Deep inside each half, clear of the boundary at x=24 and the frame edges by well over
    // `search_radius + blksize` (6).
    let block_y = 6u32;
    let left_block_x = 10u32;
    let right_block_x = 32u32;

    let mv_at = |left_shift: i32, right_shift: i32| -> ((i32, i32), (i32, i32)) {
        let base = split_half_frame(width, height, half, &left, &right, 0, 0);
        let shifted = split_half_frame(width, height, half, &left, &right, left_shift, right_shift);
        let data = block_search_field(&motion_ctx, width, height, &base, &shifted);
        let left_index = ((block_y * motion_ctx.blocks_x + left_block_x) * 2) as usize;
        let right_index = ((block_y * motion_ctx.blocks_x + right_block_x) * 2) as usize;
        (
            (data[left_index], data[left_index + 1]),
            (data[right_index], data[right_index + 1]),
        )
    };

    // Both halves share one vector here, so any coarse block seeds any fine block correctly.
    let (uniform_left, uniform_right) = mv_at(2, 2);
    assert_eq!(
        uniform_left,
        (2, 0),
        "uniform motion: left block got {uniform_left:?}"
    );
    assert_eq!(
        uniform_right,
        (2, 0),
        "uniform motion: right block got {uniform_right:?}"
    );

    // The halves move oppositely, so a fine block only recovers its own half's motion when it is
    // seeded from the coarse block covering the same region.
    let (varying_left, varying_right) = mv_at(2, -2);
    assert_eq!(
        varying_left,
        (2, 0),
        "varying motion: left block got {varying_left:?}"
    );
    assert_eq!(
        varying_right,
        (-2, 0),
        "varying motion: right block got {varying_right:?}"
    );
}

/// With a single pyramid level the fine pass runs unseeded straight off level 0, so a skipped
/// level 0 extraction leaves the recovered vector unrelated to the shift.
#[test]
fn pyramid_level0_extracted_at_one_level() {
    let client = test_client();
    let side = LEVEL0_CHECK_SIDE;
    let motion_ctx = search_ctx(BLKSIZE, OVERLAP, SEARCH_RADIUS, 1, side, side);

    let build = |frames: &[f32]| build_two_frame_pyramid(&client, &motion_ctx, side, side, frames);
    check_level0_at_one_level(&client, &motion_ctx, build);
}

/// Checks that the one-level block search of `ctx` recovers a clean shift at an interior block.
///
/// `build_pyramid` builds both slots of the pyramid of a [LEVEL0_CHECK_SIDE] square two-frame luma
/// ring on `client`, a frame and its shifted copy.
pub(crate) fn check_level0_at_one_level(
    client: &Client,
    ctx: &MotionCtx,
    build_pyramid: impl Fn(&[f32]) -> Handle,
) {
    let side = LEVEL0_CHECK_SIDE;
    let shift_x = 2i32;
    let shift_y = 1i32;

    let world = noisy_copy(side, 0.5, 0.2, 77);
    let shifted = frame_shifted_by(&world, side, side, shift_x, shift_y);
    let mut frames = world;
    frames.extend_from_slice(&shifted);

    let pyramid = build_pyramid(&frames);
    let field = search_pyramid(client, ctx, side, side, &pyramid);

    // An interior block, well clear of the frame edges.
    let block_x = ctx.blocks_x / 2;
    let block_y = ctx.blocks_y / 2;
    let mv_index = ((block_y * ctx.blocks_x + block_x) * 2) as usize;
    let vector = (field[mv_index], field[mv_index + 1]);

    assert_eq!(
        vector,
        (shift_x, shift_y),
        "a clean ({shift_x}, {shift_y}) shift with one level should give exactly that vector at an \
         interior block once level 0 is extracted, got {vector:?}",
    );
}

/// The coarse and fine block counts round up over different widths and steps, so at some sizes
/// the coarse grid ends one fine block short and its last block must reach the trailing edge.
///
/// An unseeded trailing block keeps whatever the motion field already held. The shift escapes the
/// unseeded search window but is reachable through a correct seed. It is negative because a
/// trailing-edge block can only tell apart offsets that pull content in from the interior, so a
/// positive shift there is unrecoverable by any search.
#[test]
fn coarse_seeding_covers_ragged_last_block() {
    let runner = CubeclRunner::new();
    check_coarse_seeding_covers_ragged_last_block(&runner);
}

/// Checks [coarse_seeding_covers_ragged_last_block] on `runner` with the camera producer's refit
/// search.
pub(crate) fn check_coarse_seeding_covers_ragged_last_block(runner: &dyn MatchRunner) {
    let shift = -6i32;

    // A ragged side of 57 is one more than a multiple of the step (8), so the coarse grid ends one
    // block short on that axis. The even side of 64 is an exact multiple. Each case is ragged on
    // one axis only, because two odd sides can never give a pixel count that meets the ring
    // buffers' 32-byte frame-stride alignment.
    let ragged_side = 57u32;
    let even_side = 64u32;
    let align = runner.align();
    let step = BLKSIZE - OVERLAP;

    let build_mv_field = |width: u32, height: u32| -> (MotionCtx, Vec<i32>) {
        let motion_ctx = MotionCtx::new(BLKSIZE, step, SEARCH_RADIUS, 2, width, height, align);
        let flat = vec![0.5f32; (width * height) as usize];
        let world = noisy_field_over(&flat, width, height, 0.2, 57);
        let shifted = frame_shifted_by(&world, width, height, shift, shift);
        let mut frames = world;
        frames.extend_from_slice(&shifted);
        let job = SearchJob {
            ctx: &motion_ctx,
            width,
            height,
            frames: &frames,
            predictions: None,
        };
        let data = runner.block_search(&job);
        (motion_ctx, data)
    };
    let mv_at = |motion_ctx: &MotionCtx, data: &[i32], block_x: u32, block_y: u32| -> (i32, i32) {
        let mv_index = ((block_y * motion_ctx.blocks_x + block_x) * 2) as usize;
        (data[mv_index], data[mv_index + 1])
    };
    // Recomputes the coarse grid to confirm the named axis is ragged and the other is equal.
    let assert_ragged_on = |motion_ctx: &MotionCtx, width: u32, height: u32, ragged_axis_is_x: bool| {
        let coarse_scale = 1u32 << (motion_ctx.pyramid_levels - 1);
        let coarse_step = (motion_ctx.step / coarse_scale).max(1);
        let coarse_blocks_x = (width / coarse_scale).div_ceil(coarse_step).max(1);
        let coarse_blocks_y = (height / coarse_scale).div_ceil(coarse_step).max(1);

        if ragged_axis_is_x {
            assert_eq!(
                width % motion_ctx.step,
                1,
                "test premise: width must be step*k + 1"
            );
            assert_eq!(
                coarse_blocks_x,
                motion_ctx.blocks_x - 1,
                "test premise: ragged coarse grid, one block short in x"
            );
            assert_eq!(
                coarse_blocks_y, motion_ctx.blocks_y,
                "test premise: y axis is an ordinary equal grid here"
            );
        } else {
            assert_eq!(
                height % motion_ctx.step,
                1,
                "test premise: height must be step*k + 1"
            );
            assert_eq!(
                coarse_blocks_y,
                motion_ctx.blocks_y - 1,
                "test premise: ragged coarse grid, one block short in y"
            );
            assert_eq!(
                coarse_blocks_x, motion_ctx.blocks_x,
                "test premise: x axis is an ordinary equal grid here"
            );
        }
    };

    // X-axis case, the last column at a non-edge row.
    let (x_case_ctx, x_case_field) = build_mv_field(ragged_side, even_side);
    assert_ragged_on(&x_case_ctx, ragged_side, even_side, true);
    let middle_x = x_case_ctx.blocks_x / 2;
    let middle_y = x_case_ctx.blocks_y / 2;
    let interior_mv = mv_at(&x_case_ctx, &x_case_field, middle_x, middle_y);
    assert_eq!(
        interior_mv,
        (shift, shift),
        "interior control block (x-axis case) should recover ({shift}, {shift})"
    );
    let last_column_mv = mv_at(&x_case_ctx, &x_case_field, x_case_ctx.blocks_x - 1, middle_y);
    assert_eq!(
        last_column_mv,
        (shift, shift),
        "last-column block (x-axis coverage gap) should recover ({shift}, {shift})"
    );

    // Y-axis case, the last row at a non-edge column, using the transposed frame size.
    let (y_case_ctx, y_case_field) = build_mv_field(even_side, ragged_side);
    assert_ragged_on(&y_case_ctx, even_side, ragged_side, false);
    let middle_x = y_case_ctx.blocks_x / 2;
    let middle_y = y_case_ctx.blocks_y / 2;
    let interior_mv = mv_at(&y_case_ctx, &y_case_field, middle_x, middle_y);
    assert_eq!(
        interior_mv,
        (shift, shift),
        "interior control block (y-axis case) should recover ({shift}, {shift})"
    );
    let last_row_mv = mv_at(&y_case_ctx, &y_case_field, middle_x, y_case_ctx.blocks_y - 1);
    assert_eq!(
        last_row_mv,
        (shift, shift),
        "last-row block (y-axis coverage gap) should recover ({shift}, {shift})"
    );
}
