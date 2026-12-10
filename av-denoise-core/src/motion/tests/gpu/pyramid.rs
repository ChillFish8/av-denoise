use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{MotionParityCase, UNWRITTEN, gpu_align, hashed_values, shared_align};
use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_same_bits, assert_sum_parity, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, GpuError};
use crate::motion::gpu::pyramid::{
    run_pyramid_build as gpu_pyramid_build,
    run_pyramid_downscale as gpu_downscale,
};
use crate::motion::pyramid::{pyramid_slot_byte_offset, run_pyramid_downscale};
use crate::motion::tests::seeding::{LEVEL0_CHECK_SIDE, check_level0_at_one_level};
use crate::motion::{MAX_PYRAMID_LEVELS, MotionCtx, level_dims, pyramid_pixels_per_frame, run_pyramid_build};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

/// Frame slots of each test ring and pyramid.
const FRAMES: u32 = 3;

/// The slot each test builds, the last so its windows end at the end of the buffers.
const SLOT: u32 = FRAMES - 1;

/// Frame slots of the producer's pyramid, which the downscale alone runs on.
const PRODUCER_FRAMES: u32 = 2;

const BLKSIZE: u32 = 16;
const STEP: u32 = 8;
const SEARCH_RADIUS: u32 = 4;

/// The block search the test pyramids are laid out for, with `levels` levels.
fn pyramid_ctx(width: u32, height: u32, levels: u32, align: StorageAlign) -> MotionCtx {
    MotionCtx::new(BLKSIZE, STEP, SEARCH_RADIUS, levels, width, height, align)
}

/// The words of a pyramid of `frames` slots for `ctx`, every one unwritten.
fn unwritten_pyramid(ctx: &MotionCtx, width: u32, height: u32, frames: u32) -> Vec<f32> {
    let per_frame = pyramid_pixels_per_frame(width, height, ctx.pyramid_levels, ctx.align);
    vec![UNWRITTEN; per_frame * frames as usize]
}

/// The pyramid and ring words one build reads and writes.
struct BuildInput {
    /// The interleaved frame ring.
    ring: Vec<f32>,
    /// The pyramid before the build.
    pyramid: Vec<f32>,
}

fn cubecl_build(client: &Client, ctx: &MotionCtx, case: MotionParityCase, input: &BuildInput) -> Vec<f32> {
    let ring = upload(client, &input.ring);
    let pyramid = upload(client, &input.pyramid);

    let built = run_pyramid_build(
        client,
        ctx,
        case.width,
        case.height,
        FRAMES,
        SLOT,
        &ring,
        &pyramid,
        case.channels,
    );
    built.expect("the cubecl pyramid builds");

    read_cubecl(client, pyramid)
}

fn rust_gpu_build(
    client: &GpuClient,
    ctx: &MotionCtx,
    case: MotionParityCase,
    input: &BuildInput,
) -> Vec<f32> {
    let ring = client.upload(&input.ring).expect("upload the ring");
    let pyramid = client.upload(&input.pyramid).expect("upload the pyramid");

    let built = gpu_pyramid_build(
        client,
        ctx,
        case.width,
        case.height,
        FRAMES,
        SLOT,
        &ring,
        &pyramid,
        case.channels,
    );
    built.expect("the rust-gpu pyramid builds");

    client.read(&pyramid).expect("read the pyramid")
}

#[test]
fn pyramid_build_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = shared_align(&cubecl, &gpu);

    for case in MotionParityCase::all() {
        let ctx = pyramid_ctx(case.width, case.height, MAX_PYRAMID_LEVELS, align);
        let ring_len = case.pixels() * FRAMES as usize * case.channels as usize;
        let input = BuildInput {
            ring: hashed_values(ring_len, 0x51ed),
            pyramid: unwritten_pyramid(&ctx, case.width, case.height, FRAMES),
        };

        let expected = cubecl_build(&cubecl, &ctx, case, &input);
        let got = rust_gpu_build(&gpu, &ctx, case, &input);

        let label = case.label();
        assert_sum_parity(gpu.api(), &label, &expected, &got);
    }
}

#[test]
fn pyramid_downscale_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = shared_align(&cubecl, &gpu);

    for case in MotionParityCase::all()
        .into_iter()
        .filter(|case| case.channels == 1)
    {
        let ctx = pyramid_ctx(case.width, case.height, MAX_PYRAMID_LEVELS, align);
        let per_frame = pyramid_pixels_per_frame(case.width, case.height, ctx.pyramid_levels, ctx.align);
        let words = hashed_values(per_frame * PRODUCER_FRAMES as usize, 0xd0e5);
        let slot = PRODUCER_FRAMES - 1;

        let cubecl_pyramid = upload(&cubecl, &words);
        run_pyramid_downscale(
            &cubecl,
            &ctx,
            case.width,
            case.height,
            PRODUCER_FRAMES,
            slot,
            &cubecl_pyramid,
        );
        let expected = read_cubecl(&cubecl, cubecl_pyramid);

        let gpu_pyramid = gpu.upload(&words).expect("upload the pyramid");
        let downscaled = gpu_downscale(
            &gpu,
            &ctx,
            case.width,
            case.height,
            PRODUCER_FRAMES,
            slot,
            &gpu_pyramid,
        );
        downscaled.expect("the rust-gpu downscale queues");
        let got = gpu.read(&gpu_pyramid).expect("read the pyramid");

        let label = case.label();
        assert_sum_parity(gpu.api(), &label, &expected, &got);
    }
}

/// The words of `level` in pyramid slot `slot`, without the slot's padding.
fn slot_words(
    pyramid: &[f32],
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    frames: u32,
    level: u32,
    slot: u32,
) -> Vec<f32> {
    let offset_bytes = pyramid_slot_byte_offset(width, height, frames, level, slot, ctx.align);
    let start = offset_bytes as usize / size_of::<f32>();
    let (level_width, level_height) = level_dims(width, height, level);
    let end = start + (level_width * level_height) as usize;

    pyramid[start..end].to_vec()
}

/// The next pyramid level of a `width` by `height` plane, each pixel the mean of its 2x2 group.
fn host_downscale(plane: &[f32], width: u32, height: u32) -> Vec<f32> {
    let (dst_width, dst_height) = level_dims(width, height, 1);
    let mut level = Vec::with_capacity((dst_width * dst_height) as usize);

    for y in 0..dst_height {
        for x in 0..dst_width {
            let src_x = x * 2;
            let src_y = y * 2;
            let src_x1 = (src_x + 1).min(width - 1);
            let src_y1 = (src_y + 1).min(height - 1);
            let at = |column: u32, row: u32| plane[(row * width + column) as usize];

            let total = at(src_x, src_y) + at(src_x1, src_y) + at(src_x, src_y1) + at(src_x1, src_y1);
            level.push(total * 0.25);
        }
    }

    level
}

#[test]
fn pyramid_build_extracts_lane_zero_and_averages_each_level_on_rust_gpu() {
    let gpu = test_gpu_client();
    let align = gpu_align(&gpu);

    // A 1-pixel tall level repeats its row, and 7 and 5 drop their odd last column and row.
    for (width, height) in [(6, 2), (7, 5)] {
        let case = MotionParityCase {
            width,
            height,
            channels: 2,
        };
        let ctx = pyramid_ctx(width, height, MAX_PYRAMID_LEVELS, align);
        let ring_len = case.pixels() * FRAMES as usize * 2;
        let input = BuildInput {
            ring: hashed_values(ring_len, 0x1ce),
            pyramid: unwritten_pyramid(&ctx, width, height, FRAMES),
        };

        let got = rust_gpu_build(&gpu, &ctx, case, &input);

        let frame_start = SLOT as usize * case.pixels() * 2;
        let frame_end = frame_start + case.pixels() * 2;
        let frame = &input.ring[frame_start..frame_end];
        let mut expected_level: Vec<f32> = frame.iter().step_by(2).copied().collect();
        let mut level_width = width;
        let mut level_height = height;

        for level in 0..MAX_PYRAMID_LEVELS {
            let label = format!("{width}x{height} level {level}");
            let got_level = slot_words(&got, &ctx, width, height, FRAMES, level, SLOT);
            assert_sum_parity(gpu.api(), &label, &expected_level, &got_level);

            expected_level = host_downscale(&expected_level, level_width, level_height);
            (level_width, level_height) = level_dims(level_width, level_height, 1);
        }
    }
}

#[test]
fn pyramid_build_writes_only_its_slot_on_rust_gpu() {
    let gpu = test_gpu_client();
    let align = gpu_align(&gpu);
    let case = MotionParityCase {
        width: 96,
        height: 64,
        channels: 1,
    };
    let ctx = pyramid_ctx(case.width, case.height, MAX_PYRAMID_LEVELS, align);
    let ring_len = case.pixels() * FRAMES as usize;
    let input = BuildInput {
        ring: hashed_values(ring_len, 0xf00d),
        pyramid: unwritten_pyramid(&ctx, case.width, case.height, FRAMES),
    };

    let got = rust_gpu_build(&gpu, &ctx, case, &input);

    for level in 0..MAX_PYRAMID_LEVELS {
        for slot in 0..FRAMES - 1 {
            let words = slot_words(&got, &ctx, case.width, case.height, FRAMES, level, slot);
            let unwritten = vec![UNWRITTEN; words.len()];
            let label = format!("level {level} slot {slot}");
            assert_same_bits(&label, &unwritten, &words);
        }
    }
}

/// The rust-gpu pyramid feeds the CubeCL block search.
#[test]
fn pyramid_level0_extracted_at_one_level_from_a_rust_gpu_pyramid() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let side = LEVEL0_CHECK_SIDE;
    let align = shared_align(&cubecl, &gpu);
    let ctx = pyramid_ctx(side, side, 1, align);

    let build = |frames: &[f32]| rust_gpu_pyramid_on_cubecl(&cubecl, &gpu, &ctx, frames);
    check_level0_at_one_level(&cubecl, &ctx, build);
}

/// Builds both slots of the pyramid of the two-frame luma ring `frames` on rust-gpu, then uploads
/// it to `cubecl`.
fn rust_gpu_pyramid_on_cubecl(cubecl: &Client, gpu: &GpuClient, ctx: &MotionCtx, frames: &[f32]) -> Handle {
    let side = LEVEL0_CHECK_SIDE;
    let ring = gpu.upload(frames).expect("upload the ring");
    let pyramid_words = unwritten_pyramid(ctx, side, side, 2);
    let pyramid = gpu.upload(&pyramid_words).expect("upload the pyramid");

    for slot in 0..2 {
        let built = gpu_pyramid_build(gpu, ctx, side, side, 2, slot, &ring, &pyramid, 1);
        built.expect("the rust-gpu pyramid builds");
    }

    let built_words: Vec<f32> = gpu.read(&pyramid).expect("read the pyramid");
    upload(cubecl, &built_words)
}

#[test]
fn a_pyramid_slot_past_the_ring_is_refused() {
    let gpu = test_gpu_client();
    let width = 96u32;
    let height = 64u32;
    let align = gpu_align(&gpu);
    let ctx = pyramid_ctx(width, height, MAX_PYRAMID_LEVELS, align);
    let frame_count = 2u32;

    let ring_words = vec![0.0_f32; (width * height * frame_count) as usize];
    let ring = gpu.upload(&ring_words).expect("upload the ring");
    let pyramid_words = unwritten_pyramid(&ctx, width, height, frame_count);
    let pyramid = gpu.upload(&pyramid_words).expect("upload the pyramid");

    let built = gpu_pyramid_build(
        &gpu,
        &ctx,
        width,
        height,
        frame_count,
        frame_count,
        &ring,
        &pyramid,
        1,
    );
    let downscaled = gpu_downscale(&gpu, &ctx, width, height, frame_count, frame_count, &pyramid);

    assert!(
        matches!(
            built,
            Err(GpuError::LaunchMismatch {
                what: "frame slots",
                ..
            })
        ),
        "the build took slot {frame_count} of a {frame_count} frame ring: {built:?}"
    );
    assert!(
        matches!(
            downscaled,
            Err(GpuError::LaunchMismatch {
                what: "frame slots",
                ..
            })
        ),
        "the downscale took slot {frame_count} of a {frame_count} frame ring: {downscaled:?}"
    );
}
