use cubecl::prelude::*;

use super::{MotionParityCase, UNWRITTEN, gpu_align, hashed_values, shared_align};
use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_same_bits, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, GpuError};
use crate::motion::gpu::compensate::run_compensate as gpu_compensate;
use crate::motion::{MotionCtx, run_compensate};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

/// Frame slots of each test ring.
const FRAMES: u32 = 3;

/// The ring slot each test warps, the last so its window ends at the end of the ring.
const NEIGHBOUR_SLOT: u32 = FRAMES - 1;

/// The neighbours the motion field holds vectors for.
const NEIGHBOURS: u32 = 2;

/// The neighbour whose vectors each test reads, the last.
const NEIGHBOUR_IDX: u32 = NEIGHBOURS - 1;

const BLKSIZE: u32 = 16;
const STEP: u32 = 8;
const SEARCH_RADIUS: u32 = 4;

/// The largest vector component the parity fields hold, far enough to reach past every edge.
const MAX_SHIFT: i32 = 40;

fn warp_ctx(width: u32, height: u32, align: StorageAlign) -> MotionCtx {
    MotionCtx::new(BLKSIZE, STEP, SEARCH_RADIUS, 1, width, height, align)
}

/// A motion field of `NEIGHBOURS` padded slices, each component between `-MAX_SHIFT` and
/// `MAX_SHIFT`.
fn hashed_field(ctx: &MotionCtx) -> Vec<i32> {
    let len = (ctx.mv_stride() * NEIGHBOURS) as usize;
    let span = (2 * MAX_SHIFT + 1) as f32;

    hashed_values(len, 0x7a3)
        .into_iter()
        .map(|value| (value * span) as i32 - MAX_SHIFT)
        .collect()
}

/// The ring, destination and field words one warp reads and writes.
struct WarpInput {
    /// The interleaved neighbour ring.
    src: Vec<f32>,
    /// The destination ring before the warp.
    dst: Vec<f32>,
    /// Every neighbour's motion field.
    mv_field: Vec<i32>,
}

impl WarpInput {
    fn new(case: MotionParityCase, mv_field: Vec<i32>) -> WarpInput {
        let ring_len = case.pixels() * FRAMES as usize * case.channels as usize;

        WarpInput {
            src: hashed_values(ring_len, 0xbeef),
            dst: vec![UNWRITTEN; ring_len],
            mv_field,
        }
    }
}

fn cubecl_warp(client: &Client, ctx: &MotionCtx, case: MotionParityCase, input: &WarpInput) -> Vec<f32> {
    let src = upload(client, &input.src);
    let dst = upload(client, &input.dst);
    let field_bytes = i32::as_bytes(&input.mv_field);
    let mv_field = client.create_from_slice(field_bytes);

    let warped = run_compensate(
        client,
        ctx,
        case.channels,
        case.width,
        case.height,
        FRAMES,
        NEIGHBOUR_SLOT,
        NEIGHBOUR_IDX,
        &src,
        &dst,
        &mv_field,
    );
    warped.expect("the cubecl warp runs");

    read_cubecl(client, dst)
}

fn rust_gpu_warp(
    client: &GpuClient,
    ctx: &MotionCtx,
    case: MotionParityCase,
    input: &WarpInput,
) -> Result<Vec<f32>, GpuError> {
    let src = client.upload_read_only(&input.src)?;
    let dst = client.upload(&input.dst)?;
    let mv_field = client.upload_read_only(&input.mv_field)?;

    gpu_compensate(
        client,
        ctx,
        case.channels,
        case.width,
        case.height,
        FRAMES,
        NEIGHBOUR_SLOT,
        NEIGHBOUR_IDX,
        &src,
        &dst,
        &mv_field,
    )?;

    client.read(&dst)
}

#[test]
fn compensate_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = shared_align(&cubecl, &gpu);

    for case in MotionParityCase::all() {
        let ctx = warp_ctx(case.width, case.height, align);
        let mv_field = hashed_field(&ctx);
        let input = WarpInput::new(case, mv_field);

        let expected = cubecl_warp(&cubecl, &ctx, case, &input);
        let warped = rust_gpu_warp(&gpu, &ctx, case, &input);
        let got = warped.expect("the rust-gpu warp runs");

        let label = case.label();
        assert_same_bits(&label, &expected, &got);
    }
}

#[test]
fn compensate_shifts_each_pixel_by_its_block_vector_on_rust_gpu() {
    let gpu = test_gpu_client();
    let case = MotionParityCase {
        width: 37,
        height: 21,
        channels: 2,
    };
    let align = gpu_align(&gpu);
    let ctx = warp_ctx(case.width, case.height, align);
    let mv_field = hashed_field(&ctx);
    let input = WarpInput::new(case, mv_field);

    let warped = rust_gpu_warp(&gpu, &ctx, case, &input);
    let got = warped.expect("the rust-gpu warp runs");

    let slice_start = (ctx.mv_stride() * NEIGHBOUR_IDX) as usize;
    let frame_start = NEIGHBOUR_SLOT as usize * case.pixels();
    let mut expected = input.dst.clone();
    for y in 0..case.height {
        for x in 0..case.width {
            let block_col = (x / STEP).min(ctx.blocks_x - 1);
            let block_row = (y / STEP).min(ctx.blocks_y - 1);
            let mv_index = slice_start + ((block_row * ctx.blocks_x + block_col) * 2) as usize;
            let src_x = (x as i32 + input.mv_field[mv_index]).clamp(0, case.width as i32 - 1);
            let src_y = (y as i32 + input.mv_field[mv_index + 1]).clamp(0, case.height as i32 - 1);

            let src_pixel = frame_start + (src_y as u32 * case.width + src_x as u32) as usize;
            let dst_pixel = frame_start + (y * case.width + x) as usize;
            for lane in 0..2 {
                expected[dst_pixel * 2 + lane] = input.src[src_pixel * 2 + lane];
            }
        }
    }

    assert_same_bits("warped ring", &expected, &got);
}

#[test]
fn a_neighbour_slot_past_the_ring_is_refused() {
    let gpu = test_gpu_client();
    let case = MotionParityCase {
        width: 96,
        height: 64,
        channels: 1,
    };
    let align = gpu_align(&gpu);
    let ctx = warp_ctx(case.width, case.height, align);
    let mv_field = hashed_field(&ctx);
    let input = WarpInput::new(case, mv_field);
    let src = gpu.upload_read_only(&input.src).expect("upload the ring");
    let dst = gpu.upload(&input.dst).expect("upload the destination");
    let field = gpu.upload_read_only(&input.mv_field).expect("upload the field");

    let refused = gpu_compensate(
        &gpu,
        &ctx,
        case.channels,
        case.width,
        case.height,
        FRAMES,
        FRAMES,
        NEIGHBOUR_IDX,
        &src,
        &dst,
        &field,
    );
    assert!(
        matches!(refused, Err(GpuError::LaunchMismatch { .. })),
        "a slot past the ring gave {refused:?}"
    );
}
