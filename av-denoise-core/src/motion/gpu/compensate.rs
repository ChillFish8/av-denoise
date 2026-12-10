use super::{IMAGE_TILE, check_frame_slot, image_groups};
use crate::gpu::shader_index::MC_WARP;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES, check_channels};
use crate::motion::MotionCtx;
use crate::motion::context::mv_field_byte_offset;

const _: () = assert!(
    MC_WARP.workgroup[0] == IMAGE_TILE && MC_WARP.workgroup[1] == IMAGE_TILE,
    "mc_warp runs one thread per pixel of a square tile"
);

/// Queues the shift of neighbour frame `neighbour_slot` of `src` into line with the centre frame,
/// into the same slot of `dst`.
///
/// `src` and `dst` are rings of `frame_count` frames of `channels` interleaved samples per pixel.
/// The vectors are neighbour `neighbour_idx`'s slice of `mv_field`.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the CubeCL launch"
)]
pub fn run_compensate(
    client: &GpuClient,
    motion_ctx: &MotionCtx,
    channels: u32,
    width: u32,
    height: u32,
    frame_count: u32,
    neighbour_slot: u32,
    neighbour_idx: u32,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    mv_field: &GpuBuffer,
) -> Result<(), GpuError> {
    check_channels(&MC_WARP, channels)?;
    check_frame_slot(&MC_WARP, neighbour_slot, frame_count)?;

    let frame_words = u64::from(width) * u64::from(height) * u64::from(channels);
    let ring_bytes = u64::from(frame_count) * frame_words * WORD_BYTES;
    let blocks = u64::from(motion_ctx.blocks_x) * u64::from(motion_ctx.blocks_y);
    let mv_offset = mv_field_byte_offset(motion_ctx, neighbour_idx);
    let mv_bytes = blocks * 2 * WORD_BYTES;

    let spec = [
        motion_ctx.step,
        motion_ctx.blocks_x,
        motion_ctx.blocks_y,
        width,
        height,
        channels,
    ];
    let push = [neighbour_slot];
    let bindings = [
        src.range(0, ring_bytes),
        dst.range(0, ring_bytes),
        mv_field.range(mv_offset, mv_bytes),
    ];
    let launch = Launch {
        kernel: &MC_WARP,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: image_groups(width, height),
    };
    client.dispatch(&launch)
}
