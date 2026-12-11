use super::{IMAGE_TILE, check_frame_slot, image_groups};
use crate::engine::align::StorageAlign;
use crate::gpu::shader_index::{MC_DOWNSCALE, MC_EXTRACT_LUMA};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES, check_channels};
use crate::motion::MotionCtx;
use crate::motion::pyramid::{level_dims, pyramid_slot_byte_offset};

const _: () = assert!(
    MC_EXTRACT_LUMA.workgroup[0] == IMAGE_TILE && MC_EXTRACT_LUMA.workgroup[1] == IMAGE_TILE,
    "mc_extract_luma runs one thread per pixel of a square tile"
);
const _: () = assert!(
    MC_DOWNSCALE.workgroup[0] == IMAGE_TILE && MC_DOWNSCALE.workgroup[1] == IMAGE_TILE,
    "mc_downscale runs one thread per pixel of a square tile"
);

/// One frame slot of a pyramid buffer.
#[derive(Debug, Clone, Copy)]
pub struct PyramidSlot {
    /// The level 0 width in pixels.
    pub width: u32,
    /// The level 0 height in pixels.
    pub height: u32,
    /// The frame slots every level holds.
    pub frame_count: u32,
    /// The frame slot this names.
    pub slot: u32,
    /// The alignment every slot starts on.
    pub align: StorageAlign,
}

impl PyramidSlot {
    /// The window of `pyramid` holding this slot's pixels at `level`, without its padding.
    pub fn range<'a>(&self, pyramid: &'a GpuBuffer, level: u32) -> BufferRange<'a> {
        let offset = pyramid_slot_byte_offset(
            self.width,
            self.height,
            self.frame_count,
            level,
            self.slot,
            self.align,
        );
        let (level_width, level_height) = level_dims(self.width, self.height, level);
        let pixels = u64::from(level_width) * u64::from(level_height);

        pyramid.range(offset, pixels * WORD_BYTES)
    }
}

/// Queues every pyramid level for slot `slot`, the one just uploaded to `full_res`.
///
/// Level 0 is lane 0 of the frame's `channels` interleaved samples, and each further level is the
/// one before averaged 2x2 at half size. A `slot` past the ring's `frame_count` is refused.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the kernel launch"
)]
pub fn run_pyramid_build(
    client: &GpuClient,
    motion_ctx: &MotionCtx,
    width: u32,
    height: u32,
    frame_count: u32,
    slot: u32,
    full_res: &GpuBuffer,
    pyramid: &GpuBuffer,
    channels: u32,
) -> Result<(), GpuError> {
    check_frame_slot(&MC_EXTRACT_LUMA, slot, frame_count)?;

    let pyramid_slot = PyramidSlot {
        width,
        height,
        frame_count,
        slot,
        align: motion_ctx.align,
    };
    extract_luma(client, full_res, pyramid, pyramid_slot, channels)?;

    run_pyramid_downscale(client, motion_ctx, width, height, frame_count, slot, pyramid)
}

/// Queues every level past level 0 for slot `slot`, each the one before averaged 2x2 at half size.
///
/// A `slot` past the ring's `frame_count` is refused.
pub fn run_pyramid_downscale(
    client: &GpuClient,
    motion_ctx: &MotionCtx,
    width: u32,
    height: u32,
    frame_count: u32,
    slot: u32,
    pyramid: &GpuBuffer,
) -> Result<(), GpuError> {
    check_frame_slot(&MC_DOWNSCALE, slot, frame_count)?;

    let pyramid_slot = PyramidSlot {
        width,
        height,
        frame_count,
        slot,
        align: motion_ctx.align,
    };

    for level in 1..motion_ctx.pyramid_levels {
        downscale_level(client, pyramid, pyramid_slot, level)?;
    }

    Ok(())
}

fn extract_luma(
    client: &GpuClient,
    full_res: &GpuBuffer,
    pyramid: &GpuBuffer,
    pyramid_slot: PyramidSlot,
    channels: u32,
) -> Result<(), GpuError> {
    check_channels(&MC_EXTRACT_LUMA, channels)?;

    let width = pyramid_slot.width;
    let height = pyramid_slot.height;
    let frame_words = u64::from(width) * u64::from(height) * u64::from(channels);
    let full_res_bytes = u64::from(pyramid_slot.frame_count) * frame_words * WORD_BYTES;

    let spec = [width, height, channels];
    let push = [pyramid_slot.slot];
    let bindings = [full_res.range(0, full_res_bytes), pyramid_slot.range(pyramid, 0)];
    let launch = Launch {
        kernel: &MC_EXTRACT_LUMA,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: image_groups(width, height),
    };
    client.dispatch(&launch)
}

fn downscale_level(
    client: &GpuClient,
    pyramid: &GpuBuffer,
    pyramid_slot: PyramidSlot,
    level: u32,
) -> Result<(), GpuError> {
    let (src_width, src_height) = level_dims(pyramid_slot.width, pyramid_slot.height, level - 1);
    let (dst_width, dst_height) = level_dims(pyramid_slot.width, pyramid_slot.height, level);

    let spec = [src_width, src_height, dst_width, dst_height];
    let bindings = [
        pyramid_slot.range(pyramid, level - 1),
        pyramid_slot.range(pyramid, level),
    ];
    let launch = Launch {
        kernel: &MC_DOWNSCALE,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: image_groups(dst_width, dst_height),
    };
    client.dispatch(&launch)
}
