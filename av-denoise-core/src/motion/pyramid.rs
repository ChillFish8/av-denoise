#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::{IMAGE_TILE, MotionCtx, check_frame_slot, image_groups};
use crate::engine::align::StorageAlign;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{MC_DOWNSCALE, MC_EXTRACT_LUMA};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES, check_channels};

/// The hard ceiling on a pyramid's levels.
///
/// Each extra level halves the resolution again and adds a kernel launch per neighbour.
#[cfg(any(test, feature = "bench-api"))]
pub const MAX_PYRAMID_LEVELS: u32 = 3;

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    MC_EXTRACT_LUMA.workgroup[0] == IMAGE_TILE && MC_EXTRACT_LUMA.workgroup[1] == IMAGE_TILE,
    "mc_extract_luma runs one thread per pixel of a square tile"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    MC_DOWNSCALE.workgroup[0] == IMAGE_TILE && MC_DOWNSCALE.workgroup[1] == IMAGE_TILE,
    "mc_downscale runs one thread per pixel of a square tile"
);

/// One frame's luma pixel count at `level`, padded to whole alignment boundaries.
///
/// Slot offsets are sums of whole strides, so padding the stride keeps every offset aligned.
/// Kernels only read a slot's leading `width * height` pixels, so the padding is never touched.
fn level_slot_pixels(width: u32, height: u32, level: u32, align: StorageAlign) -> usize {
    let (level_width, level_height) = level_dims(width, height, level);
    let level_pixels = (level_width as usize) * (level_height as usize);
    align.pad_elems::<f32>(level_pixels)
}

/// One frame's luma pixel count across every pyramid level, padded the way
/// [pyramid_slot_byte_offset] addresses it.
pub fn pyramid_pixels_per_frame(width: u32, height: u32, levels: u32, align: StorageAlign) -> usize {
    (0..levels)
        .map(|level| level_slot_pixels(width, height, level, align))
        .sum()
}

/// Where a level and frame slot starts in the flat pyramid buffer, always on an alignment boundary.
pub fn pyramid_slot_byte_offset(
    width: u32,
    height: u32,
    frame_count: u32,
    level: u32,
    frame: u32,
    align: StorageAlign,
) -> u64 {
    let mut offset_pixels: usize = 0;
    for lower_level in 0..level {
        offset_pixels += (frame_count as usize) * level_slot_pixels(width, height, lower_level, align);
    }

    offset_pixels += (frame as usize) * level_slot_pixels(width, height, level, align);
    (offset_pixels * size_of::<f32>()) as u64
}

/// One frame slot's length at `level`, in values, padded as [pyramid_slot_byte_offset] steps.
pub(crate) fn pyramid_slot_pixels(width: u32, height: u32, level: u32, align: StorageAlign) -> u32 {
    let pixels = level_slot_pixels(width, height, level, align);
    pixels as u32
}

/// Where `level` starts in the flat pyramid buffer, in values.
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn pyramid_level_offset(
    width: u32,
    height: u32,
    frame_count: u32,
    level: u32,
    align: StorageAlign,
) -> u32 {
    let offset_bytes = pyramid_slot_byte_offset(width, height, frame_count, level, 0, align);
    let offset_values = offset_bytes / size_of::<f32>() as u64;
    offset_values as u32
}

/// The pixel dimensions at `level`, where level 0 is full resolution.
pub fn level_dims(width: u32, height: u32, level: u32) -> (u32, u32) {
    let mut level_width = width;
    let mut level_height = height;
    for _ in 0..level {
        level_width = (level_width / 2).max(1);
        level_height = (level_height / 2).max(1);
    }

    (level_width, level_height)
}

/// One frame slot of a pyramid buffer.
#[cfg(any(feature = "vulkan", feature = "metal"))]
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

#[cfg(any(feature = "vulkan", feature = "metal"))]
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
#[cfg(any(feature = "vulkan", feature = "metal"))]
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
#[cfg(any(feature = "vulkan", feature = "metal"))]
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

#[cfg(any(feature = "vulkan", feature = "metal"))]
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

#[cfg(any(feature = "vulkan", feature = "metal"))]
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The alignment the Vulkan adapters these tests run on report.
    fn align() -> StorageAlign {
        StorageAlign::new(32)
    }

    #[test]
    fn pyramid_pixels_single_level_matches_image() {
        let align = align();
        let pixels = pyramid_pixels_per_frame(64, 32, 1, align);
        assert_eq!(pixels, 64 * 32);
    }

    #[test]
    fn pyramid_pixels_two_levels_sums_levels() {
        // Level 0 is 64x32, so 2048 pixels, and level 1 is 32x16, so 512.
        let align = align();
        let pixels = pyramid_pixels_per_frame(64, 32, 2, align);
        assert_eq!(pixels, 2048 + 512);
    }

    #[test]
    fn level_dims_halve() {
        let full = level_dims(64, 32, 0);
        let half = level_dims(64, 32, 1);
        let quarter = level_dims(64, 32, 2);

        assert_eq!(full, (64, 32));
        assert_eq!(half, (32, 16));
        assert_eq!(quarter, (16, 8));
    }

    #[test]
    fn slot_byte_offsets_respect_every_alignment_a_runtime_can_report() {
        // Backends report alignments between 4 and 256 bytes. Each size has a level whose unpadded
        // stride falls short, such as 180x137, the half-size level of a 720x548 frame's chroma
        // plane, at 16 bytes short of a 32-byte boundary.
        for bytes in [4u64, 16, 32, 64, 256] {
            let align = StorageAlign::new(bytes);
            for (width, height) in [(360, 274), (720, 548), (722, 546), (66, 66), (42, 28)] {
                for level in 0..MAX_PYRAMID_LEVELS {
                    for frame in 0..5 {
                        let offset = pyramid_slot_byte_offset(width, height, 5, level, frame, align);
                        assert_eq!(
                            offset % bytes,
                            0,
                            "align {bytes}: {width}x{height} level={level} frame={frame} lands at byte {offset}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pixels_per_frame_covers_the_last_slot_of_every_level() {
        let (width, height, frames, levels) = (360u32, 274u32, 5u32, 3u32);

        for bytes in [4u64, 16, 32, 64, 256] {
            let align = StorageAlign::new(bytes);
            let total_bytes =
                pyramid_pixels_per_frame(width, height, levels, align) * frames as usize * size_of::<f32>();

            for level in 0..levels {
                let (level_width, level_height) = level_dims(width, height, level);
                let last = pyramid_slot_byte_offset(width, height, frames, level, frames - 1, align) as usize;
                let end = last + (level_width * level_height) as usize * size_of::<f32>();
                assert!(
                    end <= total_bytes,
                    "align {bytes}: level {level} slot {} ends at {end}, past the {total_bytes}-byte buffer",
                    frames - 1
                );
            }
        }
    }

    #[test]
    fn slot_byte_offset_advances_past_full_levels() {
        // Level 1, frame 2 skips all of level 0 at 8192 pixels, then two level 1 frames at 512 each.
        let align = align();
        let bytes = pyramid_slot_byte_offset(64, 32, 4, 1, 2, align);
        assert_eq!(bytes as usize, (8192 + 1024) * 4);
    }
}
