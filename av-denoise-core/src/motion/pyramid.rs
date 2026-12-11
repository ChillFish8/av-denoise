use crate::engine::align::StorageAlign;

/// The hard ceiling on a pyramid's levels.
///
/// Each extra level halves the resolution again and adds a kernel launch per neighbour.
pub const MAX_PYRAMID_LEVELS: u32 = 3;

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
