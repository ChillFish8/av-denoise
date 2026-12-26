use crate::engine::align::StorageAlign;

/// The block geometry of one block search over a frame.
#[derive(Debug, Clone)]
pub(crate) struct MotionCtx {
    pub blksize: u32,
    pub step: u32,
    #[cfg(any(test, feature = "bench-api"))]
    pub search_radius: u32,
    /// The search radius of the coarse pass, on the smallest pyramid level.
    #[cfg(any(test, feature = "bench-api"))]
    pub coarse_search_radius: u32,
    /// How many times wider a coarse block is than the content one fine block covers.
    #[cfg(any(test, feature = "bench-api"))]
    pub coarse_block_factor: u32,
    pub pyramid_levels: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    /// The alignment each per-slot slice of the motion field, confidence and pyramid must respect.
    pub align: StorageAlign,
}

impl MotionCtx {
    /// A search of `blksize` blocks every `step` pixels over a `width` by `height` frame.
    ///
    /// It searches `search_radius` either side on every level of a `pyramid_levels` level pyramid.
    pub(crate) fn new(
        blksize: u32,
        step: u32,
        search_radius: u32,
        pyramid_levels: u32,
        width: u32,
        height: u32,
        align: StorageAlign,
    ) -> Self {
        #[cfg(not(any(test, feature = "bench-api")))]
        let _ = search_radius;
        Self {
            blksize,
            step,
            #[cfg(any(test, feature = "bench-api"))]
            search_radius,
            #[cfg(any(test, feature = "bench-api"))]
            coarse_search_radius: search_radius,
            #[cfg(any(test, feature = "bench-api"))]
            coarse_block_factor: 1,
            pyramid_levels,
            blocks_x: width.div_ceil(step).max(1),
            blocks_y: height.div_ceil(step).max(1),
            align,
        }
    }

    /// This geometry with the coarse pass searching `radius` with blocks `block_factor` times wider.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn with_coarse_search(self, radius: u32, block_factor: u32) -> Self {
        Self {
            coarse_search_radius: radius,
            coarse_block_factor: block_factor,
            ..self
        }
    }

    /// This block grid with a single pyramid level searching `radius`.
    pub fn single_level(&self, radius: u32) -> Self {
        #[cfg(not(any(test, feature = "bench-api")))]
        let _ = radius;
        Self {
            #[cfg(any(test, feature = "bench-api"))]
            search_radius: radius,
            #[cfg(any(test, feature = "bench-api"))]
            coarse_search_radius: radius,
            pyramid_levels: 1,
            ..self.clone()
        }
    }

    /// The per-neighbour motion-field stride in bytes, two `i32` per block padded to the alignment.
    ///
    /// wgpu rejects a bind-group offset that is not a multiple of its
    /// `min_storage_buffer_offset_alignment`, and an odd block count leaves the unpadded stride
    /// short of it.
    pub(crate) fn mv_field_bytes_per_neighbour(&self) -> u64 {
        let blocks = (self.blocks_x as u64) * (self.blocks_y as u64);
        let unpadded = blocks * 2 * size_of::<i32>() as u64;
        self.align.pad_bytes(unpadded)
    }

    /// The per-neighbour confidence stride in bytes, one `f32` per block padded to the alignment.
    pub(crate) fn confidence_bytes_per_neighbour(&self) -> u64 {
        let blocks = (self.blocks_x as u64) * (self.blocks_y as u64);
        let unpadded = blocks * size_of::<f32>() as u64;
        self.align.pad_bytes(unpadded)
    }

    /// `i32` values between neighbours in a motion field.
    pub(crate) fn mv_stride(&self) -> u32 {
        let values = self.mv_field_bytes_per_neighbour() / size_of::<i32>() as u64;
        values as u32
    }

    /// `f32` values between neighbours in a confidence buffer.
    pub(crate) fn conf_stride(&self) -> u32 {
        let values = self.confidence_bytes_per_neighbour() / size_of::<f32>() as u64;
        values as u32
    }

    /// The unpadded `i32` count of one pair-field direction, two per block.
    #[cfg(test)]
    pub(crate) fn pair_direction_len(&self) -> u32 {
        self.blocks_x * self.blocks_y * 2
    }

    /// The per-direction pair-field stride in bytes, padded to the alignment.
    #[cfg(test)]
    pub(crate) fn pair_direction_bytes(&self) -> u64 {
        let unpadded = self.pair_direction_len() as u64 * size_of::<i32>() as u64;
        self.align.pad_bytes(unpadded)
    }
}

/// Where a neighbour's motion-field slice starts.
///
/// The field is indexed by neighbour, block and then component, with two `i32` per block. Each
/// slice is padded as [MotionCtx::mv_field_bytes_per_neighbour] describes.
pub(crate) fn mv_field_byte_offset(motion_ctx: &MotionCtx, neighbour_idx: u32) -> u64 {
    (neighbour_idx as u64) * motion_ctx.mv_field_bytes_per_neighbour()
}

/// Where a neighbour's confidence slice starts.
///
/// It mirrors the motion field's layout with one `f32` per block, padded as
/// [MotionCtx::confidence_bytes_per_neighbour] describes.
pub(crate) fn confidence_byte_offset(motion_ctx: &MotionCtx, neighbour_idx: u32) -> u64 {
    (neighbour_idx as u64) * motion_ctx.confidence_bytes_per_neighbour()
}

/// Where a direction's pair-field slice starts.
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) fn pair_direction_byte_offset(motion_ctx: &MotionCtx, direction_idx: u32) -> u64 {
    u64::from(direction_idx) * motion_ctx.pair_direction_bytes()
}

/// The motion-field index of the neighbour at temporal offset `k` in a window `temporal_radius`
/// either side.
///
/// Neighbours run oldest first and skip the centre, so `-radius..0` maps to `0..radius` and
/// `1..=radius` to `radius..2 * radius`.
pub(crate) fn neighbour_idx_for_k(temporal_radius: u32, k: i32) -> u32 {
    debug_assert!(k != 0, "the centre frame has no motion field");

    let radius = temporal_radius as i32;
    let index = if k < 0 { k + radius } else { k + radius - 1 };
    index as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The alignment the Vulkan adapters these tests run on report.
    fn align() -> StorageAlign {
        StorageAlign::new(32)
    }

    fn motion_ctx(blksize: u32, overlap: u32) -> MotionCtx {
        let step = blksize - overlap;
        let align = align();

        MotionCtx::new(blksize, step, 4, 2, 64, 64, align)
    }

    /// A 4x4 frame at a geometry that leaves exactly one block.
    fn single_block_ctx() -> MotionCtx {
        let align = align();

        MotionCtx::new(4, 4, 1, 1, 4, 4, align)
    }

    #[test]
    fn motion_ctx_blocks_match_step() {
        let align = align();
        let ctx = MotionCtx::new(16, 8, 4, 2, 1920, 1080, align);

        assert_eq!(ctx.step, 8);
        assert_eq!(ctx.blocks_x, 1920u32.div_ceil(8));
        assert_eq!(ctx.blocks_y, 1080u32.div_ceil(8));
    }

    #[test]
    fn neighbours_run_oldest_first_and_skip_the_centre() {
        let indices: Vec<u32> = [-2, -1, 1, 2]
            .into_iter()
            .map(|k| neighbour_idx_for_k(2, k))
            .collect();

        assert_eq!(indices, [0, 1, 2, 3]);
    }

    #[test]
    fn mv_field_offset_advances_by_blocks() {
        let ctx = motion_ctx(16, 8);
        let stride = (ctx.blocks_x as u64) * (ctx.blocks_y as u64) * 2 * 4;
        let first = mv_field_byte_offset(&ctx, 0);
        let fourth = mv_field_byte_offset(&ctx, 3);

        assert_eq!(first, 0);
        assert_eq!(fourth, 3 * stride);
    }

    #[test]
    fn confidence_offset_advances_by_blocks() {
        let ctx = motion_ctx(16, 8);
        let stride = (ctx.blocks_x as u64) * (ctx.blocks_y as u64) * 4;
        let first = confidence_byte_offset(&ctx, 0);
        let fourth = confidence_byte_offset(&ctx, 3);

        assert_eq!(first, 0);
        assert_eq!(fourth, 3 * stride);
    }

    #[test]
    fn offsets_pad_small_block_counts_to_the_alignment() {
        let ctx = single_block_ctx();
        let mv_second = mv_field_byte_offset(&ctx, 1);
        let confidence_second = confidence_byte_offset(&ctx, 1);

        assert_eq!(ctx.blocks_x * ctx.blocks_y, 1, "test premise: one block");
        assert_eq!(mv_second, 32);
        assert_eq!(confidence_second, 32);
    }

    #[test]
    fn mv_field_offset_pads_an_odd_block_count() {
        // 1080x1080 at 16 px blocks every 8 gives 135x135 blocks. The unpadded stride of 145,800
        // bytes sits 8 past a 32-byte boundary, so it must round up to 145,824.
        let align = align();
        let ctx = MotionCtx::new(16, 8, 4, 2, 1080, 1080, align);
        let second = mv_field_byte_offset(&ctx, 1);

        assert_eq!(
            ctx.blocks_x * ctx.blocks_y,
            18225,
            "test premise: an odd block count"
        );
        assert_eq!(second, 145_824);
    }
}
