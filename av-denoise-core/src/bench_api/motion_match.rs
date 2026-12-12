use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::motion::block_match::{
    BLOCK_MATCH_THREADS,
    CoarseSearch,
    FINE_SAD_THREADS,
    FineGeometry,
    FineSearch,
    MatchTargets,
    SeedGrid,
    coarse_match_threads,
    queue_coarse,
    queue_fine,
};
use crate::motion::{MotionCtx, coarse_level, pyramid_pixels_per_frame};

/// The radius the motion refine searches around its seed.
const REFINE_RADIUS: u32 = 1;

/// One block-match entry production runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchEntry {
    /// The camera producer's deep coarse pass.
    CoarseDeep,
    /// The camera producer's refit coarse pass, around each camera model.
    CoarseRefit,
    /// The camera producer's deep fine pass, which writes its SADs.
    FineSad,
    /// The camera producer's refit fine pass, around each camera model.
    FineSadModel,
    /// The motion refine, one pixel around each seed.
    FineRefine,
}

impl MatchEntry {
    /// Every entry, coarse first.
    pub const ALL: [MatchEntry; 5] = [
        MatchEntry::CoarseDeep,
        MatchEntry::CoarseRefit,
        MatchEntry::FineSad,
        MatchEntry::FineSadModel,
        MatchEntry::FineRefine,
    ];

    /// The entry's name after the kernel's, for bench rows.
    pub fn name(self) -> &'static str {
        match self {
            MatchEntry::CoarseDeep => "coarse_deep",
            MatchEntry::CoarseRefit => "coarse_refit",
            MatchEntry::FineSad => "fine_sad",
            MatchEntry::FineSadModel => "fine_sad_model",
            MatchEntry::FineRefine => "fine_refine",
        }
    }

    pub fn is_coarse(self) -> bool {
        matches!(self, MatchEntry::CoarseDeep | MatchEntry::CoarseRefit)
    }

    pub fn reads_predictions(self) -> bool {
        matches!(self, MatchEntry::CoarseRefit | MatchEntry::FineSadModel)
    }

    pub fn writes_sad(self) -> bool {
        matches!(self, MatchEntry::FineSad | MatchEntry::FineSadModel)
    }

    /// The search production runs this entry in, over a `width` by `height` frame.
    fn ctx(self, width: u32, height: u32, align: StorageAlign) -> MotionCtx {
        match self {
            MatchEntry::CoarseDeep | MatchEntry::FineSad => {
                let ctx = MotionCtx::new(16, 8, 4, 3, width, height, align);
                ctx.with_coarse_search(12, 2)
            },
            MatchEntry::CoarseRefit | MatchEntry::FineSadModel => {
                MotionCtx::new(16, 8, 4, 2, width, height, align)
            },
            MatchEntry::FineRefine => {
                let ctx = MotionCtx::new(8, 4, 4, 1, width, height, align);
                ctx.single_level(REFINE_RADIUS)
            },
        }
    }
}

/// Every value one benched block-match launch takes, and the buffer sizes it reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct MatchGeometry {
    /// The width of the level the entry searches.
    pub level_width: u32,
    /// The height of the level the entry searches.
    pub level_height: u32,
    /// Where the searched level starts in the pyramid, in values.
    pub level_offset: u32,
    /// The values between frame slots on the searched level.
    pub slot_pixels: u32,
    /// The side of one block in pixels.
    pub blksize: u32,
    /// The pixels between blocks on the searched level.
    pub step: u32,
    /// How far the search reaches either side of its centre.
    pub search_radius: u32,
    /// 2 raised to the searched level.
    pub scale: u32,
    /// Workgroups along x, one per block.
    pub blocks_x: u32,
    /// Workgroups along y, one per block.
    pub blocks_y: u32,
    /// Full-resolution blocks along x.
    pub fine_blocks_x: u32,
    /// Full-resolution blocks along y.
    pub fine_blocks_y: u32,
    /// The full-resolution pixels between blocks.
    pub fine_step: u32,
    /// The values between neighbours' fields.
    pub mv_stride: u32,
    /// The values between neighbours' SADs.
    pub conf_stride: u32,
    /// 1 when the search centres on the vector already in the field.
    pub use_seed: u32,
    /// The threads of one workgroup.
    pub threads: u32,
    /// The `f32` words of a pyramid over every frame slot.
    pub pyramid_words: usize,
    /// The `i32` words of the field over every neighbour.
    pub mv_words: usize,
    /// The `f32` words of the SAD output over every neighbour.
    pub sad_words: usize,
}

/// The geometry `entry` runs at over a `width` by `height` frame, `neighbours` matched against one
/// centre frame on `client`'s storage alignment.
pub fn match_geometry(
    client: &GpuClient,
    entry: MatchEntry,
    width: u32,
    height: u32,
    neighbours: u32,
) -> MatchGeometry {
    let alignment = client.properties().storage_offset_alignment;
    let align = StorageAlign::new(alignment);
    let ctx = entry.ctx(width, height, align);
    let frame_count = neighbours + 1;
    let fine = FineGeometry::of(&ctx, width, height);
    let per_frame = pyramid_pixels_per_frame(width, height, ctx.pyramid_levels, align);
    let pyramid_words = per_frame * frame_count as usize;
    let mv_words = neighbours as usize * fine.mv_stride as usize;
    let sad_words = 2 * neighbours as usize * fine.conf_stride as usize;

    let fine_threads = if entry.writes_sad() {
        FINE_SAD_THREADS
    } else {
        BLOCK_MATCH_THREADS
    };
    let geometry = MatchGeometry {
        level_width: fine.width,
        level_height: fine.height,
        level_offset: 0,
        slot_pixels: fine.slot_pixels,
        blksize: fine.blksize,
        step: fine.step,
        search_radius: ctx.search_radius,
        scale: 1,
        blocks_x: fine.blocks_x,
        blocks_y: fine.blocks_y,
        fine_blocks_x: fine.blocks_x,
        fine_blocks_y: fine.blocks_y,
        fine_step: fine.step,
        mv_stride: fine.mv_stride,
        conf_stride: fine.conf_stride,
        use_seed: 1,
        threads: fine_threads,
        pyramid_words,
        mv_words,
        sad_words,
    };

    if !entry.is_coarse() {
        return geometry;
    }

    let Some(level) = coarse_level(&ctx, width, height, frame_count) else {
        return geometry;
    };

    MatchGeometry {
        level_width: level.width,
        level_height: level.height,
        level_offset: level.level_offset,
        slot_pixels: level.slot_pixels,
        blksize: level.blksize,
        step: level.step,
        search_radius: ctx.coarse_search_radius,
        scale: level.scale,
        blocks_x: level.blocks_x,
        blocks_y: level.blocks_y,
        use_seed: 0,
        threads: coarse_match_threads(ctx.coarse_search_radius),
        ..geometry
    }
}

/// The buffers one benched block match reads and writes.
pub struct MatchBuffers {
    /// Every level of every frame slot.
    pub pyramid: GpuBuffer,
    /// One `u32` frame slot per neighbour.
    pub neighbour_slots: GpuBuffer,
    /// The field the search seeds from and writes.
    pub mv_field: GpuBuffer,
    /// Each neighbour's camera model, for the entries that read one.
    pub predictions: Option<GpuBuffer>,
    /// The SAD output, for the entries that write one.
    pub sad: Option<GpuBuffer>,
}

/// Queues `entry` over a `width` by `height` frame, `neighbours` matched against slot 0.
pub fn queue_match(
    client: &GpuClient,
    entry: MatchEntry,
    width: u32,
    height: u32,
    neighbours: u32,
    buffers: &MatchBuffers,
) -> Result<(), GpuError> {
    let alignment = client.properties().storage_offset_alignment;
    let align = StorageAlign::new(alignment);
    let ctx = entry.ctx(width, height, align);
    let frame_count = neighbours + 1;
    let mv_len = neighbours as usize * ctx.mv_stride() as usize;

    let targets = MatchTargets {
        pyramid: &buffers.pyramid,
        frame_count,
        centre_slot: 0,
        neighbour_slots: &buffers.neighbour_slots,
        neighbours,
        mv_field: &buffers.mv_field,
        mv_len,
        predictions: buffers.predictions.as_ref(),
        sad: buffers.sad.as_ref(),
    };

    if !entry.is_coarse() {
        let geometry = FineGeometry::of(&ctx, width, height);
        let search = FineSearch {
            search_radius: ctx.search_radius,
            use_seed: 1,
        };
        return queue_fine(client, &geometry, &targets, search);
    }

    let Some(level) = coarse_level(&ctx, width, height, frame_count) else {
        let variant = format!("{} without a coarse level", entry.name());
        return Err(GpuError::MissingVariant {
            name: "mc_block_match_coarse",
            variant,
        });
    };

    let grid = SeedGrid {
        blocks_x: ctx.blocks_x,
        blocks_y: ctx.blocks_y,
        step: ctx.step,
        mv_stride: ctx.mv_stride(),
    };
    let search = CoarseSearch {
        level,
        search_radius: ctx.coarse_search_radius,
        grid,
    };
    queue_coarse(client, &search, &targets)
}
