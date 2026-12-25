use super::MotionCtx;
#[cfg(any(test, feature = "bench-api"))]
use super::pyramid::pyramid_level_offset;
use super::pyramid::{level_dims, pyramid_slot_pixels};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::{AFFINE_WORDS, check_frame_slot, spec_values};
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
use crate::gpu::shader_index::{MC_BLOCK_MATCH_COARSE_DEEP, MC_BLOCK_MATCH_COARSE_REFIT};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    MC_BLOCK_MATCH_FINE_REFINE,
    MC_BLOCK_MATCH_FINE_SAD,
    MC_BLOCK_MATCH_FINE_SAD_MODEL,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};

/// The threads in one block-match workgroup.
pub const BLOCK_MATCH_THREADS: u32 = 32;

/// The threads in one fine SAD block-match workgroup (`sad` and `sad_model`).
pub const FINE_SAD_THREADS: u32 = 64;

/// The minimum threads in one coarse block-match workgroup.
#[cfg(any(test, feature = "bench-api"))]
const MIN_COARSE_MATCH_THREADS: u32 = 64;

/// How many horizontally adjacent candidate offsets one thread scores together.
#[cfg(any(test, feature = "bench-api"))]
const OFFSETS_PER_THREAD: u32 = 3;

/// The most threads [coarse_match_threads] gives one cube.
#[cfg(any(test, feature = "bench-api"))]
const MAX_COARSE_MATCH_THREADS: u32 = 256;

/// The threads a coarse block-match cube runs for a window `search_radius` either side.
///
/// A wide window has many more work items than [MIN_COARSE_MATCH_THREADS] threads, so the count
/// doubles until each thread has at most two. The chosen offset is the same for any thread count.
#[cfg(any(test, feature = "bench-api"))]
pub const fn coarse_match_threads(search_radius: u32) -> u32 {
    let window_side = 2 * search_radius + 1;
    let groups_per_row = window_side.div_ceil(OFFSETS_PER_THREAD);
    let work_items = window_side * groups_per_row;

    let mut threads = MIN_COARSE_MATCH_THREADS;
    while threads * 2 < work_items && threads < MAX_COARSE_MATCH_THREADS {
        threads *= 2;
    }

    threads
}

/// The smallest pyramid level the coarse pass searches, and how its blocks map onto the fine grid.
#[cfg(any(test, feature = "bench-api"))]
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
#[cfg(any(test, feature = "bench-api"))]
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

/// The binding slots of a fine entry without the SAD and prediction outputs.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FINE_PLAIN_SLOTS: u32 = 3;

/// The binding slots of a fine entry that writes SADs.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FINE_SAD_SLOTS: u32 = 4;

/// The binding slots of a fine entry that writes SADs and reads predictions.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FINE_MODEL_SLOTS: u32 = 5;

/// The binding slots of a coarse entry without predictions.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
const COARSE_PLAIN_SLOTS: u32 = 3;

/// The binding slots of a coarse entry that reads predictions.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
const COARSE_MODEL_SLOTS: u32 = 4;

/// The fine search one entry runs.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct FineVariant {
    /// The side of one block in pixels.
    pub blksize: u32,
    /// How far the search reaches either side of its centre.
    pub search_radius: u32,
    /// Whether the entry writes each block's winning and window mean SADs.
    pub write_sad: bool,
    /// Whether the entry also searches around the camera model's prediction.
    pub model_candidate: bool,
    /// The entry.
    pub kernel: &'static KernelEntry,
}

/// Every fine search production runs.
///
/// The camera producer's deep match writes SADs, its refit match also reads predictions, and the
/// motion refine searches 8-pixel blocks one pixel either side.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) static FINE_VARIANTS: [FineVariant; 3] = [
    FineVariant {
        blksize: 16,
        search_radius: 4,
        write_sad: true,
        model_candidate: false,
        kernel: &MC_BLOCK_MATCH_FINE_SAD,
    },
    FineVariant {
        blksize: 16,
        search_radius: 4,
        write_sad: true,
        model_candidate: true,
        kernel: &MC_BLOCK_MATCH_FINE_SAD_MODEL,
    },
    FineVariant {
        blksize: 8,
        search_radius: 1,
        write_sad: false,
        model_candidate: false,
        kernel: &MC_BLOCK_MATCH_FINE_REFINE,
    },
];

/// The coarse search one entry runs.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
pub(crate) struct CoarseVariant {
    /// The side of one coarse block in pixels.
    pub blksize: u32,
    /// How far the search reaches either side of zero.
    pub search_radius: u32,
    /// 2 raised to the coarse level.
    pub scale: u32,
    /// Whether the entry also searches around the camera model's prediction.
    pub model_candidate: bool,
    /// The entry.
    pub kernel: &'static KernelEntry,
}

/// Every coarse search production runs, the camera producer's deep match and its refit match.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
pub(crate) static COARSE_VARIANTS: [CoarseVariant; 2] = [
    CoarseVariant {
        blksize: 8,
        search_radius: 12,
        scale: 4,
        model_candidate: false,
        kernel: &MC_BLOCK_MATCH_COARSE_DEEP,
    },
    CoarseVariant {
        blksize: 8,
        search_radius: 4,
        scale: 2,
        model_candidate: true,
        kernel: &MC_BLOCK_MATCH_COARSE_REFIT,
    },
];

#[cfg(any(feature = "vulkan", feature = "metal"))]
const fn fine_slots(variant: &FineVariant) -> u32 {
    if variant.model_candidate {
        FINE_MODEL_SLOTS
    } else if variant.write_sad {
        FINE_SAD_SLOTS
    } else {
        FINE_PLAIN_SLOTS
    }
}

#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
const fn coarse_slots(variant: &CoarseVariant) -> u32 {
    if variant.model_candidate {
        COARSE_MODEL_SLOTS
    } else {
        COARSE_PLAIN_SLOTS
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
const fn fine_threads(variant: &FineVariant) -> u32 {
    if variant.write_sad {
        FINE_SAD_THREADS
    } else {
        BLOCK_MATCH_THREADS
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = {
    let mut index = 0;
    while index < FINE_VARIANTS.len() {
        let variant = &FINE_VARIANTS[index];
        let slots = fine_slots(variant);
        let threads = fine_threads(variant);
        assert!(
            variant.kernel.workgroup[0] == threads,
            "every fine entry runs the workgroup for its output mode"
        );
        assert!(
            variant.kernel.binds_densely(slots),
            "every fine entry binds the slots its outputs need"
        );
        index += 1;
    }
};

#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
const _: () = {
    let mut index = 0;
    while index < COARSE_VARIANTS.len() {
        let variant = &COARSE_VARIANTS[index];
        let threads = coarse_match_threads(variant.search_radius);
        let slots = coarse_slots(variant);
        assert!(
            variant.kernel.workgroup[0] == threads,
            "every coarse entry runs the workgroup for its radius"
        );
        assert!(
            variant.kernel.binds_densely(slots),
            "every coarse entry binds the slots its inputs need"
        );
        index += 1;
    }
};

/// The frames and fields one block-match launch covers.
///
/// Every frame is a slot of `pyramid`. Neighbour `n` matches slot `neighbour_slots[n]` against
/// `centre_slot` and writes its vectors `n` motion-field strides into `mv_field`, as [MotionCtx]
/// lays them out.
///
/// With `predictions`, every block also searches around its neighbour's camera model prediction,
/// [AFFINE_WORDS] words per neighbour. With `sad`, the fine pass writes each block's winning SAD
/// in the confidence layout, then each block's window mean SAD in the same layout after it.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MatchTargets<'a> {
    /// The pyramid holding every frame slot.
    pub pyramid: &'a GpuBuffer,
    /// Frame slots the pyramid holds.
    pub frame_count: u32,
    /// The slot of the centre frame.
    pub centre_slot: u32,
    /// One `u32` ring slot per neighbour.
    pub neighbour_slots: &'a GpuBuffer,
    /// The neighbours one launch matches.
    pub neighbours: u32,
    /// The motion field the search seeds from and writes.
    pub mv_field: &'a GpuBuffer,
    /// `i32` values `mv_field` holds.
    pub mv_len: usize,
    /// Each neighbour's camera model prediction, when the search also centres on it.
    pub predictions: Option<&'a GpuBuffer>,
    /// Holds twice `neighbours` confidence strides of `f32` when set.
    pub sad: Option<&'a GpuBuffer>,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl MatchTargets<'_> {
    fn neighbour_slots_range(&self) -> BufferRange<'_> {
        let bytes = u64::from(self.neighbours) * WORD_BYTES;
        self.neighbour_slots.range(0, bytes)
    }

    fn mv_field_range(&self) -> BufferRange<'_> {
        let bytes = self.mv_len as u64 * WORD_BYTES;
        self.mv_field.range(0, bytes)
    }

    /// The predictions, or the dummy buffer without them.
    fn predictions_range<'a>(&'a self, client: &'a GpuClient) -> BufferRange<'a> {
        let Some(predictions) = self.predictions else {
            let dummy = client.dummy_buffer();
            return dummy.whole();
        };

        let words = u64::from(self.neighbours * AFFINE_WORDS);
        predictions.range(0, words * WORD_BYTES)
    }

    /// The SAD output, or the dummy buffer without one.
    fn sad_range<'a>(&'a self, client: &'a GpuClient, conf_stride: u32) -> BufferRange<'a> {
        let Some(sad) = self.sad else {
            let dummy = client.dummy_buffer();
            return dummy.whole();
        };

        let words = 2 * u64::from(self.neighbours) * u64::from(conf_stride);
        sad.range(0, words * WORD_BYTES)
    }
}

/// The frame, block grid and field layout of one fine pass.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct FineGeometry {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The values between frame slots in the pyramid.
    pub slot_pixels: u32,
    /// The side of one block in pixels.
    pub blksize: u32,
    /// The pixels between blocks.
    pub step: u32,
    /// Blocks along x.
    pub blocks_x: u32,
    /// Blocks along y.
    pub blocks_y: u32,
    /// The values between neighbours' fields.
    pub mv_stride: u32,
    /// The values between neighbours' SADs.
    pub conf_stride: u32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl FineGeometry {
    /// The fine pass of `ctx` over level 0 of a `width` by `height` frame's pyramid.
    pub(crate) fn of(ctx: &MotionCtx, width: u32, height: u32) -> FineGeometry {
        let (fine_width, fine_height) = level_dims(width, height, 0);
        let slot_pixels = pyramid_slot_pixels(width, height, 0, ctx.align);

        FineGeometry {
            width: fine_width,
            height: fine_height,
            slot_pixels,
            blksize: ctx.blksize,
            step: ctx.step,
            blocks_x: ctx.blocks_x,
            blocks_y: ctx.blocks_y,
            mv_stride: ctx.mv_stride(),
            conf_stride: ctx.conf_stride(),
        }
    }
}

/// The fine grid one coarse pass seeds.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SeedGrid {
    /// Fine blocks along x.
    pub blocks_x: u32,
    /// Fine blocks along y.
    pub blocks_y: u32,
    /// The full-resolution pixels between fine blocks.
    pub step: u32,
    /// The values between neighbours' fields.
    pub mv_stride: u32,
}

/// The fine entry that runs `blksize` blocks searched `search_radius` either side, with the outputs
/// and inputs `write_sad` and `model_candidate` name.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn fine_variant(
    blksize: u32,
    search_radius: u32,
    write_sad: bool,
    model_candidate: bool,
) -> Result<&'static FineVariant, GpuError> {
    let found = FINE_VARIANTS.iter().find(|variant| {
        let same_shape = variant.blksize == blksize && variant.search_radius == search_radius;
        let same_io = variant.write_sad == write_sad && variant.model_candidate == model_candidate;
        same_shape && same_io
    });

    let Some(variant) = found else {
        let variant = format!(
            "{blksize} px blocks at radius {search_radius}, SAD {write_sad}, model {model_candidate}"
        );
        return Err(GpuError::MissingVariant {
            name: "mc_block_match_fine",
            variant,
        });
    };

    Ok(variant)
}

/// The coarse entry that runs `level`'s blocks searched `search_radius` either side.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
pub(crate) fn coarse_variant(
    level: &CoarseLevel,
    search_radius: u32,
    model_candidate: bool,
) -> Result<&'static CoarseVariant, GpuError> {
    let found = COARSE_VARIANTS.iter().find(|variant| {
        let same_block = variant.blksize == level.blksize && variant.scale == level.scale;
        let same_search = variant.search_radius == search_radius;
        let same_input = variant.model_candidate == model_candidate;
        same_block && same_search && same_input
    });

    let Some(variant) = found else {
        let variant = format!(
            "{} px blocks at scale {} and radius {search_radius}, model {model_candidate}",
            level.blksize, level.scale
        );
        return Err(GpuError::MissingVariant {
            name: "mc_block_match_coarse",
            variant,
        });
    };

    Ok(variant)
}

/// Estimates how each neighbour frame moved relative to the centre frame.
///
/// A coarse pass on the smallest pyramid level seeds a fine pass at full resolution, which writes
/// each neighbour's `mv_field` slice. Both passes search around the camera model's prediction too
/// when `targets` carries one, and keep their existing seed unless the prediction scores a lower
/// SAD. A search production never runs is refused.
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) fn run_block_search(
    client: &GpuClient,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    targets: &MatchTargets<'_>,
) -> Result<(), GpuError> {
    let coarse = coarse_level(ctx, width, height, targets.frame_count);
    let seeded = coarse.is_some();

    if let Some(level) = coarse {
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
        queue_coarse(client, &search, targets)?;
    }

    // A single level has no coarse seed, and the fine pass then treats the seed as zero.
    let use_seed = u32::from(seeded);
    let fine = FineSearch {
        search_radius: ctx.search_radius,
        use_seed,
    };
    let geometry = FineGeometry::of(ctx, width, height);
    queue_fine(client, &geometry, targets, fine)
}

/// Refines the seed already sitting in each neighbour's `mv_field` slice.
///
/// It searches `refine_radius` around the seed at full resolution and writes the corrected vector
/// back.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn run_seeded_refine(
    client: &GpuClient,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    targets: &MatchTargets<'_>,
    refine_radius: u32,
) -> Result<(), GpuError> {
    let fine = FineSearch {
        search_radius: refine_radius,
        use_seed: 1,
    };
    let geometry = FineGeometry::of(ctx, width, height);

    queue_fine(client, &geometry, targets, fine)
}

/// How one fine pass searches.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct FineSearch {
    /// How far the search reaches either side of its centre.
    pub search_radius: u32,
    /// 1 when the search centres on the vector already in the field, 0 for no motion.
    pub use_seed: u32,
}

/// One coarse pass, its level and the fine grid it seeds.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
pub(crate) struct CoarseSearch {
    /// The smallest pyramid level, which the pass searches.
    pub level: CoarseLevel,
    /// How far the search reaches either side of zero.
    pub search_radius: u32,
    /// The fine grid the winners seed.
    pub grid: SeedGrid,
}

/// Queues the coarse pass of `search` over every neighbour in `targets`.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
pub(crate) fn queue_coarse(
    client: &GpuClient,
    search: &CoarseSearch,
    targets: &MatchTargets<'_>,
) -> Result<(), GpuError> {
    let model_candidate = targets.predictions.is_some();
    let variant = coarse_variant(&search.level, search.search_radius, model_candidate)?;

    queue_coarse_entry(client, variant.kernel, search, targets)
}

/// Queues `kernel` as the coarse pass of `search` over every neighbour in `targets`.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
pub(crate) fn queue_coarse_entry(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    search: &CoarseSearch,
    targets: &MatchTargets<'_>,
) -> Result<(), GpuError> {
    let level = &search.level;
    let grid = &search.grid;
    check_frame_slot(kernel, targets.centre_slot, targets.frame_count)?;

    let values = [
        level.width,
        level.height,
        level.level_offset,
        level.slot_pixels,
        level.step,
        grid.blocks_x,
        grid.blocks_y,
        grid.step,
        grid.mv_stride,
    ];
    let spec = spec_values(kernel, &values);
    let push = [targets.centre_slot];

    let pyramid = targets.pyramid.whole();
    let neighbour_slots = targets.neighbour_slots_range();
    let mv_field = targets.mv_field_range();
    let predictions = targets.predictions_range(client);
    let all_bindings = [pyramid, neighbour_slots, mv_field, predictions];
    let slots = kernel.binding_slots() as usize;

    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &all_bindings[..slots],
        groups: [level.blocks_x, level.blocks_y, targets.neighbours],
    };
    client.dispatch(&launch)
}

/// Queues the fine pass over `geometry`'s frame and grid for every neighbour in `targets`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn queue_fine(
    client: &GpuClient,
    geometry: &FineGeometry,
    targets: &MatchTargets<'_>,
    search: FineSearch,
) -> Result<(), GpuError> {
    let write_sad = targets.sad.is_some();
    let model_candidate = targets.predictions.is_some();
    let variant = fine_variant(geometry.blksize, search.search_radius, write_sad, model_candidate)?;
    let entry = FineEntry {
        kernel: variant.kernel,
        search,
    };

    queue_fine_entry(client, geometry, targets, entry)
}

/// One fine entry and the search it runs.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone, Copy)]
pub(crate) struct FineEntry {
    /// The entry to launch, with the bindings and spec ids every fine entry shares.
    pub kernel: &'static KernelEntry,
    /// How the pass searches.
    pub search: FineSearch,
}

/// Queues `entry` as the fine pass over `geometry`'s frame and grid for every neighbour in
/// `targets`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn queue_fine_entry(
    client: &GpuClient,
    geometry: &FineGeometry,
    targets: &MatchTargets<'_>,
    entry: FineEntry,
) -> Result<(), GpuError> {
    let kernel = entry.kernel;
    check_frame_slot(kernel, targets.centre_slot, targets.frame_count)?;

    let inverse_candidates = inverse_candidates_bits(entry.search.search_radius);
    let values = [
        geometry.width,
        geometry.height,
        geometry.slot_pixels,
        geometry.step,
        geometry.blocks_x,
        geometry.mv_stride,
        geometry.conf_stride,
        inverse_candidates,
    ];
    let spec = spec_values(kernel, &values);
    let push = [targets.centre_slot, entry.search.use_seed];

    let pyramid = targets.pyramid.whole();
    let neighbour_slots = targets.neighbour_slots_range();
    let mv_field = targets.mv_field_range();
    let sad = targets.sad_range(client, geometry.conf_stride);
    let predictions = targets.predictions_range(client);
    let all_bindings = [pyramid, neighbour_slots, mv_field, sad, predictions];
    let slots = kernel.binding_slots() as usize;

    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &all_bindings[..slots],
        groups: [geometry.blocks_x, geometry.blocks_y, targets.neighbours],
    };
    client.dispatch(&launch)
}

/// The bits of `1 / (2 * search_radius + 1)^2`, the window mean's reciprocal.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn inverse_candidates_bits(search_radius: u32) -> u32 {
    let window_side = 2 * search_radius + 1;
    let candidates = window_side * window_side;
    let inverse = 1.0_f32 / candidates as f32;

    inverse.to_bits()
}
