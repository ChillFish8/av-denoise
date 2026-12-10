use super::check_frame_slot;
use crate::gpu::shader_index::{
    MC_BLOCK_MATCH_COARSE_DEEP,
    MC_BLOCK_MATCH_COARSE_REFIT,
    MC_BLOCK_MATCH_FINE_REFINE,
    MC_BLOCK_MATCH_FINE_SAD,
    MC_BLOCK_MATCH_FINE_SAD_MODEL,
};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
use crate::motion::block_match::{CoarseLevel, coarse_level};
use crate::motion::kernels::{BLOCK_MATCH_THREADS, coarse_match_threads};
use crate::motion::pyramid::{level_dims, pyramid_slot_pixels};
use crate::motion::{AFFINE_WORDS, MotionCtx};

/// The binding slots of a fine entry without the SAD and prediction outputs.
const FINE_PLAIN_SLOTS: u32 = 3;

/// The binding slots of a fine entry that writes SADs.
const FINE_SAD_SLOTS: u32 = 4;

/// The binding slots of a fine entry that writes SADs and reads predictions.
const FINE_MODEL_SLOTS: u32 = 5;

/// The binding slots of a coarse entry without predictions.
const COARSE_PLAIN_SLOTS: u32 = 3;

/// The binding slots of a coarse entry that reads predictions.
const COARSE_MODEL_SLOTS: u32 = 4;

/// The fine search one entry runs.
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

const fn fine_slots(variant: &FineVariant) -> u32 {
    if variant.model_candidate {
        FINE_MODEL_SLOTS
    } else if variant.write_sad {
        FINE_SAD_SLOTS
    } else {
        FINE_PLAIN_SLOTS
    }
}

const fn coarse_slots(variant: &CoarseVariant) -> u32 {
    if variant.model_candidate {
        COARSE_MODEL_SLOTS
    } else {
        COARSE_PLAIN_SLOTS
    }
}

const _: () = {
    let mut index = 0;
    while index < FINE_VARIANTS.len() {
        let variant = &FINE_VARIANTS[index];
        let slots = fine_slots(variant);
        assert!(
            variant.kernel.workgroup[0] == BLOCK_MATCH_THREADS,
            "every fine entry runs CubeCL's block-match workgroup"
        );
        assert!(
            variant.kernel.binds_densely(slots),
            "every fine entry binds the slots its outputs need"
        );
        index += 1;
    }

    let mut index = 0;
    while index < COARSE_VARIANTS.len() {
        let variant = &COARSE_VARIANTS[index];
        let threads = coarse_match_threads(variant.search_radius);
        let slots = coarse_slots(variant);
        assert!(
            variant.kernel.workgroup[0] == threads,
            "every coarse entry runs the workgroup CubeCL gives its radius"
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
pub(crate) struct GpuMatchTargets<'a> {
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

impl GpuMatchTargets<'_> {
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
#[cfg_attr(not(test), expect(dead_code, reason = "only the tests run the whole search"))]
pub(crate) fn run_block_search(
    client: &GpuClient,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    targets: &GpuMatchTargets<'_>,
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
#[cfg_attr(not(test), expect(dead_code, reason = "only the tests run the refine"))]
pub(crate) fn run_seeded_refine(
    client: &GpuClient,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    targets: &GpuMatchTargets<'_>,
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
#[derive(Debug, Clone, Copy)]
pub(crate) struct FineSearch {
    /// How far the search reaches either side of its centre.
    pub search_radius: u32,
    /// 1 when the search centres on the vector already in the field, 0 for no motion.
    pub use_seed: u32,
}

/// One coarse pass, its level and the fine grid it seeds.
pub(crate) struct CoarseSearch {
    /// The smallest pyramid level, which the pass searches.
    pub level: CoarseLevel,
    /// How far the search reaches either side of zero.
    pub search_radius: u32,
    /// The fine grid the winners seed.
    pub grid: SeedGrid,
}

/// Queues the coarse pass of `search` over every neighbour in `targets`.
pub(crate) fn queue_coarse(
    client: &GpuClient,
    search: &CoarseSearch,
    targets: &GpuMatchTargets<'_>,
) -> Result<(), GpuError> {
    let model_candidate = targets.predictions.is_some();
    let variant = coarse_variant(&search.level, search.search_radius, model_candidate)?;

    queue_coarse_entry(client, variant.kernel, search, targets)
}

/// Queues `kernel` as the coarse pass of `search` over every neighbour in `targets`.
pub(crate) fn queue_coarse_entry(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    search: &CoarseSearch,
    targets: &GpuMatchTargets<'_>,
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
pub(crate) fn queue_fine(
    client: &GpuClient,
    geometry: &FineGeometry,
    targets: &GpuMatchTargets<'_>,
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
#[derive(Clone, Copy)]
pub(crate) struct FineEntry {
    /// The entry to launch, with the bindings and spec ids every fine entry shares.
    pub kernel: &'static KernelEntry,
    /// How the pass searches.
    pub search: FineSearch,
}

/// Queues `entry` as the fine pass over `geometry`'s frame and grid for every neighbour in
/// `targets`.
pub(crate) fn queue_fine_entry(
    client: &GpuClient,
    geometry: &FineGeometry,
    targets: &GpuMatchTargets<'_>,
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
fn inverse_candidates_bits(search_radius: u32) -> u32 {
    let window_side = 2 * search_radius + 1;
    let candidates = window_side * window_side;
    let inverse = 1.0_f32 / candidates as f32;

    inverse.to_bits()
}

/// The value of each of `kernel`'s spec ids, taken from `values` by id.
///
/// An entry that never reads a spec constant has it stripped, so its ids may skip some values.
fn spec_values(kernel: &KernelEntry, values: &[u32]) -> Vec<u32> {
    kernel.spec_ids.iter().map(|id| values[*id as usize]).collect()
}
