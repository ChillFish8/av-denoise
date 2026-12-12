use super::constants::SEARCH_UNITS;
use super::grid::PassGrid;
use super::params::{COARSE, COARSE_SCALE, COARSE_STEP, LEVELS, LevelSpec, PassParams};
use super::ring::PAIR_STATS_WORDS;
use crate::gpu::shader_index::{
    PASS_LEVEL_SEARCH_COARSE,
    PASS_LEVEL_SEARCH_COARSE_STEP,
    PASS_LEVEL_SEARCH_LEVEL1,
    PASS_LEVEL_SEARCH_LEVEL1_F16,
    PASS_LEVEL_SEARCH_LEVEL1_SEEDED,
    PASS_LEVEL_SEARCH_LEVEL1_SEEDED_F16,
    PASS_LEVEL_SEARCH_LEVEL2,
    PASS_LEVEL_SEARCH_LEVEL3,
};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
use crate::motion::AFFINE_WORDS;

/// The binding slots of the `pass_level_search` entries.
const SEARCH_SLOTS: u32 = 8;

/// Units in one cube of `pass_level_search_coarse`.
const COARSE_SEARCH_UNITS: u32 = 256;

/// Units in one cube of `pass_level_search_level2`.
const LEVEL2_SEARCH_UNITS: u32 = 128;

/// Units in one cube of `pass_level_search_level3`.
const LEVEL3_SEARCH_UNITS: u32 = 64;

/// The start of every block SSD's row counter.
///
/// It reaches the shader as a push constant, so the compiler keeps the row loop and its exit stays
/// one scalar compare. It is always 0, since a value within the block size less one of `u32::MAX`
/// stops each SSD after one row.
pub(super) const SSD_LOOP_BASE: u32 = 0;

/// Where one level's search starts, as the entries see it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SearchStarts {
    /// Around the camera and zero on the coarse guide, with the camera as predictor.
    Coarse,
    /// Around the camera and zero, with the camera as predictor.
    Camera {
        /// Whether each block also starts at its own seed.
        seeded: bool,
        /// Whether each block also starts at the best of its coarse block's 3x3 neighbourhood.
        parented: bool,
    },
    /// Around the coarser level's vectors, with the median of their 3x3 neighbourhood as
    /// predictor.
    Parent,
}

/// One `pass_level_search` entry and the level and starts it runs.
pub(crate) struct SearchVariant {
    /// The level the entry searches.
    pub level: LevelSpec,
    /// Where the entry's searches start.
    pub starts: SearchStarts,
    /// The entry.
    pub kernel: &'static KernelEntry,
    /// The packed 16-bit entry when one exists.
    pub kernel_f16: Option<&'static KernelEntry>,
}

/// Every level and set of starts the search has an entry for.
pub(crate) static SEARCH_VARIANTS: [SearchVariant; 6] = [
    SearchVariant {
        level: COARSE,
        starts: SearchStarts::Coarse,
        kernel: &PASS_LEVEL_SEARCH_COARSE,
        kernel_f16: None,
    },
    SearchVariant {
        level: COARSE_STEP,
        starts: SearchStarts::Coarse,
        kernel: &PASS_LEVEL_SEARCH_COARSE_STEP,
        kernel_f16: None,
    },
    SearchVariant {
        level: LEVELS[0],
        starts: SearchStarts::Camera {
            seeded: false,
            parented: true,
        },
        kernel: &PASS_LEVEL_SEARCH_LEVEL1,
        kernel_f16: Some(&PASS_LEVEL_SEARCH_LEVEL1_F16),
    },
    SearchVariant {
        level: LEVELS[0],
        starts: SearchStarts::Camera {
            seeded: true,
            parented: true,
        },
        kernel: &PASS_LEVEL_SEARCH_LEVEL1_SEEDED,
        kernel_f16: Some(&PASS_LEVEL_SEARCH_LEVEL1_SEEDED_F16),
    },
    SearchVariant {
        level: LEVELS[1],
        starts: SearchStarts::Parent,
        kernel: &PASS_LEVEL_SEARCH_LEVEL2,
        kernel_f16: None,
    },
    SearchVariant {
        level: LEVELS[2],
        starts: SearchStarts::Parent,
        kernel: &PASS_LEVEL_SEARCH_LEVEL3,
        kernel_f16: None,
    },
];

const _: () = {
    let mut index = 0;
    while index < SEARCH_VARIANTS.len() {
        let variant = &SEARCH_VARIANTS[index];
        let kernel = variant.kernel;
        let expected_units = match variant.starts {
            SearchStarts::Coarse if variant.level.radius == COARSE.radius => COARSE_SEARCH_UNITS,
            SearchStarts::Parent if variant.level.block == LEVELS[1].block => LEVEL2_SEARCH_UNITS,
            SearchStarts::Parent if variant.level.block == LEVELS[2].block => LEVEL3_SEARCH_UNITS,
            _ => SEARCH_UNITS,
        };
        assert!(
            kernel.workgroup[0] == expected_units,
            "every level search entry runs its expected workgroup size"
        );
        assert!(
            kernel.binding_slots() == SEARCH_SLOTS,
            "every level search entry binds its eight slots"
        );
        if let Some(kernel_f16) = SEARCH_VARIANTS[index].kernel_f16 {
            assert!(
                kernel_f16.workgroup[0] == SEARCH_UNITS,
                "every f16 level search entry runs the search kernel's units"
            );
            assert!(
                kernel_f16.binding_slots() == SEARCH_SLOTS,
                "every f16 level search entry binds its eight slots"
            );
        }
        index += 1;
    }
};

const _: () = assert!(
    COARSE.block == 32 && COARSE.step == 16 && COARSE.radius == 24,
    "pass_level_search_coarse is sized for 32 px blocks 16 px apart, searched 24 px either side"
);
const _: () = assert!(
    COARSE_STEP.block == 32 && COARSE_STEP.step == 16 && COARSE_STEP.radius == 12,
    "pass_level_search_coarse_step is sized for 32 px blocks 16 px apart, searched 12 px either side"
);
const _: () = assert!(
    LEVELS[0].block == 64 && LEVELS[0].step == 32 && LEVELS[0].radius == 12,
    "the level-1 entries are sized for 64 px blocks 32 px apart, searched 12 px either side"
);
const _: () = assert!(
    LEVELS[1].block == 32 && LEVELS[1].step == 16 && LEVELS[1].radius == 2,
    "pass_level_search_level2 is sized for 32 px blocks 16 px apart, searched 2 px either side"
);
const _: () = assert!(
    LEVELS[2].block == 16 && LEVELS[2].step == 8 && LEVELS[2].radius == 2,
    "pass_level_search_level3 is sized for 16 px blocks 8 px apart, searched 2 px either side"
);
const _: () = assert!(
    COARSE_SCALE == 4,
    "the coarse entries scale the camera by 4 and the level-1 entries scale the coarse field by 4"
);

/// The entry that searches `level` from `starts`.
///
/// A level or set of starts production never searches is refused.
pub(crate) fn search_variant(
    level: &LevelSpec,
    starts: SearchStarts,
) -> Result<&'static SearchVariant, GpuError> {
    let found = SEARCH_VARIANTS.iter().find(|variant| {
        let same_shape = variant.level.block == level.block && variant.level.step == level.step;
        let same_reach = variant.level.radius == level.radius;
        same_shape && same_reach && variant.starts == starts
    });

    let Some(variant) = found else {
        let block = level.block;
        let radius = level.radius;
        let variant = format!("{block} px blocks searched {radius} px either side from {starts:?}");
        return Err(GpuError::MissingVariant {
            name: "pass_level_search",
            variant,
        });
    };

    Ok(variant)
}

/// Where one level's search starts.
#[derive(Clone, Copy)]
pub(crate) enum LevelStarts<'a> {
    /// Around the camera and zero on the coarse guide, with the camera as predictor.
    Coarse,
    /// Around the camera and zero, with the camera as predictor.
    Camera {
        /// One extra start per block, two `i32` words each.
        seeds: Option<&'a GpuBuffer>,
        /// The coarse level's vectors. Each block also starts at the one of its coarse block's 3x3
        /// neighbourhood that matches it best.
        coarse: Option<&'a GpuBuffer>,
    },
    /// Around the coarser level's vectors, with the median of their 3x3 neighbourhood as
    /// predictor.
    Parent(&'a GpuBuffer),
}

impl LevelStarts<'_> {
    fn kind(&self) -> SearchStarts {
        match self {
            LevelStarts::Coarse => SearchStarts::Coarse,
            LevelStarts::Camera { seeds, coarse } => SearchStarts::Camera {
                seeded: seeds.is_some(),
                parented: coarse.is_some(),
            },
            LevelStarts::Parent(_) => SearchStarts::Parent,
        }
    }
}

/// What one level's search reads.
pub(crate) struct LevelInputs<'a> {
    /// The centre frame's guide for the level.
    pub centre: &'a GpuBuffer,
    /// The neighbour frame's guide for the level.
    pub neighbour: &'a GpuBuffer,
    /// Where the level's search starts.
    pub starts: LevelStarts<'a>,
    /// Camera models of [AFFINE_WORDS] words each.
    pub camera: &'a GpuBuffer,
    /// The model of this neighbour within `camera`.
    pub camera_index: u32,
    /// The pair's [PAIR_STATS_WORDS] stats words.
    pub guide_stats: BufferRange<'a>,
    /// The guide's width, the coarse guide's on the coarse level.
    pub width: u32,
    /// The guide's height, the coarse guide's on the coarse level.
    pub height: u32,
    /// The knobs of the deviation penalty.
    pub params: PassParams,
}

/// Where one level's search writes.
pub(crate) struct LevelOutputs<'a> {
    /// Two `i32` words per block, the vector in pixels.
    pub vectors: BufferRange<'a>,
    /// One `f32` per block, the winning vector's SSD on the guide.
    pub costs: BufferRange<'a>,
}

/// Fails with a size mismatch of `kernel` unless `range` holds at least `words` words.
fn check_words(
    kernel: &KernelEntry,
    what: &'static str,
    range: &BufferRange,
    words: u64,
) -> Result<(), GpuError> {
    let held = range.bytes / WORD_BYTES;
    if held >= words {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what,
        expected: words as usize,
        got: held as usize,
    })
}

/// Returns the default coarse search kernel for `radius`.
pub(crate) fn default_coarse_kernel(radius: u32) -> Result<&'static KernelEntry, GpuError> {
    if radius == COARSE.radius {
        return Ok(&PASS_LEVEL_SEARCH_COARSE);
    }

    if radius == COARSE_STEP.radius {
        return Ok(&PASS_LEVEL_SEARCH_COARSE_STEP);
    }

    Err(GpuError::MissingVariant {
        name: "pass_level_search_coarse",
        variant: format!("unsupported coarse radius {radius}"),
    })
}

/// Returns the default level-1 search kernel for `seeded` and `use_f16`.
pub(crate) fn default_level1_kernel(seeded: bool, use_f16: bool) -> &'static KernelEntry {
    match (seeded, use_f16) {
        (false, false) => &PASS_LEVEL_SEARCH_LEVEL1,
        (false, true) => &PASS_LEVEL_SEARCH_LEVEL1_F16,
        (true, false) => &PASS_LEVEL_SEARCH_LEVEL1_SEEDED,
        (true, true) => &PASS_LEVEL_SEARCH_LEVEL1_SEEDED_F16,
    }
}

/// Queues one level of the motion search with an explicit kernel entry and dispatch grid.
pub(crate) fn dispatch_level_search_entry(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    level: &LevelSpec,
    inputs: &LevelInputs,
    outputs: &LevelOutputs,
    groups: [u32; 3],
) -> Result<(), GpuError> {
    let width = inputs.width;
    let height = inputs.height;
    let grid = PassGrid::for_level(width, height, level);
    let blocks = grid.blocks();
    let parent_blocks_x = grid.blocks_x.div_ceil(2);
    let parent_blocks_y = grid.blocks_y.div_ceil(2);
    let parent_words = u64::from(parent_blocks_x * parent_blocks_y * 2);

    check_words(kernel, "pair stats words", &inputs.guide_stats, PAIR_STATS_WORDS)?;
    check_words(kernel, "vector words", &outputs.vectors, blocks * 2)?;
    check_words(kernel, "cost words", &outputs.costs, blocks)?;

    let guide_bytes = u64::from(width * height) * WORD_BYTES;
    let camera_bytes = u64::from((inputs.camera_index + 1) * AFFINE_WORDS) * WORD_BYTES;
    let parent_bytes = parent_words * WORD_BYTES;
    let seeds_bytes = blocks * 2 * WORD_BYTES;

    let mut parent = client.dummy_buffer().whole();
    let mut seeds = client.dummy_buffer().whole();
    match inputs.starts {
        LevelStarts::Coarse => {},
        LevelStarts::Camera {
            seeds: seed_field,
            coarse,
        } => {
            if let Some(field) = seed_field {
                seeds = field.range(0, seeds_bytes);
            }

            if let Some(field) = coarse {
                parent = field.range(0, parent_bytes);
            }
        },
        LevelStarts::Parent(field) => parent = field.range(0, parent_bytes),
    }

    let params = inputs.params;
    let push = [
        width,
        height,
        inputs.camera_index,
        params.lambda_flat.to_bits(),
        params.ratio_knee.to_bits(),
        params.lambda_min.to_bits(),
        SSD_LOOP_BASE,
    ];
    let bindings = [
        inputs.centre.range(0, guide_bytes),
        inputs.neighbour.range(0, guide_bytes),
        parent,
        seeds,
        inputs.camera.range(0, camera_bytes),
        inputs.guide_stats,
        outputs.vectors,
        outputs.costs,
    ];
    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups,
    };

    client.dispatch(&launch)
}

/// Queues one level of the motion search over every block of the level's grid.
///
/// A level that starts from a parent must step half as far as the parent's grid. A level or set of
/// starts production never searches is refused.
pub(crate) fn run_level_search(
    client: &GpuClient,
    level: &LevelSpec,
    inputs: &LevelInputs,
    outputs: &LevelOutputs,
) -> Result<(), GpuError> {
    let starts = inputs.starts.kind();
    let variant = search_variant(level, starts)?;
    let kernel = if client.properties().supports_f16 {
        variant.kernel_f16.unwrap_or(variant.kernel)
    } else {
        variant.kernel
    };

    let grid = PassGrid::for_level(inputs.width, inputs.height, level);
    let groups = [grid.blocks_x, grid.blocks_y, 1];

    dispatch_level_search_entry(client, kernel, level, inputs, outputs, groups)
}
