#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::constants::{POOLED_WORDS, SEARCH_UNITS};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::grid::PassGrid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::params::LEVEL3;
use super::params::LevelSpec;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::ring::PAIR_STATS_WORDS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    PASS_QUICK_SEARCH,
    PASS_RESIDUAL_STATS_AREA,
    PASS_RESIDUAL_STATS_LEVEL3,
    PASS_STATS_FINISH_LEVEL3_256,
    PASS_STATS_FINISH_LEVEL3_1024,
    PASS_STATS_FINISH_QUICK_256,
    PASS_STATS_FINISH_QUICK_1024,
    PASS_STATS_HIST,
    PASS_STATS_RADIX_HIST,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::AFFINE_WORDS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::KernelSelector;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::sites::MotionQuickSearchSite;

/// The blocks of the quick estimate's search, touching without overlap.
pub(crate) const QUICK_LEVEL: LevelSpec = LevelSpec {
    block: 16,
    step: 16,
    radius: 3,
    blur: 1.0,
};

/// The blocks of the quick estimate's grain area, touching without overlap.
pub(crate) const AREA_LEVEL: LevelSpec = LevelSpec {
    block: 8,
    step: 8,
    radius: 0,
    blur: 1.0,
};

/// The binding slots of `pass_quick_search`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const SEARCH_SLOTS: u32 = 5;

/// The binding slots of the `pass_residual_stats` entries.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const RESIDUAL_SLOTS: u32 = 8;

/// The binding slots of `pass_stats_hist`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const SCOPE_SLOTS: u32 = 5;

/// The binding slots of `pass_stats_radix_hist`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const RADIX_SLOTS: u32 = 7;

/// The binding slots of the `pass_stats_finish` entries.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FINISH_SLOTS: u32 = 5;

/// Threads in one `pass_stats_hist` or `pass_stats_radix_hist` workgroup.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_HIST_THREADS: u32 = 256;

/// Maximum workgroups dispatched by `pass_stats_hist` and `pass_stats_radix_hist`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_HIST_GROUPS: u32 = 64;

/// Words in the pass-0 histogram buffer holding `inside_count` and three 256-bin histograms.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_HIST_WORDS: u64 = 1 + 3 * 256;

/// Words in the per-stage finish histogram buffer (four 256-bin histograms).
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FINISH_HIST_WORDS: u64 = 4 * 256;

/// Words in the finish state buffer carried between radix stages.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FINISH_STATE_WORDS: u64 = 16;

/// Zeroed pass-0 histogram buffer written before each histogram pass.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const ZERO_HIST: [u32; STATS_HIST_WORDS as usize] = [0; STATS_HIST_WORDS as usize];

#[cfg(any(feature = "vulkan", feature = "metal"))]
const fn runs_level(entry: &KernelEntry, level: &LevelSpec) -> bool {
    entry.workgroup[0] == level.block * level.block
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    PASS_QUICK_SEARCH.binds_densely(SEARCH_SLOTS),
    "pass_quick_search binds its five slots"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    PASS_QUICK_SEARCH.workgroup[0] == SEARCH_UNITS,
    "pass_quick_search runs the search kernel's units"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    QUICK_LEVEL.block == 16 && QUICK_LEVEL.step == 16 && QUICK_LEVEL.radius == 3,
    "pass_quick_search is sized for 16 px blocks searched 3 px either side"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    runs_level(&PASS_RESIDUAL_STATS_AREA, &AREA_LEVEL),
    "pass_residual_stats_area runs one unit per pixel of an area block"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    runs_level(&PASS_RESIDUAL_STATS_LEVEL3, &LEVEL3),
    "pass_residual_stats_level3 runs one unit per pixel of a level-3 block"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    AREA_LEVEL.block == 8 && AREA_LEVEL.step == 8,
    "pass_residual_stats_area is sized for 8 px blocks 8 px apart"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    LEVEL3.block == 16 && LEVEL3.step == 8,
    "pass_residual_stats_level3 is sized for 16 px blocks 8 px apart"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    PASS_RESIDUAL_STATS_AREA.binding_slots() == RESIDUAL_SLOTS,
    "the residual entries bind their eight slots"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    PASS_RESIDUAL_STATS_LEVEL3.binding_slots() == RESIDUAL_SLOTS,
    "the residual entries bind their eight slots"
);

/// The scope and finish entries sized for one workgroup.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct StatsVariant {
    /// The workgroup's threads.
    pub threads: u32,
    /// The scope entry.
    pub scope: &'static KernelEntry,
    /// The finish entry of the quick estimate.
    pub quick_finish: &'static KernelEntry,
    /// The finish entry of the level-3 measurement.
    pub level3_finish: &'static KernelEntry,
}

/// Every workgroup size the scope and finish run on.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) static STATS_VARIANTS: [StatsVariant; 2] = [
    StatsVariant {
        threads: 256,
        scope: &PASS_STATS_HIST,
        quick_finish: &PASS_STATS_FINISH_QUICK_256,
        level3_finish: &PASS_STATS_FINISH_LEVEL3_256,
    },
    StatsVariant {
        threads: 1024,
        scope: &PASS_STATS_HIST,
        quick_finish: &PASS_STATS_FINISH_QUICK_1024,
        level3_finish: &PASS_STATS_FINISH_LEVEL3_1024,
    },
];

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = {
    assert!(
        PASS_STATS_HIST.workgroup[0] == STATS_HIST_THREADS,
        "pass_stats_hist runs 256 threads per workgroup"
    );
    assert!(
        PASS_STATS_HIST.binds_densely(SCOPE_SLOTS),
        "pass_stats_hist binds its five slots"
    );
    assert!(
        PASS_STATS_RADIX_HIST.workgroup[0] == STATS_HIST_THREADS,
        "pass_stats_radix_hist runs 256 threads per workgroup"
    );
    assert!(
        PASS_STATS_RADIX_HIST.binds_densely(RADIX_SLOTS),
        "pass_stats_radix_hist binds its seven slots"
    );

    let mut index = 0;
    while index < STATS_VARIANTS.len() {
        let variant = &STATS_VARIANTS[index];
        assert!(
            variant.scope.binding_slots() == SCOPE_SLOTS,
            "every scope entry binds its five slots"
        );
        assert!(
            variant.quick_finish.binding_slots() == FINISH_SLOTS,
            "every quick finish entry binds its five slots"
        );
        assert!(
            variant.level3_finish.binding_slots() == FINISH_SLOTS,
            "every level-3 finish entry binds its five slots"
        );
        index += 1;
    }
};

/// The scope and finish entries that run on `cube_threads` threads.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn stats_variant(cube_threads: u32) -> Result<&'static StatsVariant, GpuError> {
    let found = STATS_VARIANTS
        .iter()
        .find(|variant| variant.threads == cube_threads);

    let Some(variant) = found else {
        let variant = format!("a workgroup of {cube_threads} threads");
        return Err(GpuError::MissingVariant {
            name: "pass_stats_finish",
            variant,
        });
    };

    Ok(variant)
}

/// The per-block arrays the grain stats fill before reducing them, sized for one frame.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct StatsScratch {
    /// The frame width the arrays are sized for, in pixels.
    width: u32,
    /// The frame height the arrays are sized for, in pixels.
    height: u32,
    /// The scope and finish entries the reductions run.
    variant: &'static StatsVariant,
    /// Each quick block's grain variance.
    pub block_values: GpuBuffer,
    /// Each block's residual energy.
    pub energies: GpuBuffer,
    /// Each block's residual lag-1 autocorrelation.
    pub rhos: GpuBuffer,
    /// Each block's energy, or a value past the inside limit when its footprint leaves the frame.
    pub gates: GpuBuffer,
    /// Global pass-0 histograms and inside-frame count written by `pass_stats_hist`.
    pub hist: GpuBuffer,
    /// Per-stage histograms written by `pass_stats_radix_hist` and cleared by `pass_stats_finish`.
    pub finish_hist: GpuBuffer,
    /// Radix state words carried between `pass_stats_finish` and `pass_stats_radix_hist` stages.
    pub finish_state: GpuBuffer,
    /// A static zeroed pooled buffer so unconditional launches share the same bindings.
    pub never_pooled: GpuBuffer,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl StatsScratch {
    /// The scratch of a `width` by `height` frame, reduced on `cube_threads` threads.
    ///
    /// A thread count with no sized entries is refused.
    pub(crate) fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        cube_threads: u32,
    ) -> Result<Self, GpuError> {
        let variant = stats_variant(cube_threads)?;
        let quick_grid = PassGrid::for_level(width, height, &QUICK_LEVEL);
        let area_grid = PassGrid::for_level(width, height, &AREA_LEVEL);
        let level3_grid = PassGrid::for_level(width, height, &LEVEL3);
        let residual_blocks = area_grid.blocks().max(level3_grid.blocks());
        let quick_bytes = quick_grid.blocks() * WORD_BYTES;
        let residual_bytes = residual_blocks * WORD_BYTES;
        let hist_bytes = STATS_HIST_WORDS * WORD_BYTES;
        let finish_hist_bytes = FINISH_HIST_WORDS * WORD_BYTES;
        let finish_state_bytes = FINISH_STATE_WORDS * WORD_BYTES;
        let never_pooled_words = [0.0_f32; POOLED_WORDS as usize];

        Ok(Self {
            width,
            height,
            variant,
            block_values: client.alloc(quick_bytes)?,
            energies: client.alloc(residual_bytes)?,
            rhos: client.alloc(residual_bytes)?,
            gates: client.alloc(residual_bytes)?,
            hist: client.alloc(hist_bytes)?,
            finish_hist: client.alloc(finish_hist_bytes)?,
            finish_state: client.alloc(finish_state_bytes)?,
            never_pooled: client.upload_read_only(&never_pooled_words)?,
        })
    }

    /// Fails with a size mismatch of `PASS_QUICK_SEARCH` unless the scratch is for `width` by
    /// `height`.
    pub(crate) fn check_quick(&self, width: u32, height: u32) -> Result<(), GpuError> {
        self.check(&PASS_QUICK_SEARCH, width, height)
    }

    /// Fails with a size mismatch of `PASS_RESIDUAL_STATS_LEVEL3` unless the scratch is for
    /// `width` by `height`.
    pub(crate) fn check_level3(&self, width: u32, height: u32) -> Result<(), GpuError> {
        self.check(&PASS_RESIDUAL_STATS_LEVEL3, width, height)
    }

    /// Fails with a size mismatch of `kernel` unless the scratch is for a `width` by `height`
    /// frame.
    fn check(&self, kernel: &KernelEntry, width: u32, height: u32) -> Result<(), GpuError> {
        let fits = self.width == width && self.height == height;
        if fits {
            return Ok(());
        }

        Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "stats scratch pixels",
            expected: (width * height) as usize,
            got: (self.width * self.height) as usize,
        })
    }
}

/// What the quick estimate reads.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct QuickInputs<'a> {
    /// The centre frame's blur 1.0 guide.
    pub centre: &'a GpuBuffer,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: &'a GpuBuffer,
    /// Camera models of [AFFINE_WORDS] words each.
    pub camera: &'a GpuBuffer,
    /// The model of this neighbour within `camera`.
    pub camera_index: u32,
    /// The guides' width in pixels.
    pub width: u32,
    /// The guides' height in pixels.
    pub height: u32,
    /// The quantile of the per-block variances that becomes `quick_v`.
    pub quantile: f32,
}

/// What the level-3 measurement reads.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(any(test, feature = "bench-api"))]
pub(crate) struct Level3Inputs<'a> {
    /// The level-3 vectors, two `i32` words per block of the level-3 grid.
    pub vectors: &'a GpuBuffer,
    /// The centre frame's blur 1.0 guide.
    pub centre: &'a GpuBuffer,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: &'a GpuBuffer,
    /// The guides' width in pixels.
    pub width: u32,
    /// The guides' height in pixels.
    pub height: u32,
}

/// Queues the pair's `quick_v` and `quick_area` into `out_stats`.
///
/// `quick_v` is the `quantile` of `mean(diff^2) / 2` over 16 px blocks, each searched 3 px either
/// side of the camera's motion. `quick_area` comes from the camera-motion residual of 8 px blocks,
/// as `((1 + rho) / (1 - rho))^2` with `rho` the calm half's median lag-1 autocorrelation. The calm
/// half is the blocks whose residual energy is at or below the median.
///
/// The area counts only blocks whose centre and moved footprints lie inside the frame, or every
/// block when none does.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn run_quick_noise(
    client: &GpuClient,
    inputs: &QuickInputs,
    scratch: &StatsScratch,
    out_stats: BufferRange<'_>,
) -> Result<(), GpuError> {
    run_quick_noise_if_unpooled(client, inputs, scratch, &scratch.never_pooled, out_stats)
}

/// Queues the pair's `quick_v` and `quick_area` into `out_stats`, selecting the quick search
/// kernel through `kernels` when provided.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn run_quick_noise_with_kernels(
    client: &GpuClient,
    kernels: Option<&KernelSelector>,
    inputs: &QuickInputs,
    scratch: &StatsScratch,
    out_stats: BufferRange<'_>,
) -> Result<(), anyhow::Error> {
    let width = inputs.width;
    let height = inputs.height;
    scratch.check(&PASS_QUICK_SEARCH, width, height)?;

    if let Some(kernels) = kernels {
        let site = MotionQuickSearchSite::new(client, inputs, scratch, &scratch.never_pooled);
        kernels.run(&site)?;
    } else {
        queue_quick_search(client, inputs, scratch, &scratch.never_pooled)?;
    }

    let residuals = ResidualLaunch {
        centre: inputs.centre,
        neighbour: inputs.neighbour,
        source: VectorSource::Camera {
            camera: inputs.camera,
            index: inputs.camera_index,
        },
        width,
        height,
    };
    residuals.queue(client, scratch, &scratch.never_pooled)?;

    let finish = StatsFinish::quick(width, height, inputs.quantile);
    queue_scope(client, scratch, &finish, &scratch.never_pooled)?;
    queue_finish(client, scratch, &finish, &scratch.never_pooled, out_stats)?;

    Ok(())
}

/// Queues the pair's `quick_v` and `quick_area` into `out_stats`, skipping on the GPU when
/// `pooled` marks the window as pooled.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn run_quick_noise_if_unpooled(
    client: &GpuClient,
    inputs: &QuickInputs,
    scratch: &StatsScratch,
    pooled: &GpuBuffer,
    out_stats: BufferRange<'_>,
) -> Result<(), GpuError> {
    let width = inputs.width;
    let height = inputs.height;
    scratch.check(&PASS_QUICK_SEARCH, width, height)?;

    queue_quick_search(client, inputs, scratch, pooled)?;

    let residuals = ResidualLaunch {
        centre: inputs.centre,
        neighbour: inputs.neighbour,
        source: VectorSource::Camera {
            camera: inputs.camera,
            index: inputs.camera_index,
        },
        width,
        height,
    };
    residuals.queue(client, scratch, pooled)?;

    let finish = StatsFinish::quick(width, height, inputs.quantile);
    queue_scope(client, scratch, &finish, pooled)?;

    queue_finish(client, scratch, &finish, pooled, out_stats)
}

/// Queues the pair's level-3 `v` and `area` into `out_stats`, from the level-3 field.
///
/// Each 16 px block of the level-3 grid gives the residual of its own vector, mean removed. `v` is
/// half the calm half's median residual energy. `area` is `((1 + rho) / (1 - rho))^2` with `rho`
/// the calm half's median lag-1 autocorrelation. The calm half is the blocks whose residual energy
/// is at or below the median.
///
/// Only blocks whose centre and moved footprints lie inside the frame count, or every block when
/// none does.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn run_level3_stats(
    client: &GpuClient,
    inputs: &Level3Inputs,
    scratch: &StatsScratch,
    out_stats: BufferRange<'_>,
) -> Result<(), GpuError> {
    let width = inputs.width;
    let height = inputs.height;
    scratch.check(&PASS_RESIDUAL_STATS_LEVEL3, width, height)?;

    let residuals = ResidualLaunch {
        centre: inputs.centre,
        neighbour: inputs.neighbour,
        source: VectorSource::Vectors(inputs.vectors),
        width,
        height,
    };
    residuals.queue(client, scratch, &scratch.never_pooled)?;

    let finish = StatsFinish::level3(width, height);
    queue_scope(client, scratch, &finish, &scratch.never_pooled)?;

    queue_finish(client, scratch, &finish, &scratch.never_pooled, out_stats)
}

/// Dispatches a quick search kernel entry with caller-chosen `groups` and optional output override.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn dispatch_quick_search_entry(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    inputs: &QuickInputs,
    scratch: &StatsScratch,
    pooled: &GpuBuffer,
    groups: [u32; 3],
    out_values_override: Option<BufferRange<'_>>,
) -> Result<(), GpuError> {
    let width = inputs.width;
    let height = inputs.height;
    let grid = PassGrid::for_level(width, height, &QUICK_LEVEL);
    let guide_bytes = u64::from(width * height) * WORD_BYTES;
    let camera_bytes = u64::from((inputs.camera_index + 1) * AFFINE_WORDS) * WORD_BYTES;
    let values_bytes = grid.blocks() * WORD_BYTES;
    let pooled_bytes = u64::from(POOLED_WORDS) * WORD_BYTES;
    let out_values = out_values_override.unwrap_or_else(|| scratch.block_values.range(0, values_bytes));

    let push = [width, height, inputs.camera_index];
    let bindings = [
        inputs.centre.range(0, guide_bytes),
        inputs.neighbour.range(0, guide_bytes),
        inputs.camera.range(0, camera_bytes),
        out_values,
        pooled.range(0, pooled_bytes),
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

/// Queues each quick block's grain variance into the scratch's `block_values`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn queue_quick_search(
    client: &GpuClient,
    inputs: &QuickInputs,
    scratch: &StatsScratch,
    pooled: &GpuBuffer,
) -> Result<(), GpuError> {
    let grid = PassGrid::for_level(inputs.width, inputs.height, &QUICK_LEVEL);
    let groups = [grid.blocks_x, grid.blocks_y, 1];

    dispatch_quick_search_entry(client, &PASS_QUICK_SEARCH, inputs, scratch, pooled, groups, None)
}

/// Where a residual launch reads each block's vector from.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) enum VectorSource<'a> {
    /// The camera's rounded motion at each block centre.
    Camera {
        /// Camera models of [AFFINE_WORDS] words each.
        camera: &'a GpuBuffer,
        /// The model to read within `camera`.
        index: u32,
    },
    /// Each block's entry of a level-3 field, two `i32` words per block.
    Vectors(&'a GpuBuffer),
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl VectorSource<'_> {
    /// The blocks the residuals of this source cover, the area grid for the camera.
    fn level(&self) -> &'static LevelSpec {
        match self {
            VectorSource::Camera { .. } => &AREA_LEVEL,
            VectorSource::Vectors(_) => &LEVEL3,
        }
    }
}

/// The inputs of one `pass_residual_stats` launch.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct ResidualLaunch<'a> {
    /// The centre frame's blur 1.0 guide.
    pub centre: &'a GpuBuffer,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: &'a GpuBuffer,
    /// Where each block's vector comes from, which also picks the grid.
    pub source: VectorSource<'a>,
    /// The guides' width in pixels.
    pub width: u32,
    /// The guides' height in pixels.
    pub height: u32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl ResidualLaunch<'_> {
    /// Queues each block's residual energy, autocorrelation and gate into the scratch.
    ///
    /// Camera vectors run the area grid and field vectors the level-3 grid.
    pub(crate) fn queue(
        &self,
        client: &GpuClient,
        scratch: &StatsScratch,
        pooled: &GpuBuffer,
    ) -> Result<(), GpuError> {
        let width = self.width;
        let height = self.height;
        let level = self.source.level();
        let grid = PassGrid::for_level(width, height, level);
        let guide_bytes = u64::from(width * height) * WORD_BYTES;
        let block_bytes = grid.blocks() * WORD_BYTES;
        let pooled_bytes = u64::from(POOLED_WORDS) * WORD_BYTES;

        let mut camera = client.dummy_buffer().whole();
        let mut vectors = client.dummy_buffer().whole();
        let mut camera_index = 0;
        let kernel = match self.source {
            VectorSource::Camera {
                camera: models,
                index,
            } => {
                let camera_bytes = u64::from((index + 1) * AFFINE_WORDS) * WORD_BYTES;
                camera = models.range(0, camera_bytes);
                camera_index = index;
                &PASS_RESIDUAL_STATS_AREA
            },
            VectorSource::Vectors(field) => {
                let vector_bytes = 2 * grid.blocks() * WORD_BYTES;
                vectors = field.range(0, vector_bytes);
                &PASS_RESIDUAL_STATS_LEVEL3
            },
        };

        let pairs = level.block * (level.block - 1);
        let inverse_pairs = 1.0_f32 / pairs as f32;

        let push = [width, height, camera_index];
        let spec = [inverse_pairs.to_bits()];
        let bindings = [
            self.centre.range(0, guide_bytes),
            self.neighbour.range(0, guide_bytes),
            camera,
            vectors,
            scratch.energies.range(0, block_bytes),
            scratch.rhos.range(0, block_bytes),
            scratch.gates.range(0, block_bytes),
            pooled.range(0, pooled_bytes),
        ];
        let launch = Launch {
            kernel,
            spec: &spec,
            push: bytemuck::cast_slice(&push),
            bindings: &bindings,
            groups: [grid.blocks_x, grid.blocks_y, 1],
        };

        client.dispatch(&launch)
    }
}

/// What one scope and finish reduce, the quick estimate's or the level-3 measurement's.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct StatsFinish {
    /// Whether the finish writes the quick estimate.
    quick: bool,
    /// The quick blocks `block_values` covers, or 1 for the level-3 measurement, which reads none.
    values: u32,
    /// The blocks the residual arrays cover.
    residuals: u32,
    /// The quantile of `block_values` that becomes `quick_v`.
    quantile: f32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl StatsFinish {
    /// The quick estimate of a `width` by `height` frame, taking `quantile` of the block values.
    pub(crate) fn quick(width: u32, height: u32, quantile: f32) -> Self {
        let quick_grid = PassGrid::for_level(width, height, &QUICK_LEVEL);
        let area_grid = PassGrid::for_level(width, height, &AREA_LEVEL);

        Self {
            quick: true,
            values: quick_grid.blocks() as u32,
            residuals: area_grid.blocks() as u32,
            quantile,
        }
    }

    /// The level-3 measurement of a `width` by `height` frame.
    pub(crate) fn level3(width: u32, height: u32) -> Self {
        let grid = PassGrid::for_level(width, height, &LEVEL3);

        Self {
            quick: false,
            values: 1,
            residuals: grid.blocks() as u32,
            quantile: 0.0,
        }
    }
}

/// Zeroes the pass-0 histogram buffer of `scratch` before a histogram pass.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn queue_scope_reset(client: &GpuClient, scratch: &StatsScratch) -> Result<(), GpuError> {
    client.write_small(&scratch.hist, &ZERO_HIST)
}

/// Queues the pass-0 histogram and scope count dispatch over the blocks `finish` reduces,
/// assuming [queue_scope_reset] has already zeroed `scratch.hist`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn queue_scope_dispatch(
    client: &GpuClient,
    scratch: &StatsScratch,
    finish: &StatsFinish,
    pooled: &GpuBuffer,
) -> Result<(), GpuError> {
    let values_bytes = u64::from(finish.values) * WORD_BYTES;
    let block_bytes = u64::from(finish.residuals) * WORD_BYTES;
    let pooled_bytes = u64::from(POOLED_WORDS) * WORD_BYTES;
    let hist_bytes = STATS_HIST_WORDS * WORD_BYTES;
    let values = if finish.quick {
        scratch.block_values.range(0, values_bytes)
    } else {
        client.dummy_buffer().whole()
    };

    let max_count = finish.residuals.max(finish.values);
    let groups = max_count.div_ceil(STATS_HIST_THREADS).clamp(1, STATS_HIST_GROUPS);
    let push = [finish.values, finish.residuals, u32::from(finish.quick)];
    let bindings = [
        values,
        scratch.energies.range(0, block_bytes),
        scratch.gates.range(0, block_bytes),
        pooled.range(0, pooled_bytes),
        scratch.hist.range(0, hist_bytes),
    ];
    let launch = Launch {
        kernel: scratch.variant.scope,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups, 1, 1],
    };

    client.dispatch(&launch)
}

/// Queues the pass-0 histogram and scope count over the blocks `finish` reduces.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn queue_scope(
    client: &GpuClient,
    scratch: &StatsScratch,
    finish: &StatsFinish,
    pooled: &GpuBuffer,
) -> Result<(), GpuError> {
    queue_scope_reset(client, scratch)?;

    queue_scope_dispatch(client, scratch, finish, pooled)
}

/// One independent stats finish reduction to interleave with others in [queue_finish_batch].
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct FinishItem<'a> {
    /// The per-lag scratch buffers for this reduction.
    pub scratch: &'a StatsScratch,
    /// The quick or level-3 reduction shape.
    pub finish: &'a StatsFinish,
    /// The pooled quick-stats flag buffer.
    pub pooled: &'a GpuBuffer,
    /// The destination pair stats buffer range.
    pub out_stats: BufferRange<'a>,
}

/// Queues one or more independent stats finish reductions, interleaving each radix stage across
/// items so disjoint scratch buffers execute without barriers between them.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn queue_finish_batch(client: &GpuClient, items: &[FinishItem<'_>]) -> Result<(), GpuError> {
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
    let hist_bytes = STATS_HIST_WORDS * WORD_BYTES;
    let finish_hist_bytes = FINISH_HIST_WORDS * WORD_BYTES;
    let finish_state_bytes = FINISH_STATE_WORDS * WORD_BYTES;
    let pooled_bytes = u64::from(POOLED_WORDS) * WORD_BYTES;

    for item in items {
        let kernel = finish_kernel(item.scratch, item.finish);
        if item.out_stats.bytes < stats_bytes {
            return Err(GpuError::LaunchMismatch {
                name: kernel.name,
                what: "pair stats words",
                expected: PAIR_STATS_WORDS as usize,
                got: (item.out_stats.bytes / WORD_BYTES) as usize,
            });
        }
    }

    for item in items {
        let kernel = finish_kernel(item.scratch, item.finish);
        let quantile_bits = item.finish.quantile.to_bits();
        let finish_bindings = [
            item.scratch.hist.range(0, hist_bytes),
            item.scratch.finish_hist.range(0, finish_hist_bytes),
            item.scratch.finish_state.range(0, finish_state_bytes),
            item.out_stats,
            item.pooled.range(0, pooled_bytes),
        ];
        let push_stage0 = [item.finish.values, item.finish.residuals, quantile_bits, 0];
        let launch_stage0 = Launch {
            kernel,
            spec: &[],
            push: bytemuck::cast_slice(&push_stage0),
            bindings: &finish_bindings,
            groups: [1, 1, 1],
        };
        client.dispatch(&launch_stage0)?;
    }

    for stage in 1..=7_u32 {
        for item in items {
            let values_bytes = u64::from(item.finish.values) * WORD_BYTES;
            let block_bytes = u64::from(item.finish.residuals) * WORD_BYTES;
            let values = if item.finish.quick {
                item.scratch.block_values.range(0, values_bytes)
            } else {
                client.dummy_buffer().whole()
            };
            let max_count = item.finish.residuals.max(item.finish.values);
            let groups = max_count.div_ceil(STATS_HIST_THREADS).clamp(1, STATS_HIST_GROUPS);
            let quick_flag = u32::from(item.finish.quick);
            let radix_bindings = [
                values,
                item.scratch.energies.range(0, block_bytes),
                item.scratch.rhos.range(0, block_bytes),
                item.scratch.gates.range(0, block_bytes),
                item.pooled.range(0, pooled_bytes),
                item.scratch.finish_state.range(0, finish_state_bytes),
                item.scratch.finish_hist.range(0, finish_hist_bytes),
            ];
            let radix_push = [item.finish.values, item.finish.residuals, stage, quick_flag];
            let radix_launch = Launch {
                kernel: &PASS_STATS_RADIX_HIST,
                spec: &[],
                push: bytemuck::cast_slice(&radix_push),
                bindings: &radix_bindings,
                groups: [groups, 1, 1],
            };
            client.dispatch(&radix_launch)?;
        }

        for item in items {
            let kernel = finish_kernel(item.scratch, item.finish);
            let quantile_bits = item.finish.quantile.to_bits();
            let finish_bindings = [
                item.scratch.hist.range(0, hist_bytes),
                item.scratch.finish_hist.range(0, finish_hist_bytes),
                item.scratch.finish_state.range(0, finish_state_bytes),
                item.out_stats,
                item.pooled.range(0, pooled_bytes),
            ];
            let finish_push = [item.finish.values, item.finish.residuals, quantile_bits, stage];
            let finish_launch = Launch {
                kernel,
                spec: &[],
                push: bytemuck::cast_slice(&finish_push),
                bindings: &finish_bindings,
                groups: [1, 1, 1],
            };
            client.dispatch(&finish_launch)?;
        }
    }

    Ok(())
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn finish_kernel(scratch: &StatsScratch, finish: &StatsFinish) -> &'static KernelEntry {
    if finish.quick {
        scratch.variant.quick_finish
    } else {
        scratch.variant.level3_finish
    }
}

/// Queues the finish `finish` describes, reducing the scratch into `out_stats`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn queue_finish(
    client: &GpuClient,
    scratch: &StatsScratch,
    finish: &StatsFinish,
    pooled: &GpuBuffer,
    out_stats: BufferRange<'_>,
) -> Result<(), GpuError> {
    let item = FinishItem {
        scratch,
        finish,
        pooled,
        out_stats,
    };

    queue_finish_batch(client, &[item])
}
