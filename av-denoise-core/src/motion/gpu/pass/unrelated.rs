use crate::gpu::shader_index::PASS_UNRELATED_ENERGY;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::motion::pass::constants::{UNRELATED_PART, UNRELATED_UNITS};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{LEVELS, LevelSpec};

/// The binding slots of `pass_unrelated_energy`.
const UNRELATED_SLOTS: u32 = 5;

const _: () = assert!(
    PASS_UNRELATED_ENERGY.workgroup[0] == UNRELATED_UNITS,
    "pass_unrelated_energy runs the CubeCL kernel's units"
);
const _: () = assert!(
    PASS_UNRELATED_ENERGY.binding_slots() == UNRELATED_SLOTS,
    "pass_unrelated_energy binds CubeCL's five slots"
);
const _: () = assert!(
    LEVELS[0].block == 64 && LEVELS[0].step == 32 && UNRELATED_PART == 8,
    "pass_unrelated_energy is sized for 64 px blocks 32 px apart, in 8 px parts"
);

/// What the unrelated energy of one level's field reads.
pub(crate) struct GpuUnrelatedInputs<'a> {
    /// The level's vectors, two `i32` words per block of the level's grid.
    pub vectors: &'a GpuBuffer,
    /// The centre frame's guide at the level's blur.
    pub centre: &'a GpuBuffer,
    /// The neighbour frame's guide at the level's blur.
    pub neighbour: &'a GpuBuffer,
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
}

/// Where the unrelated energy of one level's field goes, each one word per block of the level's
/// grid.
pub(crate) struct GpuUnrelatedOutputs<'a> {
    /// Each block's unrelated energy.
    pub energies: BufferRange<'a>,
    /// The least unrelated energy over each block's parts.
    pub part_energies: BufferRange<'a>,
}

/// Queues each block's unrelated energy and the least over its parts into `outputs`.
///
/// Only level 1 has an entry, and an output shorter than the level's grid is refused.
pub(crate) fn run_unrelated_energy(
    client: &GpuClient,
    inputs: &GpuUnrelatedInputs,
    level: &LevelSpec,
    outputs: &GpuUnrelatedOutputs,
) -> Result<(), GpuError> {
    let kernel = &PASS_UNRELATED_ENERGY;
    let entry_level = &LEVELS[0];
    let same_level = level.block == entry_level.block && level.step == entry_level.step;
    if !same_level {
        let block = level.block;
        let step = level.step;
        let variant = format!("{block} px blocks {step} px apart");
        return Err(GpuError::MissingVariant {
            name: kernel.name,
            variant,
        });
    }

    let width = inputs.width;
    let height = inputs.height;
    let grid = PassGrid::for_level(width, height, level);
    let blocks = grid.blocks();
    let block_bytes = blocks * WORD_BYTES;
    for output in [&outputs.energies, &outputs.part_energies] {
        if output.bytes < block_bytes {
            let held = output.bytes / WORD_BYTES;
            return Err(GpuError::LaunchMismatch {
                name: kernel.name,
                what: "energy words",
                expected: blocks as usize,
                got: held as usize,
            });
        }
    }

    let guide_bytes = u64::from(width * height) * WORD_BYTES;
    let vector_bytes = blocks * 2 * WORD_BYTES;
    let push = [width, height];
    let bindings = [
        inputs.centre.range(0, guide_bytes),
        inputs.neighbour.range(0, guide_bytes),
        inputs.vectors.range(0, vector_bytes),
        outputs.energies,
        outputs.part_energies,
    ];
    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [grid.blocks_x, grid.blocks_y, 1],
    };

    client.dispatch(&launch)
}
