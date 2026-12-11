use super::{PassRingBuffers, check_centre_slot};
use crate::gpu::shader_index::PASS_EXTRAPOLATE_SEEDS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::motion::pass::constants::SEED_UNITS;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LEVELS};

const _: () = assert!(
    PASS_EXTRAPOLATE_SEEDS.workgroup[0] == SEED_UNITS,
    "pass_extrapolate_seeds runs one thread per level 1 block"
);

/// Queues level 1's extra starts for `lag` into `seeds`, from the fine fields of the two lags of
/// `slot` nearer the centre.
///
/// Lags 2 and -2 have no second field, so they extrapolate the nearer one alone. A `slot` past the
/// ring is refused.
pub(crate) fn extrapolate_seeds(
    client: &GpuClient,
    ring: &PassRingBuffers<'_>,
    slot: u32,
    lag: i32,
    width: u32,
    height: u32,
    seeds: &GpuBuffer,
) -> Result<(), GpuError> {
    check_centre_slot(&PASS_EXTRAPOLATE_SEEDS, ring.layout, slot)?;

    let toward = lag.signum();
    let has_before = lag.unsigned_abs() > 2;
    let level = &LEVELS[0];
    let grid = PassGrid::for_level(width, height, level);
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let blocks = grid.blocks() as u32;
    let fine_bytes = fine_grid.blocks() * 2 * WORD_BYTES;
    let seeds_bytes = u64::from(blocks) * 2 * WORD_BYTES;

    let previous_offset = ring.layout.vector_offset(slot, lag - toward) as u64;
    let previous = ring.vectors.range(previous_offset, fine_bytes);
    let before = if has_before {
        let before_offset = ring.layout.vector_offset(slot, lag - 2 * toward) as u64;
        ring.vectors.range(before_offset, fine_bytes)
    } else {
        client.dummy_buffer().whole()
    };

    let inverse_fine_step = 1.0_f32 / FINE.step as f32;
    let spec = [
        level.step,
        FINE.step,
        inverse_fine_step.to_bits(),
        u32::from(has_before),
    ];
    let push = [
        grid.blocks_x,
        grid.blocks_y,
        fine_grid.blocks_x,
        fine_grid.blocks_y,
    ];
    let bindings = [previous, before, seeds.range(0, seeds_bytes)];
    let groups = blocks.div_ceil(SEED_UNITS);
    let launch = Launch {
        kernel: &PASS_EXTRAPOLATE_SEEDS,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups, 1, 1],
    };

    client.dispatch(&launch)
}
