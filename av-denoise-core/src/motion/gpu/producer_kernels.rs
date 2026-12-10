use crate::gpu::shader_index::{MC_BLOCK_MEANS, MC_BOX_ROWS, MC_HIGH_PASS_COLS, MC_MODEL_IDENTITY};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::motion::global::{HIGH_PASS_RADIUS, HIGH_PASS_TILE};
use crate::motion::{FIT_THREADS, MODEL_WORDS, MotionCtx};

const _: () = assert!(
    MODEL_WORDS == 5,
    "mc_model_identity writes a, b, tx, ty and the valid word"
);
const _: () = assert!(
    MC_BLOCK_MEANS.workgroup[0] == FIT_THREADS,
    "mc_block_means runs one thread per block on the fit's workgroup"
);
const _: () = assert!(
    MC_BOX_ROWS.workgroup[0] == HIGH_PASS_TILE && MC_BOX_ROWS.workgroup[1] == HIGH_PASS_TILE,
    "mc_box_rows runs one thread per pixel of a high-pass tile"
);
const _: () = assert!(
    MC_HIGH_PASS_COLS.workgroup[0] == HIGH_PASS_TILE && MC_HIGH_PASS_COLS.workgroup[1] == HIGH_PASS_TILE,
    "mc_high_pass_cols runs one thread per pixel of a high-pass tile"
);
const _: () = assert!(
    MC_MODEL_IDENTITY.workgroup[0] == 1,
    "mc_model_identity writes one model from one thread"
);

/// The bits of `1 / taps`, the high-pass box's reciprocal.
fn inverse_taps_bits() -> u32 {
    let taps = 2 * HIGH_PASS_RADIUS + 1;
    let inverse_taps = 1.0_f32 / taps as f32;

    inverse_taps.to_bits()
}

/// The workgroups that cover a `width` by `height` plane one [HIGH_PASS_TILE] square each.
fn high_pass_groups(width: u32, height: u32) -> [u32; 3] {
    let groups_x = width.div_ceil(HIGH_PASS_TILE);
    let groups_y = height.div_ceil(HIGH_PASS_TILE);

    [groups_x, groups_y, 1]
}

/// Queues the block means of the `width` by `height` plane `luma` into the third confidence
/// stride of `sad`, one per block of `ctx`'s grid.
pub fn run_block_means(
    client: &GpuClient,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    luma: &GpuBuffer,
    sad: &GpuBuffer,
) -> Result<(), GpuError> {
    if ctx.blksize == 0 {
        return Err(GpuError::LaunchMismatch {
            name: MC_BLOCK_MEANS.name,
            what: "or more for the block size",
            expected: 1,
            got: 0,
        });
    }

    let blocks = ctx.blocks_x * ctx.blocks_y;
    let luma_bytes = u64::from(width) * u64::from(height) * WORD_BYTES;
    let means_offset = 2 * ctx.confidence_bytes_per_neighbour();
    let means_bytes = u64::from(blocks) * WORD_BYTES;
    let block_pixels = ctx.blksize * ctx.blksize;
    let inverse_pixels = 1.0_f32 / block_pixels as f32;

    let spec = [
        width,
        height,
        ctx.blksize,
        ctx.step,
        ctx.blocks_x,
        ctx.blocks_y,
        inverse_pixels.to_bits(),
    ];
    let bindings = [luma.range(0, luma_bytes), sad.range(means_offset, means_bytes)];
    let launch = Launch {
        kernel: &MC_BLOCK_MEANS,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: [blocks.div_ceil(FIT_THREADS), 1, 1],
    };
    client.dispatch(&launch)
}

/// Queues the average of each pixel of the `width` by `height` plane `luma` with its row
/// neighbours, into `luma_rows`.
pub fn run_box_rows(
    client: &GpuClient,
    luma: &GpuBuffer,
    luma_rows: &GpuBuffer,
    width: u32,
    height: u32,
) -> Result<(), GpuError> {
    let plane_bytes = u64::from(width) * u64::from(height) * WORD_BYTES;
    let inverse_taps = inverse_taps_bits();

    let spec = [width, height, HIGH_PASS_RADIUS, inverse_taps];
    let bindings = [luma.range(0, plane_bytes), luma_rows.range(0, plane_bytes)];
    let launch = Launch {
        kernel: &MC_BOX_ROWS,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: high_pass_groups(width, height),
    };
    client.dispatch(&launch)
}

/// Queues `luma` minus its local box mean into `level0`, from the row averages in `luma_rows`.
pub fn run_high_pass_cols(
    client: &GpuClient,
    luma: &GpuBuffer,
    luma_rows: &GpuBuffer,
    level0: BufferRange<'_>,
    width: u32,
    height: u32,
) -> Result<(), GpuError> {
    let plane_bytes = u64::from(width) * u64::from(height) * WORD_BYTES;
    let inverse_taps = inverse_taps_bits();

    let spec = [width, height, HIGH_PASS_RADIUS, inverse_taps];
    let bindings = [
        luma.range(0, plane_bytes),
        luma_rows.range(0, plane_bytes),
        level0,
    ];
    let launch = Launch {
        kernel: &MC_HIGH_PASS_COLS,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: high_pass_groups(width, height),
    };
    client.dispatch(&launch)
}

/// Queues the `width` by `height` plane `luma` minus its local mean into `level0`, a pyramid slot's
/// level 0, in two launches.
///
/// `luma_rows` holds the row averages between the two.
pub fn high_pass_into(
    client: &GpuClient,
    luma: &GpuBuffer,
    luma_rows: &GpuBuffer,
    level0: BufferRange<'_>,
    width: u32,
    height: u32,
) -> Result<(), GpuError> {
    run_box_rows(client, luma, luma_rows, width, height)?;

    run_high_pass_cols(client, luma, luma_rows, level0, width, height)
}

/// Queues identity with `valid` at 0 into ring slot `slot` of `models`.
pub fn run_model_identity(client: &GpuClient, models: &GpuBuffer, slot: u32) -> Result<(), GpuError> {
    let slots = u64::from(slot) + 1;
    let models_bytes = slots * u64::from(MODEL_WORDS) * WORD_BYTES;

    let push = [slot];
    let bindings = [models.range(0, models_bytes)];
    let launch = Launch {
        kernel: &MC_MODEL_IDENTITY,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [1, 1, 1],
    };
    client.dispatch(&launch)
}
