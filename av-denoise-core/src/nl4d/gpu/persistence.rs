use super::check_index;
use crate::gpu::shader_index::{GRAIN_PERSIST, GRAIN_PERSIST_REDUCE, GRAIN_PROJECT};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::nl4d::grain::GrainGeometry;
use crate::nl4d::grain::consts::{
    CELL,
    HISTORY_ENTRY_LEN,
    HISTORY_FRAMES,
    LAG_RECORD_LEN,
    PERSIST_BLOCK_CELLS,
    PERSIST_THREADS,
    PROJECTIONS,
    REDUCE_THREADS,
};
use crate::noise::gpu::check_bytes;

/// The pattern words the project kernel reads, two per projection.
const PATTERN_WORDS: u64 = 2 * PROJECTIONS as u64;

const _: () = assert!(
    GRAIN_PROJECT.workgroup[0] == CELL && GRAIN_PROJECT.workgroup[1] == CELL,
    "grain_project runs one thread per pixel of a cell"
);
const _: () = assert!(
    GRAIN_PERSIST.workgroup[0] == PERSIST_THREADS,
    "grain_persist adds a block of cells on the CubeCL kernel's threads"
);
const _: () = assert!(
    GRAIN_PERSIST_REDUCE.workgroup[0] == REDUCE_THREADS,
    "grain_persist_reduce reduces one lag on the CubeCL kernel's threads"
);

/// How one channel's persistence is measured.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GpuPersistPlan {
    /// The channel read from each pixel.
    pub channel: u32,
    /// How many lags the channel measures, from lag 1.
    pub lags: u32,
    /// Whether a cell must sit inside the luma band to count.
    pub luma_band: bool,
    /// Where the channel's sums start in a frame record.
    pub record_offset: u32,
}

/// One channel's persistence buffers.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "no engine dispatches the grain export yet")
)]
pub(crate) struct GpuPersistChannel<'a> {
    /// How the channel is measured.
    pub plan: GpuPersistPlan,
    /// Each cell's projections and flat flag for the last [HISTORY_FRAMES] completed frames.
    pub history: &'a GpuBuffer,
    /// Each lag's persistence sums per block of cells, before they add into a frame record.
    pub partials: &'a GpuBuffer,
}

/// One completed frame's source and denoised output.
pub(crate) struct GpuProjectFrame<'a> {
    /// The noisy ring, `geometry.channels` interleaved samples per pixel.
    pub input: &'a GpuBuffer,
    /// The frame's denoised output.
    pub output: &'a GpuBuffer,
    /// The frame's ring slot.
    pub frame_slot: u32,
}

/// Where one frame's persistence sums go.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "no engine dispatches the grain export yet")
)]
pub(crate) struct GpuPersistTarget<'a> {
    /// The chunk's frame records.
    pub frame_record: BufferRange<'a>,
    /// The record's first value for this frame.
    pub record_offset: u32,
    /// The history slot the frame's projections go to.
    pub history_slot: u32,
    /// Completed frames measured in this stream before this one.
    pub frames_in_stream: u32,
}

/// The blocks of cells the persist kernel covers on a `width` by `height` plane.
pub fn persist_blocks(width: u32, height: u32) -> u32 {
    let cells = (width / CELL) * (height / CELL);

    cells.div_ceil(PERSIST_BLOCK_CELLS)
}

/// Queues the projections and flat flags of `frame` into history slot `history_slot`.
pub(crate) fn run_grain_project(
    client: &GpuClient,
    geometry: &GrainGeometry,
    frame: &GpuProjectFrame,
    plan: &GpuPersistPlan,
    patterns: &GpuBuffer,
    history: &GpuBuffer,
    history_slot: u32,
) -> Result<(), GpuError> {
    let kernel = &GRAIN_PROJECT;
    check_index(kernel, "ring frames", frame.frame_slot, geometry.ring_frames)?;
    check_index(kernel, "channels", plan.channel, geometry.channels)?;
    check_index(kernel, "history frames", history_slot, HISTORY_FRAMES)?;

    let width = geometry.width;
    let height = geometry.height;
    let cells_x = width / CELL;
    let cells_y = height / CELL;
    let frame_bytes = u64::from(width * height * geometry.channels) * WORD_BYTES;
    let ring_bytes = frame_bytes * u64::from(geometry.ring_frames);
    let patterns_bytes = PATTERN_WORDS * WORD_BYTES;
    let history_bytes = history_len(width, height) * WORD_BYTES;

    let checks = [
        ("ring bytes", ring_bytes, frame.input),
        ("output bytes", frame_bytes, frame.output),
        ("pattern bytes", patterns_bytes, patterns),
        ("history bytes", history_bytes, history),
    ];
    for (what, bytes, buffer) in checks {
        check_bytes(kernel.name, what, bytes, buffer.whole())?;
    }

    if (cells_x == 0) | (cells_y == 0) {
        return Ok(());
    }

    let spec = [
        width,
        height,
        geometry.channels,
        plan.channel,
        u32::from(plan.luma_band),
    ];
    let push = [frame.frame_slot, history_slot];
    let bindings = [
        frame.input.range(0, ring_bytes),
        frame.output.range(0, frame_bytes),
        patterns.range(0, patterns_bytes),
        history.range(0, history_bytes),
    ];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [cells_x, cells_y, 1],
    };

    client.dispatch(&launch)
}

/// Values in one channel's history, an entry per cell for each history frame.
fn history_len(width: u32, height: u32) -> u64 {
    let cells = u64::from(width / CELL) * u64::from(height / CELL);

    cells * u64::from(HISTORY_FRAMES) * HISTORY_ENTRY_LEN as u64
}

/// The bytes of the block partials of `lags` lags over `blocks` blocks.
fn partials_bytes(blocks: u32, lags: u32) -> u64 {
    let words = u64::from(blocks * lags) * LAG_RECORD_LEN as u64;

    words * WORD_BYTES
}

/// Queues the block partials of history slot `now_slot` against each of the `lags` slots before
/// it.
pub fn run_grain_persist(
    client: &GpuClient,
    history: BufferRange<'_>,
    partials: BufferRange<'_>,
    now_slot: u32,
    cells: u32,
    lags: u32,
) -> Result<(), GpuError> {
    let kernel = &GRAIN_PERSIST;
    check_index(kernel, "history frames", now_slot, HISTORY_FRAMES)?;
    check_index(kernel, "history frames", lags, HISTORY_FRAMES)?;

    let blocks = cells.div_ceil(PERSIST_BLOCK_CELLS);
    let entries = u64::from(cells) * u64::from(HISTORY_FRAMES);
    let history_bytes = entries * HISTORY_ENTRY_LEN as u64 * WORD_BYTES;
    let block_bytes = partials_bytes(blocks, lags);
    check_bytes(kernel.name, "history bytes", history_bytes, history)?;
    check_bytes(kernel.name, "partial bytes", block_bytes, partials)?;

    if (blocks == 0) | (lags == 0) {
        return Ok(());
    }

    let push = [now_slot, cells, blocks];
    let bindings = [history, partials];
    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [blocks, lags, 1],
    };

    client.dispatch(&launch)
}

/// Queues the add of each of `lags` lags' block partials into `record` at `record_offset`.
pub fn run_grain_persist_reduce(
    client: &GpuClient,
    partials: BufferRange<'_>,
    record: BufferRange<'_>,
    record_offset: u32,
    blocks: u32,
    lags: u32,
) -> Result<(), GpuError> {
    let kernel = &GRAIN_PERSIST_REDUCE;
    let block_bytes = partials_bytes(blocks, lags);
    let record_end = u64::from(record_offset) + u64::from(lags) * LAG_RECORD_LEN as u64;
    let record_bytes = record_end * WORD_BYTES;
    check_bytes(kernel.name, "partial bytes", block_bytes, partials)?;
    check_bytes(kernel.name, "record bytes", record_bytes, record)?;

    if lags == 0 {
        return Ok(());
    }

    let push = [record_offset, blocks];
    let bindings = [partials, record];
    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [lags, 1, 1],
    };

    client.dispatch(&launch)
}

/// Queues the channel's projection of `frame`, then each of its lags whose earlier frame is in
/// this stream.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "no engine dispatches the grain export yet")
)]
pub(crate) fn run_grain_persistence(
    client: &GpuClient,
    geometry: &GrainGeometry,
    frame: &GpuProjectFrame,
    channel: &GpuPersistChannel,
    patterns: &GpuBuffer,
    target: &GpuPersistTarget,
) -> Result<(), GpuError> {
    let plan = &channel.plan;
    let history_slot = target.history_slot;
    run_grain_project(
        client,
        geometry,
        frame,
        plan,
        patterns,
        channel.history,
        history_slot,
    )?;

    let earlier_frames = target.frames_in_stream.min(plan.lags);
    if earlier_frames == 0 {
        return Ok(());
    }

    let cells = (geometry.width / CELL) * (geometry.height / CELL);
    let blocks = persist_blocks(geometry.width, geometry.height);
    let record_offset = target.record_offset + plan.record_offset;
    let history = channel.history.whole();
    let partials = channel.partials.whole();

    run_grain_persist(client, history, partials, history_slot, cells, earlier_frames)?;
    run_grain_persist_reduce(
        client,
        partials,
        target.frame_record,
        record_offset,
        blocks,
        earlier_frames,
    )
}
