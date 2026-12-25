use super::GrainGeometry;
use super::consts::{
    AUTOCOV_LEN,
    CELL,
    FRAME_REMOVED_LEN,
    GROUPED_AUTOCOV_LEN,
    PARTIAL_LEN,
    REDUCE_THREADS,
    REMOVED_BIN_WORDS,
    REMOVED_PARTIAL_LEN,
    SPATIAL_CELL,
    STD_BUCKETS,
    cell_count,
    spatial_cell_count,
};
use crate::gpu::shader_index::{
    GRAIN_MEASURE,
    GRAIN_REDUCE_PARTIALS,
    GRAIN_REMOVED_MEASURE,
    GRAIN_REMOVED_REDUCE,
    GRAIN_SAVE_VECTORS,
    GRAIN_SPATIAL_MEASURE,
};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
use crate::noise::check_bytes;

/// Threads in one [GRAIN_SAVE_VECTORS] workgroup.
const SAVE_THREADS: u32 = 256;

/// The sample std's divisor, one less than the pixels of a cell.
const STD_DIVISOR: f32 = 63.0;

/// The sample std's divisor for `16x16` plane-detrended spatial AR (`256 - 3` DoF).
#[cfg_attr(not(test), expect(dead_code, reason = "wired into GrainExport in Task 7"))]
const SPATIAL_STD_DIVISOR: f32 = 253.0;

/// The odd horizontal period of the unitary periodic-sinc phase shift.
const SHIFT_W_DIVISOR: f32 = 25.0;

/// The odd vertical period of the unitary periodic-sinc phase shift.
const SHIFT_H_DIVISOR: f32 = 15.0;

/// The std bucket edges, one more than the bucket count.
const EDGES_LEN: u64 = STD_BUCKETS as u64 + 1;

/// The binding slots of [GRAIN_MEASURE].
const MEASURE_SLOTS: u32 = 6;

const _: () = assert!(
    GRAIN_SAVE_VECTORS.workgroup[0] == SAVE_THREADS,
    "grain_save_vectors strides by the kernel's threads"
);
const _: () = assert!(
    GRAIN_MEASURE.workgroup[0] == CELL && GRAIN_MEASURE.workgroup[1] == CELL,
    "grain_measure runs one thread per pixel of a cell"
);
const _: () = assert!(
    GRAIN_MEASURE.binding_slots() == MEASURE_SLOTS,
    "grain_measure binds its six slots"
);
const _: () = assert!(
    GRAIN_SPATIAL_MEASURE.workgroup[0] == SPATIAL_CELL && GRAIN_SPATIAL_MEASURE.workgroup[1] == SPATIAL_CELL,
    "grain_spatial_measure runs one thread per pixel of a 16x16 cell"
);
const _: () = assert!(
    GRAIN_REDUCE_PARTIALS.workgroup[0] == REDUCE_THREADS,
    "grain_reduce_partials reduces one lane on the kernel's threads"
);

/// Fails with a `what` mismatch of `kernel` unless `index` is below `count`.
pub(super) fn check_index(
    kernel: &KernelEntry,
    what: &'static str,
    index: u32,
    count: u32,
) -> Result<(), GpuError> {
    if index < count {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what,
        expected: index as usize + 1,
        got: count as usize,
    })
}

/// Fails with a `what` mismatch of `kernel` unless `value` is at least `least`.
fn check_at_least(kernel: &KernelEntry, what: &'static str, value: u32, least: u32) -> Result<(), GpuError> {
    if value >= least {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what,
        expected: least as usize,
        got: value as usize,
    })
}

/// One pass's motion fields, each neighbour's slice `mv_stride` and `conf_stride` words apart.
pub(crate) struct PassFields<'a> {
    /// Every neighbour's vectors, two `f32` words per block.
    pub mv_field: &'a GpuBuffer,
    /// Every neighbour's confidence, one word per block.
    pub confidence: &'a GpuBuffer,
    /// The words between two neighbours' vectors.
    pub mv_stride: u32,
    /// The words between two neighbours' confidence.
    pub conf_stride: u32,
    /// The neighbours the fields hold.
    pub neighbours: u32,
}

/// The saved vectors ring, one entry per ring frame.
pub(crate) struct SavedVectors<'a> {
    /// Each entry's vectors, two `f32` words per block.
    pub saved_mv: &'a GpuBuffer,
    /// Each entry's confidence, one word per block.
    pub saved_conf: &'a GpuBuffer,
}

/// Queues the copy of neighbour `neighbour`'s vectors and confidence into saved entry
/// `centre_slot`.
pub(crate) fn run_grain_save_vectors(
    client: &GpuClient,
    geometry: &GrainGeometry,
    fields: &PassFields,
    saved: &SavedVectors,
    centre_slot: u32,
    neighbour: u32,
) -> Result<(), GpuError> {
    let kernel = &GRAIN_SAVE_VECTORS;
    check_index(kernel, "neighbours", neighbour, fields.neighbours)?;
    check_index(kernel, "ring frames", centre_slot, geometry.ring_frames)?;

    let blocks = geometry.blocks_x * geometry.blocks_y;
    check_at_least(kernel, "motion field stride", fields.mv_stride, 2 * blocks)?;
    check_at_least(kernel, "confidence stride", fields.conf_stride, blocks)?;

    let mv_bytes = u64::from(fields.neighbours * fields.mv_stride) * WORD_BYTES;
    let conf_bytes = u64::from(fields.neighbours * fields.conf_stride) * WORD_BYTES;
    let saved_conf_bytes = u64::from(geometry.ring_frames * blocks) * WORD_BYTES;
    let saved_mv_bytes = 2 * saved_conf_bytes;
    check_bytes(
        kernel.name,
        "motion field bytes",
        mv_bytes,
        fields.mv_field.whole(),
    )?;
    check_bytes(
        kernel.name,
        "confidence bytes",
        conf_bytes,
        fields.confidence.whole(),
    )?;
    check_bytes(
        kernel.name,
        "saved vector bytes",
        saved_mv_bytes,
        saved.saved_mv.whole(),
    )?;
    check_bytes(
        kernel.name,
        "saved confidence bytes",
        saved_conf_bytes,
        saved.saved_conf.whole(),
    )?;

    if blocks == 0 {
        return Ok(());
    }

    let grid = blocks.div_ceil(SAVE_THREADS);
    let total_threads = grid * SAVE_THREADS;
    let spec = [blocks, total_threads];
    let push = [
        neighbour * fields.mv_stride,
        neighbour * fields.conf_stride,
        centre_slot,
    ];
    let bindings = [
        fields.mv_field.range(0, mv_bytes),
        fields.confidence.range(0, conf_bytes),
        saved.saved_mv.range(0, saved_mv_bytes),
        saved.saved_conf.range(0, saved_conf_bytes),
    ];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [grid, 1, 1],
    };

    client.dispatch(&launch)
}

/// One completed frame's buffers and ring positions.
pub(crate) struct GrainFrame<'a> {
    /// The noisy ring, `geometry.channels` interleaved samples per pixel.
    pub input: &'a GpuBuffer,
    /// The frame's denoised output.
    pub output: &'a GpuBuffer,
    /// The frame's ring slot, which is also its saved vectors entry.
    pub frame_slot: u32,
    /// The next real frame's ring slot, or the frame's own without one.
    pub next_or_own_slot: u32,
    /// Whether the frame has a next frame and saved vectors to it.
    pub has_source: bool,
}

/// How one plane's table is measured.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TablePlan {
    /// The channel read from each pixel.
    pub channel: u32,
    /// Whether a cell must sit inside the luma band to count.
    pub luma_band: bool,
}

/// The buffers a table measure reads and writes besides the frame's own.
pub(crate) struct TableBuffers<'a> {
    /// The saved vectors ring the source grain follows.
    pub saved: SavedVectors<'a>,
    /// The std bucket edges.
    pub edges: &'a GpuBuffer,
    /// Each cell's partial, refilled by every measure.
    pub partials: &'a GpuBuffer,
    /// The chunk's grouped records, one set per plane of each frame.
    pub autocov: &'a GpuBuffer,
}

/// Queues the measure of one plane of `frame` into every cell's partial.
pub(crate) fn run_grain_measure(
    client: &GpuClient,
    geometry: &GrainGeometry,
    frame: &GrainFrame,
    plan: &TablePlan,
    buffers: &TableBuffers,
) -> Result<(), GpuError> {
    let kernel = &GRAIN_MEASURE;
    check_index(kernel, "ring frames", frame.frame_slot, geometry.ring_frames)?;
    check_index(
        kernel,
        "ring frames",
        frame.next_or_own_slot,
        geometry.ring_frames,
    )?;
    check_index(kernel, "channels", plan.channel, geometry.channels)?;

    let width = geometry.width;
    let height = geometry.height;
    let cells_x = width / CELL;
    let cells_y = height / CELL;
    let blocks = geometry.blocks_x * geometry.blocks_y;
    let frame_bytes = u64::from(width * height * geometry.channels) * WORD_BYTES;
    let ring_bytes = frame_bytes * u64::from(geometry.ring_frames);
    let saved_conf_bytes = u64::from(geometry.ring_frames * blocks) * WORD_BYTES;
    let saved_mv_bytes = 2 * saved_conf_bytes;
    let edges_bytes = EDGES_LEN * WORD_BYTES;
    let partials_bytes = u64::from(cells_x * cells_y) * PARTIAL_LEN as u64 * WORD_BYTES;
    let saved = &buffers.saved;

    let checks = [
        ("ring bytes", ring_bytes, frame.input),
        ("output bytes", frame_bytes, frame.output),
        ("saved vector bytes", saved_mv_bytes, saved.saved_mv),
        ("saved confidence bytes", saved_conf_bytes, saved.saved_conf),
        ("edge bytes", edges_bytes, buffers.edges),
        ("partial bytes", partials_bytes, buffers.partials),
    ];
    for (what, bytes, buffer) in checks {
        check_bytes(kernel.name, what, bytes, buffer.whole())?;
    }

    if (cells_x == 0) | (cells_y == 0) {
        return Ok(());
    }

    check_at_least(kernel, "motion step", geometry.step, 1)?;
    check_at_least(kernel, "motion blocks in a row", geometry.blocks_x, 1)?;
    check_at_least(kernel, "motion blocks in a column", geometry.blocks_y, 1)?;

    let spec = [
        width,
        height,
        geometry.channels,
        geometry.blocks_x,
        geometry.blocks_y,
        geometry.step,
        plan.channel,
        u32::from(plan.luma_band),
        STD_DIVISOR.to_bits(),
        SHIFT_W_DIVISOR.to_bits(),
        SHIFT_H_DIVISOR.to_bits(),
    ];
    let push = [
        frame.frame_slot,
        frame.next_or_own_slot,
        frame.frame_slot,
        u32::from(frame.has_source),
    ];
    let bindings = [
        frame.input.range(0, ring_bytes),
        frame.output.range(0, frame_bytes),
        saved.saved_mv.range(0, saved_mv_bytes),
        saved.saved_conf.range(0, saved_conf_bytes),
        buffers.edges.range(0, edges_bytes),
        buffers.partials.range(0, partials_bytes),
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

/// Queues the add of every cell's partial into its strength group's record at `record_offset` of
/// `chunk`.
pub fn run_grain_reduce_partials(
    client: &GpuClient,
    partials: BufferRange<'_>,
    chunk: BufferRange<'_>,
    record_offset: u32,
    cells: u32,
) -> Result<(), GpuError> {
    let kernel = &GRAIN_REDUCE_PARTIALS;
    let partials_bytes = u64::from(cells) * PARTIAL_LEN as u64 * WORD_BYTES;
    let records_end = record_offset as usize + GROUPED_AUTOCOV_LEN;
    let chunk_bytes = records_end as u64 * WORD_BYTES;
    check_bytes(kernel.name, "partial bytes", partials_bytes, partials)?;
    check_bytes(kernel.name, "chunk bytes", chunk_bytes, chunk)?;

    let push = [record_offset, cells];
    let bindings = [partials, chunk];
    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [AUTOCOV_LEN as u32, 1, 1],
    };

    client.dispatch(&launch)
}

/// Queues the measure of one plane of `frame` into slot `frame_plane` of the chunk, then the add of
/// its partials into the slot's records.
pub(crate) fn run_grain_measure_plan(
    client: &GpuClient,
    geometry: &GrainGeometry,
    frame: &GrainFrame,
    plan: &TablePlan,
    buffers: &TableBuffers,
    frame_plane: u32,
) -> Result<(), GpuError> {
    let record_offset = frame_plane * GROUPED_AUTOCOV_LEN as u32;
    let cells = (geometry.width / CELL) * (geometry.height / CELL);

    run_grain_measure(client, geometry, frame, plan, buffers)?;

    let partials = buffers.partials.whole();
    let chunk = buffers.autocov.whole();

    run_grain_reduce_partials(client, partials, chunk, record_offset, cells)
}

/// Buffers for `16x16` plane-detrended spatial AR measurement.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into GrainExport in Task 7"))]
pub(crate) struct SpatialTableBuffers<'a> {
    /// The std bucket edges.
    pub edges: &'a GpuBuffer,
    /// Per-cell partials (`spatial_cell_count(w, h) * PARTIAL_LEN`), overwritten unconditionally.
    pub partials: &'a GpuBuffer,
    /// The chunk's grouped spatial AR records, one set per plane of each frame.
    pub autocov: &'a GpuBuffer,
}

/// Queues the `16x16` plane-detrended spatial AR measurement of one plane of `frame`.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into GrainExport in Task 7"))]
pub(crate) fn run_grain_spatial_measure(
    client: &GpuClient,
    geometry: &GrainGeometry,
    frame: &GrainFrame,
    plan: &TablePlan,
    buffers: &SpatialTableBuffers,
) -> Result<(), GpuError> {
    let kernel = &GRAIN_SPATIAL_MEASURE;
    check_index(kernel, "ring frames", frame.frame_slot, geometry.ring_frames)?;
    check_index(kernel, "channels", plan.channel, geometry.channels)?;

    let width = geometry.width;
    let height = geometry.height;
    let cells_x = width / SPATIAL_CELL;
    let cells_y = height / SPATIAL_CELL;
    let frame_bytes = u64::from(width * height * geometry.channels) * WORD_BYTES;
    let ring_bytes = frame_bytes * u64::from(geometry.ring_frames);
    let edges_bytes = EDGES_LEN * WORD_BYTES;
    let partials_bytes = spatial_cell_count(width, height) * PARTIAL_LEN as u64 * WORD_BYTES;

    let checks = [
        ("ring bytes", ring_bytes, frame.input),
        ("output bytes", frame_bytes, frame.output),
        ("edge bytes", edges_bytes, buffers.edges),
        ("partial bytes", partials_bytes, buffers.partials),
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
        SPATIAL_STD_DIVISOR.to_bits(),
    ];
    let push = [frame.frame_slot];
    let bindings = [
        frame.input.range(0, ring_bytes),
        frame.output.range(0, frame_bytes),
        buffers.edges.range(0, edges_bytes),
        buffers.partials.range(0, partials_bytes),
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

/// Queues the `16x16` spatial AR measure of one plane of `frame` into slot `frame_plane`, then
/// reduces its partials into the slot's grouped records.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into GrainExport in Task 7"))]
pub(crate) fn run_grain_spatial_measure_plan(
    client: &GpuClient,
    geometry: &GrainGeometry,
    frame: &GrainFrame,
    plan: &TablePlan,
    buffers: &SpatialTableBuffers,
    frame_plane: u32,
) -> Result<(), GpuError> {
    let record_offset = frame_plane * GROUPED_AUTOCOV_LEN as u32;
    let cells = spatial_cell_count(geometry.width, geometry.height) as u32;

    run_grain_spatial_measure(client, geometry, frame, plan, buffers)?;

    let partials = buffers.partials.whole();
    let chunk = buffers.autocov.whole();

    run_grain_reduce_partials(client, partials, chunk, record_offset, cells)
}

/// Which plane `grain_removed_measure` reads and whether it bins by luma.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into GrainExport in Task 7"))]
pub(crate) struct RemovedPlan {
    /// The channel read from each pixel.
    pub channel: u32,
    /// True for luma (16 luma bins); false for chroma (pooled into bin 0).
    pub luma_binned: bool,
}

/// Buffers for smooth-cell removed-grain variance measurement.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into GrainExport in Task 7"))]
pub(crate) struct RemovedBuffers<'a> {
    /// Per-cell partials (`cell_count(w, h) * REMOVED_PARTIAL_LEN`), overwritten unconditionally.
    pub partials: &'a GpuBuffer,
    /// Chunk-level binned removed-grain records, `FRAME_REMOVED_LEN` words per frame-plane.
    pub removed: &'a GpuBuffer,
}

/// Queues smooth-cell removed-grain measurement of one plane of `frame`.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into GrainExport in Task 7"))]
pub(crate) fn run_grain_removed_measure(
    client: &GpuClient,
    geometry: &GrainGeometry,
    frame: &GrainFrame,
    plan: &RemovedPlan,
    buffers: &RemovedBuffers,
) -> Result<(), GpuError> {
    let kernel = &GRAIN_REMOVED_MEASURE;
    check_index(kernel, "ring frames", frame.frame_slot, geometry.ring_frames)?;
    check_index(kernel, "channels", plan.channel, geometry.channels)?;

    let width = geometry.width;
    let height = geometry.height;
    let cells_x = width / CELL;
    let cells_y = height / CELL;
    let frame_bytes = u64::from(width * height * geometry.channels) * WORD_BYTES;
    let ring_bytes = frame_bytes * u64::from(geometry.ring_frames);
    let partials_bytes = cell_count(width, height) * REMOVED_PARTIAL_LEN as u64 * WORD_BYTES;

    let checks = [
        ("ring bytes", ring_bytes, frame.input),
        ("output bytes", frame_bytes, frame.output),
        ("partial bytes", partials_bytes, buffers.partials),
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
        u32::from(plan.luma_binned),
    ];
    let push = [frame.frame_slot];
    let bindings = [
        frame.input.range(0, ring_bytes),
        frame.output.range(0, frame_bytes),
        buffers.partials.range(0, partials_bytes),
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

/// Queues reduction of `cells` removed-grain partials into `chunk_removed` at `record_offset`.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into GrainExport in Task 7"))]
pub(crate) fn run_grain_removed_reduce(
    client: &GpuClient,
    partials: BufferRange,
    chunk_removed: BufferRange,
    record_offset: u32,
    cells: u32,
) -> Result<(), GpuError> {
    let kernel = &GRAIN_REMOVED_REDUCE;
    let partials_bytes = u64::from(cells) * REMOVED_PARTIAL_LEN as u64 * WORD_BYTES;
    let chunk_bytes = (u64::from(record_offset) + FRAME_REMOVED_LEN as u64) * WORD_BYTES;
    check_bytes(kernel.name, "partial bytes", partials_bytes, partials)?;
    check_bytes(kernel.name, "chunk removed bytes", chunk_bytes, chunk_removed)?;

    let push = [record_offset, cells];
    let bindings = [partials, chunk_removed];
    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [REMOVED_BIN_WORDS as u32, 1, 1],
    };

    client.dispatch(&launch)
}

/// Queues smooth-cell removed-grain measurement of one plane of `frame` into slot `frame_plane`,
/// then reduces its partials into the slot's 16-bin record.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into GrainExport in Task 7"))]
pub(crate) fn run_grain_removed_plan(
    client: &GpuClient,
    geometry: &GrainGeometry,
    frame: &GrainFrame,
    plan: &RemovedPlan,
    buffers: &RemovedBuffers,
    frame_plane: u32,
) -> Result<(), GpuError> {
    let record_offset = frame_plane * FRAME_REMOVED_LEN as u32;
    let cells = cell_count(geometry.width, geometry.height) as u32;

    run_grain_removed_measure(client, geometry, frame, plan, buffers)?;

    let partials = buffers.partials.whole();
    let chunk_removed = buffers.removed.whole();

    run_grain_removed_reduce(client, partials, chunk_removed, record_offset, cells)
}
