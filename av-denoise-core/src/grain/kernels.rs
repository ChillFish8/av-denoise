use super::GrainGeometry;
use super::consts::{
    AUTOCOV_LEN,
    CELL,
    GROUPED_AUTOCOV_LEN,
    HIST_LEN,
    PARTIAL_LEN,
    REDUCE_THREADS,
    STD_BUCKETS,
};
use crate::gpu::shader_index::{GRAIN_MEASURE, GRAIN_REDUCE_PARTIALS, GRAIN_SAVE_VECTORS};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
use crate::noise::colour::COLOUR_MEAN_FIELDS;
use crate::noise::{TEMPORAL_NOISE_BLOCK, check_bytes};

/// Threads in one [GRAIN_SAVE_VECTORS] workgroup.
const SAVE_THREADS: u32 = 256;

/// The sample std's divisor, one less than the pixels of a cell.
const STD_DIVISOR: f32 = 63.0;

/// Turns a cell's summed squared neighbour differences into a variance.
///
/// Each axis has 56 pairs, and half a pair's squared difference reads one sample's variance.
const HIGH_PASS_DIVISOR: f32 = 224.0;

/// The std bucket edges, one more than the bucket count.
const EDGES_LEN: u64 = STD_BUCKETS as u64 + 1;

/// Counts in one plane's histograms of one frame, source grain and then one-frame grain.
const FRAME_HIST_LEN: u32 = 2 * HIST_LEN as u32;

/// The binding slots of [GRAIN_MEASURE].
const MEASURE_SLOTS: u32 = 8;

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
    "grain_measure binds its eight slots"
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
    /// Every neighbour's vectors, two `i32` words per block.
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
    /// Each entry's vectors, two `i32` words per block.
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
    /// The frame's colour block means, present while they are held.
    pub luma_means: Option<&'a GpuBuffer>,
}

/// How one plane's table is measured.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TablePlan {
    /// The channel read from each pixel.
    pub channel: u32,
    /// Whether a cell must sit inside the luma band to count.
    pub luma_band: bool,
    /// The colour blocks in one row, 0 when one-frame cells bin by their own mean.
    pub means_blocks_x: u32,
}

/// The buffers a table measure reads and writes besides the frame's own.
pub(crate) struct TableBuffers<'a> {
    /// The saved vectors ring the source grain follows.
    pub saved: SavedVectors<'a>,
    /// The std bucket edges.
    pub edges: &'a GpuBuffer,
    /// Each cell's partial, refilled by every measure.
    pub partials: &'a GpuBuffer,
    /// The chunk's histograms, two per plane of each frame.
    pub hist: &'a GpuBuffer,
    /// The chunk's grouped records, one set per plane of each frame.
    pub autocov: &'a GpuBuffer,
}

/// Queues the measure of one plane of `frame` into the histograms at `hist_offset` and every
/// cell's partial.
pub(crate) fn run_grain_measure(
    client: &GpuClient,
    geometry: &GrainGeometry,
    frame: &GrainFrame,
    plan: &TablePlan,
    buffers: &TableBuffers,
    hist_offset: u32,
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
    let hist_bytes = u64::from(hist_offset + FRAME_HIST_LEN) * WORD_BYTES;
    let saved = &buffers.saved;

    let checks = [
        ("ring bytes", ring_bytes, frame.input),
        ("output bytes", frame_bytes, frame.output),
        ("saved vector bytes", saved_mv_bytes, saved.saved_mv),
        ("saved confidence bytes", saved_conf_bytes, saved.saved_conf),
        ("edge bytes", edges_bytes, buffers.edges),
        ("partial bytes", partials_bytes, buffers.partials),
        ("histogram bytes", hist_bytes, buffers.hist),
    ];
    for (what, bytes, buffer) in checks {
        check_bytes(kernel.name, what, bytes, buffer.whole())?;
    }

    let held_means = frame.luma_means.filter(|_| plan.means_blocks_x > 0);
    let has_luma_means = held_means.is_some();
    let means_range = match held_means {
        Some(means) => {
            let row_blocks = width.div_ceil(TEMPORAL_NOISE_BLOCK);
            check_at_least(kernel, "luma means blocks", plan.means_blocks_x, row_blocks)?;

            let bytes = means_bytes(plan.means_blocks_x, height);
            check_bytes(kernel.name, "luma means bytes", bytes, means.whole())?;
            means.range(0, bytes)
        },
        None => client.dummy_buffer().whole(),
    };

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
        plan.means_blocks_x,
        STD_DIVISOR.to_bits(),
        HIGH_PASS_DIVISOR.to_bits(),
    ];
    let push = [
        frame.frame_slot,
        frame.next_or_own_slot,
        frame.frame_slot,
        u32::from(frame.has_source),
        u32::from(has_luma_means),
        hist_offset,
    ];
    let bindings = [
        frame.input.range(0, ring_bytes),
        frame.output.range(0, frame_bytes),
        saved.saved_mv.range(0, saved_mv_bytes),
        saved.saved_conf.range(0, saved_conf_bytes),
        buffers.edges.range(0, edges_bytes),
        means_range,
        buffers.hist.range(0, hist_bytes),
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

/// The bytes of a colour block means grid `means_blocks_x` blocks wide over `height` rows.
fn means_bytes(means_blocks_x: u32, height: u32) -> u64 {
    let blocks_y = height.div_ceil(TEMPORAL_NOISE_BLOCK);
    let words = means_blocks_x * blocks_y * COLOUR_MEAN_FIELDS;

    u64::from(words) * WORD_BYTES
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
    let hist_offset = frame_plane * FRAME_HIST_LEN;
    let record_offset = frame_plane * GROUPED_AUTOCOV_LEN as u32;
    let cells = (geometry.width / CELL) * (geometry.height / CELL);

    run_grain_measure(client, geometry, frame, plan, buffers, hist_offset)?;

    let partials = buffers.partials.whole();
    let chunk = buffers.autocov.whole();

    run_grain_reduce_partials(client, partials, chunk, record_offset, cells)
}
