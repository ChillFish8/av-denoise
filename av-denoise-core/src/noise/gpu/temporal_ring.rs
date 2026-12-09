use super::{FrameGeometry, WORD_BYTES};
use crate::engine::MAX_GRID_1D;
use crate::engine::align::StorageAlign;
use crate::gpu::shader_index::{NLM_TEMPORAL_STATS_ZERO, NLM_TEMPORAL_STATS_ZERO_ON_CUT};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch};
use crate::noise::NOISE_BLOCK_1D;
use crate::noise::temporal::{temporal_stats_slot_len, temporal_stats_slot_stride_bytes};

const _: () = assert!(
    NLM_TEMPORAL_STATS_ZERO.workgroup[0] == NOISE_BLOCK_1D,
    "the zero grid counts NOISE_BLOCK_1D threads per workgroup"
);
const _: () = assert!(
    NLM_TEMPORAL_STATS_ZERO_ON_CUT.workgroup[0] == NOISE_BLOCK_1D,
    "the zero grid counts NOISE_BLOCK_1D threads per workgroup"
);

/// The spec values that spread `length` words over a dispatch capped at
/// [MAX_GRID_1D](crate::engine::MAX_GRID_1D) workgroups.
struct ZeroGrid {
    /// The workgroups the dispatch launches.
    groups: u32,
    /// The words to zero.
    length: u32,
    /// The threads across every workgroup, which is also each thread's step between words.
    total_threads: u32,
    /// 1 when every word has its own thread, so no thread loops, otherwise 0.
    single_pass: u32,
}

impl ZeroGrid {
    fn new(length: u32) -> ZeroGrid {
        let groups = length.div_ceil(NOISE_BLOCK_1D).min(MAX_GRID_1D);
        let total_threads = groups * NOISE_BLOCK_1D;
        let single_pass = u32::from(total_threads >= length);

        ZeroGrid {
            groups,
            length,
            total_threads,
            single_pass,
        }
    }
}

/// Fills one ring slot's temporal-stats region with zeroes.
///
/// Slot `slot` of `stats_buf` starts at `slot` times the slot stride `align` pads to. The zeroes
/// read as no static blocks with measurable noise rather than as a reading of zero noise. An empty
/// frame queues nothing.
pub fn zero_temporal_stats_slot(
    client: &GpuClient,
    stats_buf: &GpuBuffer,
    frame: FrameGeometry,
    channels: u32,
    slot: u32,
    align: StorageAlign,
) -> Result<(), GpuError> {
    let slot_len = temporal_stats_slot_len(frame.width, frame.height, channels) as u32;
    if slot_len == 0 {
        return Ok(());
    }

    let stride = temporal_stats_slot_stride_bytes(frame.width, frame.height, channels, align);
    let slot_offset = u64::from(slot) * stride;
    let slot_bytes = u64::from(slot_len) * WORD_BYTES;
    let slot_region = stats_buf.range(slot_offset, slot_bytes);

    let grid = ZeroGrid::new(slot_len);
    let spec = [grid.length, grid.total_threads, grid.single_pass];
    let launch = Launch {
        kernel: &NLM_TEMPORAL_STATS_ZERO,
        spec: &spec,
        push: &[],
        bindings: &[slot_region],
        groups: [grid.groups, 1, 1],
    };
    client.dispatch(&launch)
}

/// Zeroes every word of `records` when word `cut_word` of `pair_stats` flags the frame pair they
/// measured as straddling a scene cut.
///
/// `records` is one slot's view of the temporal-stats ring. Empty records queue nothing.
pub fn zero_temporal_stats_on_cut(
    client: &GpuClient,
    records: BufferRange<'_>,
    pair_stats: &GpuBuffer,
    cut_word: u32,
) -> Result<(), GpuError> {
    let records_len = (records.bytes / WORD_BYTES) as u32;
    if records_len == 0 {
        return Ok(());
    }

    let flag_bytes = u64::from(cut_word + 1) * WORD_BYTES;
    let flags = pair_stats.range(0, flag_bytes);

    let grid = ZeroGrid::new(records_len);
    let spec = [cut_word, grid.length, grid.total_threads, grid.single_pass];
    let launch = Launch {
        kernel: &NLM_TEMPORAL_STATS_ZERO_ON_CUT,
        spec: &spec,
        push: &[],
        bindings: &[records, flags],
        groups: [grid.groups, 1, 1],
    };
    client.dispatch(&launch)
}
