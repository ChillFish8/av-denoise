use crate::gpu::shader_index::PASS_CUT_FLAGS;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
use crate::motion::pass::constants::{CUT_UNITS, MAX_WINDOW_STEPS, POOLED_WORDS, STATS_CUT};
use crate::motion::pass::params::{LEVELS, PassParams};

/// The binding slots of `pass_cut_flags`.
const CUT_SLOTS: u32 = 6;

const _: () = assert!(
    PASS_CUT_FLAGS.workgroup[0] == CUT_UNITS,
    "pass_cut_flags runs the CubeCL kernel's units"
);
const _: () = assert!(
    PASS_CUT_FLAGS.binding_slots() == CUT_SLOTS,
    "pass_cut_flags binds CubeCL's six slots"
);
const _: () = assert!(
    LEVELS[0].block == 64,
    "pass_cut_flags scales the grain bound by the pixels of a 64 px block"
);
const _: () = assert!(
    MAX_WINDOW_STEPS == 16,
    "pass_cut_flags holds one shared entry per pair of a 16 pair window"
);

/// The pair cache the cut flags read, one slot per adjacent pair.
pub(crate) struct GpuStepCache<'a> {
    /// Each slot's pair stats.
    pub stats: &'a GpuBuffer,
    /// Each slot's level-1 costs.
    pub costs: &'a GpuBuffer,
    /// Each slot's level-1 unrelated energies, laid out as `costs`.
    pub unrelated: &'a GpuBuffer,
    /// Each slot's least part energies, laid out as `costs`.
    pub parts: &'a GpuBuffer,
    /// The slots the cache holds.
    pub slots: u32,
    /// Words between two slots' pair stats.
    pub stats_stride: u32,
    /// Words between two slots' costs.
    pub cost_stride: u32,
    /// The level-1 blocks of each pair.
    pub level_blocks: u32,
}

/// The window whose pairs the cut flags judge.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CutWindow {
    /// The cache slot of the window's first pair.
    pub first_slot: u32,
    /// The frames of the window, one more than its pairs.
    pub frames: u32,
    /// The position of the centre frame in the window.
    pub centre_index: u32,
}

/// Where the cut flags write.
pub(crate) struct GpuCutOutputs<'a> {
    /// The ring stats of the centre's first slice, each slice `stats_stride` words on.
    pub ring_stats: BufferRange<'a>,
    /// Words between two ring slices' stats.
    pub stats_stride: u32,
    /// The ring slices of one centre.
    pub span: u32,
    /// The pooled `quick_v`, `quick_area` and 1 when any pair pooled.
    pub pooled: &'a GpuBuffer,
}

/// Fails with a size mismatch of `kernel` unless `held` covers the `needed` count.
fn check_held(kernel: &KernelEntry, what: &'static str, needed: u64, held: u64) -> Result<(), GpuError> {
    if held >= needed {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what,
        expected: needed as usize,
        got: held as usize,
    })
}

/// Fails with a limit mismatch of `kernel` unless `value` is at most `limit`.
fn check_at_most(kernel: &KernelEntry, what: &'static str, value: u64, limit: u64) -> Result<(), GpuError> {
    if value <= limit {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what,
        expected: limit as usize,
        got: value as usize,
    })
}

/// Queues the cut word of every ring slice of a centre and the window's pooled quick stats.
///
/// A window of more pairs than the kernel holds, more slices than its units, or a centre past its
/// last frame is refused. So is a cache or output too small for the window.
pub(crate) fn run_cut_flags(
    client: &GpuClient,
    cache: &GpuStepCache,
    window: &CutWindow,
    outputs: &GpuCutOutputs,
    params: &PassParams,
) -> Result<(), GpuError> {
    let kernel = &PASS_CUT_FLAGS;
    let steps = window.frames.saturating_sub(1);
    let slots = u64::from(cache.slots);
    let span = u64::from(outputs.span);
    let stats_words = slots * u64::from(cache.stats_stride);
    let cost_words = slots * u64::from(cache.cost_stride);
    let last_slice = span.saturating_sub(1);
    let last_cut_word = last_slice * u64::from(outputs.stats_stride) + u64::from(STATS_CUT);
    let ring_words = last_cut_word + 1;
    let ring_held = outputs.ring_stats.bytes / WORD_BYTES;
    let pooled_held = outputs.pooled.bytes() / WORD_BYTES;

    let pairs = u64::from(steps);
    let max_pairs = u64::from(MAX_WINDOW_STEPS);
    let units = u64::from(CUT_UNITS);
    let pooled_words = u64::from(POOLED_WORDS);
    let centre_frames = u64::from(window.centre_index) + 1;
    let frames = u64::from(window.frames);

    check_at_most(kernel, "window pairs", pairs, max_pairs)?;
    check_at_most(kernel, "ring slices", span, units)?;
    check_at_most(kernel, "frames up to the centre", centre_frames, frames)?;
    check_held(kernel, "cache slots", pairs, slots)?;
    check_held(kernel, "ring stats words", ring_words, ring_held)?;
    check_held(kernel, "pooled words", pooled_words, pooled_held)?;

    let stats_bytes = stats_words * WORD_BYTES;
    let cost_bytes = cost_words * WORD_BYTES;
    let pooled_bytes = pooled_words * WORD_BYTES;

    let push = [
        steps,
        window.first_slot,
        cache.slots,
        cache.stats_stride,
        cache.cost_stride,
        cache.level_blocks,
        window.centre_index,
        window.frames,
        outputs.span,
        outputs.stats_stride,
        params.cut_share.to_bits(),
        params.cut_factor.to_bits(),
        params.cut_mismatch.to_bits(),
        params.cut_part_factor.to_bits(),
    ];
    let bindings = [
        cache.stats.range(0, stats_bytes),
        cache.costs.range(0, cost_bytes),
        cache.unrelated.range(0, cost_bytes),
        cache.parts.range(0, cost_bytes),
        outputs.ring_stats,
        outputs.pooled.range(0, pooled_bytes),
    ];
    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [1, 1, 1],
    };

    client.dispatch(&launch)
}
