#[cfg(test)]
use super::NOISE_CHANNELS;
#[cfg(test)]
use super::select::RankRule;
#[cfg(test)]
use super::stats::{lower_quartile, median, sort_ascending};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::{FrameGeometry, WORD_BYTES};
use crate::engine::align::StorageAlign;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{NLM_TEMPORAL_NOISE_STATS_C1, NLM_TEMPORAL_NOISE_STATS_C2};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, check_channels};

/// The side of one temporal-stats block in pixels, with one GPU block per square.
pub(crate) const TEMPORAL_NOISE_BLOCK: u32 = 16;
/// The offset of the block's channel-0 texture past `2 * channels`.
///
/// It is the mean squared difference between adjacent 4x4-cell means of the new frame, over the
/// cells fully inside the frame. Averaging each cell first keeps the noise from reading as texture.
/// Every other channel's texture sits at [texture_lane].
#[cfg(test)]
pub(crate) const BLOCK_TEXTURE_LANE: u32 = 1;
/// The offset of the block's moved flag past `2 * channels`.
///
/// It reads 1.0 when the block was differenced along a non-zero motion vector, else 0.0.
pub(crate) const BLOCK_MOVED_LANE: u32 = 2;
/// The largest share of the zero-vector residual variance a block's compensated residual may keep
/// for the block to follow its motion vector.
///
/// The search picks the best of many candidates, so a vector fitted to the noise on still content
/// routinely reaches a gain near 0.8. Real motion falls far below this.
#[cfg(test)]
pub(crate) const COMPENSATION_GAIN_MAX: f32 = 0.5;
/// The largest mean block residual, in normalised units, that still counts as static.
///
/// A block above this is moving content rather than noise.
#[cfg(test)]
pub(crate) const STATIC_GATE: f32 = 1.5 / 255.0;
/// The smallest block sigma that counts as measurable noise.
///
/// Below it a block carries too little signal for its correlation reading to mean anything. It
/// gates the correlation median, the outlier ceiling's reference set and the sigma population.
#[cfg(test)]
pub(crate) const RHO_SIGMA_GATE: f32 = 0.3 / 255.0;
/// The smallest fraction of static blocks a sample needs to be trusted.
///
/// Below it, motion, a scene change or too little measurable noise dominates the frame, and the
/// Immerkær estimate is the only usable reading.
pub(crate) const STATIC_FRACTION_MIN: f32 = 0.05;

/// The fewest accepted blocks out of `total_blocks` whose static fraction reaches
/// [STATIC_FRACTION_MIN], computed with the same `f32` division the sample's gate uses.
pub(crate) fn min_static_blocks(total_blocks: u32) -> u32 {
    let total = total_blocks as f32;
    let reaches = |accepted: u32| accepted as f32 / total >= STATIC_FRACTION_MIN;
    let estimate = (STATIC_FRACTION_MIN * total) as u32;
    let mut accepted = estimate.min(total_blocks);

    while accepted > 0 && reaches(accepted - 1) {
        accepted -= 1;
    }

    while accepted < total_blocks && !reaches(accepted) {
        accepted += 1;
    }

    accepted
}

/// How far above the surviving blocks' lower quartile a block's sigma may sit before it counts as
/// moving texture.
///
/// A block panning across texture can average to nearly nothing and clear [STATIC_GATE], while
/// its variance is shifted texture running several times above the frame's other blocks. Real
/// noise keeps a much narrower spread, even where a dark region reads noisier than a bright one,
/// and this factor leaves room for that spread.
///
/// The reference is the lower quartile rather than the median, so the check still works when
/// texture makes up most of the surviving blocks, as long as a static minority remains to anchor
/// it. The quartile only counts blocks above [RHO_SIGMA_GATE], because letterbox bars and other
/// perfectly static regions read a sigma of exactly 0 and would drag it to 0, rejecting every
/// block with real noise.
#[cfg(test)]
pub(crate) const SIGMA_OUTLIER_FACTOR: f32 = 5.0;

/// The offset past `2 * channels` where every other channel's texture starts.
const BLOCK_LANES: u32 = BLOCK_MOVED_LANE + 1;

/// How many `f32`s one block's stats record holds.
///
/// That is a sum and a sum of squares per channel, one lag-1 total, channel 0's texture and the
/// moved lane, then the texture of every other channel.
pub(crate) const fn temporal_stats_record_len(channels: u32) -> u32 {
    2 * channels + BLOCK_LANES + channels - 1
}

/// The record lane of channel `channel`'s texture.
///
/// Channel 0's sits at [BLOCK_TEXTURE_LANE] past `2 * channels`. Every other channel's follows the
/// moved lane, so a single-channel record keeps the same layout.
#[cfg(test)]
pub(crate) const fn texture_lane(channels: u32, channel: u32) -> u32 {
    if channel == 0 {
        return 2 * channels + BLOCK_TEXTURE_LANE;
    }

    2 * channels + BLOCK_LANES + channel - 1
}

/// The row-major block grid covering a frame, with ragged edges truncated rather than padded.
pub(crate) fn temporal_stats_blocks(width: u32, height: u32) -> (u32, u32) {
    (
        width.div_ceil(TEMPORAL_NOISE_BLOCK),
        height.div_ceil(TEMPORAL_NOISE_BLOCK),
    )
}

pub(crate) fn temporal_stats_slot_len(width: u32, height: u32, channels: u32) -> usize {
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    (blocks_x * blocks_y * temporal_stats_record_len(channels)) as usize
}

/// The byte stride between temporal-stats ring slots, padded to the buffer-binding alignment.
///
/// wgpu rejects a bind-group offset that is not a multiple of its
/// `min_storage_buffer_offset_alignment`, and a small frame or a single-channel mode can leave
/// [temporal_stats_slot_len] short of one.
pub(crate) fn temporal_stats_slot_stride_bytes(
    width: u32,
    height: u32,
    channels: u32,
    align: StorageAlign,
) -> u64 {
    let slot_bytes = temporal_stats_slot_len(width, height, channels) as u64 * size_of::<f32>() as u64;
    align.pad_bytes(slot_bytes)
}

pub(crate) fn temporal_stats_buf_bytes(
    width: u32,
    height: u32,
    channels: u32,
    frame_count: u32,
    align: StorageAlign,
) -> usize {
    (temporal_stats_slot_stride_bytes(width, height, channels, align) * frame_count as u64) as usize
}

/// One centre slot's aggregated temporal-residual noise measurement.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TemporalNoiseSample {
    /// Whether each channel has its own sample.
    ///
    /// Entries past the active channel count stay false.
    pub valid: [bool; NOISE_CHANNELS as usize],
    /// The per-channel median sigma over the static blocks with measurable noise, in normalised
    /// units.
    ///
    /// Entries past the active channel count stay 0.
    pub sigma: [f32; NOISE_CHANNELS as usize],
    /// The per-channel lower-quartile sigma in normalised units, for consumers where reading high
    /// does more harm than reading low.
    ///
    /// Entries past the active channel count stay 0.
    pub sigma_low: [f32; NOISE_CHANNELS as usize],
    /// The median lag-1 correlation of the residuals, measuring how correlated the grain is
    /// between neighbouring pixels.
    pub rho: f32,
    /// The fraction of blocks counted as static with measurable noise.
    pub static_fraction: f32,
}

/// One block's stats, held until each channel's checks are known.
#[cfg(test)]
struct BlockStats {
    index: usize,
    means: [f32; NOISE_CHANNELS as usize],
    sigmas: [f32; NOISE_CHANNELS as usize],
    var_ch0: f32,
    mean_lag: f32,
    n_pairs: f32,
    textures: [f32; NOISE_CHANNELS as usize],
    moved: bool,
}

#[cfg(test)]
impl BlockStats {
    /// Whether the block's mean residual in `channel` passes [STATIC_GATE].
    fn is_candidate(&self, channel: usize) -> bool {
        self.means[channel].abs() < STATIC_GATE
    }

    /// Whether the block's sigma in `channel` joins the sample, which a moved block whose texture
    /// in `channel` sits above `threshold` does not.
    fn keeps_sigma(&self, channel: usize, threshold: Option<f32>) -> bool {
        let textured = threshold.is_some_and(|threshold| self.textures[channel] > threshold);

        !(self.moved && textured)
    }
}

/// The indices of the blocks channel `channel` counts as static noise.
///
/// It returns `None` when the channel's outlier ceiling cannot be trusted.
#[cfg(test)]
pub(crate) fn accepted_channel_indices(
    records: &[f32],
    channels: u32,
    width: u32,
    height: u32,
    channel: u32,
) -> Option<Vec<usize>> {
    let blocks = block_stats(records, channels, width, height);
    let accepted = channel_accepted_blocks(&blocks, channel as usize)?;
    let indices = accepted.iter().map(|block| block.index).collect();

    Some(indices)
}

/// The blocks channel `channel` counts as static noise, judged on that channel's numbers alone.
///
/// Three filters run in turn. [STATIC_GATE] keeps blocks whose mean residual is near zero, which a
/// block panning across texture also passes. [SIGMA_OUTLIER_FACTOR] then rejects blocks far above
/// the population's lower quartile, since a panning block's variance comes from texture rather
/// than shared noise. Last, blocks at or below [RHO_SIGMA_GATE] carry no measurable noise and are
/// dropped.
///
/// It returns `None` when the outlier ceiling cannot be trusted. Excluding low-sigma blocks lets an
/// all-texture remainder set its own ceiling and pass it, because a value never exceeds a multiple
/// of itself. Real per-block sigma always varies a little over a finite sample, so a remainder with
/// no spread beside excluded blocks is reported as `None` rather than as a sigma texture may have
/// inflated.
#[cfg(test)]
fn channel_accepted_blocks(blocks: &[BlockStats], channel: usize) -> Option<Vec<&BlockStats>> {
    if blocks.is_empty() {
        return None;
    }

    let candidates: Vec<&BlockStats> = blocks
        .iter()
        .filter(|block| block.is_candidate(channel))
        .collect();

    // Perfectly static blocks such as letterbox bars read a sigma of 0. Left in the reference they
    // drag the quartile to 0, which rejects every block with real noise.
    let mut reference_sigma: Vec<f32> = candidates
        .iter()
        .map(|candidate| candidate.sigmas[channel])
        .filter(|&sigma| sigma > RHO_SIGMA_GATE)
        .collect();
    sort_ascending(&mut reference_sigma);

    // A reference with no spread beside excluded blocks may be all texture setting its own
    // ceiling. With nothing excluded the population is trusted directly.
    let candidates_were_excluded = candidates.len() > reference_sigma.len();
    let reference_has_spread = match (reference_sigma.first(), reference_sigma.last()) {
        (Some(&lowest), Some(&highest)) => highest > lowest,
        (None, _) | (_, None) => false,
    };

    if candidates_were_excluded && !reference_has_spread {
        return None;
    }

    let sigma_ceiling = if reference_sigma.is_empty() {
        0.0
    } else {
        lower_quartile(&reference_sigma) * SIGMA_OUTLIER_FACTOR
    };

    let accepted = candidates
        .into_iter()
        .filter(|candidate| {
            let sigma = candidate.sigmas[channel];
            sigma <= sigma_ceiling && sigma > RHO_SIGMA_GATE
        })
        .collect();

    Some(accepted)
}

/// The texture in `channel` above which a moved block's sigma in that channel is left out of the
/// sample.
///
/// It is the 40th percentile of the moved blocks `channel` holds candidates above
/// [RHO_SIGMA_GATE], or `None` when no such block exists.
#[cfg(test)]
fn moved_texture_threshold(blocks: &[BlockStats], channel: usize) -> Option<f32> {
    let mut textures: Vec<f32> = blocks
        .iter()
        .filter(|block| block.is_candidate(channel) && block.moved && block.sigmas[channel] > RHO_SIGMA_GATE)
        .map(|block| block.textures[channel])
        .collect();
    sort_ascending(&mut textures);

    let count = textures.len() as u32;
    if count == 0 {
        return None;
    }

    let rank = RankRule::TextureShare.rank(count);
    let threshold = textures[rank as usize];

    Some(threshold)
}

/// Every block's stats in one slot's records.
#[cfg(test)]
fn block_stats(records: &[f32], channels: u32, width: u32, height: u32) -> Vec<BlockStats> {
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let record_len = temporal_stats_record_len(channels) as usize;
    let moved_lane = (2 * channels + BLOCK_MOVED_LANE) as usize;
    let channel_count = channels as usize;

    let mut blocks = Vec::new();

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let block_index = (block_y * blocks_x + block_x) as usize;
            let record = &records[block_index * record_len..(block_index + 1) * record_len];

            let block_origin_x = block_x * TEMPORAL_NOISE_BLOCK;
            let block_origin_y = block_y * TEMPORAL_NOISE_BLOCK;
            let block_width = TEMPORAL_NOISE_BLOCK.min(width - block_origin_x);
            let block_height = TEMPORAL_NOISE_BLOCK.min(height - block_origin_y);
            let pixel_count = (block_width * block_height) as f32;
            let n_pairs = (block_height * block_width.saturating_sub(1)) as f32;

            let mut means = [0.0f32; NOISE_CHANNELS as usize];
            let mut sigmas = [0.0f32; NOISE_CHANNELS as usize];
            let mut textures = [0.0f32; NOISE_CHANNELS as usize];
            let mut var_ch0 = 0.0f32;
            for channel in 0..channel_count {
                let mean = record[channel] / pixel_count;
                let variance = (record[channel_count + channel] / pixel_count - mean * mean).max(0.0);
                let sigma_block = variance.sqrt() / std::f32::consts::SQRT_2;
                means[channel] = mean;
                sigmas[channel] = sigma_block;
                let lane = texture_lane(channels, channel as u32) as usize;
                textures[channel] = record[lane];
                if channel == 0 {
                    var_ch0 = variance;
                }
            }

            let mean_lag = if n_pairs > 0.0 {
                record[2 * channel_count] / n_pairs
            } else {
                0.0
            };
            let moved = record[moved_lane] != 0.0;

            blocks.push(BlockStats {
                index: block_index,
                means,
                sigmas,
                var_ch0,
                mean_lag,
                n_pairs,
                textures,
                moved,
            });
        }
    }

    blocks
}

/// The median and lower quartile of the sigmas channel `channel` keeps from its `accepted` blocks,
/// leaving out moved blocks whose texture in that channel sits above `threshold`.
///
/// It returns `None` when the accepted blocks fall below [STATIC_FRACTION_MIN] of the frame's
/// `total_blocks`, or when the channel keeps no sigma.
#[cfg(test)]
fn channel_sigma(
    accepted: &[&BlockStats],
    channel: usize,
    threshold: Option<f32>,
    total_blocks: usize,
) -> Option<(f32, f32)> {
    let static_fraction = accepted.len() as f32 / total_blocks as f32;
    if static_fraction < STATIC_FRACTION_MIN {
        return None;
    }

    let mut sigmas: Vec<f32> = accepted
        .iter()
        .filter(|block| block.keeps_sigma(channel, threshold))
        .map(|block| block.sigmas[channel])
        .collect();

    if sigmas.is_empty() {
        return None;
    }

    sort_ascending(&mut sigmas);
    let sigma = median(&sigmas);
    let sigma_low = lower_quartile(&sigmas);

    Some((sigma, sigma_low))
}

/// Builds one centre slot's temporal-noise sample.
///
/// Each channel's `sigma` and `sigma_low` come from the blocks that channel accepts on its own
/// numbers. A moved block whose texture in that channel is above that channel's
/// [moved_texture_threshold] leaves them but still counts everywhere else. A channel has its own
/// sample when its outlier ceiling can be trusted, its accepted blocks reach [STATIC_FRACTION_MIN]
/// of the frame and it keeps a sigma. Channel 0 also needs a block with a correlation. A channel
/// without a sample reads 0. The sample is `None` when no channel has one, as in a zero-filled
/// duplicate slot.
///
/// Channel 0's [channel_accepted_blocks] selection sets the correlation and the static fraction,
/// which read 0 without a sample of channel 0.
#[cfg(test)]
pub(crate) fn aggregate_temporal_noise_stats(
    records: &[f32],
    channels: u32,
    width: u32,
    height: u32,
) -> Option<TemporalNoiseSample> {
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let total_blocks = (blocks_x * blocks_y) as usize;

    let blocks = block_stats(records, channels, width, height);
    let accepted = channel_accepted_blocks(&blocks, 0).unwrap_or_default();
    let channel_count = channels as usize;

    let mut rho_samples = Vec::new();
    for block in &accepted {
        if block.n_pairs > 0.0 {
            let mean0 = block.means[0];
            let rho = (block.mean_lag - mean0 * mean0) / block.var_ch0;
            let clamped_rho = rho.clamp(0.0, 1.0);
            rho_samples.push(clamped_rho);
        }
    }

    let mut sigmas = [None; NOISE_CHANNELS as usize];
    let threshold_0 = moved_texture_threshold(&blocks, 0);
    let channel_0 = channel_sigma(&accepted, 0, threshold_0, total_blocks);
    sigmas[0] = channel_0.filter(|_| !rho_samples.is_empty());

    #[expect(
        clippy::needless_range_loop,
        reason = "the channel index also selects the blocks and the sigma lane"
    )]
    for channel in 1..channel_count {
        let channel_accepted = channel_accepted_blocks(&blocks, channel).unwrap_or_default();
        let threshold = moved_texture_threshold(&blocks, channel);
        sigmas[channel] = channel_sigma(&channel_accepted, channel, threshold, total_blocks);
    }

    let valid = sigmas.map(|channel_sigmas| channel_sigmas.is_some());
    if !valid.contains(&true) {
        return None;
    }

    let sigma = sigmas.map(|channel_sigmas| channel_sigmas.map_or(0.0, |pair| pair.0));
    let sigma_low = sigmas.map(|channel_sigmas| channel_sigmas.map_or(0.0, |pair| pair.1));

    let mut rho = 0.0;
    let mut static_fraction = 0.0;
    if valid[0] {
        sort_ascending(&mut rho_samples);
        rho = median(&rho_samples);
        static_fraction = accepted.len() as f32 / total_blocks as f32;
    }

    let sample = TemporalNoiseSample {
        valid,
        sigma,
        sigma_low,
        rho,
        static_fraction,
    };

    Some(sample)
}

/// The threads of one stats workgroup, one per pixel of a block.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_THREADS: u32 = TEMPORAL_NOISE_BLOCK * TEMPORAL_NOISE_BLOCK;

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    NLM_TEMPORAL_NOISE_STATS_C1.workgroup[0] == TEMPORAL_NOISE_BLOCK
        && NLM_TEMPORAL_NOISE_STATS_C1.workgroup[1] == TEMPORAL_NOISE_BLOCK,
    "nlm_temporal_noise_stats_c1 runs one thread per pixel of a block"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    NLM_TEMPORAL_NOISE_STATS_C2.workgroup[0] == TEMPORAL_NOISE_BLOCK
        && NLM_TEMPORAL_NOISE_STATS_C2.workgroup[1] == TEMPORAL_NOISE_BLOCK,
    "nlm_temporal_noise_stats_c2 runs one thread per pixel of a block"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    STATS_THREADS == 256,
    "the gain check's eight halving rounds need 256 threads"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    STATS_THREADS > temporal_stats_record_len(2),
    "nlm_temporal_noise_stats needs a thread per record lane"
);

/// The motion grid a compensated stats dispatch reads its vectors from.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
pub struct MotionFieldShape {
    /// The `i32` word of the field where the grid starts.
    pub offset: u32,
    /// The side of one motion block in pixels, at least 1.
    pub step: u32,
    /// The motion blocks across the frame, at least 1.
    pub blocks_x: u32,
    /// The motion blocks down the frame, at least 1.
    pub blocks_y: u32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl MotionFieldShape {
    /// A field of one zero vector, which reads a pair of frames as held still.
    #[cfg(any(test, feature = "bench-api"))]
    pub const STILL: MotionFieldShape = MotionFieldShape {
        offset: 0,
        step: 1,
        blocks_x: 1,
        blocks_y: 1,
    };

    /// The `i32` words a field needs to reach this shape's last vector.
    fn field_words(&self) -> u64 {
        let vectors = u64::from(self.blocks_x) * u64::from(self.blocks_y);
        u64::from(self.offset) + vectors * 2
    }
}

/// The ring slots one stats dispatch measures.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
pub struct StatsSlots {
    /// The slot whose records are written.
    pub new: u32,
    /// The slot it is differenced against.
    pub prev: u32,
}

/// Queues the temporal residual statistics of ring slot `slots.new` against `slots.prev`.
///
/// `input` is an interleaved ring of `channels` samples per pixel. Each block of the new slot is
/// differenced against the previous slot shifted by its vector from `mv_field`, and a block whose
/// shifted match leaves the frame writes an all-zero record. `stats` is the new slot's own region
/// of the stats ring and must hold one record per block. An empty frame queues nothing.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the kernel launch"
)]
pub fn run_temporal_noise_stats(
    client: &GpuClient,
    input: &GpuBuffer,
    mv_field: &GpuBuffer,
    stats: BufferRange<'_>,
    geometry: FrameGeometry,
    channels: u32,
    field: MotionFieldShape,
    slots: StatsSlots,
) -> Result<(), GpuError> {
    let kernel = if channels == 1 {
        &NLM_TEMPORAL_NOISE_STATS_C1
    } else {
        &NLM_TEMPORAL_NOISE_STATS_C2
    };

    check_channels(kernel, channels)?;

    let smallest = field.step.min(field.blocks_x).min(field.blocks_y);
    if smallest == 0 {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "or more for the motion step and block counts",
            expected: 1,
            got: 0,
        });
    }

    let slot_len = temporal_stats_slot_len(geometry.width, geometry.height, channels);
    let slot_bytes = slot_len as u64 * WORD_BYTES;
    if stats.bytes < slot_bytes {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "stats bytes",
            expected: slot_bytes as usize,
            got: stats.bytes as usize,
        });
    }

    let (blocks_x, blocks_y) = temporal_stats_blocks(geometry.width, geometry.height);
    if blocks_x * blocks_y == 0 {
        return Ok(());
    }

    let frames = u64::from(slots.new.max(slots.prev)) + 1;
    let frame_words = u64::from(geometry.width) * u64::from(geometry.height) * u64::from(channels);
    let input_bytes = frames * frame_words * WORD_BYTES;
    let field_bytes = field.field_words() * WORD_BYTES;

    let spec = [
        geometry.width,
        geometry.height,
        field.step,
        field.blocks_x,
        field.blocks_y,
    ];
    let push = [slots.new, slots.prev, field.offset];
    let bindings = [input.range(0, input_bytes), stats, mv_field.range(0, field_bytes)];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [blocks_x, blocks_y, 1],
    };
    client.dispatch(&launch)
}
