use super::FrameGeometry;
use crate::gpu::shader_index::{NLM_TEMPORAL_NOISE_STATS_C1, NLM_TEMPORAL_NOISE_STATS_C2};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, check_channels};
use crate::noise::temporal::{
    TEMPORAL_NOISE_BLOCK,
    temporal_stats_blocks,
    temporal_stats_record_len,
    temporal_stats_slot_len,
};

/// The bytes of one `f32` or `i32` word.
const WORD_BYTES: u64 = size_of::<f32>() as u64;

/// The threads of one stats workgroup, one per pixel of a block.
const STATS_THREADS: u32 = TEMPORAL_NOISE_BLOCK * TEMPORAL_NOISE_BLOCK;

const _: () = assert!(
    NLM_TEMPORAL_NOISE_STATS_C1.workgroup[0] == TEMPORAL_NOISE_BLOCK
        && NLM_TEMPORAL_NOISE_STATS_C1.workgroup[1] == TEMPORAL_NOISE_BLOCK,
    "nlm_temporal_noise_stats_c1 runs one thread per pixel of a block"
);
const _: () = assert!(
    NLM_TEMPORAL_NOISE_STATS_C2.workgroup[0] == TEMPORAL_NOISE_BLOCK
        && NLM_TEMPORAL_NOISE_STATS_C2.workgroup[1] == TEMPORAL_NOISE_BLOCK,
    "nlm_temporal_noise_stats_c2 runs one thread per pixel of a block"
);
const _: () = assert!(
    STATS_THREADS == 256,
    "the gain check's eight halving rounds need 256 threads"
);
const _: () = assert!(
    STATS_THREADS > temporal_stats_record_len(2),
    "nlm_temporal_noise_stats needs a thread per record lane"
);

/// The motion grid a compensated stats dispatch reads its vectors from.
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

impl MotionFieldShape {
    /// A field of one zero vector, which reads a pair of frames as held still.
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
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the CubeCL launch"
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
