#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::MC_COMPOSE_MODELS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};

/// The `f32` words of one composed prediction, `m00, m01, m10, m11, tx, ty`, in luma pixels.
pub const AFFINE_WORDS: u32 = 6;

/// A gap-table entry with no pair model, which composes as no motion.
pub const NO_PAIR: u32 = u32::MAX;

/// The threads of the compose workgroup, which caps the neighbours of one launch.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const COMPOSE_THREADS: u32 = 32;

/// The binding slots of `mc_compose_models`, the models, the gaps and the output.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const COMPOSE_SLOTS: u32 = 3;

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    MC_COMPOSE_MODELS.workgroup[0] == COMPOSE_THREADS,
    "mc_compose_models runs one fixed workgroup"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    MC_COMPOSE_MODELS.binds_densely(COMPOSE_SLOTS),
    "mc_compose_models binds the models, the gaps and the output"
);

/// Builds the gap table the compose models kernel reads.
///
/// `window_frames` holds the stream frame at each window position, oldest first, and `centre` is
/// the position of the centre frame. Every other position is a neighbour, in window order, with
/// `max_steps` entries listed from the centre outward. A gap is the slot of its newer frame's pair
/// in a ring of `ring_depth` slots. A gap that does not step exactly one stream frame, such as an
/// edge duplicate, and every entry past the neighbour's distance, is [NO_PAIR].
///
/// # Panics
///
/// Panics if a neighbour lies more than `max_steps` positions from the centre.
pub fn compose_gaps(window_frames: &[u32], centre: usize, max_steps: usize, ring_depth: u32) -> Vec<u32> {
    let gap_between = |older: usize| {
        let older_frame = window_frames[older];
        let newer_frame = window_frames[older + 1];
        let next_frame = older_frame.wrapping_add(1);
        if newer_frame == next_frame {
            newer_frame % ring_depth
        } else {
            NO_PAIR
        }
    };

    let neighbours = window_frames.len() - 1;
    let mut gaps = vec![NO_PAIR; neighbours * max_steps];

    let positions = (0..window_frames.len()).filter(|&position| position != centre);
    for (row, position) in positions.enumerate() {
        let distance = position.abs_diff(centre);
        assert!(
            distance <= max_steps,
            "a neighbour {distance} frames out needs more than {max_steps} steps"
        );

        let row_start = row * max_steps;
        for step in 0..distance {
            let older = if position < centre {
                centre - step - 1
            } else {
                centre + step
            };
            gaps[row_start + step] = gap_between(older);
        }
    }

    gaps
}

/// Queues one composed prediction per neighbour from the model ring `models` into `out`.
///
/// `gaps` holds the table [compose_gaps] builds for `neighbours` neighbours with `max_steps`
/// entries each, the first `past_neighbours` of them behind the centre. `out` takes
/// [AFFINE_WORDS] words per neighbour. Between 1 and 32 neighbours and at least one step are
/// accepted.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn run_compose_models(
    client: &GpuClient,
    models: &GpuBuffer,
    gaps: &GpuBuffer,
    out: &GpuBuffer,
    neighbours: u32,
    past_neighbours: u32,
    max_steps: u32,
) -> Result<(), GpuError> {
    let neighbours_fit = (1..=COMPOSE_THREADS).contains(&neighbours);
    if !neighbours_fit {
        return Err(GpuError::LaunchMismatch {
            name: MC_COMPOSE_MODELS.name,
            what: "neighbours or fewer",
            expected: COMPOSE_THREADS as usize,
            got: neighbours as usize,
        });
    }

    if max_steps == 0 {
        return Err(GpuError::LaunchMismatch {
            name: MC_COMPOSE_MODELS.name,
            what: "or more steps",
            expected: 1,
            got: 0,
        });
    }

    let gaps_bytes = u64::from(neighbours * max_steps) * WORD_BYTES;
    let out_bytes = u64::from(neighbours * AFFINE_WORDS) * WORD_BYTES;

    let spec = [max_steps];
    let push = [neighbours, past_neighbours];
    let bindings = [models.whole(), gaps.range(0, gaps_bytes), out.range(0, out_bytes)];
    let launch = Launch {
        kernel: &MC_COMPOSE_MODELS,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [1, 1, 1],
    };
    client.dispatch(&launch)
}
