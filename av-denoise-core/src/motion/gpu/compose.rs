use crate::gpu::shader_index::MC_COMPOSE_MODELS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::motion::AFFINE_WORDS;

/// The threads of the compose workgroup, which caps the neighbours of one launch.
const COMPOSE_THREADS: u32 = 32;

/// The binding slots of `mc_compose_models`, the models, the gaps and the output.
const COMPOSE_SLOTS: u32 = 3;

const _: () = assert!(
    MC_COMPOSE_MODELS.workgroup[0] == COMPOSE_THREADS,
    "mc_compose_models runs one fixed workgroup"
);
const _: () = assert!(
    MC_COMPOSE_MODELS.binds_densely(COMPOSE_SLOTS),
    "mc_compose_models binds the models, the gaps and the output"
);

/// Queues one composed prediction per neighbour from the model ring `models` into `out`.
///
/// `gaps` holds the table [compose_gaps](crate::motion::compose_gaps) builds for `neighbours`
/// neighbours with `max_steps` entries each, the first `past_neighbours` of them behind the centre.
/// `out` takes [AFFINE_WORDS] words per neighbour. Between 1 and 32 neighbours and at least one
/// step are accepted.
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
