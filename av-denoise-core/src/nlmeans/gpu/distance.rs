use super::NlmGeometry;
use super::pixel::{PIXEL_BLOCK_X, PIXEL_BLOCK_Y, frame_slots, pixel_groups, select_channels};
use crate::gpu::shader_index::{
    NLM_DISTANCE_C1,
    NLM_DISTANCE_C2,
    NLM_DISTANCE_PAIR_C1,
    NLM_DISTANCE_PAIR_C2,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::motion::gpu::check_frame_slot;

const _: () = assert!(
    NLM_DISTANCE_C1.workgroup[0] == PIXEL_BLOCK_X && NLM_DISTANCE_C1.workgroup[1] == PIXEL_BLOCK_Y,
    "nlm_distance runs one thread per pixel of a 32x8 block"
);
const _: () = assert!(
    NLM_DISTANCE_PAIR_C1.workgroup[0] == PIXEL_BLOCK_X && NLM_DISTANCE_PAIR_C1.workgroup[1] == PIXEL_BLOCK_Y,
    "nlm_distance_pair runs one thread per pixel of a 32x8 block"
);

/// Queues the channel-scaled squared distance between each pixel of slot `frame_t` and its
/// neighbour at `offset` in the same slot.
///
/// `frames` is the input ring or the reference ring.
pub fn run_distance(
    client: &GpuClient,
    geometry: NlmGeometry,
    frames: &GpuBuffer,
    dist: &GpuBuffer,
    frame_t: u32,
    offset: (i32, i32),
) -> Result<(), GpuError> {
    let kernel = select_channels(&NLM_DISTANCE_C1, &NLM_DISTANCE_C2, geometry.channels)?;
    let slots = frame_slots(frames, geometry);
    check_frame_slot(kernel, frame_t, slots)?;

    let pixel_bytes = geometry.pixels() * WORD_BYTES;
    let (q_x, q_y) = offset;

    let spec = [geometry.width, geometry.height];
    let push = [frame_t, q_x as u32, q_y as u32];
    let bindings = [frames.whole(), dist.range(0, pixel_bytes)];
    let groups = pixel_groups(geometry, PIXEL_BLOCK_X, PIXEL_BLOCK_Y);
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups,
    };
    client.dispatch(&launch)
}

/// Queues each pixel's squared distances to its forward and backward neighbours at `offset`.
///
/// The forward distance compares slot `frame_t` with slot `frame_fwd` at the pixel plus the
/// offset. The backward one compares slot `frame_bwd` with slot `frame_t` at the pixel plus the
/// offset. `frames` is the input ring or the reference ring.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the CubeCL launch"
)]
pub fn run_distance_pair(
    client: &GpuClient,
    geometry: NlmGeometry,
    frames: &GpuBuffer,
    dist_fwd: &GpuBuffer,
    dist_bwd: &GpuBuffer,
    frame_t: u32,
    frame_fwd: u32,
    frame_bwd: u32,
    offset: (i32, i32),
) -> Result<(), GpuError> {
    let kernel = select_channels(&NLM_DISTANCE_PAIR_C1, &NLM_DISTANCE_PAIR_C2, geometry.channels)?;
    let slots = frame_slots(frames, geometry);
    check_frame_slot(kernel, frame_t, slots)?;
    check_frame_slot(kernel, frame_fwd, slots)?;
    check_frame_slot(kernel, frame_bwd, slots)?;

    let pixel_bytes = geometry.pixels() * WORD_BYTES;
    let (q_x, q_y) = offset;

    let spec = [geometry.width, geometry.height];
    let push = [frame_t, frame_fwd, frame_bwd, q_x as u32, q_y as u32];
    let bindings = [
        frames.whole(),
        dist_fwd.range(0, pixel_bytes),
        dist_bwd.range(0, pixel_bytes),
    ];
    let groups = pixel_groups(geometry, PIXEL_BLOCK_X, PIXEL_BLOCK_Y);
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups,
    };
    client.dispatch(&launch)
}
