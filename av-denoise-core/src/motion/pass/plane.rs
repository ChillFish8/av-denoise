use crate::gpu::shader_index::PASS_FRAME_PLANE;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES, check_channels};

/// Threads per workgroup of the frame plane average.
const PLANE_UNITS: u32 = 256;

const _: () = assert!(
    PASS_FRAME_PLANE.workgroup[0] == PLANE_UNITS,
    "pass_frame_plane runs one thread per pixel"
);

/// Queues the average of the `channels` interleaved values of each pixel of the frame `offset`
/// values into `frames`, into the first `pixels` words of `plane`.
pub fn run_frame_plane(
    client: &GpuClient,
    frames: &GpuBuffer,
    plane: &GpuBuffer,
    offset: u32,
    pixels: u32,
    channels: u32,
) -> Result<(), GpuError> {
    check_channels(&PASS_FRAME_PLANE, channels)?;

    let plane_bytes = u64::from(pixels) * WORD_BYTES;
    let spec = [channels];
    let push = [offset, pixels];
    let bindings = [frames.whole(), plane.range(0, plane_bytes)];
    let groups = pixels.div_ceil(PLANE_UNITS);
    let launch = Launch {
        kernel: &PASS_FRAME_PLANE,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups, 1, 1],
    };

    client.dispatch(&launch)
}
