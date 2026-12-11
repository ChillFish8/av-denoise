use super::NlmGeometry;
use super::buckets::BilateralBucket;
use crate::gpu::shader_index::{
    NLM_BILATERAL_C1_R2,
    NLM_BILATERAL_C1_R4,
    NLM_BILATERAL_C1_R6,
    NLM_BILATERAL_C1_R9,
    NLM_BILATERAL_C1_R13,
    NLM_BILATERAL_C1_R17,
    NLM_BILATERAL_C1_R22,
    NLM_BILATERAL_C2_R2,
    NLM_BILATERAL_C2_R4,
    NLM_BILATERAL_C2_R6,
    NLM_BILATERAL_C2_R9,
    NLM_BILATERAL_C2_R13,
    NLM_BILATERAL_C2_R17,
    NLM_BILATERAL_C2_R22,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::motion::gpu::check_frame_slot;
use crate::nlmeans::prefilter::{bilateral_radius, inv_two_sigma_sq};
use crate::nlmeans::{BLOCK_X, BLOCK_Y};

const _: () = assert!(
    NLM_BILATERAL_C1_R6.workgroup[0] == BLOCK_X && NLM_BILATERAL_C1_R6.workgroup[1] == BLOCK_Y,
    "the bilateral kernel runs one thread per pixel of an nlmeans block"
);

/// Queues the bilateral prefilter of slot `frame` of `input` into the same slot of `output`.
///
/// Each pixel becomes the average of its neighbours up to `bilateral_radius(sigma_s)` away, each
/// weighted by its distance and by how far its value lies from the pixel's. Neighbours past the
/// frame edges read the edge pixel. A radius outside every [BilateralBucket], or a slot past
/// either ring, is refused.
pub fn run_bilateral(
    client: &GpuClient,
    geometry: NlmGeometry,
    input: &GpuBuffer,
    output: &GpuBuffer,
    frame: u32,
    sigma_s: f32,
    sigma_r: f32,
) -> Result<(), GpuError> {
    let radius = bilateral_radius(sigma_s);
    let bucket = BilateralBucket::for_radius(radius)?;
    let kernel = bilateral_kernel(geometry.channels, bucket);
    check_channels(kernel, geometry.channels)?;

    let input_frames = ring_frames(input, geometry);
    let output_frames = ring_frames(output, geometry);
    check_frame_slot(kernel, frame, input_frames)?;
    check_frame_slot(kernel, frame, output_frames)?;

    let inv_two_sigma_s_sq = inv_two_sigma_sq(sigma_s);
    let inv_two_sigma_r_sq = inv_two_sigma_sq(sigma_r);
    let push = [frame, inv_two_sigma_s_sq.to_bits(), inv_two_sigma_r_sq.to_bits()];
    let spec = [geometry.width, geometry.height, radius];
    let bindings = [input.whole(), output.whole()];
    let groups_x = geometry.width.div_ceil(BLOCK_X);
    let groups_y = geometry.height.div_ceil(BLOCK_Y);
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups_x, groups_y, 1],
    };
    client.dispatch(&launch)
}

/// The whole frames of `geometry` that `buffer` holds.
fn ring_frames(buffer: &GpuBuffer, geometry: NlmGeometry) -> u32 {
    let frame_bytes = geometry.frame_words() * WORD_BYTES;
    let frames = buffer.bytes().checked_div(frame_bytes).unwrap_or(0);

    u32::try_from(frames).unwrap_or(u32::MAX)
}

/// The entry for `channels` sized for `bucket`. A count past 2 takes a chroma entry, which
/// [check_channels](crate::gpu::check_channels) then refuses.
fn bilateral_kernel(channels: u32, bucket: BilateralBucket) -> &'static KernelEntry {
    match (channels, bucket) {
        (1, BilateralBucket::R2) => &NLM_BILATERAL_C1_R2,
        (1, BilateralBucket::R4) => &NLM_BILATERAL_C1_R4,
        (1, BilateralBucket::R6) => &NLM_BILATERAL_C1_R6,
        (1, BilateralBucket::R9) => &NLM_BILATERAL_C1_R9,
        (1, BilateralBucket::R13) => &NLM_BILATERAL_C1_R13,
        (1, BilateralBucket::R17) => &NLM_BILATERAL_C1_R17,
        (1, BilateralBucket::R22) => &NLM_BILATERAL_C1_R22,
        (_, BilateralBucket::R2) => &NLM_BILATERAL_C2_R2,
        (_, BilateralBucket::R4) => &NLM_BILATERAL_C2_R4,
        (_, BilateralBucket::R6) => &NLM_BILATERAL_C2_R6,
        (_, BilateralBucket::R9) => &NLM_BILATERAL_C2_R9,
        (_, BilateralBucket::R13) => &NLM_BILATERAL_C2_R13,
        (_, BilateralBucket::R17) => &NLM_BILATERAL_C2_R17,
        (_, BilateralBucket::R22) => &NLM_BILATERAL_C2_R22,
    }
}
