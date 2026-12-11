use super::{AccumBuffers, NlmGeometry};
use crate::gpu::shader_index::{
    NLM_ACCUMULATE_C1_32X8,
    NLM_ACCUMULATE_C1_32X16,
    NLM_ACCUMULATE_C2_32X8,
    NLM_ACCUMULATE_C2_32X16,
    NLM_FINISH_C1,
    NLM_FINISH_C2,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::motion::gpu::check_frame_slot;
use crate::tune::sites::AccumulateCandidate;

/// The workgroup width of the per-pixel nlmeans kernels other than `nlm_accumulate`.
pub(crate) const PIXEL_BLOCK_X: u32 = 32;

/// The workgroup height of the per-pixel nlmeans kernels other than `nlm_accumulate`.
pub(crate) const PIXEL_BLOCK_Y: u32 = 8;

/// The workgroups that cover a frame of `geometry`, one thread per pixel.
pub(crate) fn pixel_groups(geometry: NlmGeometry, block_x: u32, block_y: u32) -> [u32; 3] {
    let groups_x = geometry.width.div_ceil(block_x);
    let groups_y = geometry.height.div_ceil(block_y);

    [groups_x, groups_y, 1]
}

/// The whole frames of `geometry` that fit in `ring`.
pub(crate) fn frame_slots(ring: &GpuBuffer, geometry: NlmGeometry) -> u32 {
    let frame_bytes = geometry.frame_words() * WORD_BYTES;
    let slots = ring.bytes() / frame_bytes.max(1);

    slots as u32
}

/// The entry of `luma` or `chroma` that handles `channels` interleaved channels.
pub(crate) fn select_channels(
    luma: &'static KernelEntry,
    chroma: &'static KernelEntry,
    channels: u32,
) -> Result<&'static KernelEntry, GpuError> {
    check_channels(luma, channels)?;

    if channels == 1 {
        return Ok(luma);
    }

    Ok(chroma)
}

const _: () = assert!(
    NLM_FINISH_C1.workgroup[0] == PIXEL_BLOCK_X && NLM_FINISH_C1.workgroup[1] == PIXEL_BLOCK_Y,
    "nlm_finish runs one thread per pixel of a 32x8 block"
);

/// The workgroup shape of an `nlm_accumulate` launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumulateShape {
    /// 32 by 16 threads.
    Thin32x16,
    /// 32 by 8 threads.
    Block32x8,
}

impl AccumulateShape {
    /// The entry for this shape at `channels` interleaved channels.
    fn entry(self, channels: u32) -> Result<&'static KernelEntry, GpuError> {
        match self {
            AccumulateShape::Thin32x16 => {
                select_channels(&NLM_ACCUMULATE_C1_32X16, &NLM_ACCUMULATE_C2_32X16, channels)
            },
            AccumulateShape::Block32x8 => {
                select_channels(&NLM_ACCUMULATE_C1_32X8, &NLM_ACCUMULATE_C2_32X8, channels)
            },
        }
    }
}

impl From<AccumulateCandidate> for AccumulateShape {
    fn from(candidate: AccumulateCandidate) -> AccumulateShape {
        match candidate {
            AccumulateCandidate::Thin32x16 => AccumulateShape::Thin32x16,
            AccumulateCandidate::Thin32x8 => AccumulateShape::Block32x8,
        }
    }
}

/// The `nlm_accumulate` entry for `candidate` and `channels`.
///
/// Any count past 1 picks the two-channel entry.
pub(crate) fn accumulate_entry(candidate: AccumulateCandidate, channels: u32) -> &'static KernelEntry {
    match (candidate, channels) {
        (AccumulateCandidate::Thin32x16, 1) => &NLM_ACCUMULATE_C1_32X16,
        (AccumulateCandidate::Thin32x16, _) => &NLM_ACCUMULATE_C2_32X16,
        (AccumulateCandidate::Thin32x8, 1) => &NLM_ACCUMULATE_C1_32X8,
        (AccumulateCandidate::Thin32x8, _) => &NLM_ACCUMULATE_C2_32X8,
    }
}

/// Queues the weighted add of every pixel's neighbours at `offset` and minus `offset` into
/// `accum`.
///
/// Both neighbours come from slot `frame` of the `input` ring. `weights` holds one weight per
/// pixel for the forward neighbour, and the backward neighbour takes the weight at its own
/// position.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the kernel launch"
)]
pub fn run_accumulate(
    client: &GpuClient,
    shape: AccumulateShape,
    geometry: NlmGeometry,
    input: &GpuBuffer,
    weights: &GpuBuffer,
    accum: &AccumBuffers,
    frame: u32,
    offset: (i32, i32),
) -> Result<(), GpuError> {
    let kernel = shape.entry(geometry.channels)?;
    let input_slots = frame_slots(input, geometry);
    check_frame_slot(kernel, frame, input_slots)?;

    let pixel_bytes = geometry.pixels() * WORD_BYTES;
    let frame_bytes = geometry.frame_words() * WORD_BYTES;
    let (q_x, q_y) = offset;

    let spec = [geometry.width, geometry.height];
    let push = [frame, q_x as u32, q_y as u32];
    let bindings = [
        input.whole(),
        accum.accum.range(0, frame_bytes),
        accum.weight_sum.range(0, pixel_bytes),
        weights.range(0, pixel_bytes),
        accum.max_weight.range(0, pixel_bytes),
    ];
    let [block_x, block_y, _] = kernel.workgroup;
    let groups = pixel_groups(geometry, block_x, block_y);
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups,
    };
    client.dispatch(&launch)
}

/// Queues the division of the running sums in `accum` into denoised pixels.
///
/// Slot `centre_frame` of the `input` ring is the frame being denoised, and the result goes to slot
/// `output_frame` of the `output` ring. `wref` scales the largest neighbour weight into the
/// original pixel's own weight.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the kernel launch"
)]
pub fn run_finish(
    client: &GpuClient,
    geometry: NlmGeometry,
    input: &GpuBuffer,
    output: &GpuBuffer,
    accum: &AccumBuffers,
    centre_frame: u32,
    output_frame: u32,
    wref: f32,
) -> Result<(), GpuError> {
    let kernel = select_channels(&NLM_FINISH_C1, &NLM_FINISH_C2, geometry.channels)?;
    let input_slots = frame_slots(input, geometry);
    check_frame_slot(kernel, centre_frame, input_slots)?;
    let output_slots = frame_slots(output, geometry);
    check_frame_slot(kernel, output_frame, output_slots)?;

    let pixel_bytes = geometry.pixels() * WORD_BYTES;
    let frame_bytes = geometry.frame_words() * WORD_BYTES;

    let spec = [geometry.width, geometry.height];
    let push = [centre_frame, output_frame, wref.to_bits()];
    let bindings = [
        input.whole(),
        output.whole(),
        accum.accum.range(0, frame_bytes),
        accum.weight_sum.range(0, pixel_bytes),
        accum.max_weight.range(0, pixel_bytes),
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
