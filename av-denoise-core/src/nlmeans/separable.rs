use super::buckets::SeparableBucket;
use super::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::gpu::shader_index::{
    NLM_HSUM_P12,
    NLM_HSUM_P16,
    NLM_HSUM_PAIR_P12,
    NLM_HSUM_PAIR_P16,
    NLM_VWEIGHT_P12,
    NLM_VWEIGHT_P16,
    NLM_VWEIGHT_PAIR_ACCUMULATE_C1_P12,
    NLM_VWEIGHT_PAIR_ACCUMULATE_C1_P16,
    NLM_VWEIGHT_PAIR_ACCUMULATE_C2_P12,
    NLM_VWEIGHT_PAIR_ACCUMULATE_C2_P16,
};
use crate::gpu::{
    BufferRange,
    GpuBuffer,
    GpuClient,
    GpuError,
    KernelEntry,
    Launch,
    WORD_BYTES,
    check_channels,
};
use crate::nlmeans::{BLOCK_X, BLOCK_Y};

const _: () = assert!(
    NLM_HSUM_P12.workgroup[0] == BLOCK_X && NLM_HSUM_P12.workgroup[1] == BLOCK_Y,
    "the separable kernels run one thread per pixel of an nlmeans block"
);

/// Queues the horizontal half of the separable box filter.
///
/// Each pixel of `output` gets the sum of the `2 * patch_radius + 1` values of `input` centred on it
/// along its row, with columns past the frame edges reading the edge pixel. A patch radius outside
/// every [SeparableBucket] is refused.
pub fn run_horizontal_sum(
    client: &GpuClient,
    geometry: NlmGeometry,
    patch_radius: u32,
    input: &GpuBuffer,
    output: &GpuBuffer,
) -> Result<(), GpuError> {
    let bucket = SeparableBucket::for_patch(patch_radius)?;
    let kernel = match bucket {
        SeparableBucket::P12 => &NLM_HSUM_P12,
        SeparableBucket::P16 => &NLM_HSUM_P16,
    };

    let spec = [geometry.width, geometry.height, patch_radius];
    let bindings = [plane_range(input, geometry), plane_range(output, geometry)];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: block_groups(geometry),
    };
    client.dispatch(&launch)
}

/// Queues the vertical half of the separable box filter, writing the Welsch weight of each total.
///
/// The strength is the derived word `DERIVED_H2_INV_NORM` of `noise`, and the noise offset entry
/// `offset_index` of the spatial table `offsets`. A patch radius outside every [SeparableBucket] is
/// refused.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the kernel launch"
)]
pub fn run_vertical_weight(
    client: &GpuClient,
    geometry: NlmGeometry,
    patch_radius: u32,
    input: &GpuBuffer,
    output: &GpuBuffer,
    noise: &GpuBuffer,
    offsets: &GpuBuffer,
    offset_index: u32,
) -> Result<(), GpuError> {
    let bucket = SeparableBucket::for_patch(patch_radius)?;
    let kernel = match bucket {
        SeparableBucket::P12 => &NLM_VWEIGHT_P12,
        SeparableBucket::P16 => &NLM_VWEIGHT_P16,
    };

    let spec = [geometry.width, geometry.height, patch_radius];
    let push = [offset_index];
    let bindings = [
        plane_range(input, geometry),
        plane_range(output, geometry),
        noise.whole(),
        offsets.whole(),
    ];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: block_groups(geometry),
    };
    client.dispatch(&launch)
}

/// Queues [run_horizontal_sum] for a forward and backward plane in one pass.
pub fn run_horizontal_sum_pair(
    client: &GpuClient,
    geometry: NlmGeometry,
    patch_radius: u32,
    input_fwd: &GpuBuffer,
    input_bwd: &GpuBuffer,
    output_fwd: &GpuBuffer,
    output_bwd: &GpuBuffer,
) -> Result<(), GpuError> {
    let bucket = SeparableBucket::for_patch(patch_radius)?;
    let kernel = match bucket {
        SeparableBucket::P12 => &NLM_HSUM_PAIR_P12,
        SeparableBucket::P16 => &NLM_HSUM_PAIR_P16,
    };

    let spec = [geometry.width, geometry.height, patch_radius];
    let bindings = [
        plane_range(input_fwd, geometry),
        plane_range(input_bwd, geometry),
        plane_range(output_fwd, geometry),
        plane_range(output_bwd, geometry),
    ];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: block_groups(geometry),
    };
    client.dispatch(&launch)
}

/// Queues the end of a paired separable step, the vertical sums, the Welsch weights and the
/// accumulation of both neighbours into `accum`.
///
/// The backward sums are read from `hsum_bwd` shifted by `-offset`, so each lands on the backward
/// neighbour's weight. `frames` holds the forward and backward ring slots of `input`.
///
/// With `confidence`, each weight is scaled by its motion block's confidence. The strength and the
/// noise offset are the derived words `DERIVED_H2_INV_NORM` and `DERIVED_NOISE_OFFSET` of `noise`.
/// A patch radius outside every [SeparableBucket] or a channel count other than 1 or 2 is refused.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the kernel launch"
)]
pub fn run_vweight_pair_accumulate(
    client: &GpuClient,
    geometry: NlmGeometry,
    patch_radius: u32,
    hsum_fwd: &GpuBuffer,
    hsum_bwd: &GpuBuffer,
    input: &GpuBuffer,
    accum: &AccumBuffers,
    confidence: Option<ConfidenceViews>,
    noise: &GpuBuffer,
    frames: (u32, u32),
    offset: (i32, i32),
) -> Result<(), GpuError> {
    let bucket = SeparableBucket::for_patch(patch_radius)?;
    let kernel = vweight_pair_kernel(geometry.channels, bucket);
    check_channels(kernel, geometry.channels)?;

    let mut conf_fwd = client.dummy_buffer().whole();
    let mut conf_bwd = conf_fwd;
    let mut use_confidence = 0;
    let mut step = 1;
    let mut blocks_x = 1;
    let mut blocks_y = 1;
    if let Some(views) = confidence {
        conf_fwd = views.forward;
        conf_bwd = views.backward;
        use_confidence = 1;
        step = views.step;
        blocks_x = views.blocks_x;
        blocks_y = views.blocks_y;
    }

    let frame_bytes = geometry.frame_words() * WORD_BYTES;
    let spec = [
        geometry.width,
        geometry.height,
        patch_radius,
        use_confidence,
        step,
        blocks_x,
        blocks_y,
    ];
    let (frame_fwd, frame_bwd) = frames;
    let (q_x, q_y) = offset;
    let push = [frame_fwd, frame_bwd, q_x as u32, q_y as u32];
    let bindings = [
        plane_range(hsum_fwd, geometry),
        plane_range(hsum_bwd, geometry),
        input.whole(),
        accum.accum.range(0, frame_bytes),
        plane_range(&accum.weight_sum, geometry),
        plane_range(&accum.max_weight, geometry),
        conf_fwd,
        conf_bwd,
        noise.whole(),
    ];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: block_groups(geometry),
    };
    client.dispatch(&launch)
}

fn vweight_pair_kernel(channels: u32, bucket: SeparableBucket) -> &'static KernelEntry {
    match (channels, bucket) {
        (1, SeparableBucket::P12) => &NLM_VWEIGHT_PAIR_ACCUMULATE_C1_P12,
        (1, SeparableBucket::P16) => &NLM_VWEIGHT_PAIR_ACCUMULATE_C1_P16,
        (_, SeparableBucket::P12) => &NLM_VWEIGHT_PAIR_ACCUMULATE_C2_P12,
        (_, SeparableBucket::P16) => &NLM_VWEIGHT_PAIR_ACCUMULATE_C2_P16,
    }
}

/// The start of `buffer`, one word for every pixel of a `geometry` frame.
fn plane_range(buffer: &GpuBuffer, geometry: NlmGeometry) -> BufferRange<'_> {
    let bytes = geometry.pixels() * WORD_BYTES;

    buffer.range(0, bytes)
}

/// One workgroup per nlmeans block of the frame.
fn block_groups(geometry: NlmGeometry) -> [u32; 3] {
    let groups_x = geometry.width.div_ceil(BLOCK_X);
    let groups_y = geometry.height.div_ceil(BLOCK_Y);

    [groups_x, groups_y, 1]
}
