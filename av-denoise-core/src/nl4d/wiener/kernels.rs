use bytemuck::{Pod, Zeroable};

use super::WienerPreset;
use crate::gpu::shader_index::{NL4D_WIENER_FILTER, NL4D_WIENER_FILTER_SUB, NL4D_WIENER_OVERLAP};
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::motion::spec_values;
use crate::nl4d::stabilise::kernels::{MAX_RING_FRAMES, pack_neighbour_slots};
use crate::noise::check_bytes;
use crate::tune::DeviceLimits;

/// Workgroup side for [NL4D_WIENER_FILTER].
const FILTER_BLOCK: u32 = 8;

/// Workgroup threads for [NL4D_WIENER_FILTER_SUB] (8 lanes per block, 8 blocks per workgroup).
const FILTER_SUB_THREADS: u32 = 64;

/// Number of 8x8 blocks dispatched per workgroup in [NL4D_WIENER_FILTER_SUB].
const FILTER_SUB_BLOCKS: u32 = 8;

/// Minimum subgroup size required for [NL4D_WIENER_FILTER_SUB].
const FILTER_SUB_MIN_PLANE: u32 = 8;

/// Workgroup side for [NL4D_WIENER_OVERLAP].
const OVERLAP_TILE: u32 = 16;

const FILTER_SLOTS: u32 = 4;
const OVERLAP_SLOTS: u32 = 3;
const FILTER_SPEC_COUNT: usize = 8;
const OVERLAP_SPEC_COUNT: usize = 5;

/// Pixels per 8x8 block.
pub(crate) const BLOCK_PIXELS: u64 = 64;

/// Maximum supported neighbour count (`2 * MAX_TEMPORAL_RADIUS`).
pub(crate) const MAX_NEIGHBOURS: u32 = 16;

const _: () = assert!(MAX_NEIGHBOURS <= 16);

const _: () = assert!(
    NL4D_WIENER_FILTER.workgroup[0] == FILTER_BLOCK
        && NL4D_WIENER_FILTER.workgroup[1] == FILTER_BLOCK
        && NL4D_WIENER_FILTER.workgroup[2] == 1,
    "nl4d_wiener_filter runs an 8x8x1 workgroup"
);
const _: () = assert!(
    NL4D_WIENER_FILTER.binding_slots() == FILTER_SLOTS,
    "nl4d_wiener_filter binds four storage buffers"
);
const _: () = assert!(
    NL4D_WIENER_FILTER.spec_ids.len() == FILTER_SPEC_COUNT,
    "nl4d_wiener_filter retains all eight spec constants"
);
const _: () = assert!(
    NL4D_WIENER_FILTER.push_bytes as usize == std::mem::size_of::<WienerFilterPush>(),
    "WienerFilterPush byte layout must match compiled shader"
);
const _: () = assert!(
    !NL4D_WIENER_FILTER.needs_f16,
    "nl4d_wiener_filter must not require f16 support"
);

const _: () = assert!(
    NL4D_WIENER_FILTER_SUB.workgroup[0] == FILTER_SUB_THREADS
        && NL4D_WIENER_FILTER_SUB.workgroup[1] == 1
        && NL4D_WIENER_FILTER_SUB.workgroup[2] == 1,
    "nl4d_wiener_filter_sub runs a 64x1x1 workgroup"
);
const _: () = assert!(
    NL4D_WIENER_FILTER_SUB.binding_slots() == FILTER_SLOTS,
    "nl4d_wiener_filter_sub binds four storage buffers"
);
const _: () = assert!(
    NL4D_WIENER_FILTER_SUB.spec_ids.len() == FILTER_SPEC_COUNT,
    "nl4d_wiener_filter_sub retains all eight spec constants"
);
const _: () = assert!(
    NL4D_WIENER_FILTER_SUB.push_bytes as usize == std::mem::size_of::<WienerFilterPush>(),
    "WienerFilterPush byte layout must match compiled subgroup shader"
);
const _: () = assert!(
    !NL4D_WIENER_FILTER_SUB.needs_f16,
    "nl4d_wiener_filter_sub must not require f16 support"
);

const _: () = assert!(
    NL4D_WIENER_OVERLAP.workgroup[0] == OVERLAP_TILE
        && NL4D_WIENER_OVERLAP.workgroup[1] == OVERLAP_TILE
        && NL4D_WIENER_OVERLAP.workgroup[2] == 1,
    "nl4d_wiener_overlap runs a 16x16x1 workgroup"
);
const _: () = assert!(
    NL4D_WIENER_OVERLAP.binding_slots() == OVERLAP_SLOTS,
    "nl4d_wiener_overlap binds three storage buffers"
);
const _: () = assert!(
    NL4D_WIENER_OVERLAP.spec_ids.len() == OVERLAP_SPEC_COUNT,
    "nl4d_wiener_overlap retains all five spec constants"
);
const _: () = assert!(
    NL4D_WIENER_OVERLAP.push_bytes as usize == std::mem::size_of::<WienerOverlapPush>(),
    "WienerOverlapPush byte layout must match compiled shader"
);
const _: () = assert!(
    !NL4D_WIENER_OVERLAP.needs_f16,
    "nl4d_wiener_overlap must not require f16 support"
);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WienerFilterPush {
    centre_slot: u32,
    th_gate: f32,
    sigma_ac: f32,
    ac_damp: f32,
    neighbour_slots_packed: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WienerOverlapPush {
    centre_slot: u32,
    has_active: u32,
    output_offset_elems: u32,
}

/// Plane, block grid, and ring geometry for frequency-domain Wiener passes.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct WienerGeometry {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub neighbours: u32,
    pub mv_stride: u32,
    pub conf_stride: u32,
    pub ring_frames: u32,
}

/// Buffer bindings for [launch_wiener_filter].
pub(crate) struct WienerFilterBindings<'a> {
    pub frames: BufferRange<'a>,
    pub subpixel_mv: BufferRange<'a>,
    pub confidence: BufferRange<'a>,
    pub filtered_blocks: BufferRange<'a>,
}

/// Buffer bindings for [launch_wiener_overlap].
pub(crate) struct WienerOverlapBindings<'a> {
    pub frames: BufferRange<'a>,
    pub filtered_blocks: BufferRange<'a>,
    pub output: BufferRange<'a>,
}

/// Buffer bindings for combined [launch_wiener].
pub(crate) struct WienerBindings<'a> {
    pub frames: BufferRange<'a>,
    pub subpixel_mv: BufferRange<'a>,
    pub confidence: BufferRange<'a>,
    pub filtered_blocks: BufferRange<'a>,
    pub output: BufferRange<'a>,
}

struct CommonBufferBytes {
    frame_bytes: u64,
    ring_bytes: u64,
    filtered_blocks_bytes: u64,
}

struct FilterStrideBytes {
    mv_bytes: u64,
    conf_bytes: u64,
}

fn check_at_least(kernel: &KernelEntry, what: &'static str, value: u32, least: u32) -> Result<(), GpuError> {
    if value >= least {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what,
        expected: least as usize,
        got: value as usize,
    })
}

fn validate_common_geometry(
    kernel: &KernelEntry,
    geom: &WienerGeometry,
    centre_slot: u32,
) -> Result<CommonBufferBytes, GpuError> {
    check_channels(kernel, geom.channels)?;
    check_at_least(kernel, "frame width", geom.width, 1)?;
    check_at_least(kernel, "frame height", geom.height, 1)?;
    check_at_least(kernel, "blocks_x", geom.blocks_x, 1)?;
    check_at_least(kernel, "blocks_y", geom.blocks_y, 1)?;
    check_at_least(kernel, "ring_frames", geom.ring_frames, 1)?;

    if geom.ring_frames >= MAX_RING_FRAMES {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "ring_frames",
            expected: (MAX_RING_FRAMES - 1) as usize,
            got: geom.ring_frames as usize,
        });
    }

    if centre_slot >= geom.ring_frames {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "centre_slot",
            expected: (geom.ring_frames - 1) as usize,
            got: centre_slot as usize,
        });
    }

    if geom.neighbours > MAX_NEIGHBOURS {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "neighbours",
            expected: MAX_NEIGHBOURS as usize,
            got: geom.neighbours as usize,
        });
    }

    let frame_bytes = u64::from(geom.width) * u64::from(geom.height) * u64::from(geom.channels) * WORD_BYTES;
    let ring_bytes = u64::from(geom.ring_frames) * frame_bytes;

    if geom.neighbours == 0 {
        return Ok(CommonBufferBytes {
            frame_bytes,
            ring_bytes,
            filtered_blocks_bytes: WORD_BYTES,
        });
    }

    let blocks = u64::from(geom.blocks_x) * u64::from(geom.blocks_y);
    let filtered_blocks_bytes = blocks * BLOCK_PIXELS * u64::from(geom.channels) * WORD_BYTES;

    Ok(CommonBufferBytes {
        frame_bytes,
        ring_bytes,
        filtered_blocks_bytes,
    })
}

fn validate_and_pack_slots(
    kernel: &KernelEntry,
    geom: &WienerGeometry,
    neighbour_slots: &[u32],
) -> Result<[u32; 4], GpuError> {
    let neighbours = geom.neighbours as usize;
    if neighbour_slots.len() < neighbours {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "neighbour_slots",
            expected: neighbours,
            got: neighbour_slots.len(),
        });
    }

    for &slot in &neighbour_slots[..neighbours] {
        if slot != u32::MAX && slot >= geom.ring_frames {
            return Err(GpuError::LaunchMismatch {
                name: kernel.name,
                what: "neighbour_slots",
                expected: (geom.ring_frames - 1) as usize,
                got: slot as usize,
            });
        }
    }

    Ok(pack_neighbour_slots(&neighbour_slots[..neighbours]))
}

fn validate_filter_strides(
    kernel: &KernelEntry,
    geom: &WienerGeometry,
) -> Result<FilterStrideBytes, GpuError> {
    if geom.neighbours == 0 {
        return Ok(FilterStrideBytes {
            mv_bytes: WORD_BYTES,
            conf_bytes: WORD_BYTES,
        });
    }

    let blocks = u64::from(geom.blocks_x) * u64::from(geom.blocks_y);
    let min_mv_stride = blocks * 2;
    if u64::from(geom.mv_stride) < min_mv_stride {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "mv_stride",
            expected: min_mv_stride as usize,
            got: geom.mv_stride as usize,
        });
    }

    if u64::from(geom.conf_stride) < blocks {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "conf_stride",
            expected: blocks as usize,
            got: geom.conf_stride as usize,
        });
    }

    let mv_bytes = u64::from(geom.neighbours) * u64::from(geom.mv_stride) * WORD_BYTES;
    let conf_bytes = u64::from(geom.neighbours) * u64::from(geom.conf_stride) * WORD_BYTES;

    Ok(FilterStrideBytes { mv_bytes, conf_bytes })
}

fn filter_spec_values(kernel: &KernelEntry, geom: &WienerGeometry) -> Vec<u32> {
    spec_values(
        kernel,
        &[
            geom.width,
            geom.height,
            geom.channels,
            geom.blocks_x,
            geom.blocks_y,
            geom.neighbours,
            geom.mv_stride,
            geom.conf_stride,
        ],
    )
}

fn overlap_spec_values(kernel: &KernelEntry, geom: &WienerGeometry) -> Vec<u32> {
    spec_values(
        kernel,
        &[
            geom.width,
            geom.height,
            geom.channels,
            geom.blocks_x,
            geom.blocks_y,
        ],
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper shared by subgroup and fallback Wiener filter dispatch"
)]
fn launch_wiener_filter_kernel(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    groups: [u32; 3],
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    neighbour_slots: &[u32],
    bindings: WienerFilterBindings<'_>,
) -> Result<(), GpuError> {
    let common = validate_common_geometry(kernel, geom, centre_slot)?;
    let strides = validate_filter_strides(kernel, geom)?;
    let neighbour_slots_packed = validate_and_pack_slots(kernel, geom, neighbour_slots)?;

    check_bytes(
        kernel.name,
        "frames ring bytes",
        common.ring_bytes,
        bindings.frames,
    )?;
    check_bytes(
        kernel.name,
        "subpixel_mv bytes",
        strides.mv_bytes,
        bindings.subpixel_mv,
    )?;
    check_bytes(
        kernel.name,
        "confidence bytes",
        strides.conf_bytes,
        bindings.confidence,
    )?;
    check_bytes(
        kernel.name,
        "filtered_blocks bytes",
        common.filtered_blocks_bytes,
        bindings.filtered_blocks,
    )?;

    let spec = filter_spec_values(kernel, geom);
    let push = WienerFilterPush {
        centre_slot,
        th_gate: preset.th_gate,
        sigma_ac: preset.sigma_ac,
        ac_damp: preset.ac_damp,
        neighbour_slots_packed,
    };
    let binding_slice = [
        bindings.frames,
        bindings.subpixel_mv,
        bindings.confidence,
        bindings.filtered_blocks,
    ];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::bytes_of(&push),
        bindings: &binding_slice,
        groups,
    };

    client.dispatch(&launch)
}

/// Dispatches [NL4D_WIENER_FILTER_SUB] when the device supports subgroups of width 8 or wider,
/// falling back to [NL4D_WIENER_FILTER] otherwise.
pub(crate) fn launch_wiener_filter(
    client: &GpuClient,
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    neighbour_slots: &[u32],
    bindings: WienerFilterBindings<'_>,
) -> Result<(), GpuError> {
    let use_subgroup = DeviceLimits::from_gpu_client(client).plane_size_min >= FILTER_SUB_MIN_PLANE;
    let (kernel, groups) = if use_subgroup {
        (
            &NL4D_WIENER_FILTER_SUB,
            [geom.blocks_x.div_ceil(FILTER_SUB_BLOCKS), geom.blocks_y, 1],
        )
    } else {
        (&NL4D_WIENER_FILTER, [geom.blocks_x, geom.blocks_y, 1])
    };

    launch_wiener_filter_kernel(
        client,
        kernel,
        groups,
        geom,
        preset,
        centre_slot,
        neighbour_slots,
        bindings,
    )
}

#[cfg(test)]
pub(crate) fn launch_wiener_filter_fallback(
    client: &GpuClient,
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    neighbour_slots: &[u32],
    bindings: WienerFilterBindings<'_>,
) -> Result<(), GpuError> {
    launch_wiener_filter_kernel(
        client,
        &NL4D_WIENER_FILTER,
        [geom.blocks_x, geom.blocks_y, 1],
        geom,
        preset,
        centre_slot,
        neighbour_slots,
        bindings,
    )
}

#[cfg(test)]
pub(crate) fn launch_wiener_filter_sub(
    client: &GpuClient,
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    neighbour_slots: &[u32],
    bindings: WienerFilterBindings<'_>,
) -> Result<(), GpuError> {
    launch_wiener_filter_kernel(
        client,
        &NL4D_WIENER_FILTER_SUB,
        [geom.blocks_x.div_ceil(FILTER_SUB_BLOCKS), geom.blocks_y, 1],
        geom,
        preset,
        centre_slot,
        neighbour_slots,
        bindings,
    )
}

/// Dispatches [NL4D_WIENER_OVERLAP] to reconstruct Wiener-filtered pixels via overlap-add,
/// writing into `bindings.output` starting at `output_offset_elems` `f32` elements.
pub(crate) fn launch_wiener_overlap_at(
    client: &GpuClient,
    geom: &WienerGeometry,
    centre_slot: u32,
    has_active: bool,
    output_offset_elems: u32,
    bindings: WienerOverlapBindings<'_>,
) -> Result<(), GpuError> {
    let kernel = &NL4D_WIENER_OVERLAP;
    let common = validate_common_geometry(kernel, geom, centre_slot)?;
    let output_end_bytes = u64::from(output_offset_elems) * WORD_BYTES + common.frame_bytes;

    check_bytes(
        kernel.name,
        "frames ring bytes",
        common.ring_bytes,
        bindings.frames,
    )?;
    check_bytes(
        kernel.name,
        "filtered_blocks bytes",
        common.filtered_blocks_bytes,
        bindings.filtered_blocks,
    )?;
    check_bytes(kernel.name, "output bytes", output_end_bytes, bindings.output)?;

    let spec = overlap_spec_values(kernel, geom);
    let push = WienerOverlapPush {
        centre_slot,
        has_active: u32::from(has_active),
        output_offset_elems,
    };
    let groups = [
        geom.width.div_ceil(OVERLAP_TILE),
        geom.height.div_ceil(OVERLAP_TILE),
        1,
    ];
    let binding_slice = [bindings.frames, bindings.filtered_blocks, bindings.output];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::bytes_of(&push),
        bindings: &binding_slice,
        groups,
    };

    client.dispatch(&launch)
}

/// Dispatches [NL4D_WIENER_OVERLAP] writing at element offset 0.
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn launch_wiener_overlap(
    client: &GpuClient,
    geom: &WienerGeometry,
    centre_slot: u32,
    has_active: bool,
    bindings: WienerOverlapBindings<'_>,
) -> Result<(), GpuError> {
    launch_wiener_overlap_at(client, geom, centre_slot, has_active, 0, bindings)
}

/// Dispatches [NL4D_WIENER_FILTER_SUB] (or fallback) followed by [NL4D_WIENER_OVERLAP] writing at
/// `output_offset_elems`.
pub(crate) fn launch_wiener_at(
    client: &GpuClient,
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    neighbour_slots: &[u32],
    output_offset_elems: u32,
    bindings: WienerBindings<'_>,
) -> Result<(), GpuError> {
    launch_wiener_filter(
        client,
        geom,
        preset,
        centre_slot,
        neighbour_slots,
        WienerFilterBindings {
            frames: bindings.frames,
            subpixel_mv: bindings.subpixel_mv,
            confidence: bindings.confidence,
            filtered_blocks: bindings.filtered_blocks,
        },
    )?;

    let has_active = neighbour_slots
        .iter()
        .take(geom.neighbours as usize)
        .any(|&slot| slot != u32::MAX);

    launch_wiener_overlap_at(
        client,
        geom,
        centre_slot,
        has_active,
        output_offset_elems,
        WienerOverlapBindings {
            frames: bindings.frames,
            filtered_blocks: bindings.filtered_blocks,
            output: bindings.output,
        },
    )
}

/// Dispatches [NL4D_WIENER_FILTER_SUB] (or fallback) followed by [NL4D_WIENER_OVERLAP] writing at
/// element offset 0.
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn launch_wiener(
    client: &GpuClient,
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    neighbour_slots: &[u32],
    bindings: WienerBindings<'_>,
) -> Result<(), GpuError> {
    launch_wiener_at(client, geom, preset, centre_slot, neighbour_slots, 0, bindings)
}
