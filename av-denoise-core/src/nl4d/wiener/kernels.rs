use bytemuck::{Pod, Zeroable};

use super::WienerPreset;
use crate::gpu::shader_index::{NL4D_WIENER_FILTER, NL4D_WIENER_OVERLAP};
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::motion::spec_values;
use crate::noise::check_bytes;

/// Workgroup side for [NL4D_WIENER_FILTER].
const FILTER_BLOCK: u32 = 8;

/// Workgroup side for [NL4D_WIENER_OVERLAP].
const OVERLAP_TILE: u32 = 16;

const FILTER_SLOTS: u32 = 5;
const OVERLAP_SLOTS: u32 = 4;
const FILTER_SPEC_COUNT: usize = 8;
const OVERLAP_SPEC_COUNT: usize = 6;

/// Pixels per 8x8 block.
pub(crate) const BLOCK_PIXELS: u64 = 64;

/// Maximum supported neighbour count (`2 * MAX_TEMPORAL_RADIUS`).
pub(crate) const MAX_NEIGHBOURS: u32 = 16;

const _: () = assert!(
    NL4D_WIENER_FILTER.workgroup[0] == FILTER_BLOCK
        && NL4D_WIENER_FILTER.workgroup[1] == FILTER_BLOCK
        && NL4D_WIENER_FILTER.workgroup[2] == 1,
    "nl4d_wiener_filter runs an 8x8x1 workgroup"
);
const _: () = assert!(
    NL4D_WIENER_FILTER.binding_slots() == FILTER_SLOTS,
    "nl4d_wiener_filter binds five storage buffers"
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
    NL4D_WIENER_OVERLAP.workgroup[0] == OVERLAP_TILE
        && NL4D_WIENER_OVERLAP.workgroup[1] == OVERLAP_TILE
        && NL4D_WIENER_OVERLAP.workgroup[2] == 1,
    "nl4d_wiener_overlap runs a 16x16x1 workgroup"
);
const _: () = assert!(
    NL4D_WIENER_OVERLAP.binding_slots() == OVERLAP_SLOTS,
    "nl4d_wiener_overlap binds four storage buffers"
);
const _: () = assert!(
    NL4D_WIENER_OVERLAP.spec_ids.len() == OVERLAP_SPEC_COUNT,
    "nl4d_wiener_overlap retains all six spec constants"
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
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WienerOverlapPush {
    centre_slot: u32,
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
    pub neighbour_slots: BufferRange<'a>,
    pub filtered_blocks: BufferRange<'a>,
}

/// Buffer bindings for [launch_wiener_overlap].
pub(crate) struct WienerOverlapBindings<'a> {
    pub frames: BufferRange<'a>,
    pub filtered_blocks: BufferRange<'a>,
    pub neighbour_slots: BufferRange<'a>,
    pub output: BufferRange<'a>,
}

/// Buffer bindings for combined [launch_wiener].
pub(crate) struct WienerBindings<'a> {
    pub frames: BufferRange<'a>,
    pub subpixel_mv: BufferRange<'a>,
    pub confidence: BufferRange<'a>,
    pub neighbour_slots: BufferRange<'a>,
    pub filtered_blocks: BufferRange<'a>,
    pub output: BufferRange<'a>,
}

struct CommonBufferBytes {
    frame_bytes: u64,
    ring_bytes: u64,
    slots_bytes: u64,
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
            slots_bytes: WORD_BYTES,
            filtered_blocks_bytes: WORD_BYTES,
        });
    }

    let blocks = u64::from(geom.blocks_x) * u64::from(geom.blocks_y);
    let slots_bytes = u64::from(geom.neighbours) * WORD_BYTES;
    let filtered_blocks_bytes = blocks * BLOCK_PIXELS * u64::from(geom.channels) * WORD_BYTES;

    Ok(CommonBufferBytes {
        frame_bytes,
        ring_bytes,
        slots_bytes,
        filtered_blocks_bytes,
    })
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
            geom.neighbours,
        ],
    )
}

/// Dispatches [NL4D_WIENER_FILTER] to compute frequency-domain residual Wiener deltas.
pub(crate) fn launch_wiener_filter(
    client: &GpuClient,
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    bindings: WienerFilterBindings<'_>,
) -> Result<(), GpuError> {
    let kernel = &NL4D_WIENER_FILTER;
    let common = validate_common_geometry(kernel, geom, centre_slot)?;
    let strides = validate_filter_strides(kernel, geom)?;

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
        "neighbour_slots bytes",
        common.slots_bytes,
        bindings.neighbour_slots,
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
    };
    let groups = [geom.blocks_x, geom.blocks_y, 1];
    let binding_slice = [
        bindings.frames,
        bindings.subpixel_mv,
        bindings.confidence,
        bindings.neighbour_slots,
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

/// Dispatches [NL4D_WIENER_OVERLAP] to reconstruct Wiener-filtered pixels via overlap-add.
pub(crate) fn launch_wiener_overlap(
    client: &GpuClient,
    geom: &WienerGeometry,
    centre_slot: u32,
    bindings: WienerOverlapBindings<'_>,
) -> Result<(), GpuError> {
    let kernel = &NL4D_WIENER_OVERLAP;
    let common = validate_common_geometry(kernel, geom, centre_slot)?;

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
    check_bytes(
        kernel.name,
        "neighbour_slots bytes",
        common.slots_bytes,
        bindings.neighbour_slots,
    )?;
    check_bytes(kernel.name, "output bytes", common.frame_bytes, bindings.output)?;

    let spec = overlap_spec_values(kernel, geom);
    let push = WienerOverlapPush { centre_slot };
    let groups = [
        geom.width.div_ceil(OVERLAP_TILE),
        geom.height.div_ceil(OVERLAP_TILE),
        1,
    ];
    let binding_slice = [
        bindings.frames,
        bindings.filtered_blocks,
        bindings.neighbour_slots,
        bindings.output,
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

/// Dispatches [NL4D_WIENER_FILTER] followed by [NL4D_WIENER_OVERLAP].
pub(crate) fn launch_wiener(
    client: &GpuClient,
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    bindings: WienerBindings<'_>,
) -> Result<(), GpuError> {
    launch_wiener_filter(
        client,
        geom,
        preset,
        centre_slot,
        WienerFilterBindings {
            frames: bindings.frames,
            subpixel_mv: bindings.subpixel_mv,
            confidence: bindings.confidence,
            neighbour_slots: bindings.neighbour_slots,
            filtered_blocks: bindings.filtered_blocks,
        },
    )?;

    launch_wiener_overlap(
        client,
        geom,
        centre_slot,
        WienerOverlapBindings {
            frames: bindings.frames,
            filtered_blocks: bindings.filtered_blocks,
            neighbour_slots: bindings.neighbour_slots,
            output: bindings.output,
        },
    )
}
