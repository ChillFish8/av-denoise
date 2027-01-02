use bytemuck::{Pod, Zeroable};

use super::{StabilisePreset, StabilizeSmoothing};
use crate::gpu::shader_index::{NL4D_STABILISE_BLEND, NL4D_STABILISE_WEIGHTS};
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::motion::spec_values;
use crate::noise::check_bytes;

/// Workgroup side for [NL4D_STABILISE_WEIGHTS].
const WEIGHTS_BLOCK: u32 = 8;

/// Workgroup side for [NL4D_STABILISE_BLEND].
const BLEND_TILE: u32 = 16;

const WEIGHTS_SLOTS: u32 = 4;
const BLEND_SLOTS: u32 = 4;
const SPEC_COUNT: usize = 8;

/// Maximum supported neighbour count (`2 * MAX_TEMPORAL_RADIUS`).
pub(crate) const MAX_NEIGHBOURS: u32 = 16;

/// Exclusive upper bound on ring frames (`0xFF` is reserved as the inactive sentinel).
pub(crate) const MAX_RING_FRAMES: u32 = 255;

const _: () = assert!(MAX_NEIGHBOURS <= 16);

const _: () = assert!(
    NL4D_STABILISE_WEIGHTS.workgroup[0] == WEIGHTS_BLOCK
        && NL4D_STABILISE_WEIGHTS.workgroup[1] == WEIGHTS_BLOCK
        && NL4D_STABILISE_WEIGHTS.workgroup[2] == 1,
    "nl4d_stabilise_weights runs an 8x8x1 workgroup"
);
const _: () = assert!(
    NL4D_STABILISE_WEIGHTS.binding_slots() == WEIGHTS_SLOTS,
    "nl4d_stabilise_weights binds four storage buffers"
);
const _: () = assert!(
    NL4D_STABILISE_WEIGHTS.spec_ids.len() == SPEC_COUNT,
    "nl4d_stabilise_weights retains all eight spec constants"
);
const _: () = assert!(
    NL4D_STABILISE_WEIGHTS.push_bytes as usize == std::mem::size_of::<StabiliseWeightsPush>(),
    "StabiliseWeightsPush byte layout must match compiled shader"
);
const _: () = assert!(
    !NL4D_STABILISE_WEIGHTS.needs_f16,
    "nl4d_stabilise_weights must not require f16 support"
);

const _: () = assert!(
    NL4D_STABILISE_BLEND.workgroup[0] == BLEND_TILE
        && NL4D_STABILISE_BLEND.workgroup[1] == BLEND_TILE
        && NL4D_STABILISE_BLEND.workgroup[2] == 1,
    "nl4d_stabilise_blend runs a 16x16x1 workgroup"
);
const _: () = assert!(
    NL4D_STABILISE_BLEND.binding_slots() == BLEND_SLOTS,
    "nl4d_stabilise_blend binds four storage buffers"
);
const _: () = assert!(
    NL4D_STABILISE_BLEND.spec_ids.len() == SPEC_COUNT,
    "nl4d_stabilise_blend retains all eight spec constants"
);
const _: () = assert!(
    NL4D_STABILISE_BLEND.push_bytes as usize == std::mem::size_of::<StabiliseBlendPush>(),
    "StabiliseBlendPush byte layout must match compiled shader"
);
const _: () = assert!(
    !NL4D_STABILISE_BLEND.needs_f16,
    "nl4d_stabilise_blend must not require f16 support"
);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StabiliseWeightsPush {
    centre_slot: u32,
    th_mad: f32,
    max_blend: f32,
    neighbour_slots_packed: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StabiliseBlendPush {
    centre_slot: u32,
    neighbour_slots_packed: [u32; 4],
}

/// Packs up to 16 neighbour ring slot indices into four `u32` push-constant words.
///
/// Active slots (`0..255`) are stored as `u8`; inactive slots (`u32::MAX`) and trailing lanes are
/// encoded as `0xFF`.
pub(crate) fn pack_neighbour_slots(slots: &[u32]) -> [u32; 4] {
    let mut packed = [u32::MAX; 4];

    for (idx, &slot) in slots.iter().take(MAX_NEIGHBOURS as usize).enumerate() {
        if slot != u32::MAX {
            debug_assert!(
                slot < MAX_RING_FRAMES,
                "ring slot {slot} exceeds u8 push-constant limit"
            );
            let word = idx >> 2;
            let shift = (idx & 3) * 8;
            packed[word] = (packed[word] & !(0xFF << shift)) | ((slot & 0xFF) << shift);
        }
    }

    packed
}

/// Plane, block grid, and ring geometry for temporal stabilisation passes.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct StabiliseGeometry {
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

/// Buffer bindings for [launch_stabilise_weights].
pub(crate) struct StabiliseWeightsBindings<'a> {
    pub frames: BufferRange<'a>,
    pub subpixel_mv: BufferRange<'a>,
    pub confidence: BufferRange<'a>,
    pub block_weights: BufferRange<'a>,
}

/// Buffer bindings for [launch_stabilise_blend].
pub(crate) struct StabiliseBlendBindings<'a> {
    pub frames: BufferRange<'a>,
    pub subpixel_mv: BufferRange<'a>,
    pub block_weights: BufferRange<'a>,
    pub output: BufferRange<'a>,
}

/// Buffer bindings for combined [launch_stabilise].
pub(crate) struct StabiliseBindings<'a> {
    pub frames: BufferRange<'a>,
    pub subpixel_mv: BufferRange<'a>,
    pub confidence: BufferRange<'a>,
    pub block_weights: BufferRange<'a>,
    pub output: BufferRange<'a>,
}

struct CommonBufferBytes {
    frame_bytes: u64,
    ring_bytes: u64,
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
    geom: &StabiliseGeometry,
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

    Ok(CommonBufferBytes {
        frame_bytes,
        ring_bytes,
        mv_bytes,
        conf_bytes,
    })
}

fn validate_and_pack_slots(
    kernel: &KernelEntry,
    geom: &StabiliseGeometry,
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

fn stabilise_spec_values(kernel: &KernelEntry, geom: &StabiliseGeometry) -> Vec<u32> {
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

/// Dispatches [NL4D_STABILISE_WEIGHTS] to compute normalized L1-MAD block weights.
#[expect(
    clippy::too_many_arguments,
    reason = "takes GPU client, geometry, preset, smoothing, sigma, slot indices, and bindings"
)]
pub(crate) fn launch_stabilise_weights(
    client: &GpuClient,
    geom: &StabiliseGeometry,
    preset: StabilisePreset,
    smoothing: StabilizeSmoothing,
    scene_sigma: f32,
    centre_slot: u32,
    neighbour_slots: &[u32],
    bindings: StabiliseWeightsBindings<'_>,
) -> Result<(), GpuError> {
    let kernel = &NL4D_STABILISE_WEIGHTS;
    let sizes = validate_common_geometry(kernel, geom, centre_slot)?;
    let neighbour_slots_packed = validate_and_pack_slots(kernel, geom, neighbour_slots)?;

    check_bytes(
        kernel.name,
        "frames ring bytes",
        sizes.ring_bytes,
        bindings.frames,
    )?;
    check_bytes(
        kernel.name,
        "subpixel_mv bytes",
        sizes.mv_bytes,
        bindings.subpixel_mv,
    )?;
    check_bytes(
        kernel.name,
        "confidence bytes",
        sizes.conf_bytes,
        bindings.confidence,
    )?;
    check_bytes(
        kernel.name,
        "block_weights bytes",
        sizes.conf_bytes,
        bindings.block_weights,
    )?;

    let spec = stabilise_spec_values(kernel, geom);
    let resolved = preset.resolve_with_sigma(smoothing, scene_sigma);
    let push = StabiliseWeightsPush {
        centre_slot,
        th_mad: resolved.th_mad,
        max_blend: resolved.max_blend,
        neighbour_slots_packed,
    };
    let groups = [geom.blocks_x, geom.blocks_y, 1];
    let binding_slice = [
        bindings.frames,
        bindings.subpixel_mv,
        bindings.confidence,
        bindings.block_weights,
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

/// Dispatches [NL4D_STABILISE_BLEND] to reconstruct stabilised pixels via overlap-add.
pub(crate) fn launch_stabilise_blend(
    client: &GpuClient,
    geom: &StabiliseGeometry,
    centre_slot: u32,
    neighbour_slots: &[u32],
    bindings: StabiliseBlendBindings<'_>,
) -> Result<(), GpuError> {
    let kernel = &NL4D_STABILISE_BLEND;
    let sizes = validate_common_geometry(kernel, geom, centre_slot)?;
    let neighbour_slots_packed = validate_and_pack_slots(kernel, geom, neighbour_slots)?;

    check_bytes(
        kernel.name,
        "frames ring bytes",
        sizes.ring_bytes,
        bindings.frames,
    )?;
    check_bytes(
        kernel.name,
        "subpixel_mv bytes",
        sizes.mv_bytes,
        bindings.subpixel_mv,
    )?;
    check_bytes(
        kernel.name,
        "block_weights bytes",
        sizes.conf_bytes,
        bindings.block_weights,
    )?;
    check_bytes(kernel.name, "output bytes", sizes.frame_bytes, bindings.output)?;

    let spec = stabilise_spec_values(kernel, geom);
    let push = StabiliseBlendPush {
        centre_slot,
        neighbour_slots_packed,
    };
    let groups = [
        geom.width.div_ceil(BLEND_TILE),
        geom.height.div_ceil(BLEND_TILE),
        1,
    ];
    let binding_slice = [
        bindings.frames,
        bindings.subpixel_mv,
        bindings.block_weights,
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

/// Dispatches [NL4D_STABILISE_WEIGHTS] followed by [NL4D_STABILISE_BLEND].
#[expect(
    clippy::too_many_arguments,
    reason = "takes GPU client, geometry, preset, smoothing, sigma, slot indices, and bindings"
)]
pub(crate) fn launch_stabilise(
    client: &GpuClient,
    geom: &StabiliseGeometry,
    preset: StabilisePreset,
    smoothing: StabilizeSmoothing,
    scene_sigma: f32,
    centre_slot: u32,
    neighbour_slots: &[u32],
    bindings: StabiliseBindings<'_>,
) -> Result<(), GpuError> {
    launch_stabilise_weights(
        client,
        geom,
        preset,
        smoothing,
        scene_sigma,
        centre_slot,
        neighbour_slots,
        StabiliseWeightsBindings {
            frames: bindings.frames,
            subpixel_mv: bindings.subpixel_mv,
            confidence: bindings.confidence,
            block_weights: bindings.block_weights,
        },
    )?;

    launch_stabilise_blend(
        client,
        geom,
        centre_slot,
        neighbour_slots,
        StabiliseBlendBindings {
            frames: bindings.frames,
            subpixel_mv: bindings.subpixel_mv,
            block_weights: bindings.block_weights,
            output: bindings.output,
        },
    )
}
