use bytemuck::{Pod, Zeroable};

use super::{StabiliseIirPreset, StabilisePreset};
use crate::gpu::shader_index::{NL4D_STABILISE_BLEND, NL4D_STABILISE_IIR, NL4D_STABILISE_WEIGHTS};
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::motion::{check_frame_slot, spec_values};
use crate::noise::check_bytes;

/// Workgroup side for [NL4D_STABILISE_WEIGHTS].
const WEIGHTS_TILE: u32 = 8;

/// Workgroup side for [NL4D_STABILISE_BLEND] and [NL4D_STABILISE_IIR].
const BLEND_TILE: u32 = 16;

/// Maximum number of temporal neighbours supported by the stabilisation shaders (`2 * 8`).
pub(crate) const MAX_NEIGHBOURS: u32 = 16;

const WEIGHTS_SLOTS: u32 = 5;
const BLEND_SLOTS: u32 = 5;
const IIR_SLOTS: u32 = 6;

const _: () = assert!(
    NL4D_STABILISE_WEIGHTS.workgroup[0] == WEIGHTS_TILE
        && NL4D_STABILISE_WEIGHTS.workgroup[1] == WEIGHTS_TILE,
    "nl4d_stabilise_weights runs an 8x8 workgroup"
);
const _: () = assert!(
    NL4D_STABILISE_WEIGHTS.binding_slots() == WEIGHTS_SLOTS,
    "nl4d_stabilise_weights binds five storage buffers"
);
const _: () = assert!(
    NL4D_STABILISE_BLEND.workgroup[0] == BLEND_TILE && NL4D_STABILISE_BLEND.workgroup[1] == BLEND_TILE,
    "nl4d_stabilise_blend runs a 16x16 workgroup"
);
const _: () = assert!(
    NL4D_STABILISE_BLEND.binding_slots() == BLEND_SLOTS,
    "nl4d_stabilise_blend binds five storage buffers"
);
const _: () = assert!(
    NL4D_STABILISE_IIR.workgroup[0] == BLEND_TILE && NL4D_STABILISE_IIR.workgroup[1] == BLEND_TILE,
    "nl4d_stabilise_iir runs a 16x16 workgroup"
);
const _: () = assert!(
    NL4D_STABILISE_IIR.binding_slots() == IIR_SLOTS,
    "nl4d_stabilise_iir binds six storage buffers"
);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StabiliseIirPush {
    alpha_max: f32,
    detail_min_weight: f32,
    tau_pix: f32,
    conf_floor: f32,
    has_history: u32,
}

/// Plane and fine-block grid geometry for [launch_stabilise_iir].
#[cfg_attr(not(test), expect(dead_code, reason = "wired into Stabiliser in Task 2"))]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct StabiliseIirGeometry {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
}

/// Buffer bindings for [launch_stabilise_iir].
#[cfg_attr(not(test), expect(dead_code, reason = "wired into Stabiliser in Task 2"))]
pub(crate) struct StabiliseIirBindings<'a> {
    pub denoised: BufferRange<'a>,
    pub history: BufferRange<'a>,
    pub backward_flow: BufferRange<'a>,
    pub confidence: BufferRange<'a>,
    pub pair_flags: BufferRange<'a>,
    pub output: BufferRange<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StabiliseWeightsPush {
    centre_slot: u32,
    th_mad: f32,
    max_blend: f32,
    conf_floor: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StabiliseBlendPush {
    centre_slot: u32,
}

/// Plane, block-grid, and ring geometry shared by the stabilisation kernels.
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
    pub neighbour_slots: BufferRange<'a>,
    pub block_weights: BufferRange<'a>,
}

/// Buffer bindings for [launch_stabilise_blend].
pub(crate) struct StabiliseBlendBindings<'a> {
    pub frames: BufferRange<'a>,
    pub subpixel_mv: BufferRange<'a>,
    pub neighbour_slots: BufferRange<'a>,
    pub block_weights: BufferRange<'a>,
    pub output: BufferRange<'a>,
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

fn check_at_most(kernel: &KernelEntry, what: &'static str, value: u32, most: u32) -> Result<(), GpuError> {
    if value <= most {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what,
        expected: most as usize,
        got: value as usize,
    })
}

fn check_geometry(
    kernel: &KernelEntry,
    geom: &StabiliseGeometry,
    centre_slot: u32,
    check_conf: bool,
) -> Result<u64, GpuError> {
    check_channels(kernel, geom.channels)?;
    check_at_least(kernel, "frame width", geom.width, 1)?;
    check_at_least(kernel, "frame height", geom.height, 1)?;
    check_at_least(kernel, "blocks_x", geom.blocks_x, 1)?;
    check_at_least(kernel, "blocks_y", geom.blocks_y, 1)?;
    check_at_most(kernel, "neighbours", geom.neighbours, MAX_NEIGHBOURS)?;
    check_frame_slot(kernel, centre_slot, geom.ring_frames)?;

    let blocks = u64::from(geom.blocks_x) * u64::from(geom.blocks_y);
    if geom.neighbours > 0 {
        check_at_least(kernel, "motion field stride", geom.mv_stride, 2 * blocks as u32)?;
        if check_conf {
            check_at_least(kernel, "confidence stride", geom.conf_stride, blocks as u32)?;
        }
    }

    Ok(blocks)
}

/// Dispatches [NL4D_STABILISE_WEIGHTS] to compute normalized per-block, per-neighbour weights.
pub(crate) fn launch_stabilise_weights(
    client: &GpuClient,
    geom: &StabiliseGeometry,
    preset: StabilisePreset,
    centre_slot: u32,
    bindings: StabiliseWeightsBindings<'_>,
) -> Result<(), GpuError> {
    let kernel = &NL4D_STABILISE_WEIGHTS;
    let blocks = check_geometry(kernel, geom, centre_slot, true)?;

    let frame_elems = u64::from(geom.width) * u64::from(geom.height) * u64::from(geom.channels);
    let frames_bytes = u64::from(geom.ring_frames) * frame_elems * WORD_BYTES;
    let mv_bytes = u64::from(geom.neighbours) * u64::from(geom.mv_stride) * WORD_BYTES;
    let conf_bytes = u64::from(geom.neighbours) * u64::from(geom.conf_stride) * WORD_BYTES;
    let slots_bytes = u64::from(geom.neighbours) * WORD_BYTES;
    let weights_bytes = u64::from(geom.neighbours) * blocks * WORD_BYTES;

    check_bytes(kernel.name, "frames ring bytes", frames_bytes, bindings.frames)?;
    check_bytes(kernel.name, "subpixel mv bytes", mv_bytes, bindings.subpixel_mv)?;
    check_bytes(kernel.name, "confidence bytes", conf_bytes, bindings.confidence)?;
    check_bytes(
        kernel.name,
        "neighbour slots bytes",
        slots_bytes,
        bindings.neighbour_slots,
    )?;
    check_bytes(
        kernel.name,
        "block weights bytes",
        weights_bytes,
        bindings.block_weights,
    )?;

    let spec = spec_values(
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
    );
    let push = StabiliseWeightsPush {
        centre_slot,
        th_mad: preset.th_mad,
        max_blend: preset.max_blend,
        conf_floor: preset.conf_floor,
    };
    let groups = [
        geom.blocks_x.div_ceil(WEIGHTS_TILE),
        geom.blocks_y.div_ceil(WEIGHTS_TILE),
        1,
    ];
    let binding_slice = [
        bindings.frames,
        bindings.subpixel_mv,
        bindings.confidence,
        bindings.neighbour_slots,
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

/// Dispatches [NL4D_STABILISE_BLEND] to blend the centre frame with its motion-compensated
/// neighbours using overlapped raised-sine windows.
pub(crate) fn launch_stabilise_blend(
    client: &GpuClient,
    geom: &StabiliseGeometry,
    centre_slot: u32,
    bindings: StabiliseBlendBindings<'_>,
) -> Result<(), GpuError> {
    let kernel = &NL4D_STABILISE_BLEND;
    let blocks = check_geometry(kernel, geom, centre_slot, false)?;

    let frame_elems = u64::from(geom.width) * u64::from(geom.height) * u64::from(geom.channels);
    let frames_bytes = u64::from(geom.ring_frames) * frame_elems * WORD_BYTES;
    let mv_bytes = u64::from(geom.neighbours) * u64::from(geom.mv_stride) * WORD_BYTES;
    let slots_bytes = u64::from(geom.neighbours) * WORD_BYTES;
    let weights_bytes = u64::from(geom.neighbours) * blocks * WORD_BYTES;
    let output_bytes = frame_elems * WORD_BYTES;

    check_bytes(kernel.name, "frames ring bytes", frames_bytes, bindings.frames)?;
    check_bytes(kernel.name, "subpixel mv bytes", mv_bytes, bindings.subpixel_mv)?;
    check_bytes(
        kernel.name,
        "neighbour slots bytes",
        slots_bytes,
        bindings.neighbour_slots,
    )?;
    check_bytes(
        kernel.name,
        "block weights bytes",
        weights_bytes,
        bindings.block_weights,
    )?;
    check_bytes(kernel.name, "output bytes", output_bytes, bindings.output)?;

    let spec = spec_values(
        kernel,
        &[
            geom.width,
            geom.height,
            geom.channels,
            geom.blocks_x,
            geom.blocks_y,
            geom.neighbours,
            geom.mv_stride,
        ],
    );
    let push = StabiliseBlendPush { centre_slot };
    let groups = [
        geom.width.div_ceil(BLEND_TILE),
        geom.height.div_ceil(BLEND_TILE),
        1,
    ];
    let binding_slice = [
        bindings.frames,
        bindings.subpixel_mv,
        bindings.neighbour_slots,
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

/// Dispatches [NL4D_STABILISE_IIR] to apply single-pass 1-step recursive temporal stabilisation.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into Stabiliser in Task 2"))]
pub(crate) fn launch_stabilise_iir(
    client: &GpuClient,
    geom: &StabiliseIirGeometry,
    preset: StabiliseIirPreset,
    has_history: bool,
    bindings: StabiliseIirBindings<'_>,
) -> Result<(), GpuError> {
    let kernel = &NL4D_STABILISE_IIR;
    check_channels(kernel, geom.channels)?;
    check_at_least(kernel, "frame width", geom.width, 1)?;
    check_at_least(kernel, "frame height", geom.height, 1)?;
    check_at_least(kernel, "blocks_x", geom.blocks_x, 1)?;
    check_at_least(kernel, "blocks_y", geom.blocks_y, 1)?;

    let frame_bytes = u64::from(geom.width) * u64::from(geom.height) * u64::from(geom.channels) * WORD_BYTES;
    let blocks = u64::from(geom.blocks_x) * u64::from(geom.blocks_y);
    let flow_bytes = blocks * 2 * WORD_BYTES;
    let conf_bytes = blocks * WORD_BYTES;

    check_bytes(kernel.name, "denoised bytes", frame_bytes, bindings.denoised)?;
    check_bytes(kernel.name, "history bytes", frame_bytes, bindings.history)?;
    check_bytes(
        kernel.name,
        "backward flow bytes",
        flow_bytes,
        bindings.backward_flow,
    )?;
    check_bytes(kernel.name, "confidence bytes", conf_bytes, bindings.confidence)?;
    check_bytes(kernel.name, "pair flags bytes", WORD_BYTES, bindings.pair_flags)?;
    check_bytes(kernel.name, "output bytes", frame_bytes, bindings.output)?;

    let spec = spec_values(
        kernel,
        &[
            geom.width,
            geom.height,
            geom.channels,
            geom.blocks_x,
            geom.blocks_y,
        ],
    );
    let push = StabiliseIirPush {
        alpha_max: preset.alpha_max,
        detail_min_weight: preset.detail_min_weight,
        tau_pix: preset.tau_pix,
        conf_floor: preset.conf_floor,
        has_history: u32::from(has_history),
    };
    let groups = [
        geom.width.div_ceil(BLEND_TILE),
        geom.height.div_ceil(BLEND_TILE),
        1,
    ];
    let binding_slice = [
        bindings.denoised,
        bindings.history,
        bindings.backward_flow,
        bindings.confidence,
        bindings.pair_flags,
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
