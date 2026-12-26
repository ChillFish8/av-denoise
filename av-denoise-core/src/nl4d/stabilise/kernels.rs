use bytemuck::{Pod, Zeroable};

use super::StabilisePreset;
use crate::gpu::shader_index::{NL4D_STABILISE_FIR, NL4D_STABILISE_IIR};
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::motion::spec_values;
use crate::noise::check_bytes;

/// Workgroup side for [NL4D_STABILISE_IIR].
const IIR_TILE: u32 = 16;

const IIR_SLOTS: u32 = 6;

/// Workgroup side for [NL4D_STABILISE_FIR].
const FIR_TILE: u32 = 16;

const FIR_SLOTS: u32 = 5;

const FIR_PUSH_BYTES: u32 = 20;

const _: () = assert!(
    NL4D_STABILISE_IIR.workgroup[0] == IIR_TILE && NL4D_STABILISE_IIR.workgroup[1] == IIR_TILE,
    "nl4d_stabilise_iir runs a 16x16 workgroup"
);
const _: () = assert!(
    NL4D_STABILISE_IIR.binding_slots() == IIR_SLOTS,
    "nl4d_stabilise_iir binds six storage buffers"
);
const _: () = assert!(
    NL4D_STABILISE_IIR.push_bytes as usize == std::mem::size_of::<StabiliseIirPush>(),
    "StabiliseIirPush byte layout must match compiled shader"
);
const _: () = assert!(
    !NL4D_STABILISE_IIR.needs_f16,
    "nl4d_stabilise_iir must not require f16 support"
);

const _: () = assert!(
    NL4D_STABILISE_FIR.workgroup[0] == FIR_TILE && NL4D_STABILISE_FIR.workgroup[1] == FIR_TILE,
    "nl4d_stabilise_fir runs a 16x16 workgroup"
);
const _: () = assert!(
    NL4D_STABILISE_FIR.binding_slots() == FIR_SLOTS,
    "nl4d_stabilise_fir binds five storage buffers"
);
const _: () = assert!(
    NL4D_STABILISE_FIR.push_bytes == FIR_PUSH_BYTES,
    "nl4d_stabilise_fir push constants must be 20 bytes"
);
const _: () = assert!(
    !NL4D_STABILISE_FIR.needs_f16,
    "nl4d_stabilise_fir must not require f16 support"
);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StabiliseIirPush {
    alpha_max: f32,
    detail_min_weight: f32,
    th_mad: f32,
    conf_floor: f32,
    has_history: u32,
}

/// Plane and fine-block grid geometry for [launch_stabilise_iir].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct StabiliseIirGeometry {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
}

/// Buffer bindings for [launch_stabilise_iir].
pub(crate) struct StabiliseIirBindings<'a> {
    pub denoised: BufferRange<'a>,
    pub history: BufferRange<'a>,
    pub backward_flow: BufferRange<'a>,
    pub confidence: BufferRange<'a>,
    pub pair_flags: BufferRange<'a>,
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

/// Dispatches [NL4D_STABILISE_IIR] to apply single-pass 1-step recursive temporal stabilisation.
pub(crate) fn launch_stabilise_iir(
    client: &GpuClient,
    geom: &StabiliseIirGeometry,
    preset: StabilisePreset,
    sigma_est: f32,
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
        th_mad: preset.resolve_th_mad(sigma_est),
        conf_floor: preset.conf_floor,
        has_history: u32::from(has_history),
    };
    let groups = [geom.width.div_ceil(IIR_TILE), geom.height.div_ceil(IIR_TILE), 1];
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

#[cfg(test)]
pub(crate) const MAX_NEIGHBOURS: u32 = 16;

#[cfg(test)]
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StabiliseFirPush {
    centre_slot: u32,
    max_blend: f32,
    detail_min_weight: f32,
    th_mad: f32,
    conf_floor: f32,
}

#[cfg(test)]
const _: () = assert!(
    NL4D_STABILISE_FIR.push_bytes as usize == std::mem::size_of::<StabiliseFirPush>(),
    "StabiliseFirPush byte layout must match compiled shader"
);

/// Plane, block grid, and ring geometry for [launch_stabilise_fir].
#[cfg(test)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct StabiliseFirGeometry {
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

/// Buffer bindings for [launch_stabilise_fir].
#[cfg(test)]
pub(crate) struct StabiliseFirBindings<'a> {
    pub frames: BufferRange<'a>,
    pub subpixel_mv: BufferRange<'a>,
    pub confidence: BufferRange<'a>,
    pub neighbour_slots: BufferRange<'a>,
    pub output: BufferRange<'a>,
}

/// Resolved push-constant weights for [launch_stabilise_fir] tests.
#[cfg(test)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct FirPushValues {
    pub max_blend: f32,
    pub detail_min_weight: f32,
    pub th_mad: f32,
    pub conf_floor: f32,
}

/// Dispatches [NL4D_STABILISE_FIR] to apply symmetric multi-frame Flow-FIR temporal stabilisation.
#[cfg(test)]
pub(crate) fn launch_stabilise_fir(
    client: &GpuClient,
    geom: &StabiliseFirGeometry,
    values: FirPushValues,
    centre_slot: u32,
    bindings: StabiliseFirBindings<'_>,
) -> Result<(), GpuError> {
    let kernel = &NL4D_STABILISE_FIR;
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
    check_bytes(kernel.name, "frames ring bytes", ring_bytes, bindings.frames)?;
    check_bytes(kernel.name, "output bytes", frame_bytes, bindings.output)?;

    if geom.neighbours > 0 {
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
        let slots_bytes = u64::from(geom.neighbours) * WORD_BYTES;
        check_bytes(kernel.name, "subpixel_mv bytes", mv_bytes, bindings.subpixel_mv)?;
        check_bytes(kernel.name, "confidence bytes", conf_bytes, bindings.confidence)?;
        check_bytes(
            kernel.name,
            "neighbour_slots bytes",
            slots_bytes,
            bindings.neighbour_slots,
        )?;
    } else {
        check_bytes(kernel.name, "subpixel_mv bytes", WORD_BYTES, bindings.subpixel_mv)?;
        check_bytes(kernel.name, "confidence bytes", WORD_BYTES, bindings.confidence)?;
        check_bytes(
            kernel.name,
            "neighbour_slots bytes",
            WORD_BYTES,
            bindings.neighbour_slots,
        )?;
    }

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
    let push = StabiliseFirPush {
        centre_slot,
        max_blend: values.max_blend,
        detail_min_weight: values.detail_min_weight,
        th_mad: values.th_mad,
        conf_floor: values.conf_floor,
    };
    let groups = [geom.width.div_ceil(FIR_TILE), geom.height.div_ceil(FIR_TILE), 1];
    let binding_slice = [
        bindings.frames,
        bindings.subpixel_mv,
        bindings.confidence,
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
