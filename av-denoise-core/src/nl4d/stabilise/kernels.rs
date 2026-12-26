use bytemuck::{Pod, Zeroable};

use super::{StabilisePreset, StabilizeSmoothing};
use crate::gpu::shader_index::NL4D_STABILISE_FIR;
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::motion::spec_values;
use crate::noise::check_bytes;

/// Workgroup side for [NL4D_STABILISE_FIR].
const FIR_TILE: u32 = 16;

const FIR_SLOTS: u32 = 5;

/// Maximum supported neighbour count (`2 * MAX_TEMPORAL_RADIUS`).
pub(crate) const MAX_NEIGHBOURS: u32 = 16;

const _: () = assert!(
    NL4D_STABILISE_FIR.workgroup[0] == FIR_TILE && NL4D_STABILISE_FIR.workgroup[1] == FIR_TILE,
    "nl4d_stabilise_fir runs a 16x16 workgroup"
);
const _: () = assert!(
    NL4D_STABILISE_FIR.binding_slots() == FIR_SLOTS,
    "nl4d_stabilise_fir binds five storage buffers"
);
const _: () = assert!(
    NL4D_STABILISE_FIR.push_bytes as usize == std::mem::size_of::<StabiliseFirPush>(),
    "StabiliseFirPush byte layout must match compiled shader"
);
const _: () = assert!(
    !NL4D_STABILISE_FIR.needs_f16,
    "nl4d_stabilise_fir must not require f16 support"
);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StabiliseFirPush {
    centre_slot: u32,
    max_blend: f32,
    detail_min_weight: f32,
    th_mad: f32,
    conf_floor: f32,
    w_pixel_hi_ratio: f32,
    conf_full_weight: f32,
}

/// Plane, block grid, and ring geometry for [launch_stabilise_fir].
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
pub(crate) struct StabiliseFirBindings<'a> {
    pub frames: BufferRange<'a>,
    pub subpixel_mv: BufferRange<'a>,
    pub confidence: BufferRange<'a>,
    pub neighbour_slots: BufferRange<'a>,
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

/// Dispatches [NL4D_STABILISE_FIR] to apply symmetric multi-frame Flow-FIR temporal stabilisation.
pub(crate) fn launch_stabilise_fir(
    client: &GpuClient,
    geom: &StabiliseFirGeometry,
    preset: StabilisePreset,
    smoothing: StabilizeSmoothing,
    sigma_est: f32,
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
    let resolved = preset.resolve(smoothing, sigma_est);
    let push = StabiliseFirPush {
        centre_slot,
        max_blend: resolved.max_blend,
        detail_min_weight: resolved.detail_min_weight,
        th_mad: resolved.th_mad,
        conf_floor: resolved.conf_floor,
        w_pixel_hi_ratio: resolved.w_pixel_hi_ratio,
        conf_full_weight: resolved.conf_full_weight,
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
