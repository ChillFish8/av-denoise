use bytemuck::{Pod, Zeroable};

use super::guide::{GuideFrame, GuideLayout};
use super::params::FlowParams;
use super::repeat::{IndirectSlot, RepeatScratch};
use crate::gpu::shader_index::{
    FLOW_IC_SUBPIXEL,
    FLOW_IC_SUBPIXEL_SUB16_B8,
    FLOW_IC_SUBPIXEL_SUB16_B16,
    FLOW_IC_SUBPIXEL_SUB32_B4,
    FLOW_IC_SUBPIXEL_SUB32_B8,
};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, IndirectLaunch, KernelEntry, Launch};
use crate::tune::sites::FlowIcSubpixelCandidate;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct IcSubpixelPush {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) l1_width: u32,
    pub(crate) l1_height: u32,
    pub(crate) dir_stride_words: u32,
    pub(crate) ic_iters: u32,
    pub(crate) ic_min_active_trits: u32,
    pub(crate) ic_beta: f32,
}

const _: () = assert!(size_of::<IcSubpixelPush>() == FLOW_IC_SUBPIXEL.push_bytes as usize);
const _: () = assert!(size_of::<IcSubpixelPush>() == FLOW_IC_SUBPIXEL_SUB32_B4.push_bytes as usize);
const _: () = assert!(size_of::<IcSubpixelPush>() == FLOW_IC_SUBPIXEL_SUB32_B8.push_bytes as usize);
const _: () = assert!(size_of::<IcSubpixelPush>() == FLOW_IC_SUBPIXEL_SUB16_B8.push_bytes as usize);
const _: () = assert!(size_of::<IcSubpixelPush>() == FLOW_IC_SUBPIXEL_SUB16_B16.push_bytes as usize);
const _: () = assert!(FLOW_IC_SUBPIXEL.binding_slots() == 9);
const _: () = assert!(FLOW_IC_SUBPIXEL_SUB32_B4.binding_slots() == 9);
const _: () = assert!(FLOW_IC_SUBPIXEL_SUB32_B8.binding_slots() == 9);
const _: () = assert!(FLOW_IC_SUBPIXEL_SUB16_B8.binding_slots() == 9);
const _: () = assert!(FLOW_IC_SUBPIXEL_SUB16_B16.binding_slots() == 9);
const _: () = assert!(FLOW_IC_SUBPIXEL.workgroup[0] == 64);

/// Returns the shader entry corresponding to `candidate`.
pub(crate) fn ic_subpixel_kernel(candidate: FlowIcSubpixelCandidate) -> &'static KernelEntry {
    match candidate {
        FlowIcSubpixelCandidate::Wg64Tiled => &FLOW_IC_SUBPIXEL,
        FlowIcSubpixelCandidate::Sub32B4 => &FLOW_IC_SUBPIXEL_SUB32_B4,
        FlowIcSubpixelCandidate::Sub32B8 => &FLOW_IC_SUBPIXEL_SUB32_B8,
        FlowIcSubpixelCandidate::Sub16B8 => &FLOW_IC_SUBPIXEL_SUB16_B8,
        FlowIcSubpixelCandidate::Sub16B16 => &FLOW_IC_SUBPIXEL_SUB16_B16,
    }
}

fn ic_subpixel_push(layout: &GuideLayout, dir_stride_words: u32, params: &FlowParams) -> IcSubpixelPush {
    let l1 = layout.l1();

    IcSubpixelPush {
        width: layout.width,
        height: layout.height,
        l1_width: l1.width,
        l1_height: l1.height,
        dir_stride_words,
        ic_iters: params.ic_iters,
        ic_min_active_trits: params.ic_min_active_trits,
        ic_beta: params.ic_beta,
    }
}

fn ic_subpixel_bindings<'a>(
    prev_guide: &'a GuideFrame,
    curr_guide: &'a GuideFrame,
    in_flows: &'a GpuBuffer,
    out_flows: &'a GpuBuffer,
    out_ic_active: &'a GpuBuffer,
) -> [BufferRange<'a>; 9] {
    [
        prev_guide.l0.whole(),
        curr_guide.l0.whole(),
        prev_guide.pyramid_census.whole(),
        curr_guide.pyramid_census.whole(),
        prev_guide.pyramid_sigma.whole(),
        curr_guide.pyramid_sigma.whole(),
        in_flows.whole(),
        out_flows.whole(),
        out_ic_active.whole(),
    ]
}

/// Runs Stage 3 IC sub-pixel polish directly for `candidate` using its computed workgroup grid.
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, input/output flows, and IC parameters"
)]
pub(crate) fn run_ic_subpixel_direct(
    client: &GpuClient,
    candidate: FlowIcSubpixelCandidate,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_flows: &GpuBuffer,
    out_flows: &GpuBuffer,
    out_ic_active: &GpuBuffer,
    dir_stride_words: u32,
    params: &FlowParams,
) -> Result<(), GpuError> {
    let l1 = layout.l1();
    let push = ic_subpixel_push(layout, dir_stride_words, params);
    let bindings = ic_subpixel_bindings(prev_guide, curr_guide, in_flows, out_flows, out_ic_active);

    client.dispatch(&Launch {
        kernel: ic_subpixel_kernel(candidate),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings,
        groups: candidate.groups(l1.width, l1.height),
    })
}

/// Runs Stage 3 IC sub-pixel polish for `candidate` via indirect dispatch (`0` workgroups on held
/// repeats or when disabled).
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, input/output flows, and indirect scratch"
)]
pub(crate) fn run_ic_subpixel_indirect(
    client: &GpuClient,
    candidate: FlowIcSubpixelCandidate,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_flows: &GpuBuffer,
    out_flows: &GpuBuffer,
    out_ic_active: &GpuBuffer,
    dir_stride_words: u32,
    repeat_scratch: &RepeatScratch,
    params: &FlowParams,
) -> Result<(), GpuError> {
    let push = ic_subpixel_push(layout, dir_stride_words, params);
    let bindings = ic_subpixel_bindings(prev_guide, curr_guide, in_flows, out_flows, out_ic_active);

    client.dispatch_indirect(&IndirectLaunch {
        kernel: ic_subpixel_kernel(candidate),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings,
        indirect: &repeat_scratch.indirect,
        indirect_offset: IndirectSlot::IcL1.byte_offset(),
    })
}

/// Runs Stage 3 structure-gated 16x16 Inverse Compositional sub-pixel polish for the exact
/// baseline via indirect dispatch.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, input/output flows, and scratch"
)]
pub(crate) fn run_ic_subpixel(
    client: &GpuClient,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_flows: &GpuBuffer,
    out_flows: &GpuBuffer,
    out_ic_active: &GpuBuffer,
    dir_stride_words: u32,
    repeat_scratch: &RepeatScratch,
    params: &FlowParams,
) -> Result<(), GpuError> {
    run_ic_subpixel_indirect(
        client,
        FlowIcSubpixelCandidate::Wg64Tiled,
        prev_guide,
        curr_guide,
        layout,
        in_flows,
        out_flows,
        out_ic_active,
        dir_stride_words,
        repeat_scratch,
        params,
    )
}
