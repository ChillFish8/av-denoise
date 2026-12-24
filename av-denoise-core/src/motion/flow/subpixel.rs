use bytemuck::{Pod, Zeroable};

use super::guide::{GuideFrame, GuideLayout};
use super::params::FlowParams;
use super::repeat::{IndirectSlot, RepeatScratch};
use crate::gpu::shader_index::FLOW_IC_SUBPIXEL;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, IndirectLaunch};

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct IcSubpixelPush {
    width: u32,
    height: u32,
    l1_width: u32,
    l1_height: u32,
    dir_stride_words: u32,
    ic_iters: u32,
    ic_min_active_trits: u32,
    ic_beta: f32,
}

const _: () = assert!(size_of::<IcSubpixelPush>() == FLOW_IC_SUBPIXEL.push_bytes as usize);
const _: () = assert!(FLOW_IC_SUBPIXEL.workgroup[0] == 64);

/// Runs Stage 3 structure-gated 16x16 Inverse Compositional sub-pixel polish for Forward and
/// Backward directions via indirect dispatch (`0` workgroups on held repeats or when disabled).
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
    let l1 = layout.l1();
    let push = IcSubpixelPush {
        width: layout.width,
        height: layout.height,
        l1_width: l1.width,
        l1_height: l1.height,
        dir_stride_words,
        ic_iters: params.ic_iters,
        ic_min_active_trits: params.ic_min_active_trits,
        ic_beta: params.ic_beta,
    };
    let bindings = [
        prev_guide.l0.whole(),
        curr_guide.l0.whole(),
        prev_guide.pyramid_census.whole(),
        curr_guide.pyramid_census.whole(),
        prev_guide.pyramid_sigma.whole(),
        curr_guide.pyramid_sigma.whole(),
        in_flows.whole(),
        out_flows.whole(),
        out_ic_active.whole(),
    ];

    client.dispatch_indirect(&IndirectLaunch {
        kernel: &FLOW_IC_SUBPIXEL,
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings,
        indirect: &repeat_scratch.indirect,
        indirect_offset: IndirectSlot::IcL1.byte_offset(),
    })
}
