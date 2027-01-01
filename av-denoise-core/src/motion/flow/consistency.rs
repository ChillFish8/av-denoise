use bytemuck::{Pod, Zeroable};

use super::guide::{GuideFrame, GuideLayout};
use super::params::FlowParams;
use super::repeat::{IndirectSlot, RepeatScratch};
use super::ring::FlowRing;
use crate::gpu::shader_index::{FLOW_CUT_DECIDE, FLOW_FB_CONSISTENCY, FLOW_FB_CONSISTENCY_CHROMA};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, IndirectLaunch};

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct FbConsistencyPush {
    l1_width: u32,
    l1_height: u32,
    flow_base_words: u32,
    conf_base_words: u32,
    fb_tau0: f32,
    fb_alpha: f32,
    l2_width: u32,
    l2_height: u32,
    l2_offset: u32,
    has_chroma: u32,
    chroma_sigma_offset: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct CutDecidePush {
    total_blocks: u32,
    pair_slot: u32,
    flags_stride_words: u32,
    cut_valid_ratio: f32,
    cut_edge_ratio: f32,
}

const _: () = assert!(size_of::<FbConsistencyPush>() == FLOW_FB_CONSISTENCY.push_bytes as usize);
const _: () = assert!(size_of::<FbConsistencyPush>() == FLOW_FB_CONSISTENCY_CHROMA.push_bytes as usize);
const _: () = assert!(size_of::<CutDecidePush>() == FLOW_CUT_DECIDE.push_bytes as usize);

/// Runs Stage 5 noise-independent forward-backward consistency confidence and scene-cut decision
/// for `pair_slot`, updating `last_non_repeat_slot` / `has_non_repeat` after writing `FlowRing`.
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, flow ring, scratch, and params"
)]
pub(crate) fn run_fb_consistency_and_cut(
    client: &GpuClient,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    flow_ring: &FlowRing,
    pair_slot: u32,
    repeat_scratch: &RepeatScratch,
    params: &FlowParams,
    has_chroma: bool,
    placeholder: &GpuBuffer,
) -> Result<(), GpuError> {
    let l1 = layout.l1();
    let l2 = layout.coarse_levels()[1];
    let fb_push = FbConsistencyPush {
        l1_width: l1.width,
        l1_height: l1.height,
        flow_base_words: pair_slot * flow_ring.layout.flow_stride_words(),
        conf_base_words: pair_slot * flow_ring.layout.conf_stride_words(),
        fb_tau0: params.fb_tau0,
        fb_alpha: params.fb_alpha,
        l2_width: l2.width,
        l2_height: l2.height,
        l2_offset: l2.offset_words,
        has_chroma: u32::from(has_chroma),
        chroma_sigma_offset: if has_chroma {
            layout.chroma_sigma_offset()
        } else {
            0
        },
    };

    let prev_chroma = if has_chroma {
        prev_guide.pyramid_chroma.as_ref().unwrap_or(placeholder)
    } else {
        placeholder
    };

    let curr_chroma = if has_chroma {
        curr_guide.pyramid_chroma.as_ref().unwrap_or(placeholder)
    } else {
        placeholder
    };

    let fb_bindings = [
        flow_ring.flow_fwd.whole(),
        flow_ring.flow_bwd.whole(),
        prev_guide.pyramid_census.whole(),
        curr_guide.pyramid_census.whole(),
        flow_ring.conf_fwd.whole(),
        flow_ring.conf_bwd.whole(),
        repeat_scratch.state.whole(),
        prev_guide.pyramid_luma.whole(),
        curr_guide.pyramid_luma.whole(),
        prev_guide.pyramid_sigma.whole(),
        curr_guide.pyramid_sigma.whole(),
        prev_chroma.whole(),
        curr_chroma.whole(),
    ];
    let (fb_kernel, fb_binding_count) = if has_chroma {
        (&FLOW_FB_CONSISTENCY_CHROMA, fb_bindings.len())
    } else {
        (&FLOW_FB_CONSISTENCY, 11)
    };
    client.dispatch_indirect(&IndirectLaunch {
        kernel: fb_kernel,
        spec: &[],
        push: bytemuck::bytes_of(&fb_push),
        bindings: &fb_bindings[..fb_binding_count],
        indirect: &repeat_scratch.indirect,
        indirect_offset: IndirectSlot::L1.byte_offset(),
    })?;

    let cut_push = CutDecidePush {
        total_blocks: l1.width * l1.height,
        pair_slot,
        flags_stride_words: flow_ring.layout.flags_stride_words(),
        cut_valid_ratio: params.cut_valid_ratio,
        cut_edge_ratio: params.cut_edge_ratio,
    };
    let cut_bindings = [repeat_scratch.state.whole(), flow_ring.flags.whole()];
    client.dispatch_indirect(&IndirectLaunch {
        kernel: &FLOW_CUT_DECIDE,
        spec: &[],
        push: bytemuck::bytes_of(&cut_push),
        bindings: &cut_bindings,
        indirect: &repeat_scratch.indirect,
        indirect_offset: IndirectSlot::CutDecide.byte_offset(),
    })
}
