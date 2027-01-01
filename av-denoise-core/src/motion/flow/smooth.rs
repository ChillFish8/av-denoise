use bytemuck::{Pod, Zeroable};

use super::guide::{GuideFrame, GuideLayout};
use super::repeat::{IndirectSlot, RepeatScratch};
use super::ring::FlowRing;
use crate::gpu::shader_index::{FLOW_EDGE_AWARE_SMOOTH, FLOW_EDGE_AWARE_SMOOTH_CHROMA};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, IndirectLaunch};

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct SmoothPush {
    l1_width: u32,
    l1_height: u32,
    dir_stride_words: u32,
    flow_base_words: u32,
    use_ic_active: u32,
    has_chroma: u32,
}

const _: () = assert!(size_of::<SmoothPush>() == FLOW_EDGE_AWARE_SMOOTH.push_bytes as usize);
const _: () = assert!(size_of::<SmoothPush>() == FLOW_EDGE_AWARE_SMOOTH_CHROMA.push_bytes as usize);
const _: () = assert!(FLOW_EDGE_AWARE_SMOOTH.workgroup[0] == 16);
const _: () = assert!(FLOW_EDGE_AWARE_SMOOTH.workgroup[1] == 16);
const _: () = assert!(FLOW_EDGE_AWARE_SMOOTH_CHROMA.workgroup[0] == 16);
const _: () = assert!(FLOW_EDGE_AWARE_SMOOTH_CHROMA.workgroup[1] == 16);
const _: () = assert!(FLOW_EDGE_AWARE_SMOOTH.binding_slots() == 8);
const _: () = assert!(FLOW_EDGE_AWARE_SMOOTH_CHROMA.binding_slots() == 10);

/// Runs Stage 4 edge-aware cross-bilateral/median smoothness on Forward and Backward flows and
/// writes the smoothed fields directly into `flow_ring` at `pair_slot`.
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, scratch flows, ring, and indirect args"
)]
pub(crate) fn run_edge_aware_smooth(
    client: &GpuClient,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_flows: &GpuBuffer,
    ic_active: &GpuBuffer,
    dir_stride_words: u32,
    use_ic_active: bool,
    flow_ring: &FlowRing,
    pair_slot: u32,
    repeat_scratch: &RepeatScratch,
    has_chroma: bool,
    placeholder: &GpuBuffer,
) -> Result<(), GpuError> {
    let l1 = layout.l1();
    let push = SmoothPush {
        l1_width: l1.width,
        l1_height: l1.height,
        dir_stride_words,
        flow_base_words: pair_slot * flow_ring.layout.flow_stride_words(),
        use_ic_active: u32::from(use_ic_active),
        has_chroma: u32::from(has_chroma),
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

    let bindings = [
        prev_guide.pyramid_luma.whole(),
        prev_guide.pyramid_census.whole(),
        curr_guide.pyramid_luma.whole(),
        curr_guide.pyramid_census.whole(),
        in_flows.whole(),
        ic_active.whole(),
        flow_ring.flow_fwd.whole(),
        flow_ring.flow_bwd.whole(),
        prev_chroma.whole(),
        curr_chroma.whole(),
    ];

    let (kernel, binding_count) = if has_chroma {
        (&FLOW_EDGE_AWARE_SMOOTH_CHROMA, bindings.len())
    } else {
        (&FLOW_EDGE_AWARE_SMOOTH, 8)
    };

    client.dispatch_indirect(&IndirectLaunch {
        kernel,
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings[..binding_count],
        indirect: &repeat_scratch.indirect,
        indirect_offset: IndirectSlot::L1.byte_offset(),
    })
}
