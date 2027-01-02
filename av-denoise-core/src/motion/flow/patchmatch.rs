use bytemuck::{Pod, Zeroable};

use super::guide::{GuideFrame, GuideLayout};
use super::params::FlowParams;
use super::repeat::{IndirectSlot, RepeatScratch};
use super::ring::FlowRing;
use crate::gpu::shader_index::{
    FLOW_PM_INIT_COARSE,
    FLOW_PM_INIT_COARSE_CHROMA,
    FLOW_PM_INIT_LEVEL,
    FLOW_PM_INIT_LEVEL_CHROMA,
    FLOW_PM_L0_INT_REFINE,
    FLOW_PM_L0_INT_REFINE_SUB16_B8,
    FLOW_PM_L0_INT_REFINE_SUB32_B4,
    FLOW_PM_L0_INT_REFINE_SUB32_B8,
    FLOW_PM_L0_INT_REFINE_SUB64_B4,
    FLOW_PM_L0_INT_REFINE_WG8X8_TILED,
    FLOW_PM_PROPAGATE,
    FLOW_PM_PROPAGATE_8X8,
    FLOW_PM_PROPAGATE_8X8_CHROMA,
    FLOW_PM_PROPAGATE_32X8,
    FLOW_PM_PROPAGATE_32X8_CHROMA,
    FLOW_PM_PROPAGATE_CHROMA,
    FLOW_PM_REFINE,
    FLOW_PM_REFINE_8X8,
    FLOW_PM_REFINE_8X8_CHROMA,
    FLOW_PM_REFINE_32X8,
    FLOW_PM_REFINE_32X8_CHROMA,
    FLOW_PM_REFINE_CHROMA,
};
use crate::gpu::{
    BufferRange,
    GpuBuffer,
    GpuClient,
    GpuError,
    IndirectLaunch,
    KernelEntry,
    Launch,
    WORD_BYTES,
};
use crate::tune::KernelSelector;
use crate::tune::sites::{
    FlowL0RefineCandidate,
    FlowL0RefineSite,
    FlowPmL1Candidate,
    FlowPmL1Site,
    FlowPmRefineCandidate,
    FlowPmRefineSite,
};

/// SoA pair of GPU buffers storing `2 * l1_blocks * 2` `(vx, vy)` words and `2 * l1_blocks`
/// scalar `cost` (or `ic_active`) words across Forward (`z = 0`) and Backward (`z = 1`).
#[derive(Clone)]
pub(crate) struct FlowSoaBuffers {
    pub xy: GpuBuffer,
    pub cost: GpuBuffer,
}

/// Double-buffered SoA ping-pong flow storage shared across Stage 2 PatchMatch and Stage 3 IC.
pub(crate) struct PatchMatchScratch {
    pub ping: FlowSoaBuffers,
    pub pong: FlowSoaBuffers,
    xy_dir_stride_words: u32,
}

impl PatchMatchScratch {
    pub(crate) fn new(client: &GpuClient, layout: &GuideLayout) -> Result<Self, GpuError> {
        let l1 = layout.l1();
        let cost_dir_stride_words = l1.width * l1.height;
        let xy_dir_stride_words = cost_dir_stride_words * 2;
        let xy_bytes = u64::from(xy_dir_stride_words) * 2 * WORD_BYTES;
        let cost_bytes = u64::from(cost_dir_stride_words) * 2 * WORD_BYTES;
        let ping = FlowSoaBuffers {
            xy: client.alloc(xy_bytes)?,
            cost: client.alloc(cost_bytes)?,
        };
        let pong = FlowSoaBuffers {
            xy: client.alloc(xy_bytes)?,
            cost: client.alloc(cost_bytes)?,
        };

        Ok(Self {
            ping,
            pong,
            xy_dir_stride_words,
        })
    }

    pub(crate) fn dir_stride_words(&self) -> u32 {
        self.xy_dir_stride_words
    }

    #[cfg(test)]
    pub(crate) fn cost_dir_stride_words(&self) -> u32 {
        self.xy_dir_stride_words / 2
    }

    /// Total GPU bytes held by [PatchMatchScratch].
    pub(crate) fn memory_bytes(layout: &GuideLayout) -> u64 {
        let l1 = layout.l1();
        u64::from(l1.width * l1.height) * 3 * 2 * 2 * WORD_BYTES
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct PmInitCoarsePush {
    width: u32,
    height: u32,
    level_offset: u32,
    level_scale: f32,
    dir_stride_words: u32,
    l1_width: u32,
    l1_height: u32,
    flow_stride_words: u32,
    weight_census: f32,
    weight_mrsad: f32,
    weight_smooth: f32,
    smooth_cap: f32,
    weight_chroma: f32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct PmInitLevelPush {
    width: u32,
    height: u32,
    level_offset: u32,
    level_scale: f32,
    parent_width: u32,
    parent_height: u32,
    dir_stride_words: u32,
    parent_dir_stride_words: u32,
    l1_width: u32,
    l1_height: u32,
    flow_stride_words: u32,
    weight_census: f32,
    weight_mrsad: f32,
    weight_smooth: f32,
    smooth_cap: f32,
    weight_chroma: f32,
    weight_smooth_flat: f32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct PmStepPush {
    width: u32,
    height: u32,
    level_offset: u32,
    dir_stride_words: u32,
    stride: u32,
    frame_idx: u32,
    iter_flags: u32,
    weight_census: f32,
    weight_mrsad: f32,
    weight_smooth: f32,
    smooth_cap: f32,
    weight_chroma: f32,
    weight_smooth_flat: f32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct PmL0RefinePush {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) l1_width: u32,
    pub(crate) l1_height: u32,
    pub(crate) dir_stride_words: u32,
}

const _: () = assert!(size_of::<PmInitCoarsePush>() == FLOW_PM_INIT_COARSE.push_bytes as usize);
const _: () = assert!(size_of::<PmInitCoarsePush>() == FLOW_PM_INIT_COARSE_CHROMA.push_bytes as usize);
const _: () = assert!(size_of::<PmInitLevelPush>() == FLOW_PM_INIT_LEVEL.push_bytes as usize);
const _: () = assert!(size_of::<PmInitLevelPush>() == FLOW_PM_INIT_LEVEL_CHROMA.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_PROPAGATE.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_PROPAGATE_CHROMA.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_PROPAGATE_32X8.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_PROPAGATE_32X8_CHROMA.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_PROPAGATE_8X8.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_PROPAGATE_8X8_CHROMA.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_REFINE.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_REFINE_CHROMA.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_REFINE_32X8.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_REFINE_32X8_CHROMA.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_REFINE_8X8.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_REFINE_8X8_CHROMA.push_bytes as usize);
const _: () = assert!(size_of::<PmL0RefinePush>() == FLOW_PM_L0_INT_REFINE.push_bytes as usize);
const _: () = assert!(size_of::<PmL0RefinePush>() == FLOW_PM_L0_INT_REFINE_WG8X8_TILED.push_bytes as usize);
const _: () = assert!(size_of::<PmL0RefinePush>() == FLOW_PM_L0_INT_REFINE_SUB32_B4.push_bytes as usize);
const _: () = assert!(size_of::<PmL0RefinePush>() == FLOW_PM_L0_INT_REFINE_SUB32_B8.push_bytes as usize);
const _: () = assert!(size_of::<PmL0RefinePush>() == FLOW_PM_L0_INT_REFINE_SUB16_B8.push_bytes as usize);
const _: () = assert!(size_of::<PmL0RefinePush>() == FLOW_PM_L0_INT_REFINE_SUB64_B4.push_bytes as usize);

const _: () = assert!(FLOW_PM_INIT_COARSE.binding_slots() == 10);
const _: () = assert!(FLOW_PM_INIT_COARSE_CHROMA.binding_slots() == 10);
const _: () = assert!(FLOW_PM_INIT_LEVEL.binding_slots() == 9);
const _: () = assert!(FLOW_PM_INIT_LEVEL_CHROMA.binding_slots() == 9);
const _: () = assert!(FLOW_PM_REFINE.binding_slots() == 8);
const _: () = assert!(FLOW_PM_REFINE_CHROMA.binding_slots() == 10);
const _: () = assert!(FLOW_PM_REFINE_32X8.binding_slots() == 8);
const _: () = assert!(FLOW_PM_REFINE_32X8_CHROMA.binding_slots() == 10);
const _: () = assert!(FLOW_PM_REFINE_8X8.binding_slots() == 8);
const _: () = assert!(FLOW_PM_REFINE_8X8_CHROMA.binding_slots() == 10);
const _: () = assert!(FLOW_PM_PROPAGATE.binding_slots() == 8);
const _: () = assert!(FLOW_PM_PROPAGATE_CHROMA.binding_slots() == 10);
const _: () = assert!(FLOW_PM_PROPAGATE_32X8.binding_slots() == 8);
const _: () = assert!(FLOW_PM_PROPAGATE_32X8_CHROMA.binding_slots() == 10);
const _: () = assert!(FLOW_PM_PROPAGATE_8X8.binding_slots() == 8);
const _: () = assert!(FLOW_PM_PROPAGATE_8X8_CHROMA.binding_slots() == 10);
const _: () = assert!(FLOW_PM_L0_INT_REFINE.binding_slots() == 7);
const _: () = assert!(FLOW_PM_L0_INT_REFINE_WG8X8_TILED.binding_slots() == 7);
const _: () = assert!(FLOW_PM_L0_INT_REFINE_SUB32_B4.binding_slots() == 7);
const _: () = assert!(FLOW_PM_L0_INT_REFINE_SUB32_B8.binding_slots() == 7);
const _: () = assert!(FLOW_PM_L0_INT_REFINE_SUB16_B8.binding_slots() == 7);
const _: () = assert!(FLOW_PM_L0_INT_REFINE_SUB64_B4.binding_slots() == 7);

/// Returns the `L1` PatchMatch propagation shader entry for `candidate` and `has_chroma`.
pub(crate) fn pm_propagate_kernel(candidate: FlowPmL1Candidate, has_chroma: bool) -> &'static KernelEntry {
    match (candidate, has_chroma) {
        (FlowPmL1Candidate::Wg16x16, false) => &FLOW_PM_PROPAGATE,
        (FlowPmL1Candidate::Wg16x16, true) => &FLOW_PM_PROPAGATE_CHROMA,
        (FlowPmL1Candidate::Wg32x8, false) => &FLOW_PM_PROPAGATE_32X8,
        (FlowPmL1Candidate::Wg32x8, true) => &FLOW_PM_PROPAGATE_32X8_CHROMA,
        (FlowPmL1Candidate::Wg8x8, false) => &FLOW_PM_PROPAGATE_8X8,
        (FlowPmL1Candidate::Wg8x8, true) => &FLOW_PM_PROPAGATE_8X8_CHROMA,
    }
}

/// Returns the `L1` PatchMatch refinement shader entry for `candidate` and `has_chroma`.
pub(crate) fn pm_refine_kernel(candidate: FlowPmRefineCandidate, has_chroma: bool) -> &'static KernelEntry {
    match (candidate, has_chroma) {
        (FlowPmRefineCandidate::Wg16x16, false) => &FLOW_PM_REFINE,
        (FlowPmRefineCandidate::Wg16x16, true) => &FLOW_PM_REFINE_CHROMA,
        (FlowPmRefineCandidate::Wg32x8, false) => &FLOW_PM_REFINE_32X8,
        (FlowPmRefineCandidate::Wg32x8, true) => &FLOW_PM_REFINE_32X8_CHROMA,
        (FlowPmRefineCandidate::Wg8x8, false) => &FLOW_PM_REFINE_8X8,
        (FlowPmRefineCandidate::Wg8x8, true) => &FLOW_PM_REFINE_8X8_CHROMA,
    }
}

fn pm_l1_step_push(
    layout: &GuideLayout,
    dir_stride_words: u32,
    stride: u32,
    frame_idx: u32,
    iter_flags: u32,
    params: &FlowParams,
    has_chroma: bool,
) -> PmStepPush {
    let l1 = layout.l1();
    let weight_chroma = if has_chroma { params.weight_chroma } else { 0.0 };

    PmStepPush {
        width: l1.width,
        height: l1.height,
        level_offset: l1.offset_words,
        dir_stride_words,
        stride,
        frame_idx,
        iter_flags,
        weight_census: params.weight_census,
        weight_mrsad: params.weight_mrsad,
        weight_smooth: params.weight_smooth,
        smooth_cap: params.smooth_cap,
        weight_chroma,
        weight_smooth_flat: params.weight_smooth_flat,
    }
}

fn pm_step_bindings<'a>(
    prev_guide: &'a GuideFrame,
    curr_guide: &'a GuideFrame,
    in_flows: &'a FlowSoaBuffers,
    out_flows: &'a FlowSoaBuffers,
    has_chroma: bool,
    placeholder: &'a GpuBuffer,
) -> ([BufferRange<'a>; 10], usize) {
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
        in_flows.xy.whole(),
        in_flows.cost.whole(),
        out_flows.xy.whole(),
        out_flows.cost.whole(),
        prev_chroma.whole(),
        curr_chroma.whole(),
    ];
    let len = if has_chroma { 10 } else { 8 };

    (bindings, len)
}

/// Runs Stage 2 `L1` PatchMatch propagation directly for `candidate` using its computed workgroup grid.
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, flows, layout, params, and optional chroma"
)]
pub(crate) fn run_pm_l1_propagate_direct(
    client: &GpuClient,
    candidate: FlowPmL1Candidate,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_flows: &FlowSoaBuffers,
    out_flows: &FlowSoaBuffers,
    dir_stride_words: u32,
    stride: u32,
    frame_idx: u32,
    params: &FlowParams,
    has_chroma: bool,
    placeholder: &GpuBuffer,
) -> Result<(), GpuError> {
    let l1 = layout.l1();
    let push = pm_l1_step_push(layout, dir_stride_words, stride, frame_idx, 0, params, has_chroma);
    let (bindings, binding_len) = pm_step_bindings(
        prev_guide,
        curr_guide,
        in_flows,
        out_flows,
        has_chroma,
        placeholder,
    );

    client.dispatch(&Launch {
        kernel: pm_propagate_kernel(candidate, has_chroma),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings[..binding_len],
        groups: candidate.groups(l1.width, l1.height),
    })
}

/// Runs Stage 2 `L1` PatchMatch propagation for `candidate` via indirect dispatch (`0` workgroups on
/// held repeats).
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, flows, layout, params, optional chroma, and indirect scratch"
)]
pub(crate) fn run_pm_l1_propagate_indirect(
    client: &GpuClient,
    candidate: FlowPmL1Candidate,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_flows: &FlowSoaBuffers,
    out_flows: &FlowSoaBuffers,
    dir_stride_words: u32,
    stride: u32,
    frame_idx: u32,
    params: &FlowParams,
    has_chroma: bool,
    placeholder: &GpuBuffer,
    repeat_scratch: &RepeatScratch,
) -> Result<(), GpuError> {
    let push = pm_l1_step_push(layout, dir_stride_words, stride, frame_idx, 0, params, has_chroma);
    let (bindings, binding_len) = pm_step_bindings(
        prev_guide,
        curr_guide,
        in_flows,
        out_flows,
        has_chroma,
        placeholder,
    );

    client.dispatch_indirect(&IndirectLaunch {
        kernel: pm_propagate_kernel(candidate, has_chroma),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings[..binding_len],
        indirect: &repeat_scratch.indirect,
        indirect_offset: IndirectSlot::PmL1Step.byte_offset(),
    })
}

/// Runs Stage 2 `L1` PatchMatch refinement directly for `candidate` using its computed workgroup grid.
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, flows, layout, params, and optional chroma"
)]
pub(crate) fn run_pm_l1_refine_direct(
    client: &GpuClient,
    candidate: FlowPmRefineCandidate,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_flows: &FlowSoaBuffers,
    out_flows: &FlowSoaBuffers,
    dir_stride_words: u32,
    frame_idx: u32,
    iter_flags: u32,
    params: &FlowParams,
    has_chroma: bool,
    placeholder: &GpuBuffer,
) -> Result<(), GpuError> {
    let l1 = layout.l1();
    let push = pm_l1_step_push(
        layout,
        dir_stride_words,
        1,
        frame_idx,
        iter_flags,
        params,
        has_chroma,
    );
    let (bindings, binding_len) = pm_step_bindings(
        prev_guide,
        curr_guide,
        in_flows,
        out_flows,
        has_chroma,
        placeholder,
    );

    client.dispatch(&Launch {
        kernel: pm_refine_kernel(candidate, has_chroma),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings[..binding_len],
        groups: candidate.groups(l1.width, l1.height),
    })
}

/// Runs Stage 2 `L1` PatchMatch refinement for `candidate` via indirect dispatch (`0` workgroups on
/// held repeats).
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, flows, layout, params, optional chroma, and indirect scratch"
)]
pub(crate) fn run_pm_l1_refine_indirect(
    client: &GpuClient,
    candidate: FlowPmRefineCandidate,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_flows: &FlowSoaBuffers,
    out_flows: &FlowSoaBuffers,
    dir_stride_words: u32,
    frame_idx: u32,
    iter_flags: u32,
    params: &FlowParams,
    has_chroma: bool,
    placeholder: &GpuBuffer,
    repeat_scratch: &RepeatScratch,
) -> Result<(), GpuError> {
    let push = pm_l1_step_push(
        layout,
        dir_stride_words,
        1,
        frame_idx,
        iter_flags,
        params,
        has_chroma,
    );
    let (bindings, binding_len) = pm_step_bindings(
        prev_guide,
        curr_guide,
        in_flows,
        out_flows,
        has_chroma,
        placeholder,
    );

    client.dispatch_indirect(&IndirectLaunch {
        kernel: pm_refine_kernel(candidate, has_chroma),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings[..binding_len],
        indirect: &repeat_scratch.indirect,
        indirect_offset: IndirectSlot::PmRefine.byte_offset(),
    })
}

/// Returns the shader entry corresponding to `candidate`.
pub(crate) fn l0_refine_kernel(candidate: FlowL0RefineCandidate) -> &'static KernelEntry {
    match candidate {
        FlowL0RefineCandidate::Wg16x16 => &FLOW_PM_L0_INT_REFINE,
        FlowL0RefineCandidate::Wg8x8Tiled => &FLOW_PM_L0_INT_REFINE_WG8X8_TILED,
        FlowL0RefineCandidate::Sub32B4 => &FLOW_PM_L0_INT_REFINE_SUB32_B4,
        FlowL0RefineCandidate::Sub32B8 => &FLOW_PM_L0_INT_REFINE_SUB32_B8,
        FlowL0RefineCandidate::Sub16B8 => &FLOW_PM_L0_INT_REFINE_SUB16_B8,
        FlowL0RefineCandidate::Sub64B4 => &FLOW_PM_L0_INT_REFINE_SUB64_B4,
    }
}

fn l0_refine_push(layout: &GuideLayout, dir_stride_words: u32) -> PmL0RefinePush {
    let l1 = layout.l1();

    PmL0RefinePush {
        width: layout.width,
        height: layout.height,
        l1_width: l1.width,
        l1_height: l1.height,
        dir_stride_words,
    }
}

fn l0_refine_bindings<'a>(
    prev_guide: &'a GuideFrame,
    curr_guide: &'a GuideFrame,
    in_xy: &'a GpuBuffer,
    out_flows: &'a FlowSoaBuffers,
) -> [BufferRange<'a>; 7] {
    [
        prev_guide.l0.whole(),
        curr_guide.l0.whole(),
        in_xy.whole(),
        out_flows.xy.whole(),
        prev_guide.pyramid_sigma.whole(),
        curr_guide.pyramid_sigma.whole(),
        out_flows.cost.whole(),
    ]
}

/// Runs Stage 2 `L0` integer refinement directly for `candidate` using its computed workgroup grid.
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, input/output flows, and layout parameters"
)]
pub(crate) fn run_l0_refine_direct(
    client: &GpuClient,
    candidate: FlowL0RefineCandidate,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_xy: &GpuBuffer,
    out_flows: &FlowSoaBuffers,
    dir_stride_words: u32,
) -> Result<(), GpuError> {
    let l1 = layout.l1();
    let push = l0_refine_push(layout, dir_stride_words);
    let bindings = l0_refine_bindings(prev_guide, curr_guide, in_xy, out_flows);

    client.dispatch(&Launch {
        kernel: l0_refine_kernel(candidate),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings,
        groups: candidate.groups(l1.width, l1.height),
    })
}

/// Runs Stage 2 `L0` integer refinement for `candidate` via indirect dispatch (`0` workgroups on
/// held repeats).
#[expect(
    clippy::too_many_arguments,
    reason = "binds pair guides, input/output flows, and indirect scratch"
)]
pub(crate) fn run_l0_refine_indirect(
    client: &GpuClient,
    candidate: FlowL0RefineCandidate,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    in_xy: &GpuBuffer,
    out_flows: &FlowSoaBuffers,
    dir_stride_words: u32,
    repeat_scratch: &RepeatScratch,
) -> Result<(), GpuError> {
    let push = l0_refine_push(layout, dir_stride_words);
    let bindings = l0_refine_bindings(prev_guide, curr_guide, in_xy, out_flows);

    client.dispatch_indirect(&IndirectLaunch {
        kernel: l0_refine_kernel(candidate),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings,
        indirect: &repeat_scratch.indirect,
        indirect_offset: IndirectSlot::L0Refine.byte_offset(),
    })
}

struct CoarseKernels {
    init_coarse: &'static KernelEntry,
    init_level: &'static KernelEntry,
    propagate: &'static KernelEntry,
    refine: &'static KernelEntry,
    step_binding_len: usize,
}

fn select_coarse_kernels(has_chroma: bool) -> CoarseKernels {
    if has_chroma {
        CoarseKernels {
            init_coarse: &FLOW_PM_INIT_COARSE_CHROMA,
            init_level: &FLOW_PM_INIT_LEVEL_CHROMA,
            propagate: &FLOW_PM_PROPAGATE_CHROMA,
            refine: &FLOW_PM_REFINE_CHROMA,
            step_binding_len: 10,
        }
    } else {
        CoarseKernels {
            init_coarse: &FLOW_PM_INIT_COARSE,
            init_level: &FLOW_PM_INIT_LEVEL,
            propagate: &FLOW_PM_PROPAGATE,
            refine: &FLOW_PM_REFINE,
            step_binding_len: 8,
        }
    }
}

fn indirect_slot_for_level(level_idx: usize) -> IndirectSlot {
    match level_idx {
        0 => IndirectSlot::L1,
        1 => IndirectSlot::L2,
        2 => IndirectSlot::L3,
        3 => IndirectSlot::L4,
        _ => unreachable!("FlowPass supports at most 4 coarse levels"),
    }
}

/// Runs Stage 2 coarse-to-fine deterministic PatchMatch (`L4/L3 -> L2 -> L1`) plus `L0` full-res
/// integer refinement using the baseline kernel selector.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "dispatches Stage 2 across pyramid, ring, and scratch"
)]
pub(crate) fn run_patchmatch<'a>(
    client: &GpuClient,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    flow_ring: &FlowRing,
    repeat_scratch: &RepeatScratch,
    pm_scratch: &'a PatchMatchScratch,
    frame_idx: u32,
    params: &FlowParams,
    has_chroma: bool,
    placeholder: &GpuBuffer,
) -> Result<&'a FlowSoaBuffers, anyhow::Error> {
    let baseline = KernelSelector::baseline(client);

    run_patchmatch_with_selector(
        client,
        prev_guide,
        curr_guide,
        layout,
        flow_ring,
        repeat_scratch,
        pm_scratch,
        frame_idx,
        params,
        has_chroma,
        placeholder,
        &baseline,
        false,
        FlowL0RefineCandidate::Wg16x16,
        FlowPmL1Candidate::Wg16x16,
        FlowPmRefineCandidate::Wg16x16,
    )
}

/// Runs Stage 2 coarse-to-fine deterministic PatchMatch (`L4/L3 -> L2 -> L1`) plus autotuned `L0`
/// full-res integer refinement, returning the ping-pong buffer holding the final integer flows.
#[expect(
    clippy::too_many_arguments,
    reason = "dispatches Stage 2 across pyramid, ring, scratch, and kernel selector"
)]
pub(crate) fn run_patchmatch_with_selector<'a>(
    client: &GpuClient,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    flow_ring: &FlowRing,
    repeat_scratch: &RepeatScratch,
    pm_scratch: &'a PatchMatchScratch,
    frame_idx: u32,
    params: &FlowParams,
    has_chroma: bool,
    placeholder: &GpuBuffer,
    kernels: &KernelSelector,
    skip_indirect_tuning: bool,
    planned_l0: FlowL0RefineCandidate,
    planned_pm_l1: FlowPmL1Candidate,
    planned_pm_refine: FlowPmRefineCandidate,
) -> Result<&'a FlowSoaBuffers, anyhow::Error> {
    let levels = layout.coarse_levels();
    let l1 = layout.l1();
    let dir_stride = pm_scratch.xy_dir_stride_words;
    let coarsest_idx = levels.len() - 1;
    let coarsest = levels[coarsest_idx];
    let coarsest_slot = indirect_slot_for_level(coarsest_idx);
    let weight_chroma = if has_chroma { params.weight_chroma } else { 0.0 };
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

    let mut active_is_ping = true;
    let active_pair = |is_ping: bool| -> (&'a FlowSoaBuffers, &'a FlowSoaBuffers) {
        if is_ping {
            (&pm_scratch.ping, &pm_scratch.pong)
        } else {
            (&pm_scratch.pong, &pm_scratch.ping)
        }
    };

    let coarse_kernels = select_coarse_kernels(has_chroma);

    // Coarsest level initialization into `ping`.
    let init_coarse_push = PmInitCoarsePush {
        width: coarsest.width,
        height: coarsest.height,
        level_offset: coarsest.offset_words,
        level_scale: coarsest.scale as f32,
        dir_stride_words: dir_stride,
        l1_width: l1.width,
        l1_height: l1.height,
        flow_stride_words: flow_ring.layout.flow_stride_words(),
        weight_census: params.weight_census,
        weight_mrsad: params.weight_mrsad,
        weight_smooth: params.weight_smooth,
        smooth_cap: params.smooth_cap,
        weight_chroma,
    };
    let init_coarse_bindings = [
        prev_guide.pyramid_luma.whole(),
        prev_guide.pyramid_census.whole(),
        curr_guide.pyramid_luma.whole(),
        curr_guide.pyramid_census.whole(),
        prev_chroma.whole(),
        curr_chroma.whole(),
        pm_scratch.ping.xy.whole(),
        prev_guide.pyramid_sigma.whole(),
        curr_guide.pyramid_sigma.whole(),
        pm_scratch.ping.cost.whole(),
    ];
    client.dispatch_indirect(&IndirectLaunch {
        kernel: coarse_kernels.init_coarse,
        spec: &[],
        push: bytemuck::bytes_of(&init_coarse_push),
        bindings: &init_coarse_bindings,
        indirect: &repeat_scratch.indirect,
        indirect_offset: coarsest_slot.byte_offset(),
    })?;

    // Coarsest level: propagate stride 4, propagate stride 2, refine (diamond + 2 random offsets).
    for stride in [4_u32, 2_u32] {
        let (in_buf, out_buf) = active_pair(active_is_ping);
        let step_push = PmStepPush {
            width: coarsest.width,
            height: coarsest.height,
            level_offset: coarsest.offset_words,
            dir_stride_words: dir_stride,
            stride,
            frame_idx,
            iter_flags: 0,
            weight_census: params.weight_census,
            weight_mrsad: params.weight_mrsad,
            weight_smooth: params.weight_smooth,
            smooth_cap: params.smooth_cap,
            weight_chroma,
            weight_smooth_flat: params.weight_smooth,
        };
        let (bindings, _) =
            pm_step_bindings(prev_guide, curr_guide, in_buf, out_buf, has_chroma, placeholder);
        client.dispatch_indirect(&IndirectLaunch {
            kernel: coarse_kernels.propagate,
            spec: &[],
            push: bytemuck::bytes_of(&step_push),
            bindings: &bindings[..coarse_kernels.step_binding_len],
            indirect: &repeat_scratch.indirect,
            indirect_offset: coarsest_slot.byte_offset(),
        })?;
        active_is_ping = !active_is_ping;
    }

    {
        let (in_buf, out_buf) = active_pair(active_is_ping);
        let refine_push = PmStepPush {
            width: coarsest.width,
            height: coarsest.height,
            level_offset: coarsest.offset_words,
            dir_stride_words: dir_stride,
            stride: 1,
            frame_idx,
            iter_flags: 0b11,
            weight_census: params.weight_census,
            weight_mrsad: params.weight_mrsad,
            weight_smooth: params.weight_smooth,
            smooth_cap: params.smooth_cap,
            weight_chroma,
            weight_smooth_flat: params.weight_smooth,
        };
        let (bindings, _) =
            pm_step_bindings(prev_guide, curr_guide, in_buf, out_buf, has_chroma, placeholder);
        client.dispatch_indirect(&IndirectLaunch {
            kernel: coarse_kernels.refine,
            spec: &[],
            push: bytemuck::bytes_of(&refine_push),
            bindings: &bindings[..coarse_kernels.step_binding_len],
            indirect: &repeat_scratch.indirect,
            indirect_offset: coarsest_slot.byte_offset(),
        })?;
        active_is_ping = !active_is_ping;
    }

    // Finer levels down to `L1`.
    for level_idx in (0..coarsest_idx).rev() {
        let level = levels[level_idx];
        let parent = levels[level_idx + 1];
        let slot = indirect_slot_for_level(level_idx);

        {
            let (in_buf, out_buf) = active_pair(active_is_ping);
            let init_push = PmInitLevelPush {
                width: level.width,
                height: level.height,
                level_offset: level.offset_words,
                level_scale: level.scale as f32,
                parent_width: parent.width,
                parent_height: parent.height,
                dir_stride_words: dir_stride,
                parent_dir_stride_words: dir_stride,
                l1_width: l1.width,
                l1_height: l1.height,
                flow_stride_words: flow_ring.layout.flow_stride_words(),
                weight_census: params.weight_census,
                weight_mrsad: params.weight_mrsad,
                weight_smooth: params.weight_smooth,
                smooth_cap: params.smooth_cap,
                weight_chroma,
                weight_smooth_flat: params.weight_smooth_flat,
            };
            let bindings = [
                prev_guide.pyramid_luma.whole(),
                prev_guide.pyramid_census.whole(),
                curr_guide.pyramid_luma.whole(),
                curr_guide.pyramid_census.whole(),
                in_buf.xy.whole(),
                prev_chroma.whole(),
                curr_chroma.whole(),
                out_buf.xy.whole(),
                out_buf.cost.whole(),
            ];
            client.dispatch_indirect(&IndirectLaunch {
                kernel: coarse_kernels.init_level,
                spec: &[],
                push: bytemuck::bytes_of(&init_push),
                bindings: &bindings,
                indirect: &repeat_scratch.indirect,
                indirect_offset: slot.byte_offset(),
            })?;
            active_is_ping = !active_is_ping;
        }

        {
            let (in_buf, out_buf) = active_pair(active_is_ping);
            let iter_flags = if level_idx == 0 { 0 } else { 1 };
            if level_idx == 0 {
                if skip_indirect_tuning {
                    run_pm_l1_refine_indirect(
                        client,
                        planned_pm_refine,
                        prev_guide,
                        curr_guide,
                        layout,
                        in_buf,
                        out_buf,
                        dir_stride,
                        frame_idx,
                        iter_flags,
                        params,
                        has_chroma,
                        placeholder,
                        repeat_scratch,
                    )?;
                } else {
                    let site = FlowPmRefineSite {
                        client,
                        prev_guide,
                        curr_guide,
                        layout,
                        in_flows: in_buf,
                        out_flows: out_buf,
                        dir_stride_words: dir_stride,
                        frame_idx,
                        iter_flags,
                        params: *params,
                        has_chroma,
                        placeholder,
                    };
                    kernels.run_with(&site, |candidate| {
                        if candidate == planned_pm_refine {
                            run_pm_l1_refine_indirect(
                                client,
                                candidate,
                                prev_guide,
                                curr_guide,
                                layout,
                                in_buf,
                                out_buf,
                                dir_stride,
                                frame_idx,
                                iter_flags,
                                params,
                                has_chroma,
                                placeholder,
                                repeat_scratch,
                            )
                        } else {
                            run_pm_l1_refine_direct(
                                client,
                                candidate,
                                prev_guide,
                                curr_guide,
                                layout,
                                in_buf,
                                out_buf,
                                dir_stride,
                                frame_idx,
                                iter_flags,
                                params,
                                has_chroma,
                                placeholder,
                            )
                        }
                    })?;
                }
            } else {
                let refine_push = PmStepPush {
                    width: level.width,
                    height: level.height,
                    level_offset: level.offset_words,
                    dir_stride_words: dir_stride,
                    stride: 1,
                    frame_idx,
                    iter_flags,
                    weight_census: params.weight_census,
                    weight_mrsad: params.weight_mrsad,
                    weight_smooth: params.weight_smooth,
                    smooth_cap: params.smooth_cap,
                    weight_chroma,
                    weight_smooth_flat: params.weight_smooth_flat,
                };
                let (bindings, binding_len) =
                    pm_step_bindings(prev_guide, curr_guide, in_buf, out_buf, has_chroma, placeholder);
                client.dispatch_indirect(&IndirectLaunch {
                    kernel: coarse_kernels.refine,
                    spec: &[],
                    push: bytemuck::bytes_of(&refine_push),
                    bindings: &bindings[..binding_len],
                    indirect: &repeat_scratch.indirect,
                    indirect_offset: slot.byte_offset(),
                })?;
            }
            active_is_ping = !active_is_ping;
        }

        let strides: &[u32] = if level_idx == 0 { &[8, 4, 2, 1] } else { &[4, 2, 1] };

        for &stride in strides {
            let (in_buf, out_buf) = active_pair(active_is_ping);

            if level_idx == 0 {
                if skip_indirect_tuning {
                    run_pm_l1_propagate_indirect(
                        client,
                        planned_pm_l1,
                        prev_guide,
                        curr_guide,
                        layout,
                        in_buf,
                        out_buf,
                        dir_stride,
                        stride,
                        frame_idx,
                        params,
                        has_chroma,
                        placeholder,
                        repeat_scratch,
                    )?;
                } else {
                    let site = FlowPmL1Site {
                        client,
                        prev_guide,
                        curr_guide,
                        layout,
                        in_flows: in_buf,
                        out_flows: out_buf,
                        dir_stride_words: dir_stride,
                        stride,
                        frame_idx,
                        params: *params,
                        has_chroma,
                        placeholder,
                    };

                    kernels.run_with(&site, |candidate| {
                        if candidate == planned_pm_l1 {
                            run_pm_l1_propagate_indirect(
                                client,
                                candidate,
                                prev_guide,
                                curr_guide,
                                layout,
                                in_buf,
                                out_buf,
                                dir_stride,
                                stride,
                                frame_idx,
                                params,
                                has_chroma,
                                placeholder,
                                repeat_scratch,
                            )
                        } else {
                            run_pm_l1_propagate_direct(
                                client,
                                candidate,
                                prev_guide,
                                curr_guide,
                                layout,
                                in_buf,
                                out_buf,
                                dir_stride,
                                stride,
                                frame_idx,
                                params,
                                has_chroma,
                                placeholder,
                            )
                        }
                    })?;
                }
            } else {
                let prop_push = PmStepPush {
                    width: level.width,
                    height: level.height,
                    level_offset: level.offset_words,
                    dir_stride_words: dir_stride,
                    stride,
                    frame_idx,
                    iter_flags: 0,
                    weight_census: params.weight_census,
                    weight_mrsad: params.weight_mrsad,
                    weight_smooth: params.weight_smooth,
                    smooth_cap: params.smooth_cap,
                    weight_chroma,
                    weight_smooth_flat: params.weight_smooth_flat,
                };
                let (bindings, _) =
                    pm_step_bindings(prev_guide, curr_guide, in_buf, out_buf, has_chroma, placeholder);
                client.dispatch_indirect(&IndirectLaunch {
                    kernel: coarse_kernels.propagate,
                    spec: &[],
                    push: bytemuck::bytes_of(&prop_push),
                    bindings: &bindings[..coarse_kernels.step_binding_len],
                    indirect: &repeat_scratch.indirect,
                    indirect_offset: slot.byte_offset(),
                })?;
            }

            active_is_ping = !active_is_ping;
        }
    }

    // Full-res integer refinement on `L0` to close `L1`'s 4-px quantization gap.
    {
        let (in_buf, out_buf) = active_pair(active_is_ping);

        if skip_indirect_tuning {
            run_l0_refine_indirect(
                client,
                planned_l0,
                prev_guide,
                curr_guide,
                layout,
                &in_buf.xy,
                out_buf,
                dir_stride,
                repeat_scratch,
            )?;
        } else {
            let site = FlowL0RefineSite {
                client,
                prev_guide,
                curr_guide,
                layout,
                in_xy: &in_buf.xy,
                out_flows: out_buf,
                dir_stride_words: dir_stride,
            };

            kernels.run_with(&site, |candidate| {
                if candidate == planned_l0 {
                    run_l0_refine_indirect(
                        client,
                        candidate,
                        prev_guide,
                        curr_guide,
                        layout,
                        &in_buf.xy,
                        out_buf,
                        dir_stride,
                        repeat_scratch,
                    )
                } else {
                    run_l0_refine_direct(
                        client, candidate, prev_guide, curr_guide, layout, &in_buf.xy, out_buf, dir_stride,
                    )
                }
            })?;
        }

        active_is_ping = !active_is_ping;
    }

    let (result_buf, _) = active_pair(active_is_ping);
    Ok(result_buf)
}
