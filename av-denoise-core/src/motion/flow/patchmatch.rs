use bytemuck::{Pod, Zeroable};

use super::guide::{GuideFrame, GuideLayout};
use super::params::FlowParams;
use super::repeat::{IndirectSlot, RepeatScratch};
use super::ring::FlowRing;
use crate::gpu::shader_index::{
    FLOW_PM_INIT_COARSE,
    FLOW_PM_INIT_LEVEL,
    FLOW_PM_L0_INT_REFINE,
    FLOW_PM_PROPAGATE,
    FLOW_PM_REFINE,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, IndirectLaunch, WORD_BYTES};

/// Double-buffered ping-pong flow storage shared across Stage 2 PatchMatch and Stage 3 IC.
///
/// Each buffer holds `2 * l1_blocks * 3` `f32` words: `(vx, vy, cost)` for Forward (`z = 0`) and
/// Backward (`z = 1`).
pub(crate) struct PatchMatchScratch {
    pub ping: GpuBuffer,
    pub pong: GpuBuffer,
    dir_stride_words: u32,
}

impl PatchMatchScratch {
    pub(crate) fn new(client: &GpuClient, layout: &GuideLayout) -> Result<Self, GpuError> {
        let l1 = layout.l1();
        let dir_stride_words = l1.width * l1.height * 3;
        let bytes = u64::from(dir_stride_words) * 2 * WORD_BYTES;
        let ping = client.alloc(bytes)?;
        let pong = client.alloc(bytes)?;

        Ok(Self {
            ping,
            pong,
            dir_stride_words,
        })
    }

    pub(crate) fn dir_stride_words(&self) -> u32 {
        self.dir_stride_words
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
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct PmL0RefinePush {
    width: u32,
    height: u32,
    l1_width: u32,
    l1_height: u32,
    dir_stride_words: u32,
}

const _: () = assert!(size_of::<PmInitCoarsePush>() == FLOW_PM_INIT_COARSE.push_bytes as usize);
const _: () = assert!(size_of::<PmInitLevelPush>() == FLOW_PM_INIT_LEVEL.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_PROPAGATE.push_bytes as usize);
const _: () = assert!(size_of::<PmStepPush>() == FLOW_PM_REFINE.push_bytes as usize);
const _: () = assert!(size_of::<PmL0RefinePush>() == FLOW_PM_L0_INT_REFINE.push_bytes as usize);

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
/// integer refinement, returning the ping-pong buffer holding the final full-res integer flows.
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
) -> Result<&'a GpuBuffer, GpuError> {
    let levels = layout.coarse_levels();
    let l1 = layout.l1();
    let dir_stride = pm_scratch.dir_stride_words;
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
    let active_pair = |is_ping: bool| -> (&'a GpuBuffer, &'a GpuBuffer) {
        if is_ping {
            (&pm_scratch.ping, &pm_scratch.pong)
        } else {
            (&pm_scratch.pong, &pm_scratch.ping)
        }
    };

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
        pm_scratch.ping.whole(),
        prev_guide.pyramid_sigma.whole(),
        curr_guide.pyramid_sigma.whole(),
    ];
    client.dispatch_indirect(&IndirectLaunch {
        kernel: &FLOW_PM_INIT_COARSE,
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
        };
        let bindings = [
            prev_guide.pyramid_luma.whole(),
            prev_guide.pyramid_census.whole(),
            curr_guide.pyramid_luma.whole(),
            curr_guide.pyramid_census.whole(),
            in_buf.whole(),
            out_buf.whole(),
            prev_chroma.whole(),
            curr_chroma.whole(),
        ];
        client.dispatch_indirect(&IndirectLaunch {
            kernel: &FLOW_PM_PROPAGATE,
            spec: &[],
            push: bytemuck::bytes_of(&step_push),
            bindings: &bindings,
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
        };
        let bindings = [
            prev_guide.pyramid_luma.whole(),
            prev_guide.pyramid_census.whole(),
            curr_guide.pyramid_luma.whole(),
            curr_guide.pyramid_census.whole(),
            in_buf.whole(),
            out_buf.whole(),
            prev_chroma.whole(),
            curr_chroma.whole(),
        ];
        client.dispatch_indirect(&IndirectLaunch {
            kernel: &FLOW_PM_REFINE,
            spec: &[],
            push: bytemuck::bytes_of(&refine_push),
            bindings: &bindings,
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
            };
            let bindings = [
                prev_guide.pyramid_luma.whole(),
                prev_guide.pyramid_census.whole(),
                curr_guide.pyramid_luma.whole(),
                curr_guide.pyramid_census.whole(),
                in_buf.whole(),
                prev_chroma.whole(),
                curr_chroma.whole(),
                out_buf.whole(),
            ];
            client.dispatch_indirect(&IndirectLaunch {
                kernel: &FLOW_PM_INIT_LEVEL,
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
            };
            let bindings = [
                prev_guide.pyramid_luma.whole(),
                prev_guide.pyramid_census.whole(),
                curr_guide.pyramid_luma.whole(),
                curr_guide.pyramid_census.whole(),
                in_buf.whole(),
                out_buf.whole(),
                prev_chroma.whole(),
                curr_chroma.whole(),
            ];
            client.dispatch_indirect(&IndirectLaunch {
                kernel: &FLOW_PM_REFINE,
                spec: &[],
                push: bytemuck::bytes_of(&refine_push),
                bindings: &bindings,
                indirect: &repeat_scratch.indirect,
                indirect_offset: slot.byte_offset(),
            })?;
            active_is_ping = !active_is_ping;
        }

        let strides: &[u32] = if level_idx == 0 { &[8, 4, 2, 1] } else { &[4, 2, 1] };
        let propagate_slot = if level_idx == 0 {
            IndirectSlot::PmL1Step
        } else {
            slot
        };
        for &stride in strides {
            let (in_buf, out_buf) = active_pair(active_is_ping);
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
            };
            let bindings = [
                prev_guide.pyramid_luma.whole(),
                prev_guide.pyramid_census.whole(),
                curr_guide.pyramid_luma.whole(),
                curr_guide.pyramid_census.whole(),
                in_buf.whole(),
                out_buf.whole(),
                prev_chroma.whole(),
                curr_chroma.whole(),
            ];
            client.dispatch_indirect(&IndirectLaunch {
                kernel: &FLOW_PM_PROPAGATE,
                spec: &[],
                push: bytemuck::bytes_of(&prop_push),
                bindings: &bindings,
                indirect: &repeat_scratch.indirect,
                indirect_offset: propagate_slot.byte_offset(),
            })?;
            active_is_ping = !active_is_ping;
        }
    }

    // Full-res integer refinement on `L0` to close `L1`'s 4-px quantization gap.
    {
        let (in_buf, out_buf) = active_pair(active_is_ping);
        let l0_push = PmL0RefinePush {
            width: layout.width,
            height: layout.height,
            l1_width: l1.width,
            l1_height: l1.height,
            dir_stride_words: dir_stride,
        };
        let bindings = [
            prev_guide.l0.whole(),
            curr_guide.l0.whole(),
            in_buf.whole(),
            out_buf.whole(),
            prev_guide.pyramid_sigma.whole(),
            curr_guide.pyramid_sigma.whole(),
        ];
        client.dispatch_indirect(&IndirectLaunch {
            kernel: &FLOW_PM_L0_INT_REFINE,
            spec: &[],
            push: bytemuck::bytes_of(&l0_push),
            bindings: &bindings,
            indirect: &repeat_scratch.indirect,
            indirect_offset: IndirectSlot::L0Refine.byte_offset(),
        })?;
        active_is_ping = !active_is_ping;
    }

    let (result_buf, _) = active_pair(active_is_ping);
    Ok(result_buf)
}
