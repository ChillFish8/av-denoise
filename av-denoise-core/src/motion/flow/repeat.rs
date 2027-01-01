use bytemuck::{Pod, Zeroable};

use super::constants::GUIDE_TILE;
use super::guide::{GuideFrame, GuideLayout};
use super::ring::FlowRing;
use crate::gpu::shader_index::{FLOW_EMIT_ZERO, FLOW_REPEAT_DECIDE, FLOW_REPEAT_ENERGY};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, IndirectLaunch, Launch, WORD_BYTES};

/// Word count of `RepeatScratch::state`: 8 history entries + count/head/last_slot/has_flag + 4 cut counters.
pub(crate) const REPEAT_STATE_WORDS: u64 = 16;

/// Number of `[u32; 3]` indirect dispatch triples in `RepeatScratch::indirect`.
pub(crate) const INDIRECT_SLOT_COUNT: u64 = 10;

/// Word offset of `count` in `RepeatScratch::state`.
#[cfg(test)]
pub(crate) const STATE_COUNT: u32 = 8;

/// Word offset of `last_non_repeat_slot` in `RepeatScratch::state`.
#[cfg(test)]
pub(crate) const STATE_LAST_NON_REPEAT_SLOT: u32 = 10;

/// Word offset of `has_non_repeat` in `RepeatScratch::state`.
#[cfg(test)]
pub(crate) const STATE_HAS_NON_REPEAT: u32 = 11;

/// Word offset of the three Stage 5 cut counters (`valid`, `edge_total`, `edge_valid`).
#[cfg(test)]
pub(crate) const STATE_CUT_COUNTERS: u32 = 12;

/// Indirect dispatch triple slots populated by `flow_repeat_decide`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum IndirectSlot {
    ZeroEmit = 0,
    L4 = 1,
    L3 = 2,
    L2 = 3,
    L1 = 4,
    IcL1 = 5,
    CutDecide = 6,
    L0Refine = 7,
    PmL1Step = 8,
    PmRefine = 9,
}

/// Planned 2D dispatch group counts for autotuned Stage 2 and Stage 3 kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedFlowGroups {
    pub ic: [u32; 2],
    pub l0_refine: [u32; 2],
    pub pm_l1: [u32; 2],
    pub pm_refine: [u32; 2],
}

impl PlannedFlowGroups {
    /// Baseline workgroup counts for `layout`.
    pub(crate) fn baseline(layout: &GuideLayout) -> Self {
        let l1 = layout.l1();
        let tiled = [l1.width.div_ceil(GUIDE_TILE), l1.height.div_ceil(GUIDE_TILE)];
        Self {
            ic: [l1.width, l1.height],
            l0_refine: tiled,
            pm_l1: tiled,
            pm_refine: tiled,
        }
    }
}

impl IndirectSlot {
    /// Byte offset of this `[u32; 3]` triple inside `RepeatScratch::indirect`.
    pub(crate) const fn byte_offset(self) -> u64 {
        (self as u64) * 3 * WORD_BYTES
    }
}

/// GPU scratch buffers for Stage 1 held-frame detection and indirect dispatch scheduling.
pub(crate) struct RepeatScratch {
    pub block_energies: GpuBuffer,
    pub state: GpuBuffer,
    pub indirect: GpuBuffer,
    pub energy_width: u32,
    pub energy_height: u32,
}

impl RepeatScratch {
    pub(crate) fn new(client: &GpuClient, layout: &GuideLayout) -> Result<Self, GpuError> {
        let l1 = layout.l1();
        let energy_width = l1.width.div_ceil(4).max(1);
        let energy_height = l1.height.div_ceil(4).max(1);
        let energy_bytes = u64::from(energy_width) * u64::from(energy_height) * WORD_BYTES;
        let state_bytes = REPEAT_STATE_WORDS * WORD_BYTES;
        let indirect_bytes = INDIRECT_SLOT_COUNT * 3 * WORD_BYTES;

        let block_energies = client.alloc(energy_bytes)?;
        let state = client.alloc(state_bytes)?;
        let indirect = client.alloc(indirect_bytes)?;

        Ok(Self {
            block_energies,
            state,
            indirect,
            energy_width,
            energy_height,
        })
    }

    /// Zeroes the rolling reference history, predictor slot tags, and cut counters on stream reset.
    pub(crate) fn reset(&self, client: &GpuClient) -> Result<(), GpuError> {
        let zeros = [0_u32; REPEAT_STATE_WORDS as usize];
        client.write_small(&self.state, &zeros)
    }

    /// Total GPU bytes held by [RepeatScratch].
    pub(crate) fn memory_bytes(layout: &GuideLayout) -> u64 {
        let l1 = layout.l1();
        let energy_count = u64::from(l1.width.div_ceil(4).max(1)) * u64::from(l1.height.div_ceil(4).max(1));
        (energy_count + REPEAT_STATE_WORDS + INDIRECT_SLOT_COUNT * 3) * WORD_BYTES
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct RepeatEnergyPush {
    l1_width: u32,
    l1_height: u32,
    energy_width: u32,
    energy_height: u32,
    has_chroma: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct RepeatDecidePush {
    energy_count: u32,
    pair_slot: u32,
    flags_stride_words: u32,
    zero_groups_x: u32,
    l4_groups_x: u32,
    l4_groups_y: u32,
    l3_groups_x: u32,
    l3_groups_y: u32,
    l2_groups_x: u32,
    l2_groups_y: u32,
    l1_groups_x: u32,
    l1_groups_y: u32,
    ic_groups_x: u32,
    ic_groups_y: u32,
    subpixel_enabled: u32,
    has_l4: u32,
    l0_groups_x: u32,
    l0_groups_y: u32,
    pm_l1_groups_x: u32,
    pm_l1_groups_y: u32,
    pm_refine_groups_x: u32,
    pm_refine_groups_y: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct EmitZeroPush {
    l1_blocks: u32,
    flow_base_words: u32,
    conf_base_words: u32,
}

const _: () = assert!(size_of::<RepeatEnergyPush>() == FLOW_REPEAT_ENERGY.push_bytes as usize);
const _: () = assert!(size_of::<RepeatDecidePush>() == FLOW_REPEAT_DECIDE.push_bytes as usize);
const _: () = assert!(size_of::<EmitZeroPush>() == FLOW_EMIT_ZERO.push_bytes as usize);
const _: () = assert!(FLOW_REPEAT_ENERGY.workgroup[0] == GUIDE_TILE);
const _: () = assert!(FLOW_REPEAT_ENERGY.workgroup[1] == GUIDE_TILE);

/// Runs Stage 1 held-frame detection with baseline workgroup counts.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "takes pair guides, layout, ring, and scratch"
)]
pub(crate) fn run_repeat_check(
    client: &GpuClient,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    pair_slot: u32,
    subpixel_enabled: bool,
    ring: &FlowRing,
    scratch: &RepeatScratch,
    has_chroma: bool,
    placeholder: &GpuBuffer,
) -> Result<(), GpuError> {
    run_repeat_check_with_groups(
        client,
        prev_guide,
        curr_guide,
        layout,
        pair_slot,
        subpixel_enabled,
        PlannedFlowGroups::baseline(layout),
        ring,
        scratch,
        has_chroma,
        placeholder,
    )
}

/// Runs Stage 1 held-frame detection, populates all 9 indirect dispatch args, and zeroes `FlowRing`
/// when the adjacent pair is a repeat.
#[expect(
    clippy::too_many_arguments,
    reason = "takes pair guides, layout, planned groups, ring, and scratch"
)]
pub(crate) fn run_repeat_check_with_groups(
    client: &GpuClient,
    prev_guide: &GuideFrame,
    curr_guide: &GuideFrame,
    layout: &GuideLayout,
    pair_slot: u32,
    subpixel_enabled: bool,
    planned: PlannedFlowGroups,
    ring: &FlowRing,
    scratch: &RepeatScratch,
    has_chroma: bool,
    placeholder: &GpuBuffer,
) -> Result<(), GpuError> {
    let levels = layout.coarse_levels();
    let l1 = levels[0];
    let l2 = levels[1];
    let l3 = levels[2];
    let l4 = levels.get(3).copied();

    let energy_push = RepeatEnergyPush {
        l1_width: l1.width,
        l1_height: l1.height,
        energy_width: scratch.energy_width,
        energy_height: scratch.energy_height,
        has_chroma: u32::from(has_chroma),
    };
    let energy_groups = [l1.width.div_ceil(GUIDE_TILE), l1.height.div_ceil(GUIDE_TILE), 1];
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
    let energy_bindings = [
        prev_guide.pyramid_luma.whole(),
        curr_guide.pyramid_luma.whole(),
        scratch.block_energies.whole(),
        prev_chroma.whole(),
        curr_chroma.whole(),
    ];
    client.dispatch(&Launch {
        kernel: &FLOW_REPEAT_ENERGY,
        spec: &[],
        push: bytemuck::bytes_of(&energy_push),
        bindings: &energy_bindings,
        groups: energy_groups,
    })?;

    let l1_blocks = l1.width * l1.height;
    let decide_push = RepeatDecidePush {
        energy_count: scratch.energy_width * scratch.energy_height,
        pair_slot,
        flags_stride_words: ring.layout.flags_stride_words(),
        zero_groups_x: l1_blocks.div_ceil(FLOW_EMIT_ZERO.workgroup[0]),
        l4_groups_x: l4.map_or(0, |lvl| lvl.width.div_ceil(GUIDE_TILE)),
        l4_groups_y: l4.map_or(1, |lvl| lvl.height.div_ceil(GUIDE_TILE)),
        l3_groups_x: l3.width.div_ceil(GUIDE_TILE),
        l3_groups_y: l3.height.div_ceil(GUIDE_TILE),
        l2_groups_x: l2.width.div_ceil(GUIDE_TILE),
        l2_groups_y: l2.height.div_ceil(GUIDE_TILE),
        l1_groups_x: l1.width.div_ceil(GUIDE_TILE),
        l1_groups_y: l1.height.div_ceil(GUIDE_TILE),
        ic_groups_x: planned.ic[0],
        ic_groups_y: planned.ic[1],
        subpixel_enabled: u32::from(subpixel_enabled),
        has_l4: u32::from(l4.is_some()),
        l0_groups_x: planned.l0_refine[0],
        l0_groups_y: planned.l0_refine[1],
        pm_l1_groups_x: planned.pm_l1[0],
        pm_l1_groups_y: planned.pm_l1[1],
        pm_refine_groups_x: planned.pm_refine[0],
        pm_refine_groups_y: planned.pm_refine[1],
    };
    let decide_bindings = [
        scratch.block_energies.whole(),
        scratch.state.whole(),
        ring.flags.whole(),
        scratch.indirect.whole(),
    ];
    client.dispatch(&Launch {
        kernel: &FLOW_REPEAT_DECIDE,
        spec: &[],
        push: bytemuck::bytes_of(&decide_push),
        bindings: &decide_bindings,
        groups: [1, 1, 1],
    })?;

    let zero_push = EmitZeroPush {
        l1_blocks,
        flow_base_words: pair_slot * ring.layout.flow_stride_words(),
        conf_base_words: pair_slot * ring.layout.conf_stride_words(),
    };
    let zero_bindings = [
        ring.flow_fwd.whole(),
        ring.flow_bwd.whole(),
        ring.conf_fwd.whole(),
        ring.conf_bwd.whole(),
    ];
    client.dispatch_indirect(&IndirectLaunch {
        kernel: &FLOW_EMIT_ZERO,
        spec: &[],
        push: bytemuck::bytes_of(&zero_push),
        bindings: &zero_bindings,
        indirect: &scratch.indirect,
        indirect_offset: IndirectSlot::ZeroEmit.byte_offset(),
    })?;

    Ok(())
}
