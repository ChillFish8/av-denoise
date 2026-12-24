use bytemuck::{Pod, Zeroable};

use super::constants::{GUIDE_TILE, L4_RESOLUTION_THRESHOLD};
use crate::gpu::shader_index::{FLOW_CENSUS, FLOW_GUIDE_DOWNSAMPLE, FLOW_GUIDE_PREFILTER};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};

/// One coarse level (`L1..L3` or `L4`) in a [GuideLayout].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FlowLevel {
    pub width: u32,
    pub height: u32,
    pub scale: u32,
    pub offset_words: u32,
}

/// Dimensions and packed pyramid offsets for one frame's `L0` and coarse `L1..L3[/L4]` guide.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GuideLayout {
    pub width: u32,
    pub height: u32,
    levels: Vec<FlowLevel>,
    pyramid_words: u32,
}

impl GuideLayout {
    /// Builds the 3-level (`<= 2048 px`) or 4-level (`> 2048 px`) coarse guide layout.
    pub(crate) fn new(width: u32, height: u32) -> Self {
        let level_count = if width.max(height) > L4_RESOLUTION_THRESHOLD {
            4
        } else {
            3
        };

        let mut levels = Vec::with_capacity(level_count);
        let mut level_width = width.div_ceil(4).max(1);
        let mut level_height = height.div_ceil(4).max(1);
        let mut scale = 4u32;
        let mut offset_words = 0u32;

        for _ in 0..level_count {
            levels.push(FlowLevel {
                width: level_width,
                height: level_height,
                scale,
                offset_words,
            });
            offset_words += level_width * level_height;
            level_width = level_width.div_ceil(2).max(1);
            level_height = level_height.div_ceil(2).max(1);
            scale *= 2;
        }

        Self {
            width,
            height,
            levels,
            pyramid_words: offset_words,
        }
    }

    /// Coarse pyramid levels ordered finest (`L1`) to coarsest (`L3` or `L4`).
    pub(crate) fn coarse_levels(&self) -> &[FlowLevel] {
        &self.levels
    }

    /// The `L1` (`step = 4`) fine flow grid level.
    pub(crate) fn l1(&self) -> FlowLevel {
        self.levels[0]
    }

    /// Whether the pyramid includes `L4` (1/32 scale) for `> 2048 px` frames.
    #[cfg(test)]
    pub(crate) fn has_l4(&self) -> bool {
        self.levels.len() == 4
    }

    /// Bytes of `L0` (`f32` perceptual prefiltered luma).
    pub(crate) fn l0_bytes(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * WORD_BYTES
    }

    /// Bytes of one packed coarse pyramid buffer (`luma`, `sigma`, or `census`).
    pub(crate) fn pyramid_bytes(&self) -> u64 {
        u64::from(self.pyramid_words) * WORD_BYTES
    }

    /// Total GPU bytes for one [GuideFrame] slot.
    #[expect(dead_code, reason = "used by memory sizing in Task 7 and Task 8")]
    pub(crate) fn slot_bytes(&self) -> u64 {
        self.l0_bytes() + 3 * self.pyramid_bytes()
    }
}

/// GPU buffers holding one frame's `L0` luma and packed `L1..L3[/L4]` luma, sigma, and Census.
pub(crate) struct GuideFrame {
    pub l0: GpuBuffer,
    pub pyramid_luma: GpuBuffer,
    pub pyramid_sigma: GpuBuffer,
    pub pyramid_census: GpuBuffer,
}

impl GuideFrame {
    fn allocate(client: &GpuClient, layout: &GuideLayout) -> Result<Self, GpuError> {
        let l0 = client.alloc(layout.l0_bytes())?;
        let pyramid_luma = client.alloc(layout.pyramid_bytes())?;
        let pyramid_sigma = client.alloc(layout.pyramid_bytes())?;
        let pyramid_census = client.alloc(layout.pyramid_bytes())?;

        Ok(Self {
            l0,
            pyramid_luma,
            pyramid_sigma,
            pyramid_census,
        })
    }
}

/// Two-slot ping-pong ring holding the previous and current frame guides.
pub(crate) struct GuideRing {
    slots: [GuideFrame; 2],
}

impl GuideRing {
    pub(crate) fn new(client: &GpuClient, layout: &GuideLayout) -> Result<Self, GpuError> {
        let slot0 = GuideFrame::allocate(client, layout)?;
        let slot1 = GuideFrame::allocate(client, layout)?;

        Ok(Self {
            slots: [slot0, slot1],
        })
    }

    pub(crate) fn slot(&self, index: usize) -> &GuideFrame {
        &self.slots[index & 1]
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct PrefilterPush {
    width: u32,
    height: u32,
    l1_width: u32,
    l1_height: u32,
    l1_offset: u32,
    sigma_offset: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct DownsamplePush {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    src_offset: u32,
    dst_offset: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct CensusPush {
    width: u32,
    height: u32,
    level_offset: u32,
    tau_min: f32,
    tau_scale: f32,
}

const _: () = assert!(size_of::<PrefilterPush>() == FLOW_GUIDE_PREFILTER.push_bytes as usize);
const _: () = assert!(size_of::<DownsamplePush>() == FLOW_GUIDE_DOWNSAMPLE.push_bytes as usize);
const _: () = assert!(size_of::<CensusPush>() == FLOW_CENSUS.push_bytes as usize);
const _: () = assert!(FLOW_GUIDE_PREFILTER.workgroup[0] == GUIDE_TILE);
const _: () = assert!(FLOW_GUIDE_PREFILTER.workgroup[1] == GUIDE_TILE);

/// Builds the perceptual `L0` guide, coarse `L1..L3[/L4]` pyramid, and Ternary Census descriptors
/// into `guide_ring.slot(frame_slot)`.
pub(crate) fn build_guide_frame(
    client: &GpuClient,
    input_plane: &GpuBuffer,
    frame_slot: usize,
    layout: &GuideLayout,
    guide_ring: &mut GuideRing,
    tau_min: f32,
    tau_scale: f32,
) -> Result<(), GpuError> {
    let slot = guide_ring.slot(frame_slot);
    let l1 = layout.l1();

    let prefilter_push = PrefilterPush {
        width: layout.width,
        height: layout.height,
        l1_width: l1.width,
        l1_height: l1.height,
        l1_offset: l1.offset_words,
        sigma_offset: l1.offset_words,
    };
    let prefilter_groups = [
        layout.width.div_ceil(GUIDE_TILE),
        layout.height.div_ceil(GUIDE_TILE),
        1,
    ];
    let prefilter_bindings = [
        input_plane.whole(),
        slot.l0.whole(),
        slot.pyramid_luma.whole(),
        slot.pyramid_sigma.whole(),
    ];
    client.dispatch(&Launch {
        kernel: &FLOW_GUIDE_PREFILTER,
        spec: &[],
        push: bytemuck::bytes_of(&prefilter_push),
        bindings: &prefilter_bindings,
        groups: prefilter_groups,
    })?;

    let levels = layout.coarse_levels();
    for pair in levels.windows(2) {
        let src = pair[0];
        let dst = pair[1];
        let down_push = DownsamplePush {
            src_width: src.width,
            src_height: src.height,
            dst_width: dst.width,
            dst_height: dst.height,
            src_offset: src.offset_words,
            dst_offset: dst.offset_words,
        };
        let down_groups = [dst.width.div_ceil(GUIDE_TILE), dst.height.div_ceil(GUIDE_TILE), 1];
        let down_bindings = [slot.pyramid_luma.whole(), slot.pyramid_sigma.whole()];
        client.dispatch(&Launch {
            kernel: &FLOW_GUIDE_DOWNSAMPLE,
            spec: &[],
            push: bytemuck::bytes_of(&down_push),
            bindings: &down_bindings,
            groups: down_groups,
        })?;
    }

    for level in levels {
        let census_push = CensusPush {
            width: level.width,
            height: level.height,
            level_offset: level.offset_words,
            tau_min,
            tau_scale,
        };
        let census_groups = [
            level.width.div_ceil(GUIDE_TILE),
            level.height.div_ceil(GUIDE_TILE),
            1,
        ];
        let census_bindings = [
            slot.pyramid_luma.whole(),
            slot.pyramid_sigma.whole(),
            slot.pyramid_census.whole(),
        ];
        client.dispatch(&Launch {
            kernel: &FLOW_CENSUS,
            spec: &[],
            push: bytemuck::bytes_of(&census_push),
            bindings: &census_bindings,
            groups: census_groups,
        })?;
    }

    Ok(())
}
