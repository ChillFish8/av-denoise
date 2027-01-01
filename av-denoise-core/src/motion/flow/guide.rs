use bytemuck::{Pod, Zeroable};

use super::constants::{GUIDE_TILE, L4_RESOLUTION_THRESHOLD};
use crate::SampleFormat;
use crate::gpu::shader_index::{
    FLOW_CENSUS,
    FLOW_GUIDE_CHROMA_L1,
    FLOW_GUIDE_DOWNSAMPLE,
    FLOW_GUIDE_PREFILTER,
    FLOW_GUIDE_PREFILTER_WG16X8,
    FLOW_GUIDE_PREFILTER_WG16X16_SUBHIST,
    FLOW_GUIDE_PREFILTER_WG16X16_SUBL1,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
use crate::motion::chroma_map::Subsampling;
use crate::tune::KernelSelector;
use crate::tune::sites::{FlowGuidePrefilterCandidate, FlowGuidePrefilterSite};

/// Optional chroma input supplied alongside a luma frame when building a Stage 0 guide.
#[derive(Clone, Copy)]
pub(crate) enum ChromaInput<'a> {
    None,
    Planes {
        cb: &'a GpuBuffer,
        cr: &'a GpuBuffer,
        format: SampleFormat,
        subsampling: Subsampling,
    },
    DuplicateLast,
}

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

    /// Bytes of `L0` (`unorm16x2` packed perceptual prefiltered luma, two horizontal pixels per `u32`).
    pub(crate) fn l0_bytes(&self) -> u64 {
        u64::from(self.width.div_ceil(2)) * u64::from(self.height) * WORD_BYTES
    }

    /// Bytes of one packed coarse pyramid buffer (`luma`, `sigma`, or `census`).
    pub(crate) fn pyramid_bytes(&self) -> u64 {
        u64::from(self.pyramid_words) * WORD_BYTES
    }

    /// Word offset inside `pyramid_chroma` where per-`16x16`-`L1`-tile chroma noise is stored.
    pub(crate) fn chroma_sigma_offset(&self) -> u32 {
        self.pyramid_words
    }

    /// Bytes of the packed `unorm16x2` coarse chroma pyramid plus its per-tile noise tail.
    pub(crate) fn chroma_bytes(&self) -> u64 {
        let l1 = self.l1();
        let chroma_sigma_tiles =
            u64::from(l1.width.div_ceil(GUIDE_TILE)) * u64::from(l1.height.div_ceil(GUIDE_TILE));
        (u64::from(self.pyramid_words) + chroma_sigma_tiles) * WORD_BYTES
    }

    /// Total GPU bytes for one [GuideFrame] slot.
    pub(crate) fn slot_bytes(&self, has_chroma: bool) -> u64 {
        let chroma = if has_chroma { self.chroma_bytes() } else { 0 };
        self.l0_bytes() + 3 * self.pyramid_bytes() + chroma
    }
}

/// Upper bound of perceptual `L0` luma encoded into `unorm16x2`, matching `L0_UNORM16_MAX` in
/// the flow shaders.
#[cfg(any(test, feature = "vulkan", feature = "metal"))]
const L0_UNORM16_MAX: f32 = 2.0;

/// Packs an `f32` `width x height` `L0` plane in `0.0..=2.0` into `unorm16x2` words
/// (`width.div_ceil(2) * height`).
#[cfg(test)]
pub(crate) fn pack_l0_unorm16x2_host(plane: &[f32], width: u32, height: u32) -> Vec<u32> {
    let row_words = width.div_ceil(2) as usize;
    let width_usize = width as usize;
    let height_usize = height as usize;
    let scale = 65_535.0 / L0_UNORM16_MAX;
    let mut packed = vec![0_u32; row_words * height_usize];

    for row in 0..height_usize {
        for word_col in 0..row_words {
            let x0 = word_col * 2;
            let even = plane[row * width_usize + x0];
            let odd = if x0 + 1 < width_usize {
                plane[row * width_usize + x0 + 1]
            } else {
                0.0_f32
            };
            let lo = (even.clamp(0.0, L0_UNORM16_MAX) * scale + 0.5) as u32;
            let hi = (odd.clamp(0.0, L0_UNORM16_MAX) * scale + 0.5) as u32;
            packed[row * row_words + word_col] = lo | (hi << 16);
        }
    }

    packed
}

/// Unpacks a `unorm16x2`-packed `L0` buffer into `width * height` `f32` samples in `0.0..=2.0`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn unpack_l0_unorm16x2_host(packed: &[u32], width: u32, height: u32) -> Vec<f32> {
    let row_words = width.div_ceil(2) as usize;
    let width_usize = width as usize;
    let height_usize = height as usize;
    let inv_scale = L0_UNORM16_MAX / 65_535.0;
    let mut out = vec![0.0_f32; width_usize * height_usize];

    for row in 0..height_usize {
        for col in 0..width_usize {
            let word = packed[row * row_words + (col >> 1)];
            let half = (word >> ((col & 1) * 16)) & 0xFFFF;
            out[row * width_usize + col] = half as f32 * inv_scale;
        }
    }

    out
}

/// GPU buffers holding one frame's `L0` luma and packed `L1..L3[/L4]` luma, sigma, Census, and
/// optional packed `unorm16x2` chroma pyramid.
pub(crate) struct GuideFrame {
    pub l0: GpuBuffer,
    pub pyramid_luma: GpuBuffer,
    pub pyramid_sigma: GpuBuffer,
    pub pyramid_census: GpuBuffer,
    pub pyramid_chroma: Option<GpuBuffer>,
}

impl GuideFrame {
    fn allocate(client: &GpuClient, layout: &GuideLayout, has_chroma: bool) -> Result<Self, GpuError> {
        let l0 = client.alloc(layout.l0_bytes())?;
        let pyramid_luma = client.alloc(layout.pyramid_bytes())?;
        let pyramid_sigma = client.alloc(layout.pyramid_bytes())?;
        let pyramid_census = client.alloc(layout.pyramid_bytes())?;
        let pyramid_chroma = has_chroma
            .then(|| client.alloc(layout.chroma_bytes()))
            .transpose()?;

        Ok(Self {
            l0,
            pyramid_luma,
            pyramid_sigma,
            pyramid_census,
            pyramid_chroma,
        })
    }
}

/// Two-slot ping-pong ring holding the previous and current frame guides.
pub(crate) struct GuideRing {
    slots: [GuideFrame; 2],
}

impl GuideRing {
    pub(crate) fn new(client: &GpuClient, layout: &GuideLayout, has_chroma: bool) -> Result<Self, GpuError> {
        let slot0 = GuideFrame::allocate(client, layout, has_chroma)?;
        let slot1 = GuideFrame::allocate(client, layout, has_chroma)?;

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
pub(crate) struct PrefilterPush {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) l1_width: u32,
    pub(crate) l1_height: u32,
    pub(crate) l1_offset: u32,
    pub(crate) sigma_offset: u32,
    pub(crate) input_offset: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct ChromaL1Push {
    l1_width: u32,
    l1_height: u32,
    l1_offset: u32,
    chroma_sigma_offset: u32,
    chroma_width: u32,
    chroma_height: u32,
    shift_x: u32,
    shift_y: u32,
    samples_per_word: u32,
    float_flag: u32,
    inv_max: f32,
    bias: f32,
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
    has_chroma: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct CensusPush {
    width: u32,
    height: u32,
    level_offset: u32,
    tau_min: f32,
    tau_scale: f32,
    sigma_stride: u32,
}

const _: () = assert!(size_of::<PrefilterPush>() == FLOW_GUIDE_PREFILTER.push_bytes as usize);
const _: () = assert!(size_of::<PrefilterPush>() == FLOW_GUIDE_PREFILTER_WG16X8.push_bytes as usize);
const _: () = assert!(size_of::<PrefilterPush>() == FLOW_GUIDE_PREFILTER_WG16X16_SUBHIST.push_bytes as usize);
const _: () = assert!(size_of::<PrefilterPush>() == FLOW_GUIDE_PREFILTER_WG16X16_SUBL1.push_bytes as usize);
const _: () = assert!(FLOW_GUIDE_PREFILTER.binding_slots() == 4);
const _: () = assert!(FLOW_GUIDE_PREFILTER_WG16X8.binding_slots() == 4);
const _: () = assert!(FLOW_GUIDE_PREFILTER_WG16X16_SUBHIST.binding_slots() == 4);
const _: () = assert!(FLOW_GUIDE_PREFILTER_WG16X16_SUBL1.binding_slots() == 4);
const _: () = assert!(size_of::<ChromaL1Push>() == FLOW_GUIDE_CHROMA_L1.push_bytes as usize);
const _: () = assert!(size_of::<DownsamplePush>() == FLOW_GUIDE_DOWNSAMPLE.push_bytes as usize);
const _: () = assert!(size_of::<CensusPush>() == FLOW_CENSUS.push_bytes as usize);
const _: () = assert!(FLOW_GUIDE_PREFILTER.workgroup[0] == GUIDE_TILE);
const _: () = assert!(FLOW_GUIDE_PREFILTER.workgroup[1] == GUIDE_TILE);
const _: () = assert!(FLOW_GUIDE_PREFILTER_WG16X8.workgroup[0] == GUIDE_TILE);
const _: () = assert!(FLOW_GUIDE_PREFILTER_WG16X8.workgroup[1] == GUIDE_TILE / 2);
const _: () = assert!(FLOW_GUIDE_PREFILTER_WG16X16_SUBHIST.workgroup[0] == GUIDE_TILE);
const _: () = assert!(FLOW_GUIDE_PREFILTER_WG16X16_SUBHIST.workgroup[1] == GUIDE_TILE);
const _: () = assert!(FLOW_GUIDE_PREFILTER_WG16X16_SUBL1.workgroup[0] == GUIDE_TILE * GUIDE_TILE);
const _: () = assert!(FLOW_GUIDE_PREFILTER_WG16X16_SUBL1.workgroup[1] == 1);
const _: () = assert!(FLOW_GUIDE_CHROMA_L1.workgroup[0] == GUIDE_TILE);
const _: () = assert!(FLOW_GUIDE_CHROMA_L1.workgroup[1] == GUIDE_TILE);

/// Returns the compiled shader entry for a [FlowGuidePrefilterCandidate].
pub(crate) fn prefilter_kernel(candidate: FlowGuidePrefilterCandidate) -> &'static KernelEntry {
    match candidate {
        FlowGuidePrefilterCandidate::Wg16x16 => &FLOW_GUIDE_PREFILTER,
        FlowGuidePrefilterCandidate::Wg16x8 => &FLOW_GUIDE_PREFILTER_WG16X8,
        FlowGuidePrefilterCandidate::Wg16x16Subhist => &FLOW_GUIDE_PREFILTER_WG16X16_SUBHIST,
        FlowGuidePrefilterCandidate::Wg16x16Subl1 => &FLOW_GUIDE_PREFILTER_WG16X16_SUBL1,
    }
}

/// Dispatches one [FlowGuidePrefilterCandidate] into `l0_out`, `pyramid_luma`, and `pyramid_sigma`.
#[expect(
    clippy::too_many_arguments,
    reason = "binds input plane, element offset, layout, and three Stage 0 output buffers"
)]
pub(crate) fn run_prefilter_candidate(
    client: &GpuClient,
    candidate: FlowGuidePrefilterCandidate,
    input_plane: &GpuBuffer,
    input_offset: u32,
    layout: &GuideLayout,
    l0_out: &GpuBuffer,
    pyramid_luma: &GpuBuffer,
    pyramid_sigma: &GpuBuffer,
) -> Result<(), GpuError> {
    let l1 = layout.l1();
    let prefilter_push = PrefilterPush {
        width: layout.width,
        height: layout.height,
        l1_width: l1.width,
        l1_height: l1.height,
        l1_offset: l1.offset_words,
        sigma_offset: l1.offset_words,
        input_offset,
    };
    let prefilter_groups = [
        layout.width.div_ceil(GUIDE_TILE),
        layout.height.div_ceil(GUIDE_TILE),
        1,
    ];
    let prefilter_bindings = [
        input_plane.whole(),
        l0_out.whole(),
        pyramid_luma.whole(),
        pyramid_sigma.whole(),
    ];
    client.dispatch(&Launch {
        kernel: prefilter_kernel(candidate),
        spec: &[],
        push: bytemuck::bytes_of(&prefilter_push),
        bindings: &prefilter_bindings,
        groups: prefilter_groups,
    })
}

/// Builds the perceptual `L0` guide, coarse `L1..L3[/L4]` pyramid, optional coarse chroma pyramid,
/// and Ternary Census descriptors into `guide_ring.slot(frame_slot)` using the baseline selector.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "Stage 0 guide builder takes input plane, slots, layout, guide ring, chroma input, and thresholds"
)]
pub(crate) fn build_guide_frame(
    client: &GpuClient,
    input_plane: &GpuBuffer,
    frame_slot: usize,
    prev_frame_slot: Option<usize>,
    layout: &GuideLayout,
    guide_ring: &GuideRing,
    chroma: ChromaInput<'_>,
    placeholder: &GpuBuffer,
    tau_min: f32,
    tau_scale: f32,
) -> Result<(), anyhow::Error> {
    build_guide_frame_with_selector(
        client,
        &KernelSelector::baseline(client),
        input_plane,
        frame_slot,
        prev_frame_slot,
        layout,
        guide_ring,
        chroma,
        placeholder,
        tau_min,
        tau_scale,
    )
}

/// Builds the perceptual `L0` guide, coarse `L1..L3[/L4]` pyramid, optional coarse chroma pyramid,
/// and Ternary Census descriptors into `guide_ring.slot(frame_slot)` using `kernels`.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "Stage 0 guide builder takes selector, input plane, slots, layout, guide ring, chroma input, and thresholds"
)]
pub(crate) fn build_guide_frame_with_selector(
    client: &GpuClient,
    kernels: &KernelSelector,
    input_plane: &GpuBuffer,
    frame_slot: usize,
    prev_frame_slot: Option<usize>,
    layout: &GuideLayout,
    guide_ring: &GuideRing,
    chroma: ChromaInput<'_>,
    placeholder: &GpuBuffer,
    tau_min: f32,
    tau_scale: f32,
) -> Result<(), anyhow::Error> {
    build_guide_frame_with_offset(
        client,
        kernels,
        input_plane,
        0,
        frame_slot,
        prev_frame_slot,
        layout,
        guide_ring,
        chroma,
        placeholder,
        tau_min,
        tau_scale,
    )
}

/// Builds the perceptual `L0` guide, coarse `L1..L3[/L4]` pyramid, optional coarse chroma pyramid,
/// and Ternary Census descriptors into `guide_ring.slot(frame_slot)` reading `input_plane` at
/// `input_offset` elements.
#[expect(
    clippy::too_many_arguments,
    reason = "Stage 0 guide builder takes selector, input plane, offset, slots, layout, guide ring, chroma input, and thresholds"
)]
pub(crate) fn build_guide_frame_with_offset(
    client: &GpuClient,
    kernels: &KernelSelector,
    input_plane: &GpuBuffer,
    input_offset: u32,
    frame_slot: usize,
    prev_frame_slot: Option<usize>,
    layout: &GuideLayout,
    guide_ring: &GuideRing,
    chroma: ChromaInput<'_>,
    placeholder: &GpuBuffer,
    tau_min: f32,
    tau_scale: f32,
) -> Result<(), anyhow::Error> {
    let slot = guide_ring.slot(frame_slot);
    let l1 = layout.l1();

    let prefilter_site = FlowGuidePrefilterSite {
        client,
        input_plane,
        input_offset,
        layout,
        slot,
    };
    kernels.run(&prefilter_site)?;

    match chroma {
        ChromaInput::None => {},
        ChromaInput::Planes {
            cb,
            cr,
            format,
            subsampling,
        } => {
            let chroma_buf = slot
                .pyramid_chroma
                .as_ref()
                .expect("pyramid_chroma allocated when ChromaInput::Planes is passed");
            let is_float = matches!(format, SampleFormat::F32);
            let chroma_push = ChromaL1Push {
                l1_width: l1.width,
                l1_height: l1.height,
                l1_offset: l1.offset_words,
                chroma_sigma_offset: layout.chroma_sigma_offset(),
                chroma_width: layout.width.div_ceil(1 << subsampling.shift_x),
                chroma_height: layout.height.div_ceil(1 << subsampling.shift_y),
                shift_x: subsampling.shift_x,
                shift_y: subsampling.shift_y,
                samples_per_word: format.samples_per_word(),
                float_flag: u32::from(is_float),
                inv_max: 1.0 / format.max_value(),
                bias: if is_float { 0.5 } else { 0.0 },
            };
            let chroma_groups = [l1.width.div_ceil(GUIDE_TILE), l1.height.div_ceil(GUIDE_TILE), 1];
            let chroma_bindings = [cb.whole(), cr.whole(), chroma_buf.whole()];
            client.dispatch(&Launch {
                kernel: &FLOW_GUIDE_CHROMA_L1,
                spec: &[],
                push: bytemuck::bytes_of(&chroma_push),
                bindings: &chroma_bindings,
                groups: chroma_groups,
            })?;
        },
        ChromaInput::DuplicateLast => {
            let prev_slot = prev_frame_slot.expect("DuplicateLast requires a previous frame slot");
            assert_ne!(
                prev_slot & 1,
                frame_slot & 1,
                "DuplicateLast must copy from the alternate GuideRing slot"
            );
            let prev_chroma = guide_ring
                .slot(prev_slot)
                .pyramid_chroma
                .as_ref()
                .expect("previous pyramid_chroma allocated for DuplicateLast");
            let curr_chroma = slot
                .pyramid_chroma
                .as_ref()
                .expect("current pyramid_chroma allocated for DuplicateLast");
            client.copy(prev_chroma, curr_chroma)?;
        },
    }

    let downsample_chroma = matches!(chroma, ChromaInput::Planes { .. });
    let chroma_binding = slot.pyramid_chroma.as_ref().unwrap_or(placeholder);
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
            has_chroma: u32::from(downsample_chroma),
        };
        let down_groups = [dst.width.div_ceil(GUIDE_TILE), dst.height.div_ceil(GUIDE_TILE), 1];
        let down_bindings = [
            slot.pyramid_luma.whole(),
            slot.pyramid_sigma.whole(),
            chroma_binding.whole(),
        ];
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
            sigma_stride: (16 / level.scale).max(1),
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
