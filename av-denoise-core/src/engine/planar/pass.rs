use std::ops::Range;

use crate::engine::align::StorageAlign;
use crate::engine::{
    ChromaLayout,
    EngineSpec,
    EngineTiming,
    Geometry,
    PassGeometry,
    PassSpec,
    PlaneSource,
    SampleFormat,
    WindowSpan,
};
use crate::error::Error;
use crate::front::{FrontParams, MotionChroma, lookahead_frames, reads_scene};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::grain::{GrainChunk, IndexedGrainChunk};
use crate::motion::luma_ring::LumaMotionRing;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::shared::SharedMotion;
use crate::nl4d::engine::Nl4d;
use crate::nlmeans::engine::Nlmeans;
use crate::nlmeans::resolve_params;
use crate::noise::colour_blocks::{ColourBlocks, ColourSource};
use crate::options::ChannelMode;
use crate::tune::EngineKernels;

#[derive(Debug, Clone, Copy)]
pub(super) enum PlaneGroup {
    Luma,
    Chroma,
}

impl PlaneGroup {
    pub(super) fn indices(self, layout: ChromaLayout) -> Range<usize> {
        match self {
            PlaneGroup::Luma => 0..1,
            PlaneGroup::Chroma => 1..layout.plane_count(),
        }
    }
}

/// One pass of a [PlanarEngine](super::PlanarEngine), cleaning either luma or chroma.
pub(crate) enum FramePass {
    Nlmeans(Box<Nlmeans>),
    Nl4d(Box<Nl4d>),
}

impl FramePass {
    pub(crate) fn push(&mut self, planes: &[GpuBuffer]) -> Result<usize, Error> {
        match self {
            FramePass::Nlmeans(engine) => engine.push(planes),
            FramePass::Nl4d(engine) => engine.push(planes),
        }
    }

    pub(crate) fn push_with_chroma(
        &mut self,
        planes: &[GpuBuffer],
        chroma: Option<MotionChroma<'_>>,
    ) -> Result<usize, Error> {
        match self {
            FramePass::Nlmeans(engine) => engine.push_with_chroma(planes, chroma),
            FramePass::Nl4d(engine) => engine.push_with_chroma(planes, chroma),
        }
    }

    pub(crate) fn push_context(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        match self {
            FramePass::Nlmeans(engine) => engine.context(planes),
            FramePass::Nl4d(engine) => engine.push_context(planes),
        }
    }

    pub(crate) fn push_context_with_chroma(
        &mut self,
        planes: &[GpuBuffer],
        chroma: Option<MotionChroma<'_>>,
    ) -> Result<(), Error> {
        match self {
            FramePass::Nlmeans(engine) => engine.context_with_chroma(planes, chroma),
            FramePass::Nl4d(engine) => engine.push_context_with_chroma(planes, chroma),
        }
    }

    pub(crate) fn emit_into(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        match self {
            FramePass::Nlmeans(engine) => engine.emit_into(planes),
            FramePass::Nl4d(engine) => engine.emit_into(planes),
        }
    }

    pub(crate) fn emit_discard(&mut self) -> Result<(), Error> {
        match self {
            FramePass::Nlmeans(engine) => engine.emit_discard(),
            FramePass::Nl4d(engine) => engine.emit_discard(),
        }
    }

    pub(crate) fn finish(&mut self) -> Result<usize, Error> {
        match self {
            FramePass::Nlmeans(engine) => engine.flush(),
            FramePass::Nl4d(engine) => engine.finish(),
        }
    }

    pub(super) fn reset(&mut self) {
        match self {
            FramePass::Nlmeans(engine) => engine.reset(),
            FramePass::Nl4d(engine) => engine.reset(),
        }
    }

    pub(super) fn window_span(&self) -> WindowSpan {
        match self {
            FramePass::Nlmeans(engine) => engine.window_span(),
            FramePass::Nl4d(engine) => engine.window_span(),
        }
    }

    pub(super) fn max_held_frames(&self) -> usize {
        match self {
            FramePass::Nlmeans(engine) => engine.max_held_frames(),
            FramePass::Nl4d(engine) => engine.max_held_frames(),
        }
    }

    pub(super) fn drain_grain_chunks(&mut self) -> Result<Vec<GrainChunk>, Error> {
        match self {
            FramePass::Nlmeans(_) => Ok(Vec::new()),
            FramePass::Nl4d(engine) => engine.drain_grain_chunks(),
        }
    }

    pub(super) fn drain_indexed_grain_chunks(&mut self) -> Result<Vec<IndexedGrainChunk>, Error> {
        match self {
            FramePass::Nlmeans(_) => Ok(Vec::new()),
            FramePass::Nl4d(engine) => engine.drain_indexed_grain_chunks(),
        }
    }

    pub(super) fn discard_grain_chunks(&mut self) {
        match self {
            FramePass::Nlmeans(_) => {},
            FramePass::Nl4d(engine) => engine.discard_grain_chunks(),
        }
    }

    pub(super) fn timing(&mut self) -> EngineTiming {
        match self {
            FramePass::Nlmeans(engine) => engine.timings(),
            FramePass::Nl4d(engine) => engine.timing(),
        }
    }

    pub(super) fn sample_device_time(&mut self, every: u32) {
        match self {
            FramePass::Nlmeans(engine) => engine.sample_device_time(every),
            FramePass::Nl4d(engine) => engine.sample_device_time(every),
        }
    }

    pub(crate) fn next_frame(&self) -> u32 {
        match self {
            FramePass::Nlmeans(engine) => engine.next_frame(),
            FramePass::Nl4d(engine) => engine.next_frame(),
        }
    }

    pub(super) fn emitted_frame(&self) -> Option<u32> {
        match self {
            FramePass::Nlmeans(engine) => engine.emitted_frame(),
            FramePass::Nl4d(engine) => engine.emitted_frame(),
        }
    }

    pub(super) fn guides_only(&self) -> bool {
        match self {
            FramePass::Nlmeans(engine) => engine.guides_only(),
            FramePass::Nl4d(engine) => engine.guides_only(),
        }
    }

    pub(crate) fn measure_colour(&mut self, source: ColourSource) {
        match self {
            FramePass::Nlmeans(engine) => engine.measure_colour(source),
            FramePass::Nl4d(engine) => engine.measure_colour(source),
        }
    }

    #[cfg(test)]
    pub(super) fn scene_limits_for_test(&self) -> Option<(f32, f32)> {
        match self {
            FramePass::Nlmeans(engine) => engine.scene_limits_for_test(),
            FramePass::Nl4d(engine) => engine.scene_limits_for_test(),
        }
    }

    #[cfg(test)]
    pub(super) fn flow_has_chroma_for_test(&self) -> Option<bool> {
        match self {
            FramePass::Nlmeans(engine) => engine.flow_has_chroma_for_test(),
            FramePass::Nl4d(engine) => engine.flow_has_chroma_for_test(),
        }
    }

    #[cfg(test)]
    pub(super) fn flow_cut_count_for_test(&self, client: &GpuClient) -> usize {
        match self {
            FramePass::Nlmeans(engine) => engine.flow_cut_count_for_test(client),
            FramePass::Nl4d(engine) => engine.flow_cut_count_for_test(client),
        }
    }
}

pub(super) fn check_planes(
    geometry: &Geometry,
    planes: &[GpuBuffer],
    format: SampleFormat,
) -> Result<(), Error> {
    let expected = geometry.chroma.plane_count();
    if planes.len() != expected {
        let message = format!("expected {expected} planes, got {}", planes.len());
        return Err(Error::PlaneMismatch(message));
    }

    check_plane_sizes(geometry, planes, 0, format)
}

fn check_plane_sizes(
    geometry: &Geometry,
    planes: &[GpuBuffer],
    first: usize,
    format: SampleFormat,
) -> Result<(), Error> {
    for (offset, plane) in planes.iter().enumerate() {
        let index = first + offset;
        let needed = geometry.plane_bytes(index, format) as u64;
        let available = plane.bytes();
        if available < needed {
            let message = format!("plane {index} buffer holds {available} bytes, needs {needed}");
            return Err(Error::PlaneMismatch(message));
        }
    }

    Ok(())
}

/// A frame's planes uploaded from a [PlaneSource] one group at a time.
pub(super) struct StagedFrame<'s> {
    source: &'s mut dyn PlaneSource,
    geometry: Geometry,
    luma: Option<Vec<GpuBuffer>>,
    chroma: Option<Vec<GpuBuffer>>,
}

impl<'s> StagedFrame<'s> {
    pub(super) fn new(source: &'s mut dyn PlaneSource, geometry: Geometry) -> Self {
        Self {
            source,
            geometry,
            luma: None,
            chroma: None,
        }
    }

    pub(super) fn buffers(&mut self, group: PlaneGroup) -> Result<&[GpuBuffer], Error> {
        let indices = group.indices(self.geometry.chroma);
        let slot = match group {
            PlaneGroup::Luma => &mut self.luma,
            PlaneGroup::Chroma => &mut self.chroma,
        };

        if slot.is_none() {
            let uploaded = self.source.upload(indices.clone())?;
            if uploaded.len() != indices.len() {
                let message = format!("expected {} planes, got {}", indices.len(), uploaded.len());
                return Err(Error::PlaneMismatch(message));
            }

            let input = self.geometry.input;
            check_plane_sizes(&self.geometry, &uploaded, indices.start, input)?;
            *slot = Some(uploaded);
        }

        let buffers = slot.as_deref().expect("the group was just uploaded");
        Ok(buffers)
    }

    pub(super) fn luma_and_chroma(&mut self) -> Result<(&[GpuBuffer], &[GpuBuffer]), Error> {
        self.buffers(PlaneGroup::Luma)?;
        self.buffers(PlaneGroup::Chroma)?;

        let luma = self.luma.as_deref().expect("luma planes were just uploaded");
        let chroma = self.chroma.as_deref().expect("chroma planes were just uploaded");
        Ok((luma, chroma))
    }
}

fn luma_geometry_for(spec: &EngineSpec) -> PassGeometry {
    let geometry = spec.geometry();

    PassGeometry {
        width: geometry.width,
        height: geometry.height,
        channels: ChannelMode::Luma,
        input: geometry.input,
        output: geometry.output,
        full_range: geometry.full_range,
    }
}

fn pass_with_geometry(pass: &PassSpec, geometry: PassGeometry) -> PassSpec {
    match *pass {
        PassSpec::Nlmeans { algorithm, .. } => PassSpec::Nlmeans { algorithm, geometry },
        PassSpec::Nl4d { options, .. } => PassSpec::Nl4d { options, geometry },
    }
}

fn pass_motion_radius(pass: &PassSpec) -> Option<u32> {
    match pass {
        PassSpec::Nlmeans { algorithm, geometry } => {
            let params = resolve_params(algorithm, geometry.channels);
            let front_params = FrontParams::new(params.channels, params.temporal_radius, params.hq);
            let runs = front_params.compensates_motion() || reads_scene(&front_params);

            runs.then_some(params.temporal_radius)
        },
        PassSpec::Nl4d { options, geometry } => Nl4d::motion_pass_radius_for(options, geometry.channels),
    }
}

pub(super) fn guide_pass_for(spec: &EngineSpec) -> Option<PassSpec> {
    let (luma, chroma) = spec.passes();
    if luma.is_some() {
        return None;
    }

    let chroma = chroma?;
    pass_motion_radius(&chroma)?;

    let luma_geometry = luma_geometry_for(spec);
    let guide = pass_with_geometry(&chroma, luma_geometry);
    Some(guide)
}

fn luma_motion_pass_for(spec: &EngineSpec) -> Option<PassSpec> {
    let (luma, _) = spec.passes();
    luma.or_else(|| guide_pass_for(spec))
}

fn pass_measures_colour(pass: &PassSpec) -> bool {
    match pass {
        PassSpec::Nlmeans { algorithm, geometry } => {
            let params = resolve_params(algorithm, geometry.channels);
            let front_params = FrontParams::new(params.channels, params.temporal_radius, params.hq);
            reads_scene(&front_params)
        },
        PassSpec::Nl4d { options, geometry } => Nl4d::measures_colour_for(options, geometry.channels),
    }
}

pub(super) fn lockstep_post_stages_for(spec: &EngineSpec) -> u8 {
    match spec {
        EngineSpec::Nl4d { luma, chroma, .. } => {
            let luma_stages = luma.map_or(0, |opts| opts.post_stage_count());
            let chroma_stages = chroma.map_or(0, |opts| opts.post_stage_count());
            luma_stages.max(chroma_stages)
        },
        EngineSpec::Nlmeans { .. } => 0,
    }
}

pub(crate) fn build_luma_motion_ring(
    client: &GpuClient,
    spec: &EngineSpec,
) -> Result<Option<LumaMotionRing>, Error> {
    let (_, chroma) = spec.passes();
    let Some(chroma_pass) = chroma else {
        return Ok(None);
    };

    if pass_motion_radius(&chroma_pass).is_none() {
        return Ok(None);
    }

    let Some(luma_pass) = luma_motion_pass_for(spec) else {
        return Ok(None);
    };

    let Some(radius) = pass_motion_radius(&luma_pass) else {
        return Ok(None);
    };

    let chroma_geometry = chroma_pass.geometry();
    let align = StorageAlign::from_gpu_client(client);
    let grid = fine_motion_ctx(chroma_geometry.width, chroma_geometry.height, 0, align);
    let subsampling = spec.geometry().chroma.subsampling();
    let lockstep_post_stages = lockstep_post_stages_for(spec);
    let window_slots = LumaMotionRing::window_slots_for(radius, lockstep_post_stages);
    let reading_slots = lookahead_frames(radius);
    let subpixel = matches!(
        chroma_pass,
        PassSpec::Nl4d { options, .. }
            if options.grain_data || options.wiener.is_some() || options.stabilize.is_some()
    );
    let ring = LumaMotionRing::new(
        client,
        &grid,
        radius,
        subsampling,
        window_slots,
        reading_slots,
        subpixel,
    )?;

    Ok(Some(ring))
}

pub(crate) fn build_colour_blocks(
    client: &GpuClient,
    spec: &EngineSpec,
) -> Result<Option<ColourBlocks>, Error> {
    let passes = spec.pass_specs();
    let pools = passes.iter().any(pass_measures_colour);
    if !pools {
        return Ok(None);
    }

    let geometry = spec.geometry();
    let held = passes.iter().map(PassSpec::max_held_frames);
    let held_frames = held.max().unwrap_or(0);
    let blocks = ColourBlocks::new(client, geometry, held_frames)?;

    Ok(blocks)
}

pub(crate) fn build_pass(
    client: &GpuClient,
    pass: &PassSpec,
    kernels: EngineKernels,
    motion: Option<SharedMotion>,
    guides_only: bool,
    chroma_assisted: bool,
    lockstep_post_stages: u8,
) -> Result<FramePass, Error> {
    match *pass {
        PassSpec::Nlmeans { algorithm, geometry } => {
            let engine = Nlmeans::with_kernels(
                client,
                algorithm,
                geometry,
                kernels,
                motion,
                guides_only,
                chroma_assisted,
            )?;
            Ok(FramePass::Nlmeans(Box::new(engine)))
        },
        PassSpec::Nl4d { options, geometry } => {
            let engine = Nl4d::with_kernels(
                client,
                options,
                geometry,
                kernels,
                motion,
                guides_only,
                chroma_assisted,
                lockstep_post_stages,
            )?;
            Ok(FramePass::Nl4d(Box::new(engine)))
        },
    }
}
