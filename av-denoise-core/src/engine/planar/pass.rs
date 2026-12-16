use std::ops::Range;

use crate::engine::align::StorageAlign;
use crate::engine::{
    BufferSize,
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
use crate::front::{FrontParams, check_u32_indexable, lookahead_frames, reads_scene};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::grain::GrainChunk;
use crate::motion::global::producer::PairModelProducer;
use crate::motion::luma_ring::LumaMotionRing;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::shared::{ModelRing, SharedMotion};
use crate::motion::{
    FIT_LANES,
    FIT_THREADS,
    MAX_PYRAMID_LEVELS,
    MODEL_WORDS,
    MotionCtx,
    PRODUCER_BLKSIZE,
    PRODUCER_STEP,
    pyramid_pixels_per_frame,
};
use crate::nl4d::engine::Nl4d;
use crate::nlmeans::engine::Nlmeans;
use crate::nlmeans::resolve_params;
use crate::noise::colour_blocks::{ColourBlocks, ColourSource};
use crate::options::ChannelMode;
use crate::tune::EngineKernels;

const MODEL_RING_MARGIN: u32 = 2;
const PRODUCER_PYRAMID_SLOTS: u32 = 2;
const PRODUCER_SEARCH_RADIUS: u32 = 4;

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

    pub(crate) fn push_context(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        match self {
            FramePass::Nlmeans(engine) => engine.context(planes),
            FramePass::Nl4d(engine) => engine.push_context(planes),
        }
    }

    pub(crate) fn emit_into(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        match self {
            FramePass::Nlmeans(engine) => engine.emit_into(planes),
            FramePass::Nl4d(engine) => engine.emit_into(planes),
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

    pub(crate) fn measure_colour(&mut self, source: ColourSource) -> Result<(), Error> {
        match self {
            FramePass::Nlmeans(engine) => {
                engine.measure_colour(source);
                Ok(())
            },
            FramePass::Nl4d(engine) => engine.measure_colour(source),
        }
    }

    #[cfg(test)]
    pub(super) fn colour_cells_for_test(&self) -> Option<&crate::noise::colour::ColourCells> {
        match self {
            FramePass::Nlmeans(_) => None,
            FramePass::Nl4d(engine) => engine.colour_cells_for_test(),
        }
    }

    #[cfg(test)]
    pub(super) fn colour_gains_for_test(&self) -> Option<&GpuBuffer> {
        match self {
            FramePass::Nlmeans(_) => None,
            FramePass::Nl4d(engine) => engine.colour_gains_for_test(),
        }
    }

    #[cfg(test)]
    pub(super) fn scene_limits_for_test(&self) -> Option<(f32, f32)> {
        match self {
            FramePass::Nlmeans(engine) => engine.scene_limits_for_test(),
            FramePass::Nl4d(engine) => engine.scene_limits_for_test(),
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

fn checked_times(count: Option<u64>, factor: u64) -> Option<u64> {
    count.and_then(|count| count.checked_mul(factor))
}

fn producer_buffer_sizes(
    client: &GpuClient,
    luma_width: u32,
    luma_height: u32,
    depth: u32,
) -> Vec<BufferSize> {
    let align = StorageAlign::from_gpu_client(client);
    let ctx = MotionCtx::new(
        PRODUCER_BLKSIZE,
        PRODUCER_STEP,
        PRODUCER_SEARCH_RADIUS,
        MAX_PYRAMID_LEVELS,
        luma_width,
        luma_height,
        align,
    );

    let slots = u64::from(PRODUCER_PYRAMID_SLOTS);
    let per_frame = pyramid_pixels_per_frame(luma_width, luma_height, ctx.pyramid_levels, align);
    let per_frame = u64::try_from(per_frame).ok();
    let pyramid = checked_times(per_frame, slots);

    let blocks = u64::from(ctx.blocks_x).checked_mul(u64::from(ctx.blocks_y));
    let field_bytes = checked_times(blocks, 2 * size_of::<i32>() as u64);
    let field_bytes = field_bytes.and_then(|bytes| align.checked_pad_bytes(bytes));
    let field = field_bytes.map(|bytes| bytes / size_of::<i32>() as u64);
    let sad_bytes = checked_times(blocks, size_of::<f32>() as u64);
    let sad_bytes = sad_bytes.and_then(|bytes| align.checked_pad_bytes(bytes));
    let sad_stride = sad_bytes.map(|bytes| bytes / size_of::<f32>() as u64);
    let sad = checked_times(sad_stride, 3);
    let plane = u64::from(luma_width) * u64::from(luma_height);

    let partial_count = blocks.map(|blocks| blocks.div_ceil(u64::from(FIT_THREADS)));
    let partials = checked_times(partial_count, u64::from(FIT_LANES));
    let ring = u64::from(depth) * u64::from(MODEL_WORDS);

    vec![
        ("pair model pyramid", pyramid),
        ("pair model field", field),
        ("pair model SAD", sad),
        ("pair model luma", Some(plane)),
        ("pair model luma rows", Some(plane)),
        ("pair model fit weights", blocks),
        ("pair model fit partials", partials),
        ("pair model ring", Some(ring)),
    ]
}

pub(crate) fn build_pair_model_producer(
    client: &GpuClient,
    spec: &EngineSpec,
) -> Result<(Option<PairModelProducer>, Option<ModelRing>), Error> {
    let luma_pass = luma_motion_pass_for(spec);
    let luma_motion = luma_pass.and_then(|pass| pass_motion_radius(&pass));
    let Some(radius) = luma_motion else {
        return Ok((None, None));
    };

    let geometry = spec.geometry();
    let held = spec.max_held_frames() as u32;
    let window = 2 * radius + 1;
    let depth = held + window + MODEL_RING_MARGIN;

    let sizes = producer_buffer_sizes(client, geometry.width, geometry.height, depth);
    let indexable = check_u32_indexable(&sizes);
    indexable.map_err(Error::InvalidGeometry)?;

    let producer = PairModelProducer::new(client, geometry.width, geometry.height, geometry.input, depth)?;
    let models = producer.models().clone();
    let ring = ModelRing::from_buffer(models, depth);

    Ok((Some(producer), Some(ring)))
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
    let reading_slots = lookahead_frames(radius);
    let subpixel = matches!(
        chroma_pass,
        PassSpec::Nl4d { options, .. } if options.stabilize.is_some()
    );
    let ring = LumaMotionRing::new(client, &grid, radius, subsampling, reading_slots, subpixel)?;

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
) -> Result<FramePass, Error> {
    match *pass {
        PassSpec::Nlmeans { algorithm, geometry } => {
            let engine = Nlmeans::with_kernels(client, algorithm, geometry, kernels, motion, guides_only)?;
            Ok(FramePass::Nlmeans(Box::new(engine)))
        },
        PassSpec::Nl4d { options, geometry } => {
            let engine = Nl4d::with_kernels(client, options, geometry, kernels, motion, guides_only)?;
            Ok(FramePass::Nl4d(Box::new(engine)))
        },
    }
}
