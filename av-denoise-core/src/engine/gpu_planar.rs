use std::fmt::Debug;
use std::ops::Range;

use super::align::StorageAlign;
use super::gpu_passthrough::GpuPassthroughRing;
use super::{
    BufferSize,
    ChromaLayout,
    DevicePlane,
    Engine,
    EngineSpec,
    EngineTiming,
    Geometry,
    PassGeometry,
    PassSpec,
    PassTimings,
    PlaneSource,
    SampleFormat,
    WindowSpan,
};
use crate::error::Error;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::gpu::luma_ring::GpuLumaMotionRing;
use crate::motion::gpu::producer::GpuPairModelProducer;
use crate::motion::gpu::shared::{GpuModelRing, GpuSharedMotion};
use crate::motion::pass::grid::fine_motion_ctx;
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
use crate::nl4d::gpu::engine::GpuNl4d;
use crate::nl4d::grain::{GrainChunk, GrainChunks};
use crate::nlmeans::denoiser::{check_u32_indexable, lookahead_frames, reads_scene};
use crate::nlmeans::gpu::engine::GpuNlmeans;
use crate::nlmeans::{ChannelMode, resolve_params};
use crate::noise::colour::ColourGrid;
use crate::noise::gpu::colour_blocks::{GpuColourBlocks, GpuColourSource};
use crate::tune::GpuEngineKernels;

const MODEL_RING_MARGIN: u32 = 2;
const PRODUCER_PYRAMID_SLOTS: u32 = 2;
const PRODUCER_SEARCH_RADIUS: u32 = 4;

pub(crate) const GRAY_WARNING: &str = "the source has no colour planes, so denoising may be less effective";

pub(crate) fn stream_warning(geometry: &Geometry) -> Option<&'static str> {
    let gray = geometry.chroma == ChromaLayout::Gray;
    gray.then_some(GRAY_WARNING)
}

#[cfg(test)]
pub(crate) use super::PlaneSource as GpuPlaneSource;

#[derive(Debug, Clone, Copy)]
enum PlaneGroup {
    Luma,
    Chroma,
}

impl PlaneGroup {
    fn indices(self, layout: ChromaLayout) -> Range<usize> {
        match self {
            PlaneGroup::Luma => 0..1,
            PlaneGroup::Chroma => 1..layout.plane_count(),
        }
    }
}

/// One pass of a [GpuPlanarEngine], cleaning either luma or chroma.
pub(crate) enum GpuFramePass {
    Nlmeans(Box<GpuNlmeans>),
    Nl4d(Box<GpuNl4d>),
}

impl GpuFramePass {
    pub(crate) fn push(&mut self, planes: &[GpuBuffer]) -> Result<usize, Error> {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.push(planes),
            GpuFramePass::Nl4d(engine) => engine.push(planes),
        }
    }

    pub(crate) fn push_context(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.context(planes),
            GpuFramePass::Nl4d(engine) => engine.push_context(planes),
        }
    }

    pub(crate) fn emit_into(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.emit_into(planes),
            GpuFramePass::Nl4d(engine) => engine.emit_into(planes),
        }
    }

    pub(crate) fn finish(&mut self) -> Result<usize, Error> {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.flush(),
            GpuFramePass::Nl4d(engine) => engine.finish(),
        }
    }

    fn reset(&mut self) {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.reset(),
            GpuFramePass::Nl4d(engine) => engine.reset(),
        }
    }

    fn window_span(&self) -> WindowSpan {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.window_span(),
            GpuFramePass::Nl4d(engine) => engine.window_span(),
        }
    }

    fn max_held_frames(&self) -> usize {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.max_held_frames(),
            GpuFramePass::Nl4d(engine) => engine.max_held_frames(),
        }
    }

    fn drain_grain_chunks(&mut self) -> Result<Vec<GrainChunk>, Error> {
        match self {
            GpuFramePass::Nlmeans(_) => Ok(Vec::new()),
            GpuFramePass::Nl4d(engine) => engine.drain_grain_chunks(),
        }
    }

    fn timing(&mut self) -> EngineTiming {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.timings(),
            GpuFramePass::Nl4d(engine) => engine.timing(),
        }
    }

    fn sample_device_time(&mut self, every: u32) {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.sample_device_time(every),
            GpuFramePass::Nl4d(engine) => engine.sample_device_time(every),
        }
    }

    pub(crate) fn next_frame(&self) -> u32 {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.next_frame(),
            GpuFramePass::Nl4d(engine) => engine.next_frame(),
        }
    }

    fn emitted_frame(&self) -> Option<u32> {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.emitted_frame(),
            GpuFramePass::Nl4d(engine) => engine.emitted_frame(),
        }
    }

    fn guides_only(&self) -> bool {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.guides_only(),
            GpuFramePass::Nl4d(engine) => engine.guides_only(),
        }
    }

    pub(crate) fn measure_colour(&mut self, source: GpuColourSource) -> Result<(), Error> {
        match self {
            GpuFramePass::Nlmeans(engine) => {
                engine.measure_colour(source);
                Ok(())
            },
            GpuFramePass::Nl4d(engine) => engine.measure_colour(source),
        }
    }

    #[cfg(test)]
    fn colour_cells_for_test(&self) -> Option<&crate::noise::gpu::colour::GpuColourCells> {
        match self {
            GpuFramePass::Nlmeans(_) => None,
            GpuFramePass::Nl4d(engine) => engine.colour_cells_for_test(),
        }
    }

    #[cfg(test)]
    fn colour_gains_for_test(&self) -> Option<&GpuBuffer> {
        match self {
            GpuFramePass::Nlmeans(_) => None,
            GpuFramePass::Nl4d(engine) => engine.colour_gains_for_test(),
        }
    }

    #[cfg(test)]
    fn scene_limits_for_test(&self) -> Option<(f32, f32)> {
        match self {
            GpuFramePass::Nlmeans(engine) => engine.scene_limits_for_test(),
            GpuFramePass::Nl4d(engine) => engine.scene_limits_for_test(),
        }
    }
}

fn check_gpu_planes(geometry: &Geometry, planes: &[GpuBuffer], format: SampleFormat) -> Result<(), Error> {
    let expected = geometry.chroma.plane_count();
    if planes.len() != expected {
        let message = format!("expected {expected} planes, got {}", planes.len());
        return Err(Error::PlaneMismatch(message));
    }

    check_gpu_plane_sizes(geometry, planes, 0, format)
}

fn check_gpu_plane_sizes(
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
struct StagedGpuFrame<'s> {
    source: &'s mut dyn PlaneSource,
    geometry: Geometry,
    luma: Option<Vec<GpuBuffer>>,
    chroma: Option<Vec<GpuBuffer>>,
}

impl<'s> StagedGpuFrame<'s> {
    fn new(source: &'s mut dyn PlaneSource, geometry: Geometry) -> Self {
        Self {
            source,
            geometry,
            luma: None,
            chroma: None,
        }
    }

    fn buffers(&mut self, group: PlaneGroup) -> Result<&[GpuBuffer], Error> {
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
            check_gpu_plane_sizes(&self.geometry, &uploaded, indices.start, input)?;
            *slot = Some(uploaded);
        }

        let buffers = slot.as_deref().expect("the group was just uploaded");
        Ok(buffers)
    }
}

/// Rust-gpu engine over every plane of a frame, running a luma pass, a chroma pass, or both.
///
/// Uncleaned plane groups pass through a [GpuPassthroughRing] word for word. With a
/// [GpuPairModelProducer], each frame's luma plane is fitted into a camera model before the
/// passes see it. With a [GpuLumaMotionRing], the chroma pass refines luma's motion.
pub(crate) struct GpuPlanarEngine {
    client: GpuClient,
    geometry: Geometry,
    luma: Option<GpuFramePass>,
    chroma: Option<GpuFramePass>,
    producer: Option<GpuPairModelProducer>,
    luma_motion: Option<GpuLumaMotionRing>,
    colour: Option<GpuColourBlocks>,
    passthrough: Option<GpuPassthroughRing>,
    warning: Option<&'static str>,
    stream_started: bool,
    poisoned: bool,
}

impl GpuPlanarEngine {
    /// Builds the engine from `spec` using baseline kernels for every pass.
    #[cfg(test)]
    pub(crate) fn from_spec(client: &GpuClient, spec: &EngineSpec) -> Result<Self, Error> {
        Self::from_spec_with_kernels(client, spec, |_| GpuEngineKernels::default(), true)
    }

    /// Builds the engine from `spec`, picking each pass's candidates from `kernels`.
    pub(crate) fn from_spec_with_kernels(
        client: &GpuClient,
        spec: &EngineSpec,
        mut kernels: impl FnMut(&PassSpec) -> GpuEngineKernels,
        warns: bool,
    ) -> Result<Self, Error> {
        spec.validate()?;

        let geometry = spec.geometry();
        let (producer, ring) = build_pair_model_producer(client, spec)?;
        let luma_motion_ring = build_luma_motion_ring(client, spec)?;
        let (luma_motion, chroma_motion) = match ring {
            Some(ring) => {
                let (luma, chroma) = GpuSharedMotion::pair(ring, luma_motion_ring.clone());
                (Some(luma), Some(chroma))
            },
            None => (None, None),
        };

        let (luma, chroma) = spec.passes();
        let guide = guide_pass_for(spec);
        let guides_only = guide.is_some();
        let luma_pass = luma
            .or(guide)
            .map(|pass| {
                let pass_kernels = kernels(&pass);
                build_gpu_pass(client, &pass, pass_kernels, luma_motion, guides_only)
            })
            .transpose()?;
        let chroma_pass = chroma
            .map(|pass| {
                let pass_kernels = kernels(&pass);
                build_gpu_pass(client, &pass, pass_kernels, chroma_motion, false)
            })
            .transpose()?;

        let colour = build_colour_blocks(client, spec)?;

        Self::new(
            client,
            geometry,
            luma_pass,
            chroma_pass,
            producer,
            luma_motion_ring,
            colour,
            warns,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a part the spec built for the engine"
    )]
    pub(crate) fn new(
        client: &GpuClient,
        geometry: Geometry,
        luma: Option<GpuFramePass>,
        chroma: Option<GpuFramePass>,
        producer: Option<GpuPairModelProducer>,
        luma_motion: Option<GpuLumaMotionRing>,
        colour: Option<GpuColourBlocks>,
        warns: bool,
    ) -> Result<Self, Error> {
        let gray = geometry.chroma == ChromaLayout::Gray;
        let warning = if warns { stream_warning(&geometry) } else { None };

        let mut engine = Self {
            client: client.clone(),
            geometry,
            luma,
            chroma,
            producer,
            luma_motion,
            colour,
            passthrough: None,
            warning,
            stream_started: false,
            poisoned: false,
        };

        let passes_through = !gray && engine.cleans_luma() != engine.chroma.is_some();
        if passes_through {
            let ring = engine.passthrough_ring(client)?;
            engine.passthrough = Some(ring);
        }

        engine.attach_colour()?;

        Ok(engine)
    }

    fn attach_colour(&mut self) -> Result<(), Error> {
        let Some(colour) = self.colour.clone() else {
            return Ok(());
        };

        let cleans_luma = self.cleans_luma();
        let luma = self.luma.as_mut().filter(|_| cleans_luma);
        if let Some(pass) = luma {
            let source = colour.source(ColourGrid::Luma);
            pass.measure_colour(source)?;
        }

        if let Some(pass) = self.chroma.as_mut() {
            let source = colour.source(ColourGrid::Chroma);
            pass.measure_colour(source)?;
        }

        Ok(())
    }

    fn measure_colour(&mut self, planes: &[GpuBuffer], frame: u32) -> Result<(), Error> {
        let Some(colour) = self.colour.as_ref() else {
            return Ok(());
        };

        let trio = [&planes[0], &planes[1], &planes[2]];
        let queued = colour.queue(trio, frame);
        if let Err(error) = queued {
            self.poisoned = true;
            return Err(Error::from(error));
        }

        Ok(())
    }

    fn measure_staged_colour(&mut self, frame: u32, staged: &mut StagedGpuFrame<'_>) -> Result<(), Error> {
        if self.colour.is_none() {
            return Ok(());
        }

        let mut buffers = staged.buffers(PlaneGroup::Luma)?.to_vec();
        let chroma = staged.buffers(PlaneGroup::Chroma)?;
        buffers.extend_from_slice(chroma);

        self.measure_colour(&buffers, frame)
    }

    fn passthrough_ring(&self, client: &GpuClient) -> Result<GpuPassthroughRing, Error> {
        let slots = self.lead().max_held_frames() + 1;
        let (index, planes) = if self.cleans_luma() { (1, 2) } else { (0, 1) };
        let (width, height) = self.geometry.plane_dims(index);
        let pixels = u64::from(width) * u64::from(height);
        let bytes = self.geometry.input.plane_bytes(pixels);

        let ring = GpuPassthroughRing::new(client, slots, planes, bytes)?;
        Ok(ring)
    }

    #[cfg(test)]
    pub(crate) fn models_for_test(&self) -> Option<GpuModelRing> {
        let producer = self.producer.as_ref()?;
        let buffer = producer.models().clone();
        let depth = producer.depth();
        Some(GpuModelRing::from_buffer(buffer, depth))
    }

    #[cfg(test)]
    pub(crate) fn colour_cells_for_test(&self) -> [Option<&crate::noise::gpu::colour::GpuColourCells>; 2] {
        let luma = self.luma.as_ref();
        let chroma = self.chroma.as_ref();

        [luma, chroma].map(|pass| pass.and_then(GpuFramePass::colour_cells_for_test))
    }

    #[cfg(test)]
    pub(crate) fn colour_gains_for_test(&self) -> [Option<&GpuBuffer>; 2] {
        let luma = self.luma.as_ref();
        let chroma = self.chroma.as_ref();

        [luma, chroma].map(|pass| pass.and_then(GpuFramePass::colour_gains_for_test))
    }

    #[cfg(test)]
    pub(crate) fn scene_limits_for_test(&self) -> Option<(f32, f32)> {
        let luma = self.luma.as_ref()?;
        luma.scene_limits_for_test()
    }

    fn fit_pair_model(&mut self, luma: &GpuBuffer, frame: u32) -> Result<(), Error> {
        let Some(producer) = self.producer.as_mut() else {
            return Ok(());
        };

        let pushed = producer.push(&self.client, luma, frame);
        if let Err(error) = pushed {
            self.poisoned = true;
            return Err(Error::from(error));
        }

        Ok(())
    }

    fn lead(&self) -> &GpuFramePass {
        let luma = self.luma.as_ref();
        let chroma = self.chroma.as_ref();
        let pass = luma.or(chroma);
        pass.expect("a validated spec has at least one pass")
    }

    fn cleans_luma(&self) -> bool {
        let luma = self.luma.as_ref();
        luma.is_some_and(|pass| !pass.guides_only())
    }

    fn uncleaned_group(&self) -> PlaneGroup {
        if self.cleans_luma() {
            PlaneGroup::Chroma
        } else {
            PlaneGroup::Luma
        }
    }

    fn uncleaned<'p>(&self, planes: &'p [GpuBuffer]) -> &'p [GpuBuffer] {
        let group = self.uncleaned_group();
        let indices = group.indices(self.geometry.chroma);
        &planes[indices]
    }

    fn start_stream(&mut self) {
        if self.stream_started {
            return;
        }

        self.stream_started = true;
        if let Some(warning) = self.warning {
            tracing::warn!("{warning}");
        }
    }

    fn check_usable(&self) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::NeedsReset);
        }

        Ok(())
    }

    fn forward<T, F>(&mut self, mut call: F) -> Result<T, Error>
    where
        T: PartialEq + Debug,
        F: FnMut(&mut GpuFramePass, PlaneGroup) -> Result<T, Error>,
    {
        let passes = [
            (self.luma.as_mut(), PlaneGroup::Luma),
            (self.chroma.as_mut(), PlaneGroup::Chroma),
        ];

        let mut agreed: Option<T> = None;
        let mut failure = None;
        for (pass, group) in passes {
            let Some(pass) = pass else {
                continue;
            };

            let value = match call(pass, group) {
                Ok(value) => value,
                Err(error) => {
                    failure = Some(error);
                    break;
                },
            };

            match agreed.as_ref() {
                Some(first) if *first != value => {
                    let message = format!("the luma pass returned {first:?} but the chroma pass {value:?}");
                    let error = anyhow::anyhow!(message);
                    failure = Some(Error::Gpu(error));
                    break;
                },
                _ => agreed = Some(value),
            }
        }

        if let Some(error) = failure {
            let partial = agreed.is_some();
            if partial {
                self.poisoned = true;
            }

            return Err(error);
        }

        let value = agreed.expect("a validated spec has at least one pass");
        Ok(value)
    }

    fn forward_planes<T, F>(&mut self, planes: &[GpuBuffer], mut call: F) -> Result<T, Error>
    where
        T: PartialEq + Debug,
        F: FnMut(&mut GpuFramePass, &[GpuBuffer]) -> Result<T, Error>,
    {
        let layout = self.geometry.chroma;

        self.forward(|pass, group| {
            let indices = group.indices(layout);
            call(pass, &planes[indices])
        })
    }

    fn store_uncleaned(&mut self, frame: u32, planes: &[GpuBuffer]) -> Result<(), Error> {
        let Some(ring) = self.passthrough.as_ref() else {
            return Ok(());
        };

        let uncleaned = self.uncleaned(planes);
        let stored = ring.store(frame, uncleaned);
        if let Err(error) = stored {
            self.poisoned = true;
            return Err(Error::from(error));
        }

        Ok(())
    }

    fn store_staged(&mut self, frame: u32, staged: &mut StagedGpuFrame<'_>) -> Result<(), Error> {
        let Some(ring) = self.passthrough.as_ref() else {
            return Ok(());
        };

        let group = self.uncleaned_group();
        let buffers = staged.buffers(group)?;
        ring.store(frame, buffers)?;

        Ok(())
    }

    pub(crate) fn push(&mut self, planes: &[GpuBuffer]) -> Result<usize, Error> {
        self.check_usable()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.input)?;
        self.start_stream();

        let frame = self.lead().next_frame();
        self.fit_pair_model(&planes[0], frame)?;
        self.measure_colour(planes, frame)?;

        let ready = self.forward_planes(planes, |pass, pass_planes| pass.push(pass_planes))?;
        self.store_uncleaned(frame, planes)?;

        Ok(ready)
    }

    pub(crate) fn push_from(&mut self, source: &mut dyn PlaneSource) -> Result<usize, Error> {
        self.check_usable()?;
        self.start_stream();

        let frame = self.lead().next_frame();
        let geometry = self.geometry;
        let mut staged = StagedGpuFrame::new(source, geometry);
        if self.producer.is_some() {
            let buffers = staged.buffers(PlaneGroup::Luma)?;
            self.fit_pair_model(&buffers[0], frame)?;
        }

        self.measure_staged_colour(frame, &mut staged)?;

        let ready = self.forward(|pass, group| {
            let buffers = staged.buffers(group)?;
            pass.push(buffers)
        })?;

        if let Err(error) = self.store_staged(frame, &mut staged) {
            self.poisoned = true;
            return Err(error);
        }

        Ok(ready)
    }

    pub(crate) fn push_context(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        self.check_usable()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.input)?;
        self.start_stream();

        let frame = self.lead().next_frame();
        self.fit_pair_model(&planes[0], frame)?;
        self.measure_colour(planes, frame)?;

        self.forward_planes(planes, |pass, pass_planes| pass.push_context(pass_planes))?;
        self.store_uncleaned(frame, planes)?;

        Ok(())
    }

    pub(crate) fn emit_into(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        self.check_usable()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.output)?;

        self.forward_planes(planes, |pass, pass_planes| pass.emit_into(pass_planes))?;

        let Some(ring) = self.passthrough.as_ref() else {
            return Ok(());
        };

        let lead = self.lead();
        let frame = lead.emitted_frame();
        let frame = frame.expect("a pass names the frame of every emit");
        let newest = lead.next_frame();
        let behind = newest.saturating_sub(frame) as usize;
        debug_assert!(
            behind <= ring.slots(),
            "frame {frame} left the ring before its emit"
        );

        let uncleaned = self.uncleaned(planes);
        let loaded = ring.load(frame, uncleaned);
        if let Err(error) = loaded {
            self.poisoned = true;
            return Err(Error::from(error));
        }

        Ok(())
    }

    pub(crate) fn finish(&mut self) -> Result<usize, Error> {
        self.check_usable()?;
        self.stream_started = false;

        self.forward(|pass, _| pass.finish())
    }

    pub(crate) fn reset(&mut self) {
        let passes = [self.luma.as_mut(), self.chroma.as_mut()];
        for pass in passes.into_iter().flatten() {
            pass.reset();
        }

        if let Some(producer) = self.producer.as_mut() {
            producer.reset();
        }

        if let Some(ring) = self.luma_motion.as_ref() {
            ring.clear();
        }

        if let Some(colour) = self.colour.as_ref() {
            colour.clear();
        }

        self.stream_started = false;
        self.poisoned = false;
    }

    pub(crate) fn window_span(&self) -> WindowSpan {
        self.lead().window_span()
    }

    pub(crate) fn max_held_frames(&self) -> usize {
        self.lead().max_held_frames()
    }

    pub(crate) fn drain_grain_chunks(&mut self) -> Result<GrainChunks, Error> {
        self.check_usable()?;

        let mut drained = GrainChunks::default();

        let luma = self.luma.as_mut();
        if let Some(luma) = luma.filter(|pass| !pass.guides_only()) {
            drained.luma = luma.drain_grain_chunks()?;
        }

        if let Some(chroma) = self.chroma.as_mut() {
            drained.chroma = chroma.drain_grain_chunks()?;
        }

        Ok(drained)
    }

    pub(crate) fn timing(&mut self) -> PassTimings {
        let cleans_luma = self.cleans_luma();
        let luma = self.luma.as_mut().map(|pass| pass.timing());
        let chroma = self.chroma.as_mut().map(|pass| pass.timing());

        let guide = luma.filter(|_| !cleans_luma);
        let Some(guide) = guide else {
            return PassTimings { luma, chroma };
        };

        let chroma = chroma.map(|timing| EngineTiming {
            device_time: timing.device_time + guide.device_time,
            ..timing
        });

        PassTimings { luma: None, chroma }
    }

    pub(crate) fn sample_device_time(&mut self, every: u32) {
        let passes = [self.luma.as_mut(), self.chroma.as_mut()];
        for pass in passes.into_iter().flatten() {
            pass.sample_device_time(every);
        }
    }
}

impl Engine for GpuPlanarEngine {
    fn push(&mut self, planes: &[DevicePlane<'_>]) -> Result<usize, Error> {
        self.check_usable()?;
        self.geometry.check_planes(planes, self.geometry.input)?;
        let buffers: Vec<GpuBuffer> = planes.iter().map(|plane| plane.buffer().clone()).collect();
        GpuPlanarEngine::push(self, &buffers)
    }

    fn push_from(&mut self, source: &mut dyn PlaneSource) -> Result<usize, Error> {
        GpuPlanarEngine::push_from(self, source)
    }

    fn push_context(&mut self, planes: &[DevicePlane<'_>]) -> Result<(), Error> {
        self.check_usable()?;
        self.geometry.check_planes(planes, self.geometry.input)?;
        let buffers: Vec<GpuBuffer> = planes.iter().map(|plane| plane.buffer().clone()).collect();
        GpuPlanarEngine::push_context(self, &buffers)
    }

    fn emit_into(&mut self, planes: &[DevicePlane<'_>]) -> Result<(), Error> {
        self.check_usable()?;
        self.geometry.check_planes(planes, self.geometry.output)?;
        let buffers: Vec<GpuBuffer> = planes.iter().map(|plane| plane.buffer().clone()).collect();
        GpuPlanarEngine::emit_into(self, &buffers)
    }

    fn finish(&mut self) -> Result<usize, Error> {
        GpuPlanarEngine::finish(self)
    }

    fn reset(&mut self) {
        GpuPlanarEngine::reset(self)
    }

    fn window_span(&self) -> WindowSpan {
        GpuPlanarEngine::window_span(self)
    }

    fn max_held_frames(&self) -> usize {
        GpuPlanarEngine::max_held_frames(self)
    }

    fn drain_grain_chunks(&mut self) -> Result<GrainChunks, Error> {
        GpuPlanarEngine::drain_grain_chunks(self)
    }

    fn timing(&mut self) -> PassTimings {
        GpuPlanarEngine::timing(self)
    }

    fn sample_device_time(&mut self, every: u32) {
        GpuPlanarEngine::sample_device_time(self, every)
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

fn guide_pass_for(spec: &EngineSpec) -> Option<PassSpec> {
    let (luma, chroma) = spec.passes();
    if luma.is_some() {
        return None;
    }

    let chroma = chroma?;
    chroma.motion()?;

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
            reads_scene(&params)
        },
        PassSpec::Nl4d { options, geometry } => GpuNl4d::measures_colour_for(options, geometry.channels),
    }
}

fn checked_times(count: Option<u64>, factor: u64) -> Option<u64> {
    count.and_then(|count| count.checked_mul(factor))
}

fn gpu_producer_buffer_sizes(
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
) -> Result<(Option<GpuPairModelProducer>, Option<GpuModelRing>), Error> {
    let luma_pass = luma_motion_pass_for(spec);
    let luma_motion = luma_pass.and_then(|pass| pass.motion());
    let Some(radius) = luma_motion else {
        return Ok((None, None));
    };

    let geometry = spec.geometry();
    let held = spec.max_held_frames() as u32;
    let window = 2 * radius + 1;
    let depth = held + window + MODEL_RING_MARGIN;

    let sizes = gpu_producer_buffer_sizes(client, geometry.width, geometry.height, depth);
    let indexable = check_u32_indexable(&sizes);
    indexable.map_err(Error::InvalidGeometry)?;

    let producer = GpuPairModelProducer::new(client, geometry.width, geometry.height, geometry.input, depth)?;
    let models = producer.models().clone();
    let ring = GpuModelRing::from_buffer(models, depth);

    Ok((Some(producer), Some(ring)))
}

pub(crate) fn build_luma_motion_ring(
    client: &GpuClient,
    spec: &EngineSpec,
) -> Result<Option<GpuLumaMotionRing>, Error> {
    let (_, chroma) = spec.passes();
    let Some(chroma_pass) = chroma else {
        return Ok(None);
    };

    if chroma_pass.motion().is_none() {
        return Ok(None);
    }

    let Some(luma_pass) = luma_motion_pass_for(spec) else {
        return Ok(None);
    };

    let Some(radius) = luma_pass.motion() else {
        return Ok(None);
    };

    let chroma_geometry = chroma_pass.geometry();
    let align = StorageAlign::from_gpu_client(client);
    let grid = fine_motion_ctx(chroma_geometry.width, chroma_geometry.height, 0, align);
    let subsampling = spec.geometry().chroma.subsampling();
    let reading_slots = lookahead_frames(radius);
    let ring = GpuLumaMotionRing::new(client, &grid, radius, subsampling, reading_slots)?;

    Ok(Some(ring))
}

pub(crate) fn build_colour_blocks(
    client: &GpuClient,
    spec: &EngineSpec,
) -> Result<Option<GpuColourBlocks>, Error> {
    let passes = spec.pass_specs();
    let pools = passes.iter().any(pass_measures_colour);
    if !pools {
        return Ok(None);
    }

    let geometry = spec.geometry();
    let held = passes.iter().map(PassSpec::max_held_frames);
    let held_frames = held.max().unwrap_or(0);
    let blocks = GpuColourBlocks::new(client, geometry, held_frames)?;

    Ok(blocks)
}

pub(crate) fn build_gpu_pass(
    client: &GpuClient,
    pass: &PassSpec,
    kernels: GpuEngineKernels,
    motion: Option<GpuSharedMotion>,
    guides_only: bool,
) -> Result<GpuFramePass, Error> {
    match *pass {
        PassSpec::Nlmeans { algorithm, geometry } => {
            let engine = GpuNlmeans::with_kernels(client, algorithm, geometry, kernels, motion, guides_only)?;
            Ok(GpuFramePass::Nlmeans(Box::new(engine)))
        },
        PassSpec::Nl4d { options, geometry } => {
            let engine = GpuNl4d::with_kernels(client, options, geometry, kernels, motion, guides_only)?;
            Ok(GpuFramePass::Nl4d(Box::new(engine)))
        },
    }
}
