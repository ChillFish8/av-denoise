mod pass;

use std::fmt::Debug;

#[cfg(test)]
pub(crate) use self::pass::{
    FramePass,
    build_colour_blocks,
    build_luma_motion_ring,
    build_pair_model_producer,
    build_pass,
};
#[cfg(not(test))]
use self::pass::{
    FramePass,
    build_colour_blocks,
    build_luma_motion_ring,
    build_pair_model_producer,
    build_pass,
};
use self::pass::{PlaneGroup, StagedFrame, check_planes, guide_pass_for};
use super::passthrough::PassthroughRing;
use super::{
    ChromaLayout,
    DevicePlane,
    Engine,
    EngineSpec,
    EngineTiming,
    Geometry,
    PassSpec,
    PassTimings,
    PlaneSource,
    WindowSpan,
};
use crate::error::Error;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::global::producer::PairModelProducer;
use crate::motion::luma_ring::LumaMotionRing;
#[cfg(test)]
use crate::motion::shared::ModelRing;
use crate::motion::shared::SharedMotion;
use crate::nl4d::grain::GrainChunks;
use crate::noise::colour::ColourGrid;
use crate::noise::colour_blocks::ColourBlocks;
use crate::tune::EngineKernels;

pub(crate) const GRAY_WARNING: &str = "the source has no colour planes, so denoising may be less effective";

pub(crate) fn stream_warning(geometry: &Geometry) -> Option<&'static str> {
    let gray = geometry.chroma == ChromaLayout::Gray;
    gray.then_some(GRAY_WARNING)
}

/// Engine over every plane of a frame, running a luma pass, a chroma pass, or both.
///
/// Uncleaned plane groups pass through a [PassthroughRing] word for word. With a
/// [PairModelProducer], each frame's luma plane is fitted into a camera model before the
/// passes see it. With a [LumaMotionRing], the chroma pass refines luma's motion.
pub(crate) struct PlanarEngine {
    client: GpuClient,
    geometry: Geometry,
    luma: Option<FramePass>,
    chroma: Option<FramePass>,
    producer: Option<PairModelProducer>,
    luma_motion: Option<LumaMotionRing>,
    colour: Option<ColourBlocks>,
    passthrough: Option<PassthroughRing>,
    warning: Option<&'static str>,
    stream_started: bool,
    poisoned: bool,
}

impl PlanarEngine {
    /// Builds the engine from `spec` using baseline kernels for every pass.
    #[cfg(test)]
    pub(crate) fn from_spec(client: &GpuClient, spec: &EngineSpec) -> Result<Self, Error> {
        Self::from_spec_with_kernels(client, spec, |_| EngineKernels::default(), true)
    }

    /// Builds the engine from `spec`, picking each pass's candidates from `kernels`.
    pub(crate) fn from_spec_with_kernels(
        client: &GpuClient,
        spec: &EngineSpec,
        mut kernels: impl FnMut(&PassSpec) -> EngineKernels,
        warns: bool,
    ) -> Result<Self, Error> {
        spec.validate()?;

        let geometry = spec.geometry();
        let (producer, ring) = build_pair_model_producer(client, spec)?;
        let luma_motion_ring = build_luma_motion_ring(client, spec)?;
        let (luma_motion, chroma_motion) = match ring {
            Some(ring) => {
                let (luma, chroma) = SharedMotion::pair(ring, luma_motion_ring.clone());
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
                build_pass(client, &pass, pass_kernels, luma_motion, guides_only)
            })
            .transpose()?;
        let chroma_pass = chroma
            .map(|pass| {
                let pass_kernels = kernels(&pass);
                build_pass(client, &pass, pass_kernels, chroma_motion, false)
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
        luma: Option<FramePass>,
        chroma: Option<FramePass>,
        producer: Option<PairModelProducer>,
        luma_motion: Option<LumaMotionRing>,
        colour: Option<ColourBlocks>,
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

    fn measure_staged_colour(&mut self, frame: u32, staged: &mut StagedFrame<'_>) -> Result<(), Error> {
        if self.colour.is_none() {
            return Ok(());
        }

        let mut buffers = staged.buffers(PlaneGroup::Luma)?.to_vec();
        let chroma = staged.buffers(PlaneGroup::Chroma)?;
        buffers.extend_from_slice(chroma);

        self.measure_colour(&buffers, frame)
    }

    fn passthrough_ring(&self, client: &GpuClient) -> Result<PassthroughRing, Error> {
        let slots = self.lead().max_held_frames() + 1;
        let (index, planes) = if self.cleans_luma() { (1, 2) } else { (0, 1) };
        let (width, height) = self.geometry.plane_dims(index);
        let pixels = u64::from(width) * u64::from(height);
        let bytes = self.geometry.input.plane_bytes(pixels);

        let ring = PassthroughRing::new(client, slots, planes, bytes)?;
        Ok(ring)
    }

    #[cfg(test)]
    pub(crate) fn models_for_test(&self) -> Option<ModelRing> {
        let producer = self.producer.as_ref()?;
        let buffer = producer.models().clone();
        let depth = producer.depth();
        Some(ModelRing::from_buffer(buffer, depth))
    }

    #[cfg(test)]
    pub(crate) fn colour_cells_for_test(&self) -> [Option<&crate::noise::colour::ColourCells>; 2] {
        let luma = self.luma.as_ref();
        let chroma = self.chroma.as_ref();

        [luma, chroma].map(|pass| pass.and_then(FramePass::colour_cells_for_test))
    }

    #[cfg(test)]
    pub(crate) fn colour_gains_for_test(&self) -> [Option<&GpuBuffer>; 2] {
        let luma = self.luma.as_ref();
        let chroma = self.chroma.as_ref();

        [luma, chroma].map(|pass| pass.and_then(FramePass::colour_gains_for_test))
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

    fn lead(&self) -> &FramePass {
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
        F: FnMut(&mut FramePass, PlaneGroup) -> Result<T, Error>,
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
        F: FnMut(&mut FramePass, &[GpuBuffer]) -> Result<T, Error>,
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

    fn store_staged(&mut self, frame: u32, staged: &mut StagedFrame<'_>) -> Result<(), Error> {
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
        check_planes(&self.geometry, planes, self.geometry.input)?;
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
        let mut staged = StagedFrame::new(source, geometry);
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
        check_planes(&self.geometry, planes, self.geometry.input)?;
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
        check_planes(&self.geometry, planes, self.geometry.output)?;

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

impl Engine for PlanarEngine {
    fn push(&mut self, planes: &[DevicePlane<'_>]) -> Result<usize, Error> {
        self.check_usable()?;
        self.geometry.check_planes(planes, self.geometry.input)?;
        let buffers: Vec<GpuBuffer> = planes.iter().map(|plane| plane.buffer().clone()).collect();
        PlanarEngine::push(self, &buffers)
    }

    fn push_from(&mut self, source: &mut dyn PlaneSource) -> Result<usize, Error> {
        PlanarEngine::push_from(self, source)
    }

    fn push_context(&mut self, planes: &[DevicePlane<'_>]) -> Result<(), Error> {
        self.check_usable()?;
        self.geometry.check_planes(planes, self.geometry.input)?;
        let buffers: Vec<GpuBuffer> = planes.iter().map(|plane| plane.buffer().clone()).collect();
        PlanarEngine::push_context(self, &buffers)
    }

    fn emit_into(&mut self, planes: &[DevicePlane<'_>]) -> Result<(), Error> {
        self.check_usable()?;
        self.geometry.check_planes(planes, self.geometry.output)?;
        let buffers: Vec<GpuBuffer> = planes.iter().map(|plane| plane.buffer().clone()).collect();
        PlanarEngine::emit_into(self, &buffers)
    }

    fn finish(&mut self) -> Result<usize, Error> {
        PlanarEngine::finish(self)
    }

    fn reset(&mut self) {
        PlanarEngine::reset(self)
    }

    fn window_span(&self) -> WindowSpan {
        PlanarEngine::window_span(self)
    }

    fn max_held_frames(&self) -> usize {
        PlanarEngine::max_held_frames(self)
    }

    fn drain_grain_chunks(&mut self) -> Result<GrainChunks, Error> {
        PlanarEngine::drain_grain_chunks(self)
    }

    fn timing(&mut self) -> PassTimings {
        PlanarEngine::timing(self)
    }

    fn sample_device_time(&mut self, every: u32) {
        PlanarEngine::sample_device_time(self, every)
    }
}
