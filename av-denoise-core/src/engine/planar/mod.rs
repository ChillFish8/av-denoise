mod pass;

use std::fmt::Debug;

#[cfg(test)]
pub(crate) use self::pass::{FramePass, build_colour_blocks, build_luma_motion_ring, build_pass};
#[cfg(not(test))]
use self::pass::{FramePass, build_colour_blocks, build_luma_motion_ring, build_pass};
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
use crate::front::MotionChroma;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::grain::{GrainChunks, IndexedGrainChunks};
use crate::motion::luma_ring::LumaMotionRing;
use crate::motion::shared::SharedMotion;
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
/// [LumaMotionRing], the chroma pass refines luma's motion.
pub(crate) struct PlanarEngine {
    geometry: Geometry,
    luma: Option<FramePass>,
    chroma: Option<FramePass>,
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
        let luma_motion_ring = build_luma_motion_ring(client, spec)?;
        let (luma_motion, chroma_motion) = match luma_motion_ring.clone() {
            Some(ring) => {
                let (luma, chroma) = SharedMotion::pair(Some(ring));
                (Some(luma), Some(chroma))
            },
            None => (None, None),
        };

        let (luma, chroma) = spec.passes();
        let guide = guide_pass_for(spec);
        let guides_only = guide.is_some();
        let chroma_assisted = luma_motion_ring.is_some() && geometry.chroma != ChromaLayout::Gray;
        let lockstep_post_stages = match spec {
            EngineSpec::Nl4d { luma, chroma, .. } => {
                let luma_stages = luma.map_or(0, |opts| opts.post_stage_count());
                let chroma_stages = chroma.map_or(0, |opts| opts.post_stage_count());
                luma_stages.max(chroma_stages)
            },
            EngineSpec::Nlmeans { .. } => 0,
        };
        let luma_pass = luma
            .or(guide)
            .map(|pass| {
                let pass_kernels = kernels(&pass);
                build_pass(
                    client,
                    &pass,
                    pass_kernels,
                    luma_motion,
                    guides_only,
                    chroma_assisted,
                    lockstep_post_stages,
                )
            })
            .transpose()?;
        let chroma_pass = chroma
            .map(|pass| {
                let pass_kernels = kernels(&pass);
                build_pass(
                    client,
                    &pass,
                    pass_kernels,
                    chroma_motion,
                    false,
                    false,
                    lockstep_post_stages,
                )
            })
            .transpose()?;

        let colour = build_colour_blocks(client, spec)?;

        Self::new(
            client,
            geometry,
            luma_pass,
            chroma_pass,
            luma_motion_ring,
            colour,
            warns,
        )
    }

    pub(crate) fn new(
        client: &GpuClient,
        geometry: Geometry,
        luma: Option<FramePass>,
        chroma: Option<FramePass>,
        luma_motion: Option<LumaMotionRing>,
        colour: Option<ColourBlocks>,
        warns: bool,
    ) -> Result<Self, Error> {
        let gray = geometry.chroma == ChromaLayout::Gray;
        let warning = if warns { stream_warning(&geometry) } else { None };

        let mut engine = Self {
            geometry,
            luma,
            chroma,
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

        engine.attach_colour();

        Ok(engine)
    }

    fn attach_colour(&mut self) {
        let Some(colour) = self.colour.clone() else {
            return;
        };

        let cleans_luma = self.cleans_luma();
        let luma = self.luma.as_mut().filter(|_| cleans_luma);
        if let Some(pass) = luma {
            let source = colour.source(ColourGrid::Luma);
            pass.measure_colour(source);
        }

        if let Some(pass) = self.chroma.as_mut() {
            let source = colour.source(ColourGrid::Chroma);
            pass.measure_colour(source);
        }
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
        let Some(colour) = self.colour.as_ref() else {
            return Ok(());
        };

        let (luma, chroma) = staged.luma_and_chroma()?;
        let trio = [&luma[0], &chroma[0], &chroma[1]];
        let queued = colour.queue(trio, frame);
        if let Err(error) = queued {
            self.poisoned = true;
            return Err(Error::from(error));
        }

        Ok(())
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

    fn chroma_assisted(&self) -> bool {
        self.luma_motion.is_some() && self.geometry.chroma != ChromaLayout::Gray
    }

    #[cfg(test)]
    pub(crate) fn scene_limits_for_test(&self) -> Option<(f32, f32)> {
        let luma = self.luma.as_ref()?;
        luma.scene_limits_for_test()
    }

    #[cfg(test)]
    pub(crate) fn chroma_assisted_for_test(&self) -> bool {
        self.chroma_assisted()
    }

    #[cfg(test)]
    pub(crate) fn luma_flow_has_chroma_for_test(&self) -> Option<bool> {
        let luma = self.luma.as_ref()?;
        luma.flow_has_chroma_for_test()
    }

    #[cfg(test)]
    pub(crate) fn luma_flow_cut_count_for_test(&self, client: &GpuClient) -> usize {
        let Some(luma) = self.luma.as_ref() else {
            return 0;
        };

        luma.flow_cut_count_for_test(client)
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
        self.measure_colour(planes, frame)?;

        let layout = self.geometry.chroma;
        let motion_chroma = self.chroma_assisted().then(|| MotionChroma {
            cb: &planes[1],
            cr: &planes[2],
            format: self.geometry.input,
            subsampling: layout.subsampling(),
        });
        let ready = self.forward(|pass, group| {
            let indices = group.indices(layout);
            if matches!(group, PlaneGroup::Luma) {
                pass.push_with_chroma(&planes[indices], motion_chroma)
            } else {
                pass.push(&planes[indices])
            }
        })?;
        self.store_uncleaned(frame, planes)?;

        Ok(ready)
    }

    pub(crate) fn push_from(&mut self, source: &mut dyn PlaneSource) -> Result<usize, Error> {
        self.check_usable()?;
        self.start_stream();

        let frame = self.lead().next_frame();
        let geometry = self.geometry;
        let mut staged = StagedFrame::new(source, geometry);

        self.measure_staged_colour(frame, &mut staged)?;

        let chroma_assisted = self.chroma_assisted();
        let ready = self.forward(|pass, group| {
            if chroma_assisted && matches!(group, PlaneGroup::Luma) {
                let (luma, chroma) = staged.luma_and_chroma()?;
                let motion_chroma = MotionChroma {
                    cb: &chroma[0],
                    cr: &chroma[1],
                    format: geometry.input,
                    subsampling: geometry.chroma.subsampling(),
                };
                pass.push_with_chroma(luma, Some(motion_chroma))
            } else {
                let buffers = staged.buffers(group)?;
                pass.push(buffers)
            }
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
        self.measure_colour(planes, frame)?;

        let layout = self.geometry.chroma;
        let motion_chroma = self.chroma_assisted().then(|| MotionChroma {
            cb: &planes[1],
            cr: &planes[2],
            format: self.geometry.input,
            subsampling: layout.subsampling(),
        });
        self.forward(|pass, group| {
            let indices = group.indices(layout);
            if matches!(group, PlaneGroup::Luma) {
                pass.push_context_with_chroma(&planes[indices], motion_chroma)
            } else {
                pass.push_context(&planes[indices])
            }
        })?;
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

    pub(crate) fn drain_indexed_grain_chunks(&mut self) -> Result<IndexedGrainChunks, Error> {
        self.check_usable()?;

        let mut drained = IndexedGrainChunks::default();

        let luma = self.luma.as_mut();
        if let Some(luma) = luma.filter(|pass| !pass.guides_only()) {
            drained.luma = luma.drain_indexed_grain_chunks()?;
        }

        if let Some(chroma) = self.chroma.as_mut() {
            drained.chroma = chroma.drain_indexed_grain_chunks()?;
        }

        Ok(drained)
    }

    pub(crate) fn discard_grain_chunks(&mut self) {
        let luma = self.luma.as_mut();
        if let Some(luma) = luma.filter(|pass| !pass.guides_only()) {
            luma.discard_grain_chunks();
        }

        if let Some(chroma) = self.chroma.as_mut() {
            chroma.discard_grain_chunks();
        }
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

    fn drain_indexed_grain_chunks(&mut self) -> Result<IndexedGrainChunks, Error> {
        PlanarEngine::drain_indexed_grain_chunks(self)
    }

    fn discard_grain_chunks(&mut self) {
        PlanarEngine::discard_grain_chunks(self)
    }

    fn timing(&mut self) -> PassTimings {
        PlanarEngine::timing(self)
    }

    fn sample_device_time(&mut self, every: u32) {
        PlanarEngine::sample_device_time(self, every)
    }
}
