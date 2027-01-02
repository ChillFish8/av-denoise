use std::collections::VecDeque;

use super::denoiser::{BufferSizeFlags, CompletedRegion, Nl4dDenoiser, buffer_sizes};
use super::options::{Nl4dOptions, hq_params, resolve_params};
use crate::collab::PATCH_SIZE;
use crate::engine::io::{EgressSource, egress};
use crate::engine::{EdgePadding, EngineTiming, PassGeometry, SampleFormat, WindowSpan};
use crate::error::Error;
use crate::front::{FrontParams, MotionChroma, check_u32_indexable, lookahead_depth_for, reads_scene};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::grain::{GrainChunk, IndexedGrainChunk};
use crate::motion::shared::SharedMotion;
#[cfg(test)]
use crate::noise::NoiseSnapshot;
use crate::noise::colour_blocks::ColourSource;
use crate::options::ChannelMode;
use crate::tune::{EngineKernels, KernelSelector};

/// The frames an engine at `temporal_radius` holds with a noise look-ahead `lookahead` deep.
fn held_frames(temporal_radius: u32, lookahead: usize, post_stages: u8) -> usize {
    (2 + post_stages as usize) * temporal_radius as usize + lookahead
}

/// The window span read before and after a target frame during seeks.
fn window_span_for_params(temporal_radius: u32, lookahead: usize, post_stages: u8) -> WindowSpan {
    let held = held_frames(temporal_radius, lookahead, post_stages);

    WindowSpan {
        behind: held,
        ahead: held,
        edges: EdgePadding::Shifted,
    }
}

/// Checks plane count and that every GPU plane covers its required byte length.
fn check_gpu_planes(
    geometry: &PassGeometry,
    planes: &[GpuBuffer],
    format: SampleFormat,
) -> Result<(), Error> {
    let expected = geometry.channels.count() as usize;
    if planes.len() != expected {
        let message = format!("expected {expected} planes, got {}", planes.len());
        return Err(Error::PlaneMismatch(message));
    }

    let pixels = geometry.pixels();
    let needed = format.plane_bytes(pixels);

    for (index, plane) in planes.iter().enumerate() {
        let available = plane.bytes();
        if available < needed {
            let message = format!("plane {index} buffer holds {available} bytes, needs {needed}");
            return Err(Error::PlaneMismatch(message));
        }
    }

    Ok(())
}

/// Four-dimensional collaborative denoising over rust-gpu planes.
pub(crate) struct Nl4d {
    inner: Nl4dDenoiser,
    client: GpuClient,
    geometry: PassGeometry,
    temporal_radius: u32,
    post_stages: u8,
    /// Regions finished but not yet emitted, oldest first.
    pending: VecDeque<CompletedRegion>,
    /// Post-staged frames ready to emit during streaming.
    post_ready: usize,
    /// Stream tail frames still to emit after a finish.
    tail_remaining: usize,
    /// Pushes since the last stream start, used to mark a context-led stream as a continuation.
    pushes: usize,
    /// Whether the current stream has had a real push, after which context frames are refused.
    pushed: bool,
    /// Stream frame of the last emit.
    emitted: Option<u32>,
    poisoned: bool,
}

impl Nl4d {
    /// Builds the engine using baseline kernels.
    #[cfg(test)]
    pub(crate) fn new(
        client: &GpuClient,
        options: Nl4dOptions,
        geometry: PassGeometry,
    ) -> Result<Self, Error> {
        let kernels = EngineKernels::default();
        Self::with_kernels(client, options, geometry, kernels, None, false, false, 0)
    }

    /// Builds the engine with each launch site's candidate picked from `kernels`.
    #[expect(
        clippy::too_many_arguments,
        reason = "takes GPU client, NL4D options, geometry, kernels, shared motion, and pass flags"
    )]
    pub(crate) fn with_kernels(
        client: &GpuClient,
        options: Nl4dOptions,
        geometry: PassGeometry,
        kernels: EngineKernels,
        motion: Option<SharedMotion>,
        guides_only: bool,
        chroma_assisted: bool,
        lockstep_post_stages: u8,
    ) -> Result<Self, Error> {
        if geometry.width < PATCH_SIZE || geometry.height < PATCH_SIZE {
            let message = format!(
                "frame dimensions {}x{} must be at least {PATCH_SIZE}x{PATCH_SIZE}",
                geometry.width, geometry.height,
            );
            return Err(Error::InvalidGeometry(message));
        }

        geometry.validate()?;

        let params = resolve_params(&options, geometry.channels)?;
        let validated = params.validate();
        validated.map_err(Error::InvalidOptions)?;

        let ring_slots = 1 + 2 * u64::from(params.temporal_radius);
        geometry.check_ring_fits(ring_slots)?;

        let reads_luma_motion = motion.as_ref().is_some_and(SharedMotion::reads_luma_motion);
        let writes_subpixel_motion = motion.as_ref().is_some_and(SharedMotion::writes_subpixel_motion);
        let size_flags = BufferSizeFlags {
            reads_luma_motion,
            writes_subpixel_motion,
            chroma_assisted,
            guides_only,
            lockstep_post_stages,
        };
        let sizes = buffer_sizes(client, &params, geometry.width, geometry.height, size_flags);
        let indexable = check_u32_indexable(&sizes);
        indexable.map_err(Error::InvalidGeometry)?;

        let selector = KernelSelector::new(client, kernels);
        let mut inner = Nl4dDenoiser::with_kernels(
            client,
            params,
            geometry.width,
            geometry.height,
            selector,
            guides_only,
            lockstep_post_stages,
        )?;
        inner.set_full_range(geometry.full_range);
        inner.set_chroma_assisted(chroma_assisted);

        if let Some(motion) = motion {
            inner.set_shared_motion(motion)?;
        }

        let post_stages = options.post_stage_count().max(lockstep_post_stages);

        Ok(Self {
            inner,
            client: client.clone(),
            geometry,
            temporal_radius: options.temporal_radius,
            post_stages,
            pending: VecDeque::new(),
            post_ready: 0,
            tail_remaining: 0,
            pushes: 0,
            pushed: false,
            emitted: None,
            poisoned: false,
        })
    }

    fn check_usable(&self) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::NeedsReset);
        }

        Ok(())
    }

    fn check_nothing_pending(&self) -> Result<(), Error> {
        if !self.pending.is_empty() || self.post_ready > 0 || self.tail_remaining > 0 {
            return Err(Error::OutputsPending);
        }

        Ok(())
    }

    fn check_no_push_yet(&self) -> Result<(), Error> {
        if self.pushed {
            return Err(Error::ContextAfterPush);
        }

        Ok(())
    }

    /// Poisons the engine if `result` is an error.
    fn guard<T>(&mut self, result: Result<T, anyhow::Error>) -> Result<T, Error> {
        if result.is_err() {
            self.poisoned = true;
        }

        result.map_err(Error::Gpu)
    }

    fn restart_stream(&mut self) {
        self.inner.reset_stream();
        self.post_ready = 0;
        self.tail_remaining = 0;
        self.pushes = 0;
        self.pushed = false;
    }

    fn queue_tail_regions(&mut self) -> Result<(), anyhow::Error> {
        let drained = self.inner.drain_lookahead()?;
        if let Some(region) = drained {
            self.pending.push_back(region);
            return Ok(());
        }

        let regions = self.inner.finish_passes()?;
        let count = regions.len();
        let owed = self.tail_remaining;
        anyhow::ensure!(count == owed, "the tail completed {count} of {owed} owed regions");

        self.pending.extend(regions);

        Ok(())
    }

    fn write_out(&self, frame: &GpuBuffer, planes: &[GpuBuffer]) -> Result<(), anyhow::Error> {
        let channels = self.geometry.channels;
        let pixels = self.geometry.pixels() as u32;
        let source = EgressSource {
            frame,
            pixels,
            channels: channels.count(),
            bias: channels.float_bias(),
        };
        let placeholder = self.inner.placeholder();

        egress(&self.client, source, planes, self.geometry.output, placeholder)?;
        Ok(())
    }

    /// The most frames an engine built from `options` holds before it emits one.
    pub(crate) fn held_frames_for(options: &Nl4dOptions, channels: ChannelMode) -> usize {
        let hq = hq_params(options);
        let front_params = FrontParams::new(channels, options.temporal_radius, Some(hq));
        let lookahead = lookahead_depth_for(&front_params);

        held_frames(options.temporal_radius, lookahead, options.post_stage_count())
    }

    /// The frames before and after a target frame an engine built from `options` reads.
    pub(crate) fn window_span_for(options: &Nl4dOptions, channels: ChannelMode) -> WindowSpan {
        let hq = hq_params(options);
        let front_params = FrontParams::new(channels, options.temporal_radius, Some(hq));
        let lookahead = lookahead_depth_for(&front_params);

        window_span_for_params(options.temporal_radius, lookahead, options.post_stage_count())
    }

    /// The base `2R + L` window span without post-NL4D stage latency.
    pub(crate) fn base_window_span_for(options: &Nl4dOptions, channels: ChannelMode) -> WindowSpan {
        let hq = hq_params(options);
        let front_params = FrontParams::new(channels, options.temporal_radius, Some(hq));
        let lookahead = lookahead_depth_for(&front_params);

        window_span_for_params(options.temporal_radius, lookahead, 0)
    }

    /// Whether an engine built from `options` reads the block means of each frame's colour.
    pub(crate) fn measures_colour_for(options: &Nl4dOptions, channels: ChannelMode) -> bool {
        let hq = hq_params(options);
        let front_params = FrontParams::new(channels, options.temporal_radius, Some(hq));

        reads_scene(&front_params)
    }

    /// The temporal radius when an engine built from `options` runs or reads the motion pass.
    pub(crate) fn motion_pass_radius_for(options: &Nl4dOptions, channels: ChannelMode) -> Option<u32> {
        let hq = hq_params(options);
        let front_params = FrontParams::new(channels, options.temporal_radius, Some(hq));
        let runs = front_params.compensates_motion() || reads_scene(&front_params);

        runs.then_some(options.temporal_radius)
    }

    pub(crate) fn push(&mut self, planes: &[GpuBuffer]) -> Result<usize, Error> {
        self.push_with_chroma(planes, None)
    }

    pub(crate) fn push_with_chroma(
        &mut self,
        planes: &[GpuBuffer],
        chroma: Option<MotionChroma<'_>>,
    ) -> Result<usize, Error> {
        self.check_usable()?;
        self.check_nothing_pending()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.input)?;

        let pushed = self
            .inner
            .push_planes_with_chroma(planes, self.geometry.input, chroma);
        self.guard(pushed)?;

        self.pushed = true;

        let submitted = self.inner.submit_passes();
        let region = self.guard(submitted)?;

        self.pushes += 1;

        if let Some(region) = region {
            if self.post_stages > 0 {
                let ingested = self.inner.ingest_post_region(region);
                self.guard(ingested)?;
                if self.inner.can_emit_post() {
                    self.post_ready += 1;
                }
            } else {
                self.pending.push_back(region);
            }
        }

        Ok(if self.post_stages > 0 {
            self.post_ready
        } else {
            self.pending.len()
        })
    }

    pub(crate) fn push_context(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        self.push_context_with_chroma(planes, None)
    }

    pub(crate) fn push_context_with_chroma(
        &mut self,
        planes: &[GpuBuffer],
        chroma: Option<MotionChroma<'_>>,
    ) -> Result<(), Error> {
        self.check_usable()?;
        self.check_nothing_pending()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.input)?;
        self.check_no_push_yet()?;

        if self.pushes == 0 {
            self.inner.mark_continuation();
        }

        let pushed = self
            .inner
            .push_planes_with_chroma(planes, self.geometry.input, chroma);
        self.guard(pushed)?;

        if self.post_stages > 0 {
            let primed = self.inner.prime_post_pass();
            self.guard(primed)?;
        }

        self.pushes += 1;

        Ok(())
    }

    pub(crate) fn emit_into(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        self.check_usable()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.output)?;
        self.emit_step(Some(planes))
    }

    pub(crate) fn emit_discard(&mut self) -> Result<(), Error> {
        self.check_usable()?;
        self.emit_step(None)
    }

    fn emit_step(&mut self, planes: Option<&[GpuBuffer]>) -> Result<(), Error> {
        if self.post_stages > 0 {
            let emitted = if self.post_ready > 0 {
                self.post_ready -= 1;
                let step = self.inner.emit_post_next();
                self.guard(step)?
            } else if self.tail_remaining > 0 {
                let step = self.inner.step_post_tail();
                self.guard(step)?
            } else {
                None
            };

            let Some((frame_id, frame)) = emitted else {
                return Err(Error::NothingToEmit);
            };

            self.emitted = Some(frame_id);

            if let (Some(frame), Some(out_planes)) = (frame, planes) {
                let written = self.write_out(&frame, out_planes);
                self.guard(written)?;
            }

            if self.tail_remaining > 0 {
                self.tail_remaining -= 1;
                if self.tail_remaining == 0 {
                    let held_frames = self.inner.front.held_frames();
                    debug_assert_eq!(held_frames, 0, "the tail drained the look-ahead");
                    self.restart_stream();
                }
            }

            return Ok(());
        }

        if self.pending.is_empty() && self.tail_remaining > 0 {
            let queued = self.queue_tail_regions();
            self.guard(queued)?;
        }

        let Some(region) = self.pending.pop_front() else {
            return Err(Error::NothingToEmit);
        };

        let emitted = self.inner.front.slot_frame(region.slot);
        self.emitted = Some(emitted);

        if !self.inner.guides_only() {
            let frame = self.inner.read_region(region);
            let frame = self.guard(frame)?;
            if let Some(out_planes) = planes {
                let written = self.write_out(&frame, out_planes);
                self.guard(written)?;
            }
        }

        if self.tail_remaining > 0 {
            self.tail_remaining -= 1;
            if self.tail_remaining == 0 {
                let held_frames = self.inner.front.held_frames();
                debug_assert_eq!(held_frames, 0, "the tail drained the look-ahead");
                self.restart_stream();
            }
        }

        Ok(())
    }

    pub(crate) fn finish(&mut self) -> Result<usize, Error> {
        self.check_usable()?;
        self.check_nothing_pending()?;

        let count = self.inner.finish_count();
        if count == 0 {
            self.restart_stream();
        } else {
            self.inner.front.mark_stream_ended();
            self.tail_remaining = count;
        }

        Ok(count)
    }

    pub(crate) fn reset(&mut self) {
        self.pending.clear();
        self.emitted = None;
        self.poisoned = false;
        self.restart_stream();
    }

    pub(crate) fn window_span(&self) -> WindowSpan {
        let lookahead = self.inner.lookahead_depth();

        window_span_for_params(self.temporal_radius, lookahead, self.post_stages)
    }

    pub(crate) fn max_held_frames(&self) -> usize {
        let lookahead = self.inner.lookahead_depth();

        held_frames(self.temporal_radius, lookahead, self.post_stages)
    }

    pub(crate) fn drain_grain_chunks(&mut self) -> Result<Vec<GrainChunk>, Error> {
        self.check_usable()?;

        let drained = self.inner.drain_grain_chunks();
        self.guard(drained)
    }

    pub(crate) fn drain_indexed_grain_chunks(&mut self) -> Result<Vec<IndexedGrainChunk>, Error> {
        self.check_usable()?;

        let drained = self.inner.drain_indexed_grain_chunks();
        self.guard(drained)
    }

    pub(crate) fn discard_grain_chunks(&mut self) {
        self.inner.discard_grain_chunks();
    }

    pub(crate) fn timing(&mut self) -> EngineTiming {
        self.inner.timing()
    }

    pub(crate) fn sample_device_time(&mut self, every: u32) {
        self.inner.sample_device_time(every);
    }

    pub(crate) fn next_frame(&self) -> u32 {
        self.inner.front.stream_frames()
    }

    pub(crate) fn emitted_frame(&self) -> Option<u32> {
        self.emitted
    }

    pub(crate) fn guides_only(&self) -> bool {
        self.inner.guides_only()
    }

    pub(crate) fn measure_colour(&mut self, source: ColourSource) {
        self.inner.front.read_scene_colour(source);
    }

    #[cfg(test)]
    pub(crate) fn inner_for_test(&self) -> &Nl4dDenoiser {
        &self.inner
    }

    #[cfg(test)]
    pub(crate) fn noise_snapshot_for_test(&self) -> Option<NoiseSnapshot> {
        self.inner.noise_snapshot()
    }

    #[cfg(test)]
    pub(crate) fn fail_through_guard_for_test(&mut self) -> Result<(), Error> {
        let failure = Err(anyhow::anyhow!("synthetic gpu failure"));
        self.guard(failure)
    }

    #[cfg(test)]
    pub(crate) fn scene_limits_for_test(&self) -> Option<(f32, f32)> {
        let scene = self.inner.front.scene()?;
        Some(scene.limits())
    }

    #[cfg(test)]
    pub(crate) fn flow_has_chroma_for_test(&self) -> Option<bool> {
        self.inner.flow_has_chroma_for_test()
    }

    #[cfg(test)]
    pub(crate) fn flow_cut_count_for_test(&self, client: &GpuClient) -> usize {
        self.inner.flow_cut_count_for_test(client)
    }
}
