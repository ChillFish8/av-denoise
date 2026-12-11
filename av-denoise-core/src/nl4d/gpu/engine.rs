#![expect(dead_code, reason = "used by rust-gpu planar engine")]

use std::collections::VecDeque;

use super::denoiser::{CompletedRegion, GpuNl4dDenoiser, gpu_buffer_sizes};
use crate::collab::PATCH_SIZE;
use crate::engine::gpu_io::{GpuEgressSource, egress};
use crate::engine::{EdgePadding, EngineTiming, PassGeometry, SampleFormat, WindowSpan};
use crate::error::Error;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::gpu::shared::GpuSharedMotion;
use crate::nl4d::grain::GrainChunk;
use crate::nl4d::options::{Nl4dOptions, nlm_params, resolve_params};
use crate::nlmeans::ChannelMode;
use crate::nlmeans::denoiser::{check_u32_indexable, lookahead_depth_for, reads_scene};
#[cfg(test)]
use crate::noise::NoiseSnapshot;
use crate::noise::gpu::colour_blocks::GpuColourSource;
#[cfg(test)]
use crate::noise::gpu::colour_fit::GpuColourFit;
use crate::tune::{GpuEngineKernels, GpuKernelSelector};

/// The frames an engine at `temporal_radius` holds with a noise look-ahead `lookahead` deep.
fn held_frames(temporal_radius: u32, lookahead: usize) -> usize {
    2 * temporal_radius as usize + lookahead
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
pub(crate) struct GpuNl4d {
    inner: GpuNl4dDenoiser,
    client: GpuClient,
    geometry: PassGeometry,
    temporal_radius: u32,
    /// Regions finished but not yet emitted, oldest first.
    pending: VecDeque<CompletedRegion>,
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

impl GpuNl4d {
    /// Builds the engine using baseline kernels.
    pub(crate) fn new(
        client: &GpuClient,
        options: Nl4dOptions,
        geometry: PassGeometry,
    ) -> Result<Self, Error> {
        let kernels = GpuEngineKernels::default();
        Self::with_kernels(client, options, geometry, kernels, None, false)
    }

    /// Builds the engine with each launch site's candidate picked from `kernels`.
    pub(crate) fn with_kernels(
        client: &GpuClient,
        options: Nl4dOptions,
        geometry: PassGeometry,
        kernels: GpuEngineKernels,
        motion: Option<GpuSharedMotion>,
        guides_only: bool,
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
        let front_validated = params.nlm.validate();
        front_validated.map_err(|error| {
            let message = error.to_string();
            Error::InvalidOptions(message)
        })?;

        let ring_slots = 1 + 2 * u64::from(params.temporal_radius);
        geometry.check_ring_fits(ring_slots)?;

        let reads_luma_motion = motion.as_ref().is_some_and(GpuSharedMotion::reads_luma_motion);
        let sizes = gpu_buffer_sizes(
            client,
            &params,
            geometry.width,
            geometry.height,
            reads_luma_motion,
        );
        let indexable = check_u32_indexable(&sizes);
        indexable.map_err(Error::InvalidGeometry)?;

        let selector = GpuKernelSelector::new(client, kernels);
        let mut inner = GpuNl4dDenoiser::with_kernels(
            client,
            params,
            geometry.width,
            geometry.height,
            selector,
            guides_only,
        )?;
        inner.set_full_range(geometry.full_range);

        if let Some(motion) = motion {
            inner.set_shared_motion(motion)?;
        }

        Ok(Self {
            inner,
            client: client.clone(),
            geometry,
            temporal_radius: options.temporal_radius,
            pending: VecDeque::new(),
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
        if !self.pending.is_empty() || self.tail_remaining > 0 {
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
        let source = GpuEgressSource {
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
        let front_params = nlm_params(options, channels);
        let lookahead = lookahead_depth_for(&front_params);

        held_frames(options.temporal_radius, lookahead)
    }

    /// Whether an engine built from `options` reads the block means of each frame's colour.
    pub(crate) fn measures_colour_for(options: &Nl4dOptions, channels: ChannelMode) -> bool {
        let front_params = nlm_params(options, channels);
        let lookahead = lookahead_depth_for(&front_params);
        let colour_read = options.grain_data || channels == ChannelMode::Chroma;
        let pools = lookahead > 0 && options.temporal_radius >= 1 && colour_read;

        pools || reads_scene(&front_params)
    }

    pub(crate) fn set_selector(&mut self, selector: GpuKernelSelector) {
        self.inner.set_selector(selector);
    }

    pub(crate) fn push(&mut self, planes: &[GpuBuffer]) -> Result<usize, Error> {
        self.check_usable()?;
        self.check_nothing_pending()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.input)?;

        let pushed = self.inner.push_planes(planes, self.geometry.input);
        self.guard(pushed)?;

        self.pushed = true;

        let submitted = self.inner.submit_passes();
        let region = self.guard(submitted)?;
        if let Some(region) = region {
            self.pending.push_back(region);
        }

        self.pushes += 1;

        Ok(self.pending.len())
    }

    pub(crate) fn push_context(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        self.check_usable()?;
        self.check_nothing_pending()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.input)?;
        self.check_no_push_yet()?;

        if self.pushes == 0 {
            self.inner.mark_continuation();
        }

        let pushed = self.inner.push_planes(planes, self.geometry.input);
        self.guard(pushed)?;

        self.pushes += 1;

        Ok(())
    }

    pub(crate) fn emit_into(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        self.check_usable()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.output)?;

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
            let written = self.write_out(&frame, planes);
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

        Ok(())
    }

    pub(crate) fn finish(&mut self) -> Result<usize, Error> {
        self.check_usable()?;
        self.check_nothing_pending()?;

        let count = self.inner.finish_count();
        if count == 0 {
            self.restart_stream();
        } else {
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
        let held = self.max_held_frames();

        WindowSpan {
            behind: held,
            ahead: held,
            edges: EdgePadding::Shifted,
        }
    }

    pub(crate) fn max_held_frames(&self) -> usize {
        let lookahead = self.inner.lookahead_depth();

        held_frames(self.temporal_radius, lookahead)
    }

    pub(crate) fn drain_grain_chunks(&mut self) -> Result<Vec<GrainChunk>, Error> {
        self.check_usable()?;

        let drained = self.inner.drain_grain_chunks();
        self.guard(drained)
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

    pub(crate) fn measure_colour(&mut self, source: GpuColourSource) -> Result<(), Error> {
        let scene_source = source.clone();
        self.inner.front.read_scene_colour(scene_source);

        if !self.inner.pools_colour {
            return Ok(());
        }

        let measured = self.inner.measure_colour(source).map_err(anyhow::Error::from);
        self.guard(measured)
    }

    #[cfg(test)]
    pub(crate) fn inner_for_test(&self) -> &GpuNl4dDenoiser {
        &self.inner
    }

    #[cfg(test)]
    pub(crate) fn noise_snapshot_for_test(&self) -> Option<NoiseSnapshot> {
        self.inner.noise_snapshot()
    }

    #[cfg(test)]
    pub(crate) fn colour_fit_for_test(&self) -> Option<&GpuColourFit> {
        self.inner.front.colour_fit()
    }

    #[cfg(test)]
    pub(crate) fn colour_cells_for_test(&self) -> Option<&crate::noise::gpu::colour::GpuColourCells> {
        self.inner.front.colour_cells()
    }

    #[cfg(test)]
    pub(crate) fn colour_gains_for_test(&self) -> Option<&GpuBuffer> {
        self.inner.front.colour_gains()
    }

    #[cfg(test)]
    pub(crate) fn centre_frame_for_test(&self) -> Option<u32> {
        self.inner
            .last_fields
            .as_ref()
            .map(|fields| self.inner.front.slot_frame(fields.centre_slot))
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
}
