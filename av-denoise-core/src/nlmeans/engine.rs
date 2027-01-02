use super::denoiser::{NlmDenoiser, NlmOutput, front_params_from_nlm};
use crate::engine::io::{EgressSource, egress};
use crate::engine::{EdgePadding, EngineTiming, PassGeometry, SampleFormat, WindowSpan};
use crate::error::Error;
use crate::front::{MotionChroma, check_u32_indexable, front_buffer_sizes, lookahead_depth_for};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::shared::SharedMotion;
use crate::nlmeans::options::{NlmeansAlgorithm, resolve_params};
use crate::noise::colour_blocks::ColourSource;
use crate::options::{ChannelMode, validate_dimensions};
use crate::tune::{EngineKernels, KernelSelector};

fn held_frames(temporal_radius: u32, lookahead: usize) -> usize {
    temporal_radius as usize + lookahead
}

/// Checks plane count and that every GPU plane covers its whole words.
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

/// Non-local means over rust-gpu planes.
pub(crate) struct Nlmeans {
    front: NlmDenoiser,
    geometry: PassGeometry,
    ready: Option<GpuBuffer>,
    tail_remaining: usize,
    pushed: bool,
    emitted: Option<u32>,
    poisoned: bool,
}

impl Nlmeans {
    /// Builds the engine using baseline kernels.
    #[cfg(test)]
    pub(crate) fn new(
        client: &GpuClient,
        algorithm: NlmeansAlgorithm,
        geometry: PassGeometry,
    ) -> Result<Self, Error> {
        let kernels = EngineKernels::default();
        Self::with_kernels(client, algorithm, geometry, kernels, None, false, false)
    }

    /// Builds the engine with each launch site's candidate picked from `kernels`.
    pub(crate) fn with_kernels(
        client: &GpuClient,
        algorithm: NlmeansAlgorithm,
        geometry: PassGeometry,
        kernels: EngineKernels,
        motion: Option<SharedMotion>,
        guides_only: bool,
        chroma_assisted: bool,
    ) -> Result<Self, Error> {
        geometry.validate()?;

        let dimensions = validate_dimensions(geometry.width, geometry.height);
        dimensions.map_err(|error| Error::InvalidGeometry(error.to_string()))?;

        let params = resolve_params(&algorithm, geometry.channels);
        let validated = params.validate();
        validated.map_err(|error| Error::InvalidOptions(error.to_string()))?;

        let ring_slots = u64::from(params.total_frames());
        geometry.check_ring_fits(ring_slots)?;

        let reads_luma_motion = motion.as_ref().is_some_and(SharedMotion::reads_luma_motion);
        let front_params = front_params_from_nlm(&params);
        let sizes = front_buffer_sizes(
            client,
            &front_params,
            geometry.width,
            geometry.height,
            reads_luma_motion,
            chroma_assisted,
        );
        let indexable = check_u32_indexable(&sizes.buffers);
        indexable.map_err(Error::InvalidGeometry)?;

        let selector = KernelSelector::new(client, kernels);
        let mut front = NlmDenoiser::with_kernels(client, params, geometry.width, geometry.height, selector)?;
        front.set_full_range(geometry.full_range);
        front.set_chroma_assisted(chroma_assisted);

        if let Some(motion) = motion {
            front.set_shared_motion(motion)?;
        }

        if guides_only {
            front.set_guides_only();
        }

        Ok(Self {
            front,
            geometry,
            ready: None,
            tail_remaining: 0,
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
        if self.ready.is_some() || self.tail_remaining > 0 {
            return Err(Error::OutputsPending);
        }

        Ok(())
    }

    fn restart_stream(&mut self) {
        self.front.reset_stream_state();
        self.pushed = false;
    }

    /// Poisons the engine if `result` is an error.
    fn guard<T>(&mut self, result: Result<T, anyhow::Error>) -> Result<T, Error> {
        if result.is_err() {
            self.poisoned = true;
        }

        result.map_err(Error::Gpu)
    }

    fn next_tail_frame(&mut self) -> Result<NlmOutput, anyhow::Error> {
        loop {
            let step = self.front.flush_step()?;
            if let Some(output) = step {
                return Ok(output);
            }
        }
    }

    fn write_out(&self, frame: &GpuBuffer, planes: &[GpuBuffer]) -> Result<(), anyhow::Error> {
        if self.front.guides_only() {
            return Ok(());
        }

        let channels = self.geometry.channels;
        let pixels = self.geometry.pixels() as u32;
        let source = EgressSource {
            frame,
            pixels,
            channels: channels.count(),
            bias: channels.float_bias(),
        };
        let client = self.front.client();
        let placeholder = self.front.placeholder();
        egress(client, source, planes, self.geometry.output, placeholder)?;

        Ok(())
    }

    pub(crate) fn held_frames_for(algorithm: &NlmeansAlgorithm, channels: ChannelMode) -> usize {
        let params = resolve_params(algorithm, channels);
        let front_params = front_params_from_nlm(&params);
        let lookahead = lookahead_depth_for(&front_params);

        held_frames(params.temporal_radius, lookahead)
    }

    #[cfg(test)]
    pub(crate) fn set_selector(&mut self, selector: KernelSelector) {
        self.front.set_selector(selector);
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
            .front
            .push_planes_with_chroma(planes, self.geometry.input, chroma);
        self.guard(pushed)?;
        self.pushed = true;

        let submitted = self.front.denoise_submit();
        let output = self.guard(submitted)?;
        self.ready = output.map(|output| output.buffer);

        let has_ready = self.ready.is_some();
        Ok(usize::from(has_ready))
    }

    pub(crate) fn context(&mut self, planes: &[GpuBuffer]) -> Result<(), Error> {
        self.context_with_chroma(planes, None)
    }

    pub(crate) fn context_with_chroma(
        &mut self,
        planes: &[GpuBuffer],
        chroma: Option<MotionChroma<'_>>,
    ) -> Result<(), Error> {
        self.check_usable()?;
        self.check_nothing_pending()?;
        check_gpu_planes(&self.geometry, planes, self.geometry.input)?;

        if self.pushed {
            return Err(Error::ContextAfterPush);
        }

        let pushed = self
            .front
            .push_planes_with_chroma(planes, self.geometry.input, chroma);
        self.guard(pushed)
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
        if let Some(frame) = self.ready.take() {
            self.emitted = Some(self.front.centre_frame());
            if let Some(out_planes) = planes {
                let written = self.write_out(&frame, out_planes);
                return self.guard(written);
            }
            return Ok(());
        }

        if self.tail_remaining == 0 {
            return Err(Error::NothingToEmit);
        }

        let step = self.next_tail_frame();
        let output = self.guard(step)?;
        self.emitted = Some(self.front.centre_frame());
        if let Some(out_planes) = planes {
            let written = self.write_out(&output.buffer, out_planes);
            self.guard(written)?;
        }

        self.tail_remaining -= 1;
        if self.tail_remaining == 0 {
            self.restart_stream();
        }

        Ok(())
    }

    pub(crate) fn flush(&mut self) -> Result<usize, Error> {
        self.check_usable()?;
        self.check_nothing_pending()?;

        self.tail_remaining = self.front.flush_target();
        if self.tail_remaining == 0 {
            self.restart_stream();
        } else {
            self.front.front.mark_stream_ended();
        }

        Ok(self.tail_remaining)
    }

    pub(crate) fn reset(&mut self) {
        self.ready = None;
        self.emitted = None;
        self.tail_remaining = 0;
        self.poisoned = false;
        self.restart_stream();
    }

    pub(crate) fn window_span(&self) -> WindowSpan {
        let held = self.max_held_frames();

        WindowSpan {
            behind: held,
            ahead: held,
            edges: EdgePadding::Repeat,
        }
    }

    pub(crate) fn max_held_frames(&self) -> usize {
        let lookahead = self.front.lookahead_depth();

        held_frames(self.front.params.temporal_radius, lookahead)
    }

    pub(crate) fn timings(&mut self) -> EngineTiming {
        self.front.timing()
    }

    pub(crate) fn sample_device_time(&mut self, every: u32) {
        self.front.sample_device_time(every);
    }

    pub(crate) fn next_frame(&self) -> u32 {
        self.front.stream_frames()
    }

    pub(crate) fn emitted_frame(&self) -> Option<u32> {
        self.emitted
    }

    pub(crate) fn guides_only(&self) -> bool {
        self.front.guides_only()
    }

    #[cfg(test)]
    pub(crate) fn fail_through_guard_for_test(&mut self) -> Result<(), Error> {
        self.guard(Err(anyhow::anyhow!("injected gpu failure")))
    }

    #[cfg(test)]
    pub(crate) fn scene_limits_for_test(&self) -> Option<(f32, f32)> {
        let scene = self.front.scene()?;
        Some(scene.limits())
    }

    #[cfg(test)]
    pub(crate) fn flow_has_chroma_for_test(&self) -> Option<bool> {
        self.front.flow_has_chroma_for_test()
    }

    #[cfg(test)]
    pub(crate) fn flow_cut_count_for_test(&self, client: &GpuClient) -> usize {
        self.front.flow_cut_count_for_test(client)
    }

    pub(crate) fn measure_colour(&mut self, source: ColourSource) {
        self.front.read_scene_colour(source);
    }
}
