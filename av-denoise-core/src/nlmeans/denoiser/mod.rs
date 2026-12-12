mod dispatch;
mod dispatch_motion;
mod stages;

pub(in crate::nlmeans) use self::dispatch::pilot_h2_inv_norm;
use self::stages::NlmRingHooks;
use crate::engine::timing::{DeviceTimed, DeviceTimer};
use crate::engine::{EngineTiming, SampleFormat};
pub(crate) use crate::front::{
    BufferSize,
    FrameFront,
    FrontParams,
    FrontSizes,
    RingView,
    check_u32_indexable,
    lookahead_frames,
};
#[cfg(any(test, feature = "bench-api"))]
pub(crate) use crate::front::{pass, pass_window, ring_depth};
#[cfg(test)]
use crate::gpu::MirroredBuffer;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;
use crate::motion::shared::SharedMotion;
#[cfg(any(test, feature = "bench-api"))]
use crate::nlmeans::params::ChannelMode;
use crate::nlmeans::params::{NlmParams, SEPARABLE_THRESHOLD, validate_dimensions};
use crate::nlmeans::prefilter::PrefilterMode;
#[cfg(test)]
use crate::noise::NoiseSnapshot;
use crate::noise::colour_blocks::{ColourGainInputs, ColourSource};
use crate::noise::colour_fit::ColourFit;
use crate::noise::history::ReadingHistory;
use crate::noise::scene::state::SceneReading;
#[cfg(test)]
use crate::noise::state::NoiseState;
use crate::noise::{DerivedCoefficients, NoiseConsumer};
#[cfg(test)]
use crate::noise::{NOISE_CHANNELS, NoiseSettings};
use crate::tune::KernelSelector;

/// Builds [FrontParams] from NLM parameters.
pub(crate) fn front_params_from_nlm(params: &NlmParams) -> FrontParams {
    let auto_strength = params.hq.is_some_and(|hq| hq.auto_strength);
    let h2_per_inverse_variance = auto_strength.then(|| params.h2_inv_norm_with(Some(1.0)));
    let h2_fixed = params.h2_inv_norm_with(None);

    let unit_sigma = [1.0f32];
    let offset_per_variance = params.noise_offset_with(Some(&unit_sigma));

    let (pilot_h2_factor, main_offset) = match params.prefilter {
        PrefilterMode::NlmSpatial { strength_scale } => {
            let factor = pilot_h2_inv_norm(1.0, strength_scale);
            (factor, false)
        },
        _ => (1.0, true),
    };

    let derived_coefficients = DerivedCoefficients {
        h2_per_inverse_variance,
        h2_fixed,
        pilot_h2_factor,
        offset_per_variance,
        main_offset,
    };

    let fixed_h2_inv_norm = params.h2_inv_norm();
    let fixed_input_noise_offset = params.noise_offset();
    let (fixed_pilot_h2_inv_norm, fixed_noise_offset) = match params.prefilter {
        PrefilterMode::NlmSpatial { strength_scale } => {
            let pilot = pilot_h2_inv_norm(fixed_h2_inv_norm, strength_scale);
            (pilot, 0.0)
        },
        _ => (fixed_h2_inv_norm, fixed_input_noise_offset),
    };

    FrontParams {
        channels: params.channels,
        temporal_radius: params.temporal_radius,
        hq: params.hq,
        offset_tables_radius: Some(params.search_radius),
        derived_coefficients,
        fixed_h2_inv_norm,
        fixed_pilot_h2_inv_norm,
        fixed_noise_offset,
        fixed_input_noise_offset,
    }
}

/// The element count of every front-end buffer sized from the frame, other than the frame rings.
pub(crate) fn front_buffer_sizes(
    client: &GpuClient,
    params: &NlmParams,
    width: u32,
    height: u32,
    reads_luma_motion: bool,
) -> FrontSizes {
    let front_params = front_params_from_nlm(params);
    crate::front::front_buffer_sizes(client, &front_params, width, height, reads_luma_motion)
}

/// The frames a push waits in the look-ahead of a front built from `params`.
pub(crate) fn lookahead_depth_for(params: &NlmParams) -> usize {
    let front_params = front_params_from_nlm(params);
    crate::front::lookahead_depth_for(&front_params)
}

/// Whether a front built from `params` reads its luma sigma from a scene reading.
pub(crate) fn reads_scene(params: &NlmParams) -> bool {
    let front_params = front_params_from_nlm(params);
    crate::front::reads_scene(&front_params)
}

/// A denoised frame still resident on the GPU.
pub struct NlmOutput {
    pub buffer: GpuBuffer,
}

/// The stateful rust-gpu NLMeans denoiser that owns the GPU buffers.
pub struct NlmDenoiser {
    pub(crate) front: FrameFront,
    pub(crate) params: NlmParams,

    /// The prefiltered ring the `_ref` distance kernels read, shaped like `input_buf`.
    pub(in crate::nlmeans) reference_buf: Option<GpuBuffer>,
    /// The weighted pixel sum, one entry per channel per pixel.
    pub(super) accum: GpuBuffer,
    pub(super) weight_sum: GpuBuffer,
    pub(super) max_weight: GpuBuffer,
    /// Weight scratch for the path that compares a frame against itself.
    pub(super) weight_buf: GpuBuffer,
    /// The raw forward distance on the separable path.
    pub(super) raw_fwd: GpuBuffer,
    /// The raw backward distance on the separable path.
    pub(super) raw_bwd: GpuBuffer,
    /// The forward row sums on the separable path.
    pub(super) tmp_hsum: GpuBuffer,
    /// The backward row sums on the separable path.
    pub(super) tmp_hsum_bwd: GpuBuffer,
    /// Two output buffers used in turn.
    pub(super) outputs: [GpuBuffer; 2],
    pub(super) next_output_slot: usize,

    /// Whether the patch radius takes the separable box path.
    pub(in crate::nlmeans) use_separable: bool,
    pub(super) use_reference: bool,

    /// The motion-shifted input ring the temporal kernels read neighbours from.
    pub(in crate::nlmeans) compensated_input_buf: Option<GpuBuffer>,
    /// The motion-shifted reference ring.
    pub(super) compensated_reference_buf: Option<GpuBuffer>,
    /// The luma pyramid built from the reference ring.
    pub(super) pyramid_reference: Option<GpuBuffer>,
}

impl DeviceTimed for NlmDenoiser {
    fn device_timer(&mut self) -> &mut DeviceTimer {
        &mut self.front.device_timer
    }
}

impl NlmDenoiser {
    /// Builds a new denoiser that runs every launch site's baseline.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn new(client: &GpuClient, params: NlmParams, width: u32, height: u32) -> Result<Self, GpuError> {
        let kernels = KernelSelector::baseline(client);
        Self::with_kernels(client, params, width, height, kernels)
    }

    /// Builds a new denoiser that picks each launch site's candidate through `kernels`.
    pub fn with_kernels(
        client: &GpuClient,
        params: NlmParams,
        width: u32,
        height: u32,
        kernels: KernelSelector,
    ) -> Result<Self, GpuError> {
        params
            .validate()
            .expect("invalid NlmParams, call params.validate() first to get this as a Result");
        validate_dimensions(width, height)
            .expect("unsupported frame dimensions, call validate_dimensions first to get this as a Result");

        let front_params = front_params_from_nlm(&params);
        let front = FrameFront::with_kernels(client, front_params, width, height, kernels)?;

        let channels = u64::from(params.channels.count());
        let total_frames = u64::from(params.total_frames());
        let pixels = u64::from(width) * u64::from(height);
        let frame_bytes = pixels * channels * WORD_BYTES;
        let scalar_bytes = pixels * WORD_BYTES;
        let ring_bytes = frame_bytes * total_frames;

        let reference_buf = if params.prefilter.needs_reference_buf() {
            let reference = client.alloc(ring_bytes)?;
            Some(reference)
        } else {
            None
        };

        let accum = client.alloc(frame_bytes)?;
        let weight_sum = client.alloc(scalar_bytes)?;
        let max_weight = client.alloc(scalar_bytes)?;
        let weight_buf = client.alloc(scalar_bytes)?;
        let raw_fwd = client.alloc(scalar_bytes)?;
        let raw_bwd = client.alloc(scalar_bytes)?;
        let tmp_hsum = client.alloc(scalar_bytes)?;
        let tmp_hsum_bwd = client.alloc(scalar_bytes)?;
        let output_0 = client.alloc(frame_bytes)?;
        let output_1 = client.alloc(frame_bytes)?;
        let outputs = [output_0, output_1];

        let use_separable = params.patch_radius > SEPARABLE_THRESHOLD;
        let use_reference = params.prefilter.needs_reference_buf();

        let compensates = params.compensates_motion();
        let (compensated_input_buf, compensated_reference_buf) = if compensates {
            let compensated_input = client.alloc(ring_bytes)?;
            let compensated_reference = if use_reference {
                let reference = client.alloc(ring_bytes)?;
                Some(reference)
            } else {
                None
            };

            (Some(compensated_input), compensated_reference)
        } else {
            (None, None)
        };

        Ok(Self {
            front,
            params,
            reference_buf,
            accum,
            weight_sum,
            max_weight,
            weight_buf,
            raw_fwd,
            raw_bwd,
            tmp_hsum,
            tmp_hsum_bwd,
            outputs,
            next_output_slot: 0,
            use_separable,
            use_reference,
            compensated_input_buf,
            compensated_reference_buf,
            pyramid_reference: None,
        })
    }

    pub(crate) fn placeholder(&self) -> &GpuBuffer {
        self.front.placeholder()
    }

    #[cfg(test)]
    pub(crate) fn runs_own_pass_for_test(&self) -> bool {
        self.front.runs_own_pass_for_test()
    }

    /// Replaces the kernel selector used for tunable dispatches.
    #[cfg(test)]
    pub(crate) fn set_selector(&mut self, selector: KernelSelector) {
        self.front.set_selector(selector);
    }

    /// Makes each submit run only its noise and motion stages, before the first push.
    pub(crate) fn set_guides_only(&mut self) {
        self.front.set_guides_only();
        self.compensated_input_buf = None;
        self.compensated_reference_buf = None;

        let placeholder = self.front.placeholder().clone();
        self.outputs = [placeholder.clone(), placeholder.clone()];

        let pilot = matches!(self.params.prefilter, PrefilterMode::NlmSpatial { .. });
        if pilot {
            return;
        }

        let scratch = [
            &mut self.accum,
            &mut self.weight_sum,
            &mut self.max_weight,
            &mut self.weight_buf,
            &mut self.raw_fwd,
            &mut self.raw_bwd,
            &mut self.tmp_hsum,
            &mut self.tmp_hsum_bwd,
        ];
        for buffer in scratch {
            *buffer = placeholder.clone();
        }
    }

    pub(crate) fn guides_only(&self) -> bool {
        self.front.guides_only()
    }

    /// Takes in one pushed frame.
    pub(crate) fn push_planes(
        &mut self,
        planes: &[GpuBuffer],
        format: SampleFormat,
    ) -> Result<(), anyhow::Error> {
        let mut hooks = NlmRingHooks {
            params: &self.params,
            reference_buf: self.reference_buf.as_ref(),
            accum: &self.accum,
            weight_sum: &self.weight_sum,
            max_weight: &self.max_weight,
            pyramid_reference: self.pyramid_reference.as_ref(),
        };

        self.front.push_planes_with(planes, format, &mut hooks)
    }

    /// Queues the denoise kernels for the current window without reading the result back.
    pub fn denoise_submit(&mut self) -> Result<Option<NlmOutput>, anyhow::Error> {
        let total_frames = self.params.total_frames() as usize;
        if self.front.frames_loaded < total_frames {
            return Ok(None);
        }

        let slot = self.next_output_slot;
        self.next_output_slot = (slot + 1) % self.outputs.len();

        self.run_denoise_kernels(slot)?;

        let output = NlmOutput {
            buffer: self.outputs[slot].clone(),
        };
        Ok(Some(output))
    }

    /// How many tail frames the end-of-stream drain must emit.
    pub(crate) fn flush_target(&self) -> usize {
        self.front.flush_target()
    }

    pub(crate) fn real_pushes(&self) -> usize {
        self.front.real_pushes()
    }

    /// Runs one end-of-stream drain step and submits.
    pub(crate) fn flush_step(&mut self) -> Result<Option<NlmOutput>, anyhow::Error> {
        let mut hooks = NlmRingHooks {
            params: &self.params,
            reference_buf: self.reference_buf.as_ref(),
            accum: &self.accum,
            weight_sum: &self.weight_sum,
            max_weight: &self.max_weight,
            pyramid_reference: self.pyramid_reference.as_ref(),
        };

        self.front.advance_flush_step(&mut hooks)?;
        self.denoise_submit()
    }

    /// Resets the stream state so the next push starts a fresh temporal stream.
    pub fn reset_stream_state(&mut self) {
        self.front.reset_stream_state();
        self.next_output_slot = 0;
    }

    /// Whether every ring slot holds a frame, so a pass can run at any centre.
    pub(crate) fn window_ready(&self) -> bool {
        self.front.window_ready()
    }

    #[cfg(test)]
    pub(in crate::nlmeans) fn frames_loaded_for_test(&self) -> usize {
        self.front.frames_loaded_for_test()
    }

    /// The physical slot holding logical ring position `logical`, where 0 is the oldest frame.
    pub(crate) fn ring_slot(&self, logical: u32) -> u32 {
        self.front.ring_slot(logical)
    }

    /// The stream frame ring slot `slot` holds, where a duplicate holds the frame it copies.
    pub(crate) fn slot_frame(&self, slot: u32) -> u32 {
        self.front.slot_frame(slot)
    }

    /// The stream frame at the window centre.
    pub(crate) fn centre_frame(&self) -> u32 {
        self.front.centre_frame()
    }

    /// The frames the stream has taken, counting those still in the look-ahead.
    pub(crate) fn stream_frames(&self) -> u32 {
        self.front.stream_frames()
    }

    /// Turns the shifted-edge stream layout on or off.
    pub(crate) fn set_shifted_edges(&mut self, on: bool) {
        self.front.set_shifted_edges(on);
    }

    /// Copies the last pushed frame forward until every ring slot holds a frame.
    pub(crate) fn fill_ring_with_last_frame(&mut self) -> Result<(), anyhow::Error> {
        let mut hooks = NlmRingHooks {
            params: &self.params,
            reference_buf: self.reference_buf.as_ref(),
            accum: &self.accum,
            weight_sum: &self.weight_sum,
            max_weight: &self.max_weight,
            pyramid_reference: self.pyramid_reference.as_ref(),
        };

        self.front.fill_ring_with_last_frame_with(&mut hooks)
    }

    /// Records the readings of every frame the look-ahead still holds unread, then releases its
    /// oldest frame into the next frame-ring slot.
    pub(crate) fn release_held_frame(&mut self) -> Result<bool, anyhow::Error> {
        let mut hooks = NlmRingHooks {
            params: &self.params,
            reference_buf: self.reference_buf.as_ref(),
            accum: &self.accum,
            weight_sum: &self.weight_sum,
            max_weight: &self.max_weight,
            pyramid_reference: self.pyramid_reference.as_ref(),
        };

        self.front.release_held_frame_with(&mut hooks)
    }

    pub(crate) fn held_frames(&self) -> usize {
        self.front.held_frames()
    }

    pub(crate) fn lookahead_depth(&self) -> usize {
        self.front.lookahead_depth()
    }

    pub(crate) fn enable_search_ring(&mut self) -> Result<(), GpuError> {
        self.front.enable_search_ring()
    }

    pub(crate) fn submit_machinery(&mut self, center_t: u32) -> Result<Option<RingView>, anyhow::Error> {
        self.front
            .submit_machinery_with(center_t, self.pyramid_reference.as_ref())
    }

    pub(crate) fn client(&self) -> &GpuClient {
        self.front.client()
    }

    pub(crate) fn input_ring(&self) -> &GpuBuffer {
        self.front.input_ring()
    }

    #[cfg(test)]
    pub(crate) fn search_ring(&self) -> Option<&GpuBuffer> {
        self.front.search_ring()
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn frame_shape(&self) -> (u32, u32, ChannelMode) {
        self.front.frame_shape()
    }

    #[cfg(test)]
    pub(crate) fn neighbour_slots_for_test(&self) -> Option<&MirroredBuffer> {
        self.front.neighbour_slots_for_test()
    }

    pub(crate) fn timing(&mut self) -> EngineTiming {
        self.front.timing()
    }

    pub(crate) fn sample_device_time(&mut self, every: u32) {
        self.front.sample_device_time(every);
    }

    pub(crate) fn set_noise_consumer(&mut self, consumer: NoiseConsumer) -> Result<(), GpuError> {
        self.front.set_noise_consumer(consumer)
    }

    pub(crate) fn set_offset_tables(&mut self, on: bool) -> Result<(), GpuError> {
        self.front.set_offset_tables(on)
    }

    pub(crate) fn set_frame_spectrum(&mut self, on: bool) -> Result<(), GpuError> {
        self.front.set_frame_spectrum(on)
    }

    #[cfg(test)]
    pub(crate) fn noise_settings_for_test(&self) -> NoiseSettings {
        self.front.noise_settings_for_test()
    }

    #[cfg(test)]
    pub(crate) fn measured_noise(&self) -> Option<&NoiseState> {
        self.front.measured_noise()
    }

    pub(crate) fn measure_colour(&mut self, source: ColourSource) -> Result<(), GpuError> {
        self.front.measure_colour(source)
    }

    pub(crate) fn colour_gain_inputs(&self, frame: u32) -> Result<Option<ColourGainInputs>, anyhow::Error> {
        self.front.colour_gain_inputs(frame)
    }

    pub(crate) fn set_scene_map(&mut self) {
        self.front.set_scene_map();
    }

    pub(crate) fn read_scene_colour(&mut self, source: ColourSource) {
        self.front.read_scene_colour(source);
    }

    pub(crate) fn set_full_range(&mut self, full_range: bool) {
        self.front.set_full_range(full_range);
    }

    pub(crate) fn scene(&self) -> Option<&SceneReading> {
        self.front.scene()
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn scene_mut(&mut self) -> Option<&mut SceneReading> {
        self.front.scene_mut()
    }

    pub(crate) fn reading_history(&self) -> Option<&ReadingHistory> {
        self.front.reading_history()
    }

    pub(crate) fn colour_fit(&self) -> Option<&ColourFit> {
        self.front.colour_fit()
    }

    #[cfg(test)]
    pub(crate) fn colour_cells(&self) -> Option<&crate::noise::colour::ColourCells> {
        self.front.colour_cells()
    }

    #[cfg(test)]
    pub(crate) fn colour_gains(&self) -> Option<&GpuBuffer> {
        self.front.colour_gains()
    }

    pub(crate) fn derived_buffer(&self) -> GpuBuffer {
        self.front.derived_buffer()
    }

    #[cfg(test)]
    pub(crate) fn noise_snapshot(&self) -> Option<NoiseSnapshot> {
        self.front.noise_snapshot()
    }

    #[cfg(test)]
    pub(crate) fn current_sigmas(&self) -> [f32; NOISE_CHANNELS as usize] {
        self.front.current_sigmas()
    }

    #[cfg(test)]
    pub(crate) fn current_sigmas_low_unboosted(&self) -> [f32; NOISE_CHANNELS as usize] {
        self.front.current_sigmas_low_unboosted()
    }

    #[cfg(test)]
    pub(crate) fn current_sigmas_temporal_only(&self) -> [f32; NOISE_CHANNELS as usize] {
        self.front.current_sigmas_temporal_only()
    }

    pub(crate) fn set_shared_motion(&mut self, motion: SharedMotion) -> Result<(), GpuError> {
        self.front.set_shared_motion(motion)?;
        if self.front.reads_pass_fields() && self.reference_buf.is_some() {
            let reference_pyramid = self.front.alloc_pyramid_ring()?;
            self.pyramid_reference = Some(reference_pyramid);
        }

        Ok(())
    }

    pub(crate) fn set_subpixel_fields(&mut self, enabled: bool) -> Result<(), GpuError> {
        self.front.set_subpixel_fields(enabled)
    }

    pub(crate) fn grouping_ctx(&self) -> &MotionCtx {
        self.front.grouping_ctx()
    }
}
