mod dispatch;
mod dispatch_motion;
mod lookahead;
mod machinery;
mod noise;
pub(crate) mod pass;
mod pass_gather;
mod pass_lookahead;
mod ring;
mod sizes;
mod stages;

#[cfg(test)]
pub(in crate::nlmeans) use self::dispatch::pilot_h2_inv_norm;
use self::lookahead::LookAhead;
pub(crate) use self::lookahead::{lookahead_depth_for, lookahead_frames};
pub(crate) use self::machinery::RingView;
pub(crate) use self::noise::reads_scene;
use self::noise::{measures_noise, noise_shape, runs_motion_pass};
use self::pass::FramePass;
#[cfg(any(test, feature = "bench-api"))]
pub(crate) use self::pass::{pass_window, ring_depth};
use self::pass_gather::PassFields;
pub(crate) use self::sizes::{BufferSize, check_u32_indexable, front_buffer_sizes};
use crate::engine::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::engine::io::{IngestTarget, ingest};
use crate::engine::timing::DeviceTimer;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, MirroredBuffer, WORD_BYTES};
use crate::motion::MotionCtx;
use crate::motion::luma_ring::RingRole;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::pass::ring::pass_reach;
use crate::nlmeans::params::{NlmParams, SEPARABLE_THRESHOLD, validate_dimensions};
use crate::nlmeans::prefilter::PrefilterMode;
use crate::noise::DerivedValues;
use crate::noise::scene::SceneShape;
use crate::noise::scene::state::SceneReading;
use crate::noise::state::NoiseState;
use crate::tune::KernelSelector;

/// A denoised frame still resident on the GPU.
pub struct NlmOutput {
    pub buffer: GpuBuffer,
}

/// The stateful rust-gpu NLMeans denoiser that owns the GPU buffers.
pub struct NlmDenoiser {
    pub(in crate::nlmeans) client: GpuClient,
    pub(crate) params: NlmParams,
    pub(super) width: u32,
    pub(super) height: u32,

    /// Frames pushed including duplicates, which modulo the window size picks the next slot.
    pub(super) ring_head: usize,
    /// Frames loaded so far, capped at the window size.
    pub(in crate::nlmeans) frames_loaded: usize,
    /// Real frames the ring has taken in the current stream, not counting end duplicates.
    pub(super) real_pushes: usize,
    /// The stream frame each ring slot holds, where a duplicate holds the frame it copies.
    pub(super) slot_frames: Vec<u32>,
    /// The motion pass frame each ring slot holds.
    pub(super) slot_pass_frames: Vec<u64>,

    /// The frame ring, one slot per frame in the window.
    pub(in crate::nlmeans) input_buf: GpuBuffer,
    /// The pushed frames waiting to enter the frame ring, present when the noise is measured.
    pub(in crate::nlmeans) lookahead: Option<LookAhead>,
    /// An f16 copy of `input_buf`, slot for slot, allocated by `enable_search_ring`.
    pub(super) search_buf: Option<GpuBuffer>,
    /// The prefiltered ring the `_ref` distance kernels read, shaped like `input_buf`.
    pub(in crate::nlmeans) reference_buf: Option<GpuBuffer>,
    /// A 4-byte buffer bound for planes a kernel never reads.
    pub(super) placeholder: GpuBuffer,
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
    /// Picks the candidate each tunable launch runs.
    pub(super) kernels: KernelSelector,

    /// The physical ring slot of each neighbour of the last pass, in motion-field order.
    pub(super) neighbour_slots: Option<MirroredBuffer>,

    /// The noise state, which measures the noise automatically or holds fixed values.
    pub(in crate::nlmeans) noise: NoiseState,

    /// The motion pass's fine block grid, present on an HQ front with a temporal window.
    pub(super) mc_ctx: Option<MotionCtx>,
    /// The motion-shifted input ring the temporal kernels read neighbours from.
    pub(in crate::nlmeans) compensated_input_buf: Option<GpuBuffer>,
    /// The motion-shifted reference ring.
    pub(super) compensated_reference_buf: Option<GpuBuffer>,
    /// The luma pyramid a front reading the luma pass's fields refines them on.
    pub(in crate::nlmeans) pyramid_input: Option<GpuBuffer>,
    /// The same pyramid built from the reference ring.
    pub(super) pyramid_reference: Option<GpuBuffer>,
    /// How this front shares its motion with the other pass, when it does.
    pub(super) luma_motion: Option<RingRole>,
    /// The shared motion pass the window's motion and the scene reading come from.
    pub(in crate::nlmeans) frame_pass: Option<FramePass>,
    /// The fields the last window gathered from the motion pass.
    pub(in crate::nlmeans) window_fields: Option<PassFields>,
    /// The scene reading that sets the luma sigma.
    pub(super) scene: Option<SceneReading>,

    /// Samples the device time of this denoiser's frames.
    pub(crate) device_timer: DeviceTimer,

    /// Whether the stream's edges run off-centre passes instead of copied padding.
    pub(super) shifted_edges: bool,
    /// Whether each submit runs only the noise and motion stages and cleans nothing.
    pub(super) guides_only: bool,
    /// Whether the look-ahead skips legacy per-frame noise stats because the scene reading
    /// supplies luma's sigma and nothing exports or pools those stats.
    pub(super) skip_legacy_noise_stats: bool,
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

        let align = StorageAlign::from_gpu_client(client);
        let channels = u64::from(params.channels.count());
        let total_frames = u64::from(params.total_frames());
        let pixels = u64::from(width) * u64::from(height);
        let frame_bytes = pixels * channels * WORD_BYTES;
        let scalar_bytes = pixels * WORD_BYTES;
        let ring_bytes = frame_bytes * total_frames;

        let input_buf = client.alloc(ring_bytes)?;
        let reference_buf = if params.prefilter.needs_reference_buf() {
            let reference = client.alloc(ring_bytes)?;
            Some(reference)
        } else {
            None
        };

        let placeholder = client.alloc(WORD_BYTES)?;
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

        let neighbour_slots = if params.temporal_radius > 0 {
            let initial_slots = vec![0u32; 2 * params.temporal_radius as usize];
            let initial_slot_bytes = bytemuck::cast_slice(&initial_slots);
            let table = MirroredBuffer::new(client, initial_slot_bytes)?;
            Some(table)
        } else {
            None
        };

        let auto_noise = measures_noise(&params);
        let shape = noise_shape(&params, width, height, align);
        let unset_derived = DerivedValues::default();
        let offset_tables = Some(params.search_radius);
        let fixed_noise = NoiseState::fixed(client, shape, unset_derived, offset_tables)?;

        let compensates = params.compensates_motion();
        let mc_ctx = compensates.then(|| fine_motion_ctx(width, height, 0, align));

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

        let held_frames = lookahead_frames(params.temporal_radius);
        let lookahead = if auto_noise {
            let ring = LookAhead::new(client, frame_bytes, held_frames)?;
            Some(ring)
        } else {
            None
        };
        let lookahead_depth = lookahead.as_ref().map_or(0, |lookahead| lookahead.frames);
        let radius = params.temporal_radius;
        let on_pass = runs_motion_pass(&params);
        let frame_pass = if on_pass {
            let pass = FramePass::new(client, width, height, radius, lookahead_depth)?;
            Some(pass)
        } else {
            None
        };
        let slot_frames = vec![0u32; params.total_frames() as usize];
        let slot_pass_frames = vec![0u64; params.total_frames() as usize];

        let scene_delay = lookahead_depth + 2 * radius;
        let scene = if reads_scene(&params) {
            let scene_shape = SceneShape {
                width,
                height,
                reach: pass_reach(radius),
                delay: scene_delay,
                bit_depth: 8,
                full_range: false,
            };
            let reading = SceneReading::new(client, scene_shape)?;
            Some(reading)
        } else {
            None
        };

        let mut device_timer = DeviceTimer::for_client(client);
        let ledger = kernels.ledger().cloned();
        device_timer.set_ledger(ledger);

        let mut front = Self {
            client: client.clone(),
            params,
            width,
            height,
            ring_head: 0,
            frames_loaded: 0,
            real_pushes: 0,
            slot_frames,
            slot_pass_frames,
            input_buf,
            lookahead,
            search_buf: None,
            reference_buf,
            placeholder,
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
            kernels,
            neighbour_slots,
            noise: fixed_noise,
            mc_ctx,
            compensated_input_buf,
            compensated_reference_buf,
            pyramid_input: None,
            pyramid_reference: None,
            luma_motion: None,
            frame_pass,
            window_fields: None,
            scene,
            device_timer,
            shifted_edges: false,
            guides_only: false,
            skip_legacy_noise_stats: false,
        };

        front.init_noise(auto_noise)?;

        Ok(front)
    }

    pub(crate) fn placeholder(&self) -> &GpuBuffer {
        &self.placeholder
    }

    #[cfg(test)]
    pub(crate) fn runs_own_pass_for_test(&self) -> bool {
        self.frame_pass.as_ref().is_some_and(|pass| pass.own.is_some())
    }

    /// Replaces the kernel selector used for tunable dispatches.
    #[cfg(test)]
    pub(crate) fn set_selector(&mut self, selector: KernelSelector) {
        let ledger = selector.ledger().cloned();
        self.device_timer.set_ledger(ledger);
        self.kernels = selector;
    }

    /// Makes each submit run only its noise and motion stages, before the first push.
    pub(crate) fn set_guides_only(&mut self) {
        self.guides_only = true;
        self.scene = None;
        self.search_buf = None;
        self.compensated_input_buf = None;
        self.compensated_reference_buf = None;

        let placeholder = self.placeholder.clone();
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
        self.guides_only
    }

    /// Takes in one pushed frame.
    pub(crate) fn push_planes(
        &mut self,
        planes: &[GpuBuffer],
        format: SampleFormat,
    ) -> Result<(), anyhow::Error> {
        self.device_timer.begin_frame();

        if self.lookahead.is_some() {
            return self.push_into_lookahead(planes, format);
        }

        let total_frames = self.params.total_frames() as usize;
        let slot = self.ring_head % total_frames;
        let pixels = self.width * self.height;
        let channels = self.params.channels.count();
        let frame_len = pixels * channels;
        let offset = slot as u32 * frame_len;
        let target = IngestTarget {
            ring: &self.input_buf,
            offset,
            pixels,
            channels,
            bias: self.params.channels.float_bias(),
        };

        ingest(&self.client, planes, format, &self.placeholder, target)?;
        self.mirror_search_slot(slot)?;

        let input_buf = self.input_buf.clone();
        self.feed_motion_pass(&input_buf, offset)?;

        self.run_post_upload_stages(slot)
    }

    /// Queues the denoise kernels for the current window without reading the result back.
    pub fn denoise_submit(&mut self) -> Result<Option<NlmOutput>, anyhow::Error> {
        let total_frames = self.params.total_frames() as usize;
        if self.frames_loaded < total_frames {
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
        let held = self.held_frames();
        let temporal_radius = self.params.temporal_radius as usize;
        let released = self.real_pushes;
        let ring_tail = released.min(temporal_radius);

        held + ring_tail
    }

    pub(crate) fn real_pushes(&self) -> usize {
        self.real_pushes
    }

    /// Runs one end-of-stream drain step and submits.
    pub(crate) fn flush_step(&mut self) -> Result<Option<NlmOutput>, anyhow::Error> {
        self.device_timer.stop_sampling();

        let released = self.release_held_frame()?;
        if released {
            return self.denoise_submit();
        }

        let total_frames = self.params.total_frames() as usize;

        self.duplicate_last_frame()?;
        if self.frames_loaded < total_frames {
            self.frames_loaded += 1;
        }

        let copy_slot = (self.ring_head - 1) % total_frames;
        self.feed_end_copy(copy_slot)?;

        self.denoise_submit()
    }

    /// Resets the stream state so the next push starts a fresh temporal stream.
    pub fn reset_stream_state(&mut self) {
        self.ring_head = 0;
        self.frames_loaded = 0;
        self.next_output_slot = 0;
        self.real_pushes = 0;
        self.noise.reset_stream();
        self.reset_motion_pass();

        if let Some(scene) = self.scene.as_mut() {
            scene.reset();
        }

        if let Some(lookahead) = self.lookahead.as_mut() {
            lookahead.reset();
        }
    }

    /// Whether every ring slot holds a frame, so a pass can run at any centre.
    pub(crate) fn window_ready(&self) -> bool {
        self.frames_loaded >= self.params.total_frames() as usize
    }

    #[cfg(test)]
    pub(in crate::nlmeans) fn frames_loaded_for_test(&self) -> usize {
        self.frames_loaded
    }

    /// The physical slot holding logical ring position `logical`, where 0 is the oldest frame.
    pub(crate) fn ring_slot(&self, logical: u32) -> u32 {
        self.phys_frame(logical as i32)
    }

    /// The stream frame ring slot `slot` holds, where a duplicate holds the frame it copies.
    pub(crate) fn slot_frame(&self, slot: u32) -> u32 {
        self.slot_frames[slot as usize]
    }

    /// The stream frame at the window centre.
    pub(crate) fn centre_frame(&self) -> u32 {
        let radius = self.params.temporal_radius;
        let slot = self.ring_slot(radius);

        self.slot_frame(slot)
    }

    /// The frames the stream has taken, counting those still in the look-ahead.
    pub(crate) fn stream_frames(&self) -> u32 {
        let taken = self.real_pushes + self.held_frames();
        taken as u32
    }

    /// Turns the shifted-edge stream layout on or off.
    pub(crate) fn set_shifted_edges(&mut self, on: bool) {
        self.shifted_edges = on;
    }

    /// Copies the last pushed frame forward until every ring slot holds a frame.
    pub(crate) fn fill_ring_with_last_frame(&mut self) -> Result<(), anyhow::Error> {
        while !self.window_ready() {
            self.duplicate_last_frame()?;
            self.frames_loaded += 1;
        }

        Ok(())
    }
}
