mod lookahead;
mod machinery;
mod noise;
pub(crate) mod pass;
mod pass_gather;
mod pass_lookahead;
mod ring;
mod sizes;

pub(crate) use self::lookahead::{LookAhead, lookahead_depth_for, lookahead_frames};
pub(crate) use self::machinery::RingView;
pub(crate) use self::noise::reads_scene;
use self::noise::{measures_noise, noise_shape, runs_motion_pass};
use self::pass::FramePass;
#[cfg(any(test, feature = "bench-api"))]
pub(crate) use self::pass::{pass_window, ring_depth};
pub(crate) use self::pass_gather::PassFields;
use self::ring::NoopRingHooks;
pub(crate) use self::ring::RingHooks;
pub(crate) use self::sizes::{BufferSize, check_u32_indexable, front_buffer_sizes};
use crate::engine::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::engine::io::{IngestTarget, ingest};
use crate::engine::timing::DeviceTimer;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, MirroredBuffer, WORD_BYTES};
use crate::motion::MotionCtx;
use crate::motion::chroma_map::Subsampling;
use crate::motion::luma_ring::RingRole;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::pass::ring::pass_reach;
use crate::noise::scene::SceneShape;
use crate::noise::scene::state::SceneReading;
use crate::noise::state::NoiseState;
use crate::noise::{DerivedCoefficients, DerivedValues};
use crate::options::{ChannelMode, HqParams, validate_dimensions};
use crate::tune::KernelSelector;

/// Native chroma planes forwarded alongside luma into a chroma-assisted motion pass.
#[derive(Clone, Copy)]
pub(crate) struct MotionChroma<'a> {
    pub cb: &'a GpuBuffer,
    pub cr: &'a GpuBuffer,
    pub format: SampleFormat,
    pub subsampling: Subsampling,
}

/// Configuration shared by every denoiser front-end.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrontParams {
    pub channels: ChannelMode,
    pub temporal_radius: u32,
    pub hq: Option<HqParams>,
    pub offset_tables_radius: Option<u32>,
    pub derived_coefficients: DerivedCoefficients,
    pub fixed_h2_inv_norm: f32,
    pub fixed_pilot_h2_inv_norm: f32,
    pub fixed_noise_offset: f32,
    pub fixed_input_noise_offset: f32,
}

impl FrontParams {
    /// Builds front-end parameters for a denoiser without NLM weighting or offset tables.
    pub(crate) fn new(channels: ChannelMode, temporal_radius: u32, hq: Option<HqParams>) -> Self {
        Self {
            channels,
            temporal_radius,
            hq,
            offset_tables_radius: None,
            derived_coefficients: DerivedCoefficients::default(),
            fixed_h2_inv_norm: 0.0,
            fixed_pilot_h2_inv_norm: 0.0,
            fixed_noise_offset: 0.0,
            fixed_input_noise_offset: 0.0,
        }
    }

    /// Total frames held in the temporal ring window.
    pub(crate) fn total_frames(&self) -> u32 {
        2 * self.temporal_radius + 1
    }

    /// Whether the neighbours of a window are shifted along the motion pass's vectors.
    pub(crate) fn compensates_motion(&self) -> bool {
        self.hq.is_some() && self.temporal_radius > 0
    }
}

/// Shared frame-ring, noise-lookahead, scene-estimation, and motion-pass front-end.
pub(crate) struct FrameFront {
    pub(crate) client: GpuClient,
    pub(crate) params: FrontParams,
    pub(crate) width: u32,
    pub(crate) height: u32,

    /// Frames pushed including duplicates, which modulo the window size picks the next slot.
    pub(super) ring_head: usize,
    /// Frames loaded so far, capped at the window size.
    pub(crate) frames_loaded: usize,
    /// Real frames the ring has taken in the current stream, not counting end duplicates.
    pub(super) real_pushes: usize,
    /// The stream frame each ring slot holds, where a duplicate holds the frame it copies.
    pub(super) slot_frames: Vec<u32>,
    /// The motion pass frame each ring slot holds.
    pub(super) slot_pass_frames: Vec<u64>,

    /// The frame ring, one slot per frame in the window.
    pub(crate) input_buf: GpuBuffer,
    /// The pushed frames waiting to enter the frame ring, present when the noise is measured.
    pub(crate) lookahead: Option<LookAhead>,
    /// An f16 copy of `input_buf`, slot for slot, allocated by `enable_search_ring`.
    pub(super) search_buf: Option<GpuBuffer>,
    /// A 4-byte buffer bound for planes a kernel never reads.
    pub(super) placeholder: GpuBuffer,

    /// Picks the candidate each tunable launch runs.
    pub(crate) kernels: KernelSelector,

    /// The physical ring slot of each neighbour of the last pass, in motion-field order.
    pub(super) neighbour_slots: Option<MirroredBuffer>,

    /// The noise state, which measures the noise automatically or holds fixed values.
    pub(crate) noise: NoiseState,

    /// The motion pass's fine block grid, present on an HQ front with a temporal window.
    pub(crate) mc_ctx: Option<MotionCtx>,
    /// The luma pyramid a front reading the luma pass's fields refines them on.
    pub(crate) pyramid_input: Option<GpuBuffer>,
    /// How this front shares its motion with the other pass, when it does.
    pub(super) luma_motion: Option<RingRole>,
    /// The shared motion pass the window's motion and the scene reading come from.
    pub(crate) frame_pass: Option<FramePass>,
    /// The fields the last window gathered from the motion pass.
    pub(crate) window_fields: Option<PassFields>,
    /// The scene reading that sets the luma sigma.
    pub(super) scene: Option<SceneReading>,

    /// Samples the device time of this denoiser's frames.
    pub(crate) device_timer: DeviceTimer,

    /// Whether the stream's edges run off-centre passes instead of copied padding.
    pub(super) shifted_edges: bool,
    /// Whether each submit runs only the noise and motion stages and cleans nothing.
    pub(super) guides_only: bool,
    /// Whether this front requests gathered `2R`-neighbour sub-pixel motion fields.
    pub(super) subpixel_fields: bool,
}

impl FrameFront {
    /// Builds a new shared front-end using baseline kernels.
    #[cfg(test)]
    pub(crate) fn new(
        client: &GpuClient,
        params: FrontParams,
        width: u32,
        height: u32,
    ) -> Result<Self, GpuError> {
        let kernels = KernelSelector::baseline(client);
        Self::with_kernels(client, params, width, height, kernels)
    }

    /// Builds a new shared front-end with `kernels` for tunable launches.
    pub(crate) fn with_kernels(
        client: &GpuClient,
        params: FrontParams,
        width: u32,
        height: u32,
        kernels: KernelSelector,
    ) -> Result<Self, GpuError> {
        validate_dimensions(width, height)
            .expect("unsupported frame dimensions, call validate_dimensions first to get this as a Result");

        let align = StorageAlign::from_gpu_client(client);
        let channels = u64::from(params.channels.count());
        let total_frames = u64::from(params.total_frames());
        let pixels = u64::from(width) * u64::from(height);
        let frame_bytes = pixels * channels * WORD_BYTES;
        let ring_bytes = frame_bytes * total_frames;

        let input_buf = client.alloc(ring_bytes)?;
        let placeholder = client.alloc(WORD_BYTES)?;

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
        let fixed_noise = NoiseState::fixed(client, shape, unset_derived, params.offset_tables_radius)?;

        let compensates = params.compensates_motion();
        let mc_ctx = compensates.then(|| fine_motion_ctx(width, height, 0, align));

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
                channels: params.channels.count(),
                subsampling: crate::motion::chroma_map::Subsampling {
                    shift_x: 0,
                    shift_y: 0,
                },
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
            placeholder,
            kernels,
            neighbour_slots,
            noise: fixed_noise,
            mc_ctx,
            pyramid_input: None,
            luma_motion: None,
            frame_pass,
            window_fields: None,
            scene,
            device_timer,
            shifted_edges: false,
            guides_only: false,
            subpixel_fields: false,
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

    #[cfg(test)]
    pub(crate) fn flow_has_chroma_for_test(&self) -> Option<bool> {
        let pass = self.frame_pass.as_ref()?;
        let own = pass.own.as_ref()?;
        Some(own.pass.has_chroma_for_test())
    }

    #[cfg(test)]
    pub(crate) fn flow_cut_count_for_test(&self, client: &GpuClient) -> usize {
        let Some(pass) = self.frame_pass.as_ref() else {
            return 0;
        };
        let Some(own) = pass.own.as_ref() else {
            return 0;
        };

        own.pass.cut_count_for_test(client)
    }

    /// Enables or disables chroma-assisted motion estimation on the front's motion pass.
    pub(crate) fn set_chroma_assisted(&mut self, enabled: bool) {
        if let Some(pass) = self.frame_pass.as_mut() {
            pass.set_chroma_assisted(enabled);
        }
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
    }

    pub(crate) fn guides_only(&self) -> bool {
        self.guides_only
    }

    /// Takes in one pushed frame with no extra per-slot hooks.
    #[cfg(test)]
    pub(crate) fn push_planes(
        &mut self,
        planes: &[GpuBuffer],
        format: SampleFormat,
    ) -> Result<(), anyhow::Error> {
        self.push_planes_with_chroma(planes, format, None)
    }

    /// Takes in one pushed frame with optional native chroma for chroma-assisted motion.
    pub(crate) fn push_planes_with_chroma(
        &mut self,
        planes: &[GpuBuffer],
        format: SampleFormat,
        chroma: Option<MotionChroma<'_>>,
    ) -> Result<(), anyhow::Error> {
        let mut hooks = NoopRingHooks;
        self.push_planes_with_hooks_and_chroma(planes, format, chroma, &mut hooks)
    }

    /// Takes in one pushed frame with optional native chroma and per-slot `hooks`.
    pub(crate) fn push_planes_with_hooks_and_chroma(
        &mut self,
        planes: &[GpuBuffer],
        format: SampleFormat,
        chroma: Option<MotionChroma<'_>>,
        hooks: &mut impl RingHooks,
    ) -> Result<(), anyhow::Error> {
        self.device_timer.begin_frame();

        if self.lookahead.is_some() {
            return self.push_into_lookahead(planes, format, chroma, hooks);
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
        self.feed_motion_pass(&input_buf, offset, chroma)?;

        self.run_post_upload_stages(slot, hooks)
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

    /// Advances the ring by one end-of-stream drain step, releasing a held frame or duplicating
    /// the last frame.
    pub(crate) fn advance_flush_step(&mut self, hooks: &mut impl RingHooks) -> Result<(), anyhow::Error> {
        self.device_timer.stop_sampling();

        let released = self.release_held_frame_with(hooks)?;
        if released {
            return Ok(());
        }

        let total_frames = self.params.total_frames() as usize;

        self.duplicate_last_frame_with(hooks)?;
        if self.frames_loaded < total_frames {
            self.frames_loaded += 1;
        }

        let copy_slot = (self.ring_head - 1) % total_frames;
        self.feed_end_copy(copy_slot)
    }

    /// Resets the stream state so the next push starts a fresh temporal stream.
    pub(crate) fn reset_stream_state(&mut self) {
        self.ring_head = 0;
        self.frames_loaded = 0;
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
    pub(crate) fn frames_loaded_for_test(&self) -> usize {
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

    /// Marks the end of the current stream so tail scene fits can prefetch up to the final frame.
    pub(crate) fn mark_stream_ended(&mut self) {
        let count = self.stream_frames();
        if count == 0 {
            return;
        }

        let final_frame = u64::from(count - 1);
        if let Some(scene) = self.scene.as_mut() {
            scene.mark_stream_ended(final_frame);
        }
    }

    /// Turns the shifted-edge stream layout on or off.
    pub(crate) fn set_shifted_edges(&mut self, on: bool) {
        self.shifted_edges = on;
    }

    /// Copies the last pushed frame forward until every ring slot holds a frame.
    pub(crate) fn fill_ring_with_last_frame(&mut self) -> Result<(), anyhow::Error> {
        let mut hooks = NoopRingHooks;
        self.fill_ring_with_last_frame_with(&mut hooks)
    }

    /// Copies the last pushed frame forward until every ring slot holds a frame.
    pub(crate) fn fill_ring_with_last_frame_with(
        &mut self,
        hooks: &mut impl RingHooks,
    ) -> Result<(), anyhow::Error> {
        while !self.window_ready() {
            self.duplicate_last_frame_with(hooks)?;
            self.frames_loaded += 1;
        }

        Ok(())
    }
}
