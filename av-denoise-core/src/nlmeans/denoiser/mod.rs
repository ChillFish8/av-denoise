mod lookahead;
mod machinery;
mod noise;
mod pass;
mod pass_lookahead;
mod ring;
mod seeds;
mod sizes;
mod stages;

use cubecl::prelude::*;
use cubecl::server::Handle;

use self::lookahead::LookAhead;
pub(crate) use self::lookahead::{lookahead_depth_for, lookahead_frames};
pub(crate) use self::machinery::RingView;
use self::noise::{measures_noise, noise_shape};
use self::pass::FramePass;
pub(crate) use self::pass::{WINDOW_SEARCH_BUFFERS, motion_pass_sizes};
use self::seeds::ModelSeeds;
pub(crate) use self::sizes::{BufferSize, check_u32_indexable, front_buffer_sizes};
use super::mirror::MirroredBuffer;
use super::params::{NlmParams, SEPARABLE_THRESHOLD, validate_dimensions};
use super::prefilter::PrefilterMode;
use crate::engine::align::StorageAlign;
use crate::engine::timing::DeviceTimer;
use crate::engine::{DevicePlane, IngestTarget, SampleFormat, ingest};
use crate::motion::{self, MotionCtx, MotionEstimation, RingRole};
use crate::noise::{DerivedValues, NoiseState};
use crate::tune::KernelSelector;

/// A denoised frame still resident on the GPU.
///
/// `handle` points at one of the denoiser's two output slots and stays valid until that slot is
/// reused, so holding more than two at once lets a later submit overwrite an earlier frame.
pub struct GpuOutput {
    pub handle: Handle,
}

/// The stateful NLMeans denoiser that owns the GPU buffers.
///
/// Each push ingests one frame into a ring of frames, and each submit cleans the centre frame
/// using the neighbours around it.
pub struct NlmDenoiser {
    pub(super) client: Client,
    pub(super) params: NlmParams,
    pub(super) width: u32,
    pub(super) height: u32,

    /// Frames pushed including duplicates, which modulo the window size picks the next slot.
    pub(super) ring_head: usize,
    /// Frames loaded so far, capped at the window size.
    pub(super) frames_loaded: usize,
    /// Real frames the ring has taken in the current stream, not counting the duplicates added at
    /// either end.
    pub(super) real_pushes: usize,
    /// The stream frame each ring slot holds, where a duplicate holds the frame it copies.
    pub(super) slot_frames: Vec<u32>,

    /// The frame ring, one slot per frame in the window.
    pub(super) input_buf: Handle,
    /// The pushed frames waiting to enter the frame ring, present when the noise is measured.
    pub(super) lookahead: Option<LookAhead>,
    /// An f16 copy of `input_buf`, slot for slot, allocated by `enable_search_ring`.
    pub(super) search_buf: Option<Handle>,
    /// The prefiltered ring the `_ref` distance kernels read, shaped like `input_buf`.
    pub(super) reference_buf: Option<Handle>,
    /// A 4-byte handle bound for planes a kernel never reads.
    pub(super) placeholder: Handle,
    /// The weighted pixel sum, one entry per channel per pixel.
    pub(super) accum: Handle,
    pub(super) weight_sum: Handle,
    pub(super) max_weight: Handle,
    /// Weight scratch for the path that compares a frame against itself.
    pub(super) weight_buf: Handle,
    /// The raw forward distance on the separable path.
    pub(super) raw_fwd: Handle,
    /// The raw backward distance on the separable path.
    pub(super) raw_bwd: Handle,
    /// The forward row sums on the separable path.
    pub(super) tmp_hsum: Handle,
    /// The backward row sums on the separable path.
    pub(super) tmp_hsum_bwd: Handle,
    /// Two output buffers used in turn, so one frame's kernels overlap the previous readback.
    pub(super) outputs: [Handle; 2],
    pub(super) next_output_slot: usize,

    pub use_separable: bool,
    pub(super) use_reference: bool,
    /// Picks the candidate each tunable launch runs.
    pub(super) kernels: KernelSelector,

    /// The physical ring slot of each neighbour of the last pass, in motion-field order.
    ///
    /// Present when the temporal radius is above 0.
    pub(super) neighbour_slots: Option<MirroredBuffer>,
    /// One single-slot table per ring slot, so a pair analyse can name any one frame as its
    /// neighbour.
    ///
    /// Empty unless `Chained` motion estimation is active.
    pub(super) ring_slot_tables: Vec<Handle>,

    /// The noise state, which measures the noise when it is estimated automatically and holds
    /// fixed values otherwise.
    ///
    /// Its slots are the look-ahead's slots, and each frame's reading is recorded while the
    /// look-ahead holds the frame.
    pub(super) noise: NoiseState,

    pub(super) mc_ctx: Option<MotionCtx>,
    /// The camera model predictions the motion searches start from, when the models are fitted.
    pub(super) seeds: Option<ModelSeeds>,
    /// The motion-shifted input ring the temporal kernels read neighbours from.
    pub(super) compensated_input_buf: Option<Handle>,
    /// The motion-shifted reference ring.
    pub(super) compensated_reference_buf: Option<Handle>,
    /// Motion vectors, one slice per neighbour with two `i32` components per block.
    ///
    /// Neighbours behind the centre fill the first half of the slices.
    pub(super) mv_field_buf: Option<Handle>,
    /// Adjacent-frame motion fields for chained estimation, by slot, then direction, then block.
    ///
    /// Direction 0 runs from the older frame to the newer one. It is present only when the front
    /// searches its own window motion with `Chained` estimation.
    pub(super) pair_ring_buf: Option<Handle>,
    /// What the motion searches record for blocks that fail their first window, present when
    /// the search escalates.
    ///
    /// The look-ahead, pair and window searches run one after another, so they share it.
    pub(super) escalation_buf: Option<Handle>,
    /// The truemotion stage's seeds and field between passes, each shaped like `mv_field_buf`, then
    /// its change flags, two confidence layouts of `u32`.
    ///
    /// The look-ahead, pair and window searches run one after another, so they share them.
    pub(super) truemotion_bufs: Option<[Handle; 3]>,
    /// The luma pyramid, indexed by level, then frame, then pixel.
    pub(super) pyramid_input: Option<Handle>,
    /// The luma pyramid built from the reference ring.
    pub(super) pyramid_reference: Option<Handle>,
    /// How this front shares its motion with the other pass, when it does.
    pub(super) luma_motion: Option<RingRole>,
    /// The single-level search a chroma front refines the luma pass's vectors with.
    ///
    /// It is present only when the front reads the luma motion ring, and its pyramids then hold
    /// one level.
    pub(super) refine_ctx: Option<MotionCtx>,
    /// The shared motion pass the window groups on, in place of the window search.
    pub(super) frame_pass: Option<FramePass>,

    /// Block geometry for the confidence pass that runs without motion compensation.
    pub(super) confidence_ctx: Option<MotionCtx>,
    /// Per-block match confidence, laid out like `mv_field_buf` with one `f32` per block.
    pub(super) confidence_buf: Option<Handle>,
    /// The single-level luma pyramid ring for the confidence-only pass.
    pub(super) confidence_pyramid: Option<Handle>,
    /// Discarded motion vectors from the confidence-only pass.
    pub(super) confidence_mv_scratch: Option<Handle>,
    /// The fine block-match kernel's confidence argument when confidence weighting is off.
    ///
    /// The kernel drops the confidence write at compile time in that case, so this buffer is
    /// never indexed.
    pub(super) confidence_dummy: Handle,

    /// Samples the device time of this denoiser's frames.
    pub(crate) device_timer: DeviceTimer,

    /// Whether the stream's edges run off-centre passes instead of copied padding.
    ///
    /// With it on, a stream gets no leading copies.
    pub(super) shifted_edges: bool,
    /// Whether each submit runs only the noise and motion stages and cleans nothing.
    pub(super) guides_only: bool,
}

impl NlmDenoiser {
    /// Builds a new denoiser that runs every launch site's baseline.
    ///
    /// # Panics
    ///
    /// Panics if the parameters or the frame dimensions are invalid. [Nlmeans](crate::Nlmeans)
    /// checks both and returns a `Result` instead.
    pub fn new(client: &Client, params: NlmParams, width: u32, height: u32) -> Self {
        let kernels = KernelSelector::baseline(client);
        Self::with_kernels(client, params, width, height, kernels)
    }

    /// Builds a new denoiser that picks each launch site's candidate through `kernels`.
    ///
    /// # Panics
    ///
    /// Panics if the parameters or the frame dimensions are invalid.
    pub fn with_kernels(
        client: &Client,
        params: NlmParams,
        width: u32,
        height: u32,
        kernels: KernelSelector,
    ) -> Self {
        params
            .validate()
            .expect("invalid NlmParams, call params.validate() first to get this as a Result");
        validate_dimensions(width, height)
            .expect("unsupported frame dimensions, call validate_dimensions first to get this as a Result");

        let align = StorageAlign::from_client(client);
        let channels = params.channels.count();
        let total_frames = params.total_frames();
        let pixels = (width * height) as usize;
        let frame_bytes = pixels * channels as usize * size_of::<f32>();
        let scalar_bytes = pixels * size_of::<f32>();

        let input_buf = client.empty(frame_bytes * total_frames as usize);
        let reference_buf = if params.prefilter.needs_reference_buf() {
            let reference = client.empty(frame_bytes * total_frames as usize);
            Some(reference)
        } else {
            None
        };

        let placeholder = client.empty(4);
        let accum = client.empty(frame_bytes);
        let weight_sum = client.empty(scalar_bytes);
        let max_weight = client.empty(scalar_bytes);
        let weight_buf = client.empty(scalar_bytes);
        let raw_fwd = client.empty(scalar_bytes);
        let raw_bwd = client.empty(scalar_bytes);
        let tmp_hsum = client.empty(scalar_bytes);
        let tmp_hsum_bwd = client.empty(scalar_bytes);
        let outputs = [client.empty(frame_bytes), client.empty(frame_bytes)];

        let use_separable = params.patch_radius > SEPARABLE_THRESHOLD;
        let use_reference = params.prefilter.needs_reference_buf();

        let neighbour_slots = if params.temporal_radius > 0 {
            let initial_slots = vec![0u32; 2 * params.temporal_radius as usize];
            let initial_slot_bytes = u32::as_bytes(&initial_slots);
            let table = MirroredBuffer::new(client, initial_slot_bytes);
            Some(table)
        } else {
            None
        };

        let auto_noise = measures_noise(&params);
        let shape = noise_shape(&params, width, height, align);
        let unset_derived = DerivedValues::default();
        let offset_tables = Some(params.search_radius);
        let fixed_noise = NoiseState::fixed(client, shape, unset_derived, offset_tables);

        let mc_ctx = if params.motion_compensation.is_active() && params.temporal_radius > 0 {
            MotionCtx::new(params.motion_compensation, width, height, align)
        } else {
            None
        };

        let (
            compensated_input_buf,
            compensated_reference_buf,
            mv_field_buf,
            pyramid_input,
            pyramid_reference,
        ) = if let Some(motion_ctx) = mc_ctx.as_ref() {
            let compensated_input = client.empty(frame_bytes * total_frames as usize);
            let compensated_reference = if use_reference {
                let reference = client.empty(frame_bytes * total_frames as usize);
                Some(reference)
            } else {
                None
            };

            let neighbours = (2 * params.temporal_radius) as u64;
            let mv_field_bytes = neighbours * motion_ctx.mv_field_bytes_per_neighbour();
            let mv_field = client.empty(mv_field_bytes as usize);

            let pyramid_pixels =
                motion::pyramid_pixels_per_frame(width, height, motion_ctx.pyramid_levels, motion_ctx.align);
            let pyramid_bytes = pyramid_pixels * total_frames as usize * size_of::<f32>();
            let input_pyramid = client.empty(pyramid_bytes);
            let reference_pyramid = if use_reference {
                let pyramid = client.empty(pyramid_bytes);
                Some(pyramid)
            } else {
                None
            };

            (
                Some(compensated_input),
                compensated_reference,
                Some(mv_field),
                Some(input_pyramid),
                reference_pyramid,
            )
        } else {
            (None, None, None, None, None)
        };

        let truemotion_bufs = mc_ctx.as_ref().map(|motion_ctx| {
            let neighbours = (2 * params.temporal_radius) as u64;
            let field_bytes = neighbours * motion_ctx.mv_field_bytes_per_neighbour();
            let changes_bytes = 2 * neighbours * motion_ctx.confidence_bytes_per_neighbour();
            let seeds = client.empty(field_bytes as usize);
            let field = client.empty(field_bytes as usize);
            let changes = client.empty(changes_bytes as usize);
            [seeds, field, changes]
        });

        let escalating_ctx = mc_ctx
            .as_ref()
            .filter(|motion_ctx| motion_ctx.schedule.escalates());
        let escalation_buf = escalating_ctx.map(|motion_ctx| {
            let neighbours = 2 * params.temporal_radius;
            let state_len = motion::escalation_state_len(motion_ctx, neighbours);
            client.empty(state_len * size_of::<f32>())
        });

        let estimation = params
            .motion_compensation
            .resolved_estimation(params.temporal_radius);
        let is_chained = matches!(estimation, Some(MotionEstimation::Chained { .. }));
        let pair_ring_buf = if is_chained {
            mc_ctx.as_ref().map(|motion_ctx| {
                let pair_ring_slots = motion::pair_ring_slot_count(params.temporal_radius) as u64;
                let pair_ring_bytes = pair_ring_slots * motion_ctx.pair_slot_bytes();
                client.empty(pair_ring_bytes as usize)
            })
        } else {
            None
        };

        // This also gates the motion-compensated path, so no submit pays for an unread
        // confidence write.
        let confidence_active =
            params.hq.is_some_and(|hq| hq.temporal_confidence) && params.temporal_radius > 0;

        let confidence_only_active = confidence_active && mc_ctx.is_none();
        let confidence_ctx = confidence_only_active.then(|| MotionCtx::confidence_only(width, height, align));

        let confidence_geometry = if confidence_active {
            mc_ctx.as_ref().or(confidence_ctx.as_ref())
        } else {
            None
        };
        let confidence_buf = confidence_geometry.map(|geometry| {
            let neighbours = (2 * params.temporal_radius) as u64;
            let confidence_bytes = neighbours * geometry.confidence_bytes_per_neighbour();
            client.empty(confidence_bytes as usize)
        });

        let confidence_dummy = client.empty(size_of::<f32>());

        let ring_slot_tables = if pair_ring_buf.is_some() {
            (0..total_frames)
                .map(|slot| {
                    let table = [slot];
                    let table_bytes = u32::as_bytes(&table);
                    client.create_from_slice(table_bytes)
                })
                .collect()
        } else {
            Vec::new()
        };

        let (confidence_pyramid, confidence_mv_scratch) = if let Some(geometry) = confidence_ctx.as_ref() {
            let pyramid_pixels =
                motion::pyramid_pixels_per_frame(width, height, geometry.pyramid_levels, geometry.align);
            let pyramid_bytes = pyramid_pixels * total_frames as usize * size_of::<f32>();
            // Every neighbour gets its own slice, so no two write the same discarded vectors.
            let neighbours = (2 * params.temporal_radius) as u64;
            let mv_scratch_bytes = neighbours * geometry.mv_field_bytes_per_neighbour();
            let pyramid = client.empty(pyramid_bytes);
            let mv_scratch = client.empty(mv_scratch_bytes as usize);
            (Some(pyramid), Some(mv_scratch))
        } else {
            (None, None)
        };

        let held_frames = lookahead_frames(params.temporal_radius);
        let lookahead = auto_noise
            .then(|| LookAhead::new(client, frame_bytes, held_frames, mc_ctx.as_ref(), width, height));
        let slot_frames = vec![0u32; total_frames as usize];

        let mut device_timer = DeviceTimer::default();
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
            ring_slot_tables,
            noise: fixed_noise,
            mc_ctx,
            seeds: None,
            compensated_input_buf,
            compensated_reference_buf,
            mv_field_buf,
            pair_ring_buf,
            escalation_buf,
            truemotion_bufs,
            pyramid_input,
            pyramid_reference,
            luma_motion: None,
            refine_ctx: None,
            frame_pass: None,
            confidence_ctx,
            confidence_buf,
            confidence_pyramid,
            confidence_mv_scratch,
            confidence_dummy,
            device_timer,
            shifted_edges: false,
            guides_only: false,
        };

        // The settings and the starting derived values read the front's own parameters.
        front.init_noise(auto_noise);

        front
    }

    pub(crate) fn placeholder(&self) -> &Handle {
        &self.placeholder
    }

    /// Makes each submit run only its noise and motion stages, before the first push.
    ///
    /// The submit still hands back an output slot, which then holds no frame. It drops the buffers
    /// only the denoise stages read, the f16 search ring, the motion-shifted rings and the outputs.
    /// The NLM pilot shares the accumulators and weight scratch with the main pass, so they stay
    /// under that prefilter.
    pub(crate) fn set_guides_only(&mut self) {
        self.guides_only = true;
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
        for handle in scratch {
            *handle = placeholder.clone();
        }
    }

    pub(crate) fn guides_only(&self) -> bool {
        self.guides_only
    }

    /// Takes in one pushed frame.
    ///
    /// A front that measures the noise reads the frame's noise in the look-ahead and releases the
    /// frame pushed [lookahead_frames] pushes earlier into the ring. Otherwise the frame goes
    /// straight into the next ring slot. Every per-frame stage runs on a frame as it enters the
    /// ring.
    pub(crate) fn push_planes(
        &mut self,
        planes: &[DevicePlane<'_>],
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
        let target = IngestTarget {
            ring: &self.input_buf,
            ring_len: total_frames * frame_len as usize,
            offset: slot as u32 * frame_len,
            pixels,
            channels,
            bias: self.params.channels.float_bias(),
        };

        ingest(&self.client, planes, format, &self.placeholder, target);
        self.mirror_search_slot(slot);

        let input_buf = self.input_buf.clone();
        let input_len = total_frames * frame_len as usize;
        let offset = slot as u32 * frame_len;
        self.feed_motion_pass(&input_buf, input_len, offset)?;

        self.run_post_upload_stages(slot)
    }

    /// Queues the denoise kernels for the current window without reading the result back.
    ///
    /// Returns `Ok(None)` while the window is still filling.
    pub fn denoise_submit_gpu(&mut self) -> Result<Option<GpuOutput>, anyhow::Error> {
        let total_frames = self.params.total_frames() as usize;
        if self.frames_loaded < total_frames {
            return Ok(None);
        }

        let slot = self.next_output_slot;
        self.next_output_slot = (slot + 1) % self.outputs.len();

        self.run_denoise_kernels(slot)?;

        let output = GpuOutput {
            handle: self.outputs[slot].clone(),
        };
        Ok(Some(output))
    }

    /// How many tail frames the end-of-stream drain must emit.
    ///
    /// It counts every frame the look-ahead holds, and with a temporal radius above 0 the frames
    /// the ring still owes. It is zero for a stream with no pushes.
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
    ///
    /// A step releases the oldest frame the look-ahead holds. Once it holds none, a step duplicates
    /// the last frame forward. Returns `Ok(None)` while the window has not filled yet, so callers
    /// stop after [Self::flush_target] outputs. Duplicating needs at least one pushed frame and a
    /// temporal radius above 0.
    pub(crate) fn flush_step_gpu(&mut self) -> Result<Option<GpuOutput>, anyhow::Error> {
        self.device_timer.stop_sampling();

        let released = self.release_held_frame()?;
        if released {
            return self.denoise_submit_gpu();
        }

        let total_frames = self.params.total_frames() as usize;

        self.duplicate_last_frame()?;
        if self.frames_loaded < total_frames {
            self.frames_loaded += 1;
        }

        self.denoise_submit_gpu()
    }

    /// Resets the stream state so the next push starts a fresh temporal stream.
    ///
    /// The look-ahead drops the frames it holds and the noise state starts a new stream of
    /// recorded frames. Every GPU buffer is left alone, because a fresh stream writes every slot
    /// before reading it.
    pub fn reset_stream_state(&mut self) {
        self.ring_head = 0;
        self.frames_loaded = 0;
        self.next_output_slot = 0;
        self.real_pushes = 0;
        self.noise.reset_stream();
        self.reset_motion_pass();

        if let Some(lookahead) = self.lookahead.as_mut() {
            lookahead.reset();
        }
    }
}
