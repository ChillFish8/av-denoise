mod collab_pass;
mod grain;
mod stabilise;

use std::collections::VecDeque;

use self::grain::{grain_buffer_sizes, grain_planes};
use self::stabilise::StabilisedTail;
#[cfg(any(test, feature = "bench-api"))]
use super::params::MotionSnapshot;
use super::params::Nl4dParams;
use super::stabilise::{DenoisedDelayRing, Stabiliser, delay_ring_buffer_sizes, stabilise_buffer_sizes};
use crate::collab::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::constants::{
    MEMBER_WORDS,
    RECIPROCAL_FLOOR,
    cross_frame_accum_scale,
    dct_noise_profile,
    kaiser_window,
};
use crate::collab::geometry::{cell_map_len, ref_count};
use crate::collab::{CollabClientExt, PATCH_SIZE};
use crate::engine::align::StorageAlign;
use crate::engine::timing::{DeviceTimed, DeviceTimer, timed};
use crate::engine::{EngineTiming, SampleFormat};
use crate::error::Error;
use crate::front::{BufferSize, FrameFront, FrontParams, MotionChroma, RingView, front_buffer_sizes};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES, zero_words};
use crate::grain::export::{GrainExport, LastFields};
use crate::grain::{GrainChunk, GrainGeometry, IndexedGrainChunk};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::shared::SharedMotion;
#[cfg(test)]
use crate::noise::NoiseSnapshot;
#[cfg(any(test, feature = "bench-api"))]
use crate::noise::scene::state::SceneReading;
use crate::noise::{GRAIN_AUTOCOV_WORDS, NoiseConsumer, grain_lag_weights};
use crate::options::ChannelMode;
use crate::tune::{KernelSelector, PipelineProfile, check_plane_size};

/// A finished accumulator region and the ring slot of the frame after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompletedRegion {
    pub slot: u32,
    pub next: Option<u32>,
}

/// Which accumulator regions a pass zeroes before scattering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AccumClear {
    /// Every region, on a stream's first pass.
    WholeRing,
    /// Only the region about to be reused by the newest frame, unless normalise already zeroed it.
    NewestRegion,
    /// None, for edge passes whose regions already hold live contributions.
    Nothing,
}

/// The luma noise map the filter reads.
pub(super) enum LumaNoiseMap {
    /// The map the front's scene reading predicts, when the luma filter reads measured noise.
    Scene,
    /// A map with `NaN` in every cell.
    Empty(GpuBuffer),
}

/// How the current stream began.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamStart {
    /// The stream starts a scene, so its first frames get off-centre head passes.
    SceneStart,
    /// The stream picks up mid-clip from priming pushes, so it runs no head passes.
    Continuation,
}

/// Post-denoising temporal stage for a pass running at stabilised `+R` latency.
pub(super) enum StabiliseStage {
    /// Runs the full FIR temporal stabiliser with saved motion and confidence rings.
    Fir(Box<Stabiliser>),
    /// Delays unstabilised denoised frames by `+R` for lockstep with a stabilised sibling pass.
    Delay(DenoisedDelayRing),
    /// Delays stream frame ids by `+R` for a `guides_only` pass without GPU frame storage.
    GuidesDelay(VecDeque<u32>),
}

/// Pass-level allocation flags passed to [buffer_sizes].
#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct BufferSizeFlags {
    pub(crate) reads_luma_motion: bool,
    pub(crate) writes_subpixel_motion: bool,
    pub(crate) chroma_assisted: bool,
    pub(crate) guides_only: bool,
    pub(crate) lockstep_stabilise: bool,
}

/// Groups similar 8x8 patches across a motion-compensated window and denoises each group jointly
/// on [GpuClient].
pub struct Nl4dDenoiser {
    pub(super) front: FrameFront,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) channels: ChannelMode,
    /// Whether the threshold pools each coefficient with its neighbours.
    pub(super) pooled_threshold: bool,
    pub(super) temporal_radius: u32,
    pub(super) spatial_radius: u32,
    pub(super) lambda_ht: f32,
    pub(super) c_min: f32,
    /// Whether candidate distances read the f16 search ring.
    pub(super) f16_search: bool,
    /// Whether the fused kernel may run only its uniform walk.
    pub(super) uniform_walk_only: bool,
    /// Picks the candidate each tunable launch runs.
    pub(super) kernels: KernelSelector,
    /// Fixed-point scale the cross-frame accumulator ring counts in.
    pub(super) accum_scale: f32,
    /// Groups the collab search writes and collab filter reads, allocated under
    /// [PipelineProfile::SplitSearch].
    pub(super) members: Option<GpuBuffer>,

    pub(super) group_weight: GpuBuffer,
    pub(super) dct_profile_buf: GpuBuffer,
    /// Aggregation window's 8 taps, all ones when `kaiser_beta` is 0.
    pub(super) kaiser_buf: GpuBuffer,
    /// DCT lag weights the grain autocovariance derives from.
    pub(super) grain_weights_buf: GpuBuffer,
    /// Centre frame's grain autocovariance, rewritten before each luma pass that reads it.
    pub(super) grain_table_buf: GpuBuffer,
    pub(super) luma_map: LumaNoiseMap,
    /// Fixed-point accumulators the filter scatters into, one region per slot of the frame ring.
    pub(super) accum: GpuBuffer,
    pub(super) wsum: GpuBuffer,
    /// Regions normalise has zeroed since the last pass scattered into the ring.
    pub(super) zeroed_regions: Vec<bool>,
    #[cfg(test)]
    pub(super) region_clears: u64,
    /// Two output buffers alternated across emitted frames.
    outputs: [GpuBuffer; 2],
    next_output_slot: usize,
    /// Passes run for the current stream.
    pub(super) passes_run: u32,
    stream_start: StreamStart,
    /// Field buffers the last pass handed the collaborative kernel.
    pub(super) last_fields: Option<LastFields>,
    /// Present only with grain data enabled.
    grain: Option<GrainExport>,
    /// Post-denoising temporal stage when this pass or its sibling runs at stabilised `+R` latency.
    pub(super) stabilise_stage: Option<StabiliseStage>,
    /// Incremental tail drain state when stabilisation latency is active.
    stabilised_tail: Option<StabilisedTail>,
    /// Whether passes run only the front's motion and noise machinery and scatter nothing.
    pub(super) guides_only: bool,
}

/// The element count of every geometry-sized buffer [Nl4dDenoiser::new] allocates beyond its
/// frame rings.
pub(crate) fn buffer_sizes(
    client: &GpuClient,
    params: &Nl4dParams,
    width: u32,
    height: u32,
    flags: BufferSizeFlags,
) -> Vec<BufferSize> {
    let channels = params.channels;
    let front_params = FrontParams::new(channels, params.temporal_radius, Some(params.hq));
    let front = front_buffer_sizes(
        client,
        &front_params,
        width,
        height,
        flags.reads_luma_motion,
        flags.chroma_assisted,
    );
    let mut buffers = front.buffers;

    let needs_subpixel = ((!flags.guides_only && (params.grain_data || params.stabilize.is_some()))
        || flags.writes_subpixel_motion)
        && !flags.reads_luma_motion
        && params.temporal_radius > 0;
    if needs_subpixel {
        let align = StorageAlign::from_gpu_client(client);
        let grid = fine_motion_ctx(width, height, 0, align);
        let neighbours = 2 * u64::from(params.temporal_radius);
        let subpixel = neighbours.checked_mul(u64::from(grid.mv_stride()));
        buffers.push(("gathered subpixel motion field", subpixel));
    }

    if !flags.guides_only && params.stabilize.is_some() {
        let align = StorageAlign::from_gpu_client(client);
        let grid = fine_motion_ctx(width, height, 0, align);
        let stabiliser_buffers =
            stabilise_buffer_sizes(width, height, channels.count(), params.temporal_radius, &grid);
        buffers.extend(stabiliser_buffers);
    } else if !flags.guides_only && flags.lockstep_stabilise {
        let delay_buffers = delay_ring_buffer_sizes(width, height, channels.count());
        buffers.extend(delay_buffers);
    }

    buffers.extend(grain_buffer_sizes(client, params, width, height));

    buffers
}

/// Uploads a noise map for a `width` by `height` frame of `channels` planes with `NaN` in every cell.
fn nan_cell_map(client: &GpuClient, width: u32, height: u32, channels: u32) -> Result<GpuBuffer, GpuError> {
    let len = cell_map_len(width, height) * channels as usize;
    let cells = vec![f32::NAN; len];

    client.upload(&cells)
}

/// Allocates the post-denoising temporal stage for a pass when stabilisation latency is active.
fn build_stabilise_stage(
    front: &FrameFront,
    params: &Nl4dParams,
    width: u32,
    height: u32,
    guides_only: bool,
    lockstep_stabilise: bool,
) -> Result<Option<StabiliseStage>, GpuError> {
    let ring_frames = 1 + 2 * params.temporal_radius;
    if guides_only {
        if params.stabilize.is_some() || lockstep_stabilise {
            let queue = VecDeque::with_capacity(ring_frames as usize);
            return Ok(Some(StabiliseStage::GuidesDelay(queue)));
        }

        return Ok(None);
    }

    let client = front.client();
    let channel_count = params.channels.count();
    if let Some(strength) = params.stabilize {
        let motion_ctx = front.grouping_ctx();
        let state = Stabiliser::new(
            client,
            strength,
            params.stabilize_smoothing,
            width,
            height,
            channel_count,
            params.temporal_radius,
            motion_ctx,
        )?;
        return Ok(Some(StabiliseStage::Fir(Box::new(state))));
    }

    if lockstep_stabilise {
        let delay = DenoisedDelayRing::new(client, width, height, channel_count, params.temporal_radius)?;
        return Ok(Some(StabiliseStage::Delay(delay)));
    }

    Ok(None)
}

impl DeviceTimed for Nl4dDenoiser {
    fn device_timer(&mut self) -> &mut DeviceTimer {
        self.front.device_timer()
    }
}

impl Nl4dDenoiser {
    /// Builds the denoiser using baseline kernels.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn new(client: &GpuClient, params: Nl4dParams, width: u32, height: u32) -> Result<Self, Error> {
        let kernels = KernelSelector::baseline(client);
        Self::with_kernels(client, params, width, height, kernels, false, false)
    }

    /// Builds the denoiser with each launch site's candidate picked through `kernels`.
    pub fn with_kernels(
        client: &GpuClient,
        params: Nl4dParams,
        width: u32,
        height: u32,
        kernels: KernelSelector,
        guides_only: bool,
        lockstep_stabilise: bool,
    ) -> Result<Self, Error> {
        params.validate().map_err(Error::InvalidOptions)?;

        let limits = kernels.limits();
        check_plane_size(limits).map_err(|error| Error::InvalidOptions(error.to_string()))?;

        if width < PATCH_SIZE || height < PATCH_SIZE {
            let message = format!(
                "frame dimensions {width}x{height} must be at least {PATCH_SIZE}x{PATCH_SIZE} for \
                 the collaborative filter's patch grid",
            );
            return Err(Error::InvalidOptions(message));
        }

        let channels = params.channels;
        let front_params = FrontParams::new(channels, params.temporal_radius, Some(params.hq));
        let front_kernels = kernels.clone();
        let mut front = FrameFront::with_kernels(client, front_params, width, height, front_kernels)?;
        if guides_only {
            front.set_guides_only();
        }

        let luma_filter = channels != ChannelMode::Chroma && !guides_only;
        let apply_spectrum = params.frame_spectrum && luma_filter;
        front.set_frame_spectrum(apply_spectrum)?;

        front.set_shifted_edges(true);

        let profile_allows_f16 = kernels.profile() != PipelineProfile::F32Search;
        let legality = *kernels.legality();
        let device_supports_f16 = limits.supports_f16_search();
        let f16_search = device_supports_f16 && profile_allows_f16 && legality.f16_search && !guides_only;
        if f16_search {
            front.enable_search_ring()?;
        }

        let uniform_walk_only = legality.uniform_walk_only;

        let channel_count = channels.count();
        let refs = ref_count(width, height);
        let pixels = (width * height) as usize;
        let frame_len = pixels * channel_count as usize;

        let filter_bytes = |bytes: u64| if guides_only { WORD_BYTES } else { bytes };

        let group_weight_bytes = filter_bytes(refs as u64 * WORD_BYTES);
        let group_weight = client.alloc(group_weight_bytes)?;

        let split_search = kernels.profile() == PipelineProfile::SplitSearch && !guides_only;
        let members = if split_search {
            let member_bytes = refs as u64 * u64::from(MEMBER_WORDS) * WORD_BYTES;
            let buffer = client.alloc(member_bytes)?;
            Some(buffer)
        } else {
            None
        };

        let dct_profile = dct_noise_profile(0.0);
        let dct_profile_buf = client.upload(&dct_profile)?;

        let weight_g_max = dct_profile.iter().copied().fold(0.0f32, f32::max);
        let consumer = NoiseConsumer {
            weight_g_max,
            weight_floor: RECIPROCAL_FLOOR,
        };
        front.set_noise_consumer(consumer)?;

        let kaiser_taps = kaiser_window(params.kaiser_beta);
        let kaiser_buf = client.upload(&kaiser_taps)?;

        let grain_weights = grain_lag_weights();
        let grain_weights_buf = client.upload(&grain_weights)?;
        let grain_table_bytes = u64::from(GRAIN_AUTOCOV_WORDS) * WORD_BYTES;
        let grain_table_buf = client.alloc(grain_table_bytes)?;
        zero_words(client, grain_table_buf.whole())?;

        let reads_scene = front.scene().is_some();
        let measured_planes = grain_planes(&params, channels).filter(|_| !guides_only);
        let filters_plane = !guides_only;
        let luma_map = if (filters_plane || measured_planes.is_some()) && reads_scene {
            front.set_scene_map();
            front.set_local_eb_map(params.local_eb_map);
            LumaNoiseMap::Scene
        } else {
            let empty = nan_cell_map(client, width, height, channel_count)?;
            LumaNoiseMap::Empty(empty)
        };

        let ring_frames = 1 + 2 * params.temporal_radius;
        let (accum_len, wsum_len) = accumulator_lens(pixels, channel_count, ring_frames);
        let accum_bytes = filter_bytes(accum_len as u64 * WORD_BYTES);
        let wsum_bytes = filter_bytes(wsum_len as u64 * WORD_BYTES);
        let output_bytes = filter_bytes(frame_len as u64 * WORD_BYTES);
        let accum = client.alloc(accum_bytes)?;
        let wsum = client.alloc(wsum_bytes)?;
        let output_0 = client.alloc(output_bytes)?;
        let output_1 = client.alloc(output_bytes)?;
        let outputs = [output_0, output_1];

        let grain = if let Some(planes) = measured_planes {
            let motion_ctx = front.grouping_ctx();
            let geometry = GrainGeometry {
                width,
                height,
                channels: channel_count,
                blocks_x: motion_ctx.blocks_x,
                blocks_y: motion_ctx.blocks_y,
                step: motion_ctx.step,
                ring_frames,
            };
            let export = GrainExport::new(client, geometry, planes)?;
            Some(export)
        } else {
            None
        };

        if !guides_only && (params.grain_data || params.stabilize.is_some()) {
            front.set_subpixel_fields(true)?;
        }

        let stabilise_stage =
            build_stabilise_stage(&front, &params, width, height, guides_only, lockstep_stabilise)?;

        let accum_scale = cross_frame_accum_scale(params.spatial_radius, params.temporal_radius);

        Ok(Self {
            front,
            width,
            height,
            channels,
            pooled_threshold: params.pooled_threshold,
            temporal_radius: params.temporal_radius,
            spatial_radius: params.spatial_radius,
            lambda_ht: params.lambda_ht,
            c_min: params.c_min,
            f16_search,
            uniform_walk_only,
            kernels,
            accum_scale,
            members,
            group_weight,
            dct_profile_buf,
            kaiser_buf,
            grain_weights_buf,
            grain_table_buf,
            luma_map,
            accum,
            wsum,
            zeroed_regions: vec![false; ring_frames as usize],
            #[cfg(test)]
            region_clears: 0,
            outputs,
            next_output_slot: 0,
            passes_run: 0,
            stream_start: StreamStart::SceneStart,
            last_fields: None,
            grain,
            stabilise_stage,
            stabilised_tail: None,
            guides_only,
        })
    }

    /// Runs the grouping passes a submit owes and returns the region they completed.
    pub(crate) fn submit_passes(&mut self) -> Result<Option<CompletedRegion>, anyhow::Error> {
        if !self.front.window_ready() {
            return Ok(None);
        }

        let radius = self.temporal_radius;
        let opens_scene = self.passes_run == 0 && self.stream_start == StreamStart::SceneStart;
        let mut clear = if self.passes_run == 0 {
            AccumClear::WholeRing
        } else {
            AccumClear::NewestRegion
        };

        if opens_scene {
            for centre in 0..radius {
                let view = self.machinery_at(centre)?;
                self.run_pass(&view, clear)?;
                self.keep_pass_grain(view.centre_slot, centre, 2 * radius)?;
                clear = AccumClear::Nothing;
            }
        }

        let view = self.machinery_at(radius)?;
        self.run_pass(&view, clear)?;
        self.keep_pass_grain(view.centre_slot, radius, 2 * radius)?;

        if self.passes_run <= radius {
            return Ok(None);
        }

        let total_frames = 1 + 2 * radius;
        let slot = (view.centre_slot + total_frames - radius) % total_frames;
        let next_slot = self.front.ring_slot(1);
        let next = Some(next_slot);

        Ok(Some(CompletedRegion { slot, next }))
    }

    /// Normalises a finished region into the next output slot and measures grain on the
    /// unstabilised output.
    pub(crate) fn read_region(&mut self, region: CompletedRegion) -> Result<GpuBuffer, anyhow::Error> {
        let stream_frame = self.front.slot_frame(region.slot);
        let client = self.front.client().clone();
        let (buffer, output_slot) = timed(&client, self, move |denoiser| {
            denoiser.normalise_region(region.slot)
        })?;
        self.measure_grain(region.slot, region.next, output_slot, stream_frame)?;

        Ok(buffer)
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn push_planes(
        &mut self,
        planes: &[GpuBuffer],
        format: SampleFormat,
    ) -> Result<(), anyhow::Error> {
        self.push_planes_with_chroma(planes, format, None)
    }

    pub(crate) fn push_planes_with_chroma(
        &mut self,
        planes: &[GpuBuffer],
        format: SampleFormat,
        chroma: Option<MotionChroma<'_>>,
    ) -> Result<(), anyhow::Error> {
        self.front.push_planes_with_chroma(planes, format, chroma)
    }

    pub(crate) fn set_chroma_assisted(&mut self, enabled: bool) {
        self.front.set_chroma_assisted(enabled);
    }

    #[cfg(test)]
    pub(crate) fn flow_has_chroma_for_test(&self) -> Option<bool> {
        self.front.flow_has_chroma_for_test()
    }

    #[cfg(test)]
    pub(crate) fn flow_cut_count_for_test(&self, client: &GpuClient) -> usize {
        self.front.flow_cut_count_for_test(client)
    }

    /// The frames a push waits in the front's noise look-ahead before it enters the ring.
    pub(crate) fn lookahead_depth(&self) -> usize {
        self.front.lookahead_depth()
    }

    /// A 4-byte buffer to bind for planes a kernel never reads.
    pub(crate) fn placeholder(&self) -> &GpuBuffer {
        self.front.placeholder()
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn client(&self) -> &GpuClient {
        self.front.client()
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn frame_shape(&self) -> (u32, u32, ChannelMode) {
        (self.width, self.height, self.channels)
    }

    /// Device time this denoiser has spent.
    pub(crate) fn timing(&mut self) -> EngineTiming {
        self.front.timing()
    }

    pub(crate) fn sample_device_time(&mut self, every: u32) {
        self.front.sample_device_time(every);
    }

    /// Marks the current stream as picking up mid-clip, so it runs no head passes.
    pub(crate) fn mark_continuation(&mut self) {
        if self.passes_run == 0 {
            self.stream_start = StreamStart::Continuation;
        }
    }

    /// Starts every motion search from the camera models in `motion`, before the first push.
    pub(crate) fn set_shared_motion(&mut self, motion: SharedMotion) -> Result<(), GpuError> {
        self.front.set_shared_motion(motion)
    }

    /// Sets whether the frames use the full code range, before the first push.
    pub(crate) fn set_full_range(&mut self, full_range: bool) {
        self.front.set_full_range(full_range);
    }

    pub(crate) fn guides_only(&self) -> bool {
        self.guides_only
    }

    /// Runs the front end's motion and noise machinery for a pass centred on logical position
    /// `centre`.
    pub(super) fn machinery_at(&mut self, centre: u32) -> Result<RingView, anyhow::Error> {
        let view = self.front.submit_machinery(centre)?;
        let view = view.expect("the ring is full whenever a pass runs");

        Ok(view)
    }

    /// Releases frames the look-ahead holds, running their passes, until one completes a region.
    pub(crate) fn drain_lookahead(&mut self) -> Result<Option<CompletedRegion>, anyhow::Error> {
        self.front.device_timer().stop_sampling();

        while self.front.release_held_frame()? {
            let region = self.submit_passes()?;
            if region.is_some() {
                return Ok(region);
            }
        }

        Ok(None)
    }

    /// How many regions a stream's end owes through [Self::drain_lookahead] and
    /// [Self::finish_passes].
    pub(crate) fn finish_count(&self) -> usize {
        let held = self.front.held_frames();
        let released = self.front.real_pushes();
        let radius = self.temporal_radius;
        let passes = self.drained_pass_count(released, held);

        let completed = passes.saturating_sub(radius);
        let already_completed = self.passes_run.saturating_sub(radius);
        let drained = (completed - already_completed) as usize;
        let tail = self.tail_region_count(released + held, passes);

        drained + tail + self.stabiliser_pending_len()
    }

    fn drained_pass_count(&self, released: usize, held: usize) -> u32 {
        let radius = self.temporal_radius;
        let total_frames = 1 + 2 * radius as usize;
        let opens_scene = self.stream_start == StreamStart::SceneStart;
        let mut passes = self.passes_run;

        for taken in released + 1..=released + held {
            if taken < total_frames {
                continue;
            }

            if passes == 0 && opens_scene {
                passes += radius;
            }

            passes += 1;
        }

        passes
    }

    /// Runs the passes a stream's end owes and returns the regions to read out in emit order.
    pub(crate) fn finish_passes(&mut self) -> Result<Vec<CompletedRegion>, anyhow::Error> {
        self.front.device_timer().stop_sampling();

        let held = self.front.held_frames();
        debug_assert_eq!(held, 0, "the look-ahead is drained before the tail passes");

        let emit = self.flush_target() as u32;
        if emit == 0 {
            return Ok(Vec::new());
        }

        let radius = self.temporal_radius;
        let total_frames = 1 + 2 * radius;
        let short_stream = self.front.real_pushes() < total_frames as usize;
        if short_stream {
            self.front.fill_ring_with_last_frame()?;
        }

        let last_real = if short_stream { emit - 1 } else { 2 * radius };
        let first_region = last_real + 1 - emit;
        let first_centre = if short_stream || self.passes_run == 0 {
            first_region
        } else {
            radius + 1
        };
        let centres = first_centre..last_real + 1;

        let mut clear = if short_stream || self.passes_run == 0 {
            AccumClear::WholeRing
        } else {
            AccumClear::Nothing
        };

        for centre in centres {
            let view = self.machinery_at(centre)?;
            self.run_pass(&view, clear)?;
            self.keep_pass_grain(view.centre_slot, centre, last_real)?;
            clear = AccumClear::Nothing;
        }

        let mut regions = Vec::with_capacity(emit as usize);
        for logical in first_region..=last_real {
            let slot = self.front.ring_slot(logical);
            let next = (logical < last_real).then(|| self.front.ring_slot(logical + 1));
            regions.push(CompletedRegion { slot, next });
        }

        Ok(regions)
    }

    /// Drops the current stream and returns to a fresh denoiser's state, keeping allocations.
    pub fn reset_stream(&mut self) {
        self.front.reset_stream_state();
        self.next_output_slot = 0;
        self.passes_run = 0;
        self.stream_start = StreamStart::SceneStart;
        self.last_fields = None;
        self.zeroed_regions.fill(false);

        if let Some(grain) = self.grain.as_mut() {
            grain.reset_stream();
        }

        match self.stabilise_stage.as_mut() {
            Some(StabiliseStage::Fir(stabiliser)) => stabiliser.reset(),
            Some(StabiliseStage::Delay(delay)) => delay.reset(),
            Some(StabiliseStage::GuidesDelay(queue)) => queue.clear(),
            None => {},
        }

        self.stabilised_tail = None;
    }

    /// Reads the motion field and confidence the last pass gave the collaborative kernel.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn motion_snapshot(&self) -> Result<Option<MotionSnapshot>, GpuError> {
        let Some(fields) = self.last_fields.as_ref() else {
            return Ok(None);
        };

        let motion_ctx = self.front.grouping_ctx();
        let client = self.front.client();
        let blocks = (motion_ctx.blocks_x * motion_ctx.blocks_y) as usize;
        let mv_values: Vec<i32> = client.read(&fields.mv_field)?;
        let conf_values: Vec<f32> = client.read(&fields.confidence)?;
        let radius = self.temporal_radius;

        let mut offsets = Vec::with_capacity(fields.neighbours as usize);
        let mut vectors = Vec::with_capacity(fields.neighbours as usize);
        let mut confidence = Vec::with_capacity(fields.neighbours as usize);
        for neighbour in 0..fields.neighbours {
            let offset = if neighbour < radius {
                neighbour as i32 - radius as i32
            } else {
                neighbour as i32 - radius as i32 + 1
            };
            offsets.push(offset);

            let mv_base = (neighbour * fields.mv_stride) as usize;
            let block_vectors = (0..blocks)
                .map(|block| [mv_values[mv_base + 2 * block], mv_values[mv_base + 2 * block + 1]])
                .collect();
            vectors.push(block_vectors);

            let conf_base = (neighbour * fields.conf_stride) as usize;
            let block_confidence = conf_values[conf_base..conf_base + blocks].to_vec();
            confidence.push(block_confidence);
        }

        Ok(Some(MotionSnapshot {
            blocks_x: motion_ctx.blocks_x,
            blocks_y: motion_ctx.blocks_y,
            step: motion_ctx.step,
            blksize: motion_ctx.blksize,
            offsets,
            vectors,
            confidence,
        }))
    }

    #[cfg(test)]
    pub(crate) fn noise_snapshot(&self) -> Option<NoiseSnapshot> {
        self.front.noise_snapshot()
    }

    /// Reads back the grain chunks measured since the last call.
    pub fn drain_grain_chunks(&mut self) -> Result<Vec<GrainChunk>, anyhow::Error> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(Vec::new());
        };

        grain.drain(self.front.client())
    }

    /// Reads back the grain chunks measured since the last call, each tagged with its first
    /// stream frame.
    pub fn drain_indexed_grain_chunks(&mut self) -> Result<Vec<IndexedGrainChunk>, anyhow::Error> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(Vec::new());
        };

        grain.drain_indexed(self.front.client())
    }

    /// Drops any pending GPU grain chunks without reading them back.
    pub fn discard_grain_chunks(&mut self) {
        if let Some(grain) = self.grain.as_mut() {
            grain.discard();
        }
    }

    #[cfg(test)]
    pub(crate) fn has_grain_data(&self) -> bool {
        self.grain.is_some()
    }

    #[cfg(test)]
    pub(crate) fn grain_measured_with_entry(&self) -> u32 {
        self.grain.as_ref().map_or(0, |grain| grain.measured_with_entry())
    }

    /// The front's scene reading, or `None` unless the front reads luma sigma from the scene.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn scene_mut(&mut self) -> Option<&mut SceneReading> {
        self.front.scene_mut()
    }

    /// Returns the normalized host-side noise sigma for the current pass's centre frame
    /// without issuing any GPU readback.
    pub(super) fn pass_stabilise_sigma(&self) -> f32 {
        if let Some(pinned) = self.front.pinned_sigma() {
            return pinned;
        }

        let Some((sigmas, _, _)) = self.front.scene().and_then(|scene| scene.last_reading()) else {
            return 0.0;
        };

        match self.channels {
            ChannelMode::Luma => sigmas[0],
            ChannelMode::Chroma => sigmas[0].max(sigmas[1]),
        }
    }

    /// The map the filter binds, which the front's scene reading predicts when active.
    pub(super) fn luma_map_buffer(&self) -> GpuBuffer {
        match &self.luma_map {
            LumaNoiseMap::Scene => {
                let scene = self
                    .front
                    .scene()
                    .expect("a scene map comes from the scene reading");
                scene.map().clone()
            },
            LumaNoiseMap::Empty(empty) => empty.clone(),
        }
    }

    #[cfg(test)]
    pub(crate) fn uses_f16_search(&self) -> bool {
        self.f16_search
    }

    pub(super) fn flush_target(&self) -> usize {
        let real_pushes = self.front.real_pushes();
        self.tail_region_count(real_pushes, self.passes_run)
    }

    fn tail_region_count(&self, pushes: usize, passes: u32) -> usize {
        let radius = self.temporal_radius;
        let unread = pushes.min(2 * radius as usize);
        let context = if passes == 0 {
            0
        } else {
            radius.saturating_sub(passes)
        };

        unread - context as usize
    }

    pub(super) fn normalise_region(&mut self, region_slot: u32) -> Result<(GpuBuffer, usize), GpuError> {
        let client = self.front.client();
        let channels = self.channels.count();
        let pixels = self.width * self.height;
        let frame_offset = region_slot * pixels;

        let slot = self.next_output_slot;
        self.next_output_slot = (slot + 1) % self.outputs.len();
        let accumulators = CollabAccumulators {
            accum: &self.accum,
            wsum: &self.wsum,
        };
        let frame = CollabFrame {
            width: self.width,
            height: self.height,
            channels,
        };

        client.run_collab_normalise(
            &accumulators,
            &self.kaiser_buf,
            &self.outputs[slot],
            frame_offset,
            frame,
        )?;
        client.run_collab_zero_wsum(&accumulators, frame_offset, pixels)?;

        self.zeroed_regions[region_slot as usize] = true;

        Ok((self.outputs[slot].clone(), slot))
    }

    #[cfg(test)]
    pub(crate) fn front_for_test(&self) -> &FrameFront {
        &self.front
    }

    #[cfg(test)]
    pub(crate) fn force_f32_search_for_test(&mut self) {
        self.f16_search = false;
    }

    #[cfg(test)]
    pub(crate) fn region_clears_for_test(&self) -> u64 {
        self.region_clears
    }

    #[cfg(test)]
    pub(crate) fn has_scene_map(&self) -> bool {
        matches!(self.luma_map, LumaNoiseMap::Scene)
    }

    #[cfg(test)]
    pub(crate) fn fallback_noise_map_for_test(&self) -> Vec<f32> {
        match &self.luma_map {
            LumaNoiseMap::Empty(buffer) => self.front.client().read(buffer).expect("read noise map"),
            LumaNoiseMap::Scene => panic!("denoiser reads scene map, not fallback"),
        }
    }

    #[cfg(test)]
    pub(crate) fn group_snapshot_for_test(&self) -> Option<(Vec<u32>, u32, Vec<u32>)> {
        let members = self.members.as_ref()?;
        let fields = self.last_fields.as_ref()?;
        let client = self.front.client();
        let words: Vec<u32> = client.read(members).expect("read members");
        let centre_frame = self.front.slot_frame(fields.centre_slot);
        let radius = self.temporal_radius as i32;
        let mut neighbour_frames = Vec::with_capacity(fields.neighbours as usize);
        for index in 0..fields.neighbours as i32 {
            let offset = if index < radius {
                index - radius
            } else {
                index - radius + 1
            };
            let frame = (centre_frame as i32 + offset).max(0) as u32;
            neighbour_frames.push(frame);
        }

        Some((words, centre_frame, neighbour_frames))
    }
}

/// The element counts of `accum` and `wsum` over a ring of `ring_frames` regions.
pub(super) fn accumulator_lens(pixels: usize, channels: u32, ring_frames: u32) -> (usize, usize) {
    let frames = ring_frames as usize;
    let wsum_len = pixels * frames;
    let accum_len = pixels * channels as usize * frames;

    (accum_len, wsum_len)
}
