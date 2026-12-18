mod collab_pass;

use std::collections::VecDeque;

#[cfg(any(test, feature = "bench-api"))]
use super::params::MotionSnapshot;
use super::params::Nl4dParams;
use super::stabilise::{Stabiliser, stabilise_buffer_sizes};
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
use crate::front::{BufferSize, FrameFront, FrontParams, RingView, front_buffer_sizes};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES, zero_words};
use crate::grain::export::{GrainExport, LastFields};
use crate::grain::snapshot::PassSources;
use crate::grain::{GrainChunk, GrainGeometry, GrainParts, MeasuredPlanes};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::shared::SharedMotion;
#[cfg(test)]
use crate::noise::NoiseSnapshot;
use crate::noise::colour_blocks::ColourSource;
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

/// Incremental tail-pass cursor used when temporal stabilisation is active.
struct StabilisedTail {
    next_centre: u32,
    next_region: u32,
    last_real: u32,
    clear: AccumClear,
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
    /// Post-denoising temporal stabiliser, present when stabilisation is enabled on a real pass.
    pub(super) stabiliser: Option<Stabiliser>,
    /// Frame-ID delay queue matching stabiliser latency for `guides_only` passes.
    guides_stabilise_delay: Option<VecDeque<u32>>,
    /// Incremental tail state used when draining a stabilised stream.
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
    reads_luma_motion: bool,
) -> Vec<BufferSize> {
    let channels = params.channels;
    let front_params = FrontParams::new(channels, params.temporal_radius, Some(params.hq));
    let front = front_buffer_sizes(client, &front_params, width, height, reads_luma_motion);
    let mut buffers = front.buffers;

    if params.stabilize.is_some() {
        let align = StorageAlign::from_gpu_client(client);
        let grid = fine_motion_ctx(width, height, 0, align);
        if !reads_luma_motion && params.temporal_radius > 0 {
            let neighbours = 2 * u64::from(params.temporal_radius);
            let subpixel = neighbours.checked_mul(u64::from(grid.mv_stride()));
            buffers.push(("gathered subpixel motion field", subpixel));
        }

        let stabiliser_buffers =
            stabilise_buffer_sizes(width, height, channels.count(), params.temporal_radius, &grid);
        buffers.extend(stabiliser_buffers);
    }

    if params.grain_data {
        let align = StorageAlign::from_gpu_client(client);
        let grid = fine_motion_ctx(width, height, 0, align);
        let blocks = u64::from(grid.blocks_x) * u64::from(grid.blocks_y);
        let ring_frames = 1 + 2 * u64::from(params.temporal_radius);
        let saved_mv = blocks.checked_mul(2 * ring_frames);
        buffers.push(("grain saved vectors", saved_mv));
    }

    if let Some(planes) = grain_planes(params, channels) {
        let (history, partials) = planes.buffer_lens(width, height);
        buffers.push(("grain persistence history", Some(history)));
        buffers.push(("grain persistence partials", Some(partials)));
    }

    buffers
}

/// The planes a pass over `channels` measures grain on, or `None` without grain data.
fn grain_planes(params: &Nl4dParams, channels: ChannelMode) -> Option<MeasuredPlanes> {
    if !params.grain_data {
        return None;
    }

    let planes = match channels {
        ChannelMode::Luma => MeasuredPlanes::Luma,
        ChannelMode::Chroma => MeasuredPlanes::Chroma,
    };

    Some(planes)
}

/// Uploads a noise map for a `width` by `height` frame of `channels` planes with `NaN` in every cell.
fn nan_cell_map(client: &GpuClient, width: u32, height: u32, channels: u32) -> Result<GpuBuffer, GpuError> {
    let len = cell_map_len(width, height) * channels as usize;
    let cells = vec![f32::NAN; len];

    client.upload(&cells)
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
        Self::with_kernels(client, params, width, height, kernels, false)
    }

    /// Builds the denoiser with each launch site's candidate picked through `kernels`.
    pub fn with_kernels(
        client: &GpuClient,
        params: Nl4dParams,
        width: u32,
        height: u32,
        kernels: KernelSelector,
        guides_only: bool,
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

        let reads_noise = front.reading_history().is_some();
        let grain = if let Some(planes) = measured_planes {
            let parts = GrainParts {
                planes,
                noise: reads_noise && !reads_scene,
                scene: reads_scene && channels == ChannelMode::Luma,
            };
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
            let export = GrainExport::new(client, geometry, parts)?;
            Some(export)
        } else {
            None
        };

        let (stabiliser, guides_stabilise_delay) = match params.stabilize {
            Some(strength) if !guides_only => {
                front.set_subpixel_fields(true)?;
                let motion_ctx = front.grouping_ctx();
                let state = Stabiliser::new(
                    client,
                    strength,
                    width,
                    height,
                    channel_count,
                    params.temporal_radius,
                    motion_ctx,
                )?;
                (Some(state), None)
            },
            Some(_) => {
                let capacity = 1 + params.temporal_radius as usize;
                let queue = VecDeque::with_capacity(capacity);
                (None, Some(queue))
            },
            None => (None, None),
        };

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
            stabiliser,
            guides_stabilise_delay,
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

    /// Normalises a finished region into the next output slot and returns that slot's buffer.
    pub(crate) fn read_region(&mut self, region: CompletedRegion) -> Result<GpuBuffer, anyhow::Error> {
        let client = self.front.client().clone();
        let (buffer, output_slot) = timed(&client, self, move |denoiser| {
            denoiser.normalise_region(region.slot)
        })?;
        self.measure_grain(region.slot, region.next, output_slot)?;

        Ok(buffer)
    }

    /// Normalises a finished region, measures grain, and pushes it into the stabiliser queue.
    pub(crate) fn ingest_stabilised_region(&mut self, region: CompletedRegion) -> Result<(), anyhow::Error> {
        let frame_id = self.front.slot_frame(region.slot);
        if self.stabiliser.is_some() {
            let direct_slot = self.grain.is_none()
                && self
                    .stabiliser
                    .as_ref()
                    .and_then(|stabiliser| stabiliser.slot_range(frame_id))
                    .is_some();

            if direct_slot {
                let client = self.front.client().clone();
                timed(&client, self, move |denoiser| {
                    denoiser.normalise_region_to_stabiliser(region.slot, frame_id)
                })?;
                let stabiliser = self.stabiliser.as_mut().expect("stabiliser present");
                stabiliser.record_denoised(frame_id);
                return Ok(());
            }

            let buffer = self.read_region(region)?;
            let client = self.front.client().clone();
            let stabiliser = self.stabiliser.as_mut().expect("stabiliser present");
            stabiliser.push_denoised(&client, frame_id, &buffer)?;
            return Ok(());
        }

        if let Some(delay) = self.guides_stabilise_delay.as_mut() {
            delay.push_back(frame_id);
        }

        Ok(())
    }

    /// Runs a priming pass during context ingestion and writes any completed region into the
    /// stabiliser ring without queueing an emission or measuring grain.
    pub(crate) fn prime_stabiliser_pass(&mut self) -> Result<(), anyhow::Error> {
        let region = self.submit_passes()?;
        let Some(region) = region else {
            return Ok(());
        };

        if self.stabiliser.is_some() {
            let frame_id = self.front.slot_frame(region.slot);
            let direct_slot = self
                .stabiliser
                .as_ref()
                .and_then(|stabiliser| stabiliser.slot_range(frame_id))
                .is_some();
            let client = self.front.client().clone();

            if direct_slot {
                timed(&client, self, move |denoiser| {
                    denoiser.normalise_region_to_stabiliser(region.slot, frame_id)
                })?;
                let stabiliser = self.stabiliser.as_mut().expect("stabiliser present");
                stabiliser.record_priming_denoised(frame_id);
                return Ok(());
            }

            let (buffer, _) = timed(&client, self, move |denoiser| {
                denoiser.normalise_region(region.slot)
            })?;
            let stabiliser = self.stabiliser.as_mut().expect("stabiliser present");
            stabiliser.push_priming_denoised(&client, frame_id, &buffer)?;
        }

        Ok(())
    }

    /// Returns whether enough buffered denoised frames exist to emit a stabilised frame.
    pub(crate) fn can_emit_stabilised(&self) -> bool {
        if let Some(stabiliser) = self.stabiliser.as_ref() {
            return stabiliser.can_emit();
        }

        if let Some(delay) = self.guides_stabilise_delay.as_ref() {
            return delay.len() > self.temporal_radius as usize;
        }

        false
    }

    fn stabiliser_pending_len(&self) -> usize {
        if let Some(stabiliser) = self.stabiliser.as_ref() {
            return stabiliser.pending_len();
        }

        if let Some(delay) = self.guides_stabilise_delay.as_ref() {
            return delay.len();
        }

        0
    }

    /// Stabilises and emits the oldest buffered frame, or returns the next paced frame ID for
    /// `guides_only` passes.
    pub(crate) fn emit_stabilised_next(&mut self) -> Result<Option<(u32, Option<GpuBuffer>)>, anyhow::Error> {
        if self.stabiliser.is_some() {
            let client = self.front.client().clone();
            let emit_client = client.clone();
            let result = timed(&client, self, move |denoiser| {
                let stabiliser = denoiser.stabiliser.as_mut().expect("stabiliser present");
                stabiliser.stabilise_next(&emit_client)
            })?;
            let mapped = result.map(|(frame_id, buffer)| (frame_id, Some(buffer)));
            return Ok(mapped);
        }

        if let Some(delay) = self.guides_stabilise_delay.as_mut() {
            let mapped = delay.pop_front().map(|frame_id| (frame_id, None));
            return Ok(mapped);
        }

        Ok(None)
    }

    fn init_stabilised_tail(&mut self) -> Result<(), anyhow::Error> {
        let emit = self.flush_target() as u32;
        if emit == 0 {
            return Ok(());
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
        let clear = if short_stream || self.passes_run == 0 {
            AccumClear::WholeRing
        } else {
            AccumClear::Nothing
        };

        self.stabilised_tail = Some(StabilisedTail {
            next_centre: first_centre,
            next_region: first_region,
            last_real,
            clear,
        });

        Ok(())
    }

    /// Advances look-ahead and tail passes just enough to emit the next stabilised frame.
    pub(crate) fn step_stabilised_tail(&mut self) -> Result<Option<(u32, Option<GpuBuffer>)>, anyhow::Error> {
        self.front.device_timer().stop_sampling();

        while !self.can_emit_stabilised() && self.front.release_held_frame()? {
            if let Some(region) = self.submit_passes()? {
                self.ingest_stabilised_region(region)?;
            }
        }

        if self.can_emit_stabilised() {
            return self.emit_stabilised_next();
        }

        if self.stabilised_tail.is_none() {
            self.init_stabilised_tail()?;
        }

        while !self.can_emit_stabilised() {
            let Some((next_region, last_real)) = self
                .stabilised_tail
                .as_ref()
                .map(|tail| (tail.next_region, tail.last_real))
            else {
                break;
            };

            if next_region > last_real {
                break;
            }

            let target_centre = (next_region + self.temporal_radius).min(last_real);
            loop {
                let next_pass = self.stabilised_tail.as_mut().and_then(|tail| {
                    if tail.next_centre > target_centre {
                        return None;
                    }

                    let centre = tail.next_centre;
                    let clear = tail.clear;
                    tail.next_centre += 1;
                    tail.clear = AccumClear::Nothing;
                    Some((centre, clear))
                });

                let Some((centre, clear)) = next_pass else {
                    break;
                };

                let view = self.machinery_at(centre)?;
                self.run_pass(&view, clear)?;
                self.keep_pass_grain(view.centre_slot, centre, last_real)?;
            }

            if let Some(tail) = self.stabilised_tail.as_mut() {
                tail.next_region += 1;
            }

            let slot = self.front.ring_slot(next_region);
            let next = (next_region < last_real).then(|| self.front.ring_slot(next_region + 1));
            let region = CompletedRegion { slot, next };
            self.ingest_stabilised_region(region)?;
        }

        self.emit_stabilised_next()
    }

    pub(crate) fn push_planes(
        &mut self,
        planes: &[GpuBuffer],
        format: SampleFormat,
    ) -> Result<(), anyhow::Error> {
        self.front.push_planes(planes, format)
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
    fn machinery_at(&mut self, centre: u32) -> Result<RingView, anyhow::Error> {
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
        let buffered = self.stabiliser_pending_len();

        drained + tail + buffered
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

        if let Some(stabiliser) = self.stabiliser.as_mut() {
            stabiliser.reset();
        }

        if let Some(delay) = self.guides_stabilise_delay.as_mut() {
            delay.clear();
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

    fn flush_target(&self) -> usize {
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

    fn keep_pass_grain(&mut self, centre_slot: u32, centre: u32, last_real: u32) -> Result<(), GpuError> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(());
        };

        let fields = self
            .last_fields
            .as_ref()
            .expect("a pass ran before its vectors are saved");
        let next_neighbour = (centre < last_real).then_some(centre);
        let client = self.front.client();
        grain.save_vectors(client, fields, centre_slot, next_neighbour)?;

        let scene = (self.channels == ChannelMode::Luma)
            .then(|| self.front.scene())
            .flatten();
        let sources = PassSources {
            history: self.front.reading_history(),
            centre_frame: self.front.slot_frame(centre_slot),
            scene_sigma: scene.map(SceneReading::sigma_buffer),
            scene_map: scene.map(SceneReading::map),
        };
        grain.keep_snapshots(client, &sources, centre_slot)
    }

    /// Hands chroma grain export the block means `source` holds.
    pub(crate) fn measure_colour(&mut self, source: ColourSource) {
        let measures_chroma = self.channels == ChannelMode::Chroma;
        if measures_chroma && let Some(grain) = self.grain.as_mut() {
            grain.keep_luma_means(source);
        }
    }

    fn measure_grain(
        &mut self,
        slot_t: u32,
        slot_next: Option<u32>,
        output_slot: usize,
    ) -> Result<(), GpuError> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(());
        };

        let client = self.front.client();
        let input = self.front.input_ring();
        let stream_frame = self.front.slot_frame(slot_t);
        grain.measure(
            client,
            input,
            &self.outputs,
            slot_t,
            slot_next,
            output_slot,
            stream_frame,
        )
    }

    fn normalise_region(&mut self, region_slot: u32) -> Result<(GpuBuffer, usize), GpuError> {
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

    fn normalise_region_to_stabiliser(&mut self, region_slot: u32, frame_id: u32) -> Result<(), GpuError> {
        let client = self.front.client();
        let channels = self.channels.count();
        let pixels = self.width * self.height;
        let frame_offset = region_slot * pixels;
        let accumulators = CollabAccumulators {
            accum: &self.accum,
            wsum: &self.wsum,
        };
        let frame = CollabFrame {
            width: self.width,
            height: self.height,
            channels,
        };
        let stabiliser = self.stabiliser.as_ref().expect("stabiliser present");
        let output_range = stabiliser
            .slot_range(frame_id)
            .expect("caller verified aligned stabiliser slot");

        client.run_collab_normalise_range(
            &accumulators,
            &self.kaiser_buf,
            output_range,
            frame_offset,
            frame,
        )?;
        client.run_collab_zero_wsum(&accumulators, frame_offset, pixels)?;

        self.zeroed_regions[region_slot as usize] = true;

        Ok(())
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
