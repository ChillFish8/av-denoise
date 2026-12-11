use cubecl::prelude::*;
use cubecl::server::Handle;

use super::grain::{GrainChunk, GrainExport, GrainGeometry, GrainParts, MeasuredPlanes, PassSources};
use super::params::Nl4dParams;
use super::snapshot::{LastFields, MotionSnapshot, read_snapshot};
use crate::collab::geometry::ref_count;
use crate::collab::kernels::aggregate::{
    collab_normalise,
    collab_zero_accum,
    cross_frame_accum_scale,
    kaiser_window,
};
use crate::collab::kernels::fused::MEMBER_WORDS;
use crate::collab::kernels::transforms::{RECIPROCAL_FLOOR, dct_noise_profile};
use crate::collab::{PATCH_SIZE, nan_cell_map, needs_warp_uniform_search, supports_f16_search};
use crate::engine::align::StorageAlign;
use crate::engine::timing::{DeviceTimed, DeviceTimer, timed};
use crate::engine::{CubePlane, EngineTiming, MAX_GRID_1D, SampleFormat};
use crate::motion::SharedMotion;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nlmeans::denoiser::{BufferSize, front_buffer_sizes};
use crate::nlmeans::{BLOCK_X, BLOCK_Y, ChannelMode, NlmDenoiser, PrefilterMode, RingView};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
use crate::noise::NoiseSnapshot;
use crate::noise::colour::{ColourFit, ColourSource};
use crate::noise::scene::SceneReading;
use crate::noise::{GRAIN_AUTOCOV_WORDS, NoiseConsumer, grain_lag_weights};
use crate::tune::gpu::zeroed_words;
use crate::tune::{KernelSelector, PipelineProfile, check_plane_size};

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

/// A finished accumulator region and the ring slot of the frame after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompletedRegion {
    pub slot: u32,
    pub next: Option<u32>,
}

/// The luma noise map the filter reads.
pub(super) enum LumaNoiseMap {
    /// The map the front's scene reading predicts, when the luma filter reads a measured noise.
    Scene,
    /// A map with no value in any cell.
    Empty(Handle),
}

/// How the current stream began.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamStart {
    /// The stream starts a scene, so its first frames get off-centre head passes.
    SceneStart,
    /// The stream picks up mid-clip from priming pushes, so it runs no head passes.
    Continuation,
}

/// Groups similar 8x8 patches across a motion-compensated window and denoises each group jointly.
///
/// The NLMeans front end supplies the frame ring, motion field and confidence scores, and no NLM
/// weighting runs. Each pass groups patches by searching the centre frame around each reference
/// and each neighbour frame around where motion predicts the patch moved. It shrinks each group's
/// coefficients in the transform domain and scatters the filtered members back into an
/// accumulator ring, which `collab_normalise` turns into finished frames.
///
/// A pass scatters each member into the frame it came from, so a frame finishes only once every
/// pass that can reach it has run. Latency is `2 * temporal_radius` pushes, plus the front end's
/// look-ahead when it measures the noise.
pub struct Nl4dDenoiser {
    pub(super) front: NlmDenoiser,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) channels: ChannelMode,
    /// Whether the threshold pools each coefficient with its neighbours.
    pub(super) pooled_threshold: bool,
    pub(super) temporal_radius: u32,
    pub(super) spatial_radius: u32,
    pub(super) lambda_ht: f32,
    /// Whether the thresholds scale by the colour gains the front fits, which only chroma takes.
    pub(super) colour_gains: bool,
    /// Whether the front pools the grain into colour cells, for the chroma gains or the grain data.
    pub(super) pools_colour: bool,
    pub(super) c_min: f32,
    /// Whether candidate distances read the f16 search ring.
    pub(super) f16_search: bool,
    /// Whether the fused kernel may run only its uniform walk.
    pub(super) uniform_walk_only: bool,
    /// Picks the candidate each tunable launch runs.
    pub(super) kernels: KernelSelector,
    /// The fixed-point scale the cross-frame accumulator ring counts in.
    pub(super) accum_scale: f32,
    /// The groups the collab search writes and the collab filter reads, allocated only under
    /// [SplitSearch](crate::tune::PipelineProfile::SplitSearch).
    pub(super) members: Option<Handle>,

    pub(super) group_weight: Handle,
    pub(super) dct_profile_buf: Handle,
    /// The aggregation window's 8 taps, all ones when `kaiser_beta` is 0.
    pub(super) kaiser_buf: Handle,
    /// The DCT lag weights the grain autocovariance derives from.
    pub(super) grain_weights_buf: Handle,
    /// The centre frame's grain autocovariance, rewritten before each luma pass that reads it.
    pub(super) grain_table_buf: Handle,
    pub(super) luma_map: LumaNoiseMap,
    /// Fixed-point accumulators the filter scatters into, one region per slot of the frame ring.
    ///
    /// A pass contributes to every frame in the ring, so a frame's region stays live for as long
    /// as the frame sits in the ring.
    pub(super) accum: Handle,
    pub(super) wsum: Handle,
    /// Regions [collab_normalise](crate::collab::kernels::aggregate::collab_normalise) has zeroed
    /// since the last pass scattered into the ring.
    pub(super) zeroed_regions: Vec<bool>,
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(super) region_clears: u64,
    /// Two output buffers, alternated so one frame's kernels can overlap the previous frame's
    /// readback.
    outputs: [Handle; 2],
    next_output_slot: usize,
    /// Passes run for the current stream.
    ///
    /// At zero the accumulator ring may hold a previous stream's stale contributions, so the
    /// stream's first pass zeroes all of it.
    pub(super) passes_run: u32,
    stream_start: StreamStart,
    /// The field buffers the last pass handed the fused kernel.
    pub(super) last_fields: Option<LastFields>,
    /// Present only with grain data on.
    grain: Option<GrainExport>,
    /// Whether the passes run only the front's motion and noise machinery and scatter nothing.
    pub(super) guides_only: bool,
}

/// The element count of every geometry-sized buffer [Nl4dDenoiser::new] allocates beyond its frame rings.
///
/// The front end is sized at the grouping radius, as `new` sets it. `accum` holds as many elements
/// as the frame ring, and `wsum`, `outputs` and `group_weight` hold fewer. The grain's saved vectors
/// span one more frame than the motion field, so they are counted here, as are the grain's
/// persistence history and partials. With `reads_luma_motion`, the front end is sized as one that
/// refines luma motion.
pub(crate) fn buffer_sizes(
    client: &Client,
    params: &Nl4dParams,
    width: u32,
    height: u32,
    reads_luma_motion: bool,
) -> Vec<BufferSize> {
    let mut nlm_params = params.nlm.clone();
    nlm_params.temporal_radius = params.temporal_radius;

    let front = front_buffer_sizes(client, &nlm_params, width, height, reads_luma_motion);
    let mut buffers = front.buffers;

    if params.grain_data {
        let align = StorageAlign::from_client(client);
        let grid = fine_motion_ctx(width, height, 0, align);
        let blocks = u64::from(grid.blocks_x) * u64::from(grid.blocks_y);
        let ring_frames = 1 + 2 * u64::from(params.temporal_radius);
        let saved_mv = blocks.checked_mul(2 * ring_frames);
        buffers.push(("grain saved vectors", saved_mv));
    }

    if let Some(planes) = grain_planes(params, nlm_params.channels) {
        let (history, partials) = planes.buffer_lens(width, height);
        buffers.push(("grain persistence history", Some(history)));
        buffers.push(("grain persistence partials", Some(partials)));
    }

    buffers
}

/// The planes a pass over `channels` measures grain on, `None` without grain data.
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

impl DeviceTimed for Nl4dDenoiser {
    fn device_timer(&mut self) -> &mut DeviceTimer {
        &mut self.front.device_timer
    }
}

impl Nl4dDenoiser {
    /// Builds the denoiser, rejecting invalid `params` and frames smaller than one patch.
    pub fn new(client: &Client, params: Nl4dParams, width: u32, height: u32) -> Result<Self, String> {
        let kernels = KernelSelector::baseline(client);
        Self::with_kernels(client, params, width, height, kernels, false)
    }

    /// [Nl4dDenoiser::new] with each launch site's candidate picked through `kernels`.
    ///
    /// The [F32Search](crate::tune::PipelineProfile::F32Search) profile and a legality that forbids
    /// the f16 search keep the f16 search ring off. The
    /// [SplitSearch](crate::tune::PipelineProfile::SplitSearch) profile runs the collab search and
    /// filter as two launches. A device with planes narrower than 8 lanes is an error.
    ///
    /// With `guides_only`, every pass runs only the front's motion and noise machinery. The passes
    /// still count towards the regions they complete, so the denoiser keeps its emit order. It then
    /// allocates no filter buffers, f16 search ring, grain measurement or luma noise map.
    pub fn with_kernels(
        client: &Client,
        mut params: Nl4dParams,
        width: u32,
        height: u32,
        kernels: KernelSelector,
        guides_only: bool,
    ) -> Result<Self, String> {
        params.validate()?;

        let limits = kernels.limits();
        check_plane_size(limits).map_err(|error| error.to_string())?;

        if width < PATCH_SIZE || height < PATCH_SIZE {
            let message = format!(
                "frame dimensions {width}x{height} must be at least {p}x{p} for the \
                 collaborative filter's patch grid",
                p = PATCH_SIZE,
            );
            return Err(message);
        }

        // The ring view `submit_machinery` returns walks the front end's own window, so its radius
        // must match the grouping radius.
        params.nlm.temporal_radius = params.temporal_radius;
        params.nlm.validate().map_err(|error| error.to_string())?;

        let nlm_params = params.nlm.clone();
        let front_kernels = kernels.clone();
        let mut front = NlmDenoiser::with_kernels(client, nlm_params, width, height, front_kernels);
        if guides_only {
            front.set_guides_only();
        }

        // Only the filter reads the luma noise map, so a guide skips it.
        let channels = params.nlm.channels;
        let luma_filter = channels != ChannelMode::Chroma && !guides_only;
        let apply_spectrum = params.frame_spectrum && luma_filter;
        front.set_frame_spectrum(apply_spectrum);
        let colour_gains = channels == ChannelMode::Chroma;

        front.set_shifted_edges(true);

        // Only the NLM pilot reads an offset table on this front.
        let pilot_prefilter = matches!(params.nlm.prefilter, PrefilterMode::NlmSpatial { .. });
        front.set_offset_tables(pilot_prefilter);

        let profile_allows_f16 = kernels.profile() != PipelineProfile::F32Search;
        let legality = *kernels.legality();
        let device_supports_f16 = supports_f16_search(client);
        let f16_search = device_supports_f16 && profile_allows_f16 && legality.f16_search && !guides_only;
        if f16_search {
            front.enable_search_ring();
        }

        let cuda_needs_uniform = needs_warp_uniform_search(client);
        let uniform_walk_only = cuda_needs_uniform || legality.uniform_walk_only;

        let channel_count = channels.count();
        let refs = ref_count(width, height);
        let pixels = (width * height) as usize;
        let frame_len = pixels * channel_count as usize;

        // A guide never runs the filter, so its filter buffers are 4-byte placeholders.
        let filter_bytes = |bytes: usize| if guides_only { 4 } else { bytes };

        let group_weight_bytes = filter_bytes(refs * size_of::<f32>());
        let group_weight = client.empty(group_weight_bytes);

        // The search writes every live reference's words before the filter reads them, so the
        // member buffer needs no clearing.
        let split_search = kernels.profile() == PipelineProfile::SplitSearch && !guides_only;
        let members = split_search.then(|| {
            let member_bytes = refs * MEMBER_WORDS as usize * size_of::<u32>();
            client.empty(member_bytes)
        });

        // The correlation profile is purely spatial and has no `rho` knob, so it is built once from
        // the white-noise default.
        let dct_profile = dct_noise_profile(0.0);
        let dct_profile_bytes = f32::as_bytes(&dct_profile);
        let dct_profile_buf = client.create_from_slice(dct_profile_bytes);

        let weight_g_max = dct_profile.iter().copied().fold(0.0f32, f32::max);
        let consumer = NoiseConsumer {
            weight_g_max,
            weight_floor: RECIPROCAL_FLOOR,
        };
        front.set_noise_consumer(consumer);

        let kaiser_taps = kaiser_window(params.kaiser_beta);
        let kaiser_bytes = f32::as_bytes(&kaiser_taps);
        let kaiser_buf = client.create_from_slice(kaiser_bytes);

        let grain_weights = grain_lag_weights();
        let grain_weights_bytes = f32::as_bytes(&grain_weights);
        let grain_weights_buf = client.create_from_slice(grain_weights_bytes);
        let grain_table_buf = zeroed_words(client, GRAIN_AUTOCOV_WORDS as usize);

        // A pinned sigma reads no scene, so the luma threshold follows the pin.
        let reads_scene = front.scene().is_some();
        let luma_map = if luma_filter && reads_scene {
            front.set_scene_map();
            LumaNoiseMap::Scene
        } else {
            let empty = nan_cell_map(client, width, height);
            LumaNoiseMap::Empty(empty)
        };

        // `client.empty` memory is not zeroed, so a stream's first pass zeroes the whole ring.
        let ring_frames = 1 + 2 * params.temporal_radius;
        let (accum_len, wsum_len) = accumulator_lens(pixels, channel_count, ring_frames);
        let accum_bytes = filter_bytes(accum_len * size_of::<i32>());
        let wsum_bytes = filter_bytes(wsum_len * size_of::<i32>());
        let output_bytes = filter_bytes(frame_len * size_of::<f32>());
        let accum = client.empty(accum_bytes);
        let wsum = client.empty(wsum_bytes);
        let outputs = [client.empty(output_bytes), client.empty(output_bytes)];

        let measured_planes = grain_planes(&params, channels).filter(|_| !guides_only);
        let reads_noise = front.reading_history().is_some();
        let grain = if let Some(planes) = measured_planes {
            let parts = GrainParts {
                planes,
                noise: reads_noise,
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
            let export = GrainExport::new(client, geometry, parts);
            Some(export)
        } else {
            None
        };

        let pools_colour = colour_gains || grain.is_some();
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
            colour_gains,
            pools_colour,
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
            #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
            region_clears: 0,
            outputs,
            next_output_slot: 0,
            passes_run: 0,
            stream_start: StreamStart::SceneStart,
            last_fields: None,
            grain,
            guides_only,
        })
    }

    /// Runs the grouping passes a submit owes and returns the region they completed.
    ///
    /// The push that fills a scene's ring runs head passes centred on the ring's first
    /// `temporal_radius` frames, then the pass centred on its middle frame. Every later submit runs
    /// one pass centred on the middle frame.
    ///
    /// Once more than `temporal_radius` passes have run, each middle pass completes the region
    /// `temporal_radius` frames behind it. A continuation stream skips the head passes, so its
    /// first `temporal_radius` submits after the ring fills return `None`.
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
                self.keep_pass_grain(view.centre_slot, centre, 2 * radius);
                clear = AccumClear::Nothing;
            }
        }

        let view = self.machinery_at(radius)?;
        self.run_pass(&view, clear)?;
        self.keep_pass_grain(view.centre_slot, radius, 2 * radius);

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
    pub(crate) fn read_region(&mut self, region: CompletedRegion) -> Handle {
        let client = self.front.compute_client().clone();
        let (handle, output_slot) = timed(&client, self, move |denoiser| {
            denoiser.normalise_region(region.slot)
        });
        self.measure_grain(region.slot, region.next, output_slot);

        handle
    }

    pub(crate) fn push_planes(
        &mut self,
        planes: &[CubePlane<'_>],
        format: SampleFormat,
    ) -> Result<(), anyhow::Error> {
        self.front.push_planes(planes, format)
    }

    /// The frames a push waits in the front's noise look-ahead before it enters the ring.
    pub(crate) fn lookahead_depth(&self) -> usize {
        self.front.lookahead_depth()
    }

    /// A 4-byte handle to bind for planes a kernel never reads.
    pub(crate) fn placeholder(&self) -> &Handle {
        self.front.placeholder()
    }

    pub(crate) fn compute_client(&self) -> &Client {
        self.front.compute_client()
    }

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
    ///
    /// Only has an effect before the stream's first pass.
    pub(crate) fn mark_continuation(&mut self) {
        if self.passes_run == 0 {
            self.stream_start = StreamStart::Continuation;
        }
    }

    /// Starts every motion search from the camera models in `motion`, before the first push.
    pub(crate) fn set_shared_motion(&mut self, motion: SharedMotion) {
        self.front.set_shared_motion(motion);
    }

    /// Sets whether the frames use the full code range, before the first push.
    pub(crate) fn set_full_range(&mut self, full_range: bool) {
        self.front.set_full_range(full_range);
    }

    pub(crate) fn guides_only(&self) -> bool {
        self.guides_only
    }

    /// Runs the front end's motion and noise machinery for a pass centred on logical position `centre`.
    fn machinery_at(&mut self, centre: u32) -> Result<RingView, anyhow::Error> {
        let view = self.front.submit_machinery(centre)?;
        let view = view.expect("the ring is full whenever a pass runs");

        Ok(view)
    }

    /// Releases the frames the look-ahead holds, running their passes, until one completes a region.
    ///
    /// Returns `None` once the look-ahead holds nothing. A stream's end reads out each region before
    /// the next call, since the next release reuses its ring slot, and then runs
    /// [Self::finish_passes].
    pub(crate) fn drain_lookahead(&mut self) -> Result<Option<CompletedRegion>, anyhow::Error> {
        self.front.device_timer.stop_sampling();

        while self.front.release_held_frame()? {
            let region = self.submit_passes()?;
            if region.is_some() {
                return Ok(region);
            }
        }

        Ok(None)
    }

    /// How many regions a stream's end owes, through [Self::drain_lookahead] and then
    /// [Self::finish_passes].
    pub(crate) fn finish_count(&self) -> usize {
        let held = self.front.held_frames();
        let released = self.front.real_pushes();
        let radius = self.temporal_radius;
        let passes = self.drained_pass_count(released, held);

        // Every pass past the first `temporal_radius` completes one region.
        let completed = passes.saturating_sub(radius);
        let already_completed = self.passes_run.saturating_sub(radius);
        let drained = (completed - already_completed) as usize;
        let tail = self.tail_region_count(released + held, passes);

        drained + tail
    }

    /// The passes run once `held` more frames enter a ring that has taken `released`.
    ///
    /// It follows the pass count [Self::submit_passes] keeps, one middle pass per frame once the
    /// ring is full and the head passes before a scene's first.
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

    /// Runs the passes a stream's end owes and returns the regions to read out, in emit order.
    ///
    /// The look-ahead must be drained first. A stream that filled its ring runs tail passes centred
    /// on its last `temporal_radius` frames, then reads out the last `2 * temporal_radius` regions,
    /// less a short continuation's context frames. A ring filled without any pass also centres
    /// every frame it reads out. A shorter stream pads the ring with copies of its last frame, runs
    /// every real frame as a centre and reads out every real frame.
    pub(crate) fn finish_passes(&mut self) -> Result<Vec<CompletedRegion>, anyhow::Error> {
        self.front.device_timer.stop_sampling();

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
        // A ring primed without a pass has centred none of the frames it emits.
        let first_centre = if short_stream || self.passes_run == 0 {
            first_region
        } else {
            radius + 1
        };
        let centres = first_centre..last_real + 1;

        // A full ring with no pass run was primed through pushes alone, so its accumulators hold
        // stale data and the first tail pass clears the whole ring.
        let mut clear = if short_stream || self.passes_run == 0 {
            AccumClear::WholeRing
        } else {
            AccumClear::Nothing
        };
        for centre in centres {
            let view = self.machinery_at(centre)?;
            self.run_pass(&view, clear)?;
            self.keep_pass_grain(view.centre_slot, centre, last_real);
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

    /// Drops the current stream and returns to a fresh denoiser's state, keeping every allocation.
    ///
    /// The pass counter resets, so the next stream's first pass clears the previous stream's
    /// contributions from the accumulator ring. The next stream starts a scene unless it is marked
    /// a continuation.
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
    }

    /// The motion field and confidence the last pass gave the fused kernel.
    ///
    /// A synchronous readback for measurement tooling. It is not a stable interface.
    #[doc(hidden)]
    pub fn motion_snapshot(&self) -> Option<MotionSnapshot> {
        let fields = self.last_fields.as_ref()?;
        let motion_ctx = self.front.grouping_ctx();
        let snapshot = read_snapshot(
            self.front.compute_client(),
            fields,
            self.temporal_radius,
            motion_ctx.blocks_x,
            motion_ctx.blocks_y,
            motion_ctx.step,
            motion_ctx.blksize,
        );

        Some(snapshot)
    }

    /// The front end's GPU noise state and derived values, with no chains for a pinned sigma.
    ///
    /// # Panics
    ///
    /// Panics if the readback fails.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn noise_snapshot(&self) -> Option<NoiseSnapshot> {
        self.front.noise_snapshot()
    }

    /// Reads back the grain chunks measured since the last call. Empty with grain data off.
    ///
    /// Measured chunks stay on the GPU until drained, so callers drain after each flush.
    pub fn drain_grain_chunks(&mut self) -> Result<Vec<GrainChunk>, anyhow::Error> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(Vec::new());
        };

        let chunks = grain.drain(self.front.compute_client())?;

        Ok(chunks)
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn has_grain_data(&self) -> bool {
        self.grain.is_some()
    }

    /// How many measured frames had a saved grain entry to their next frame.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn grain_measured_with_entry(&self) -> u32 {
        self.grain.as_ref().map_or(0, |grain| grain.measured_with_entry())
    }

    /// The members the last pass's search wrote, with the stream frame of the pass's centre and of
    /// each neighbour index.
    ///
    /// It needs the [SplitSearch](crate::tune::PipelineProfile::SplitSearch) profile.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn group_snapshot_for_test(&self) -> Option<(Vec<u32>, u32, Vec<u32>)> {
        let fields = self.last_fields.as_ref()?;
        let members = self.members.as_ref()?;
        let client = self.front.compute_client();
        let bytes = client.read_one(members.clone()).expect("readback failed");
        let words = u32::from_bytes(&bytes).to_vec();
        let centre_frame = self.front.slot_frame(fields.centre_slot);
        let radius = self.temporal_radius;
        let centre_position = (0..2 * radius + 1)
            .find(|&logical| self.front.ring_slot(logical) == fields.centre_slot)
            .expect("the centre slot is in the ring");
        let neighbour_frames = self
            .front
            .window_neighbour_slots(centre_position)
            .iter()
            .map(|&slot| self.front.slot_frame(slot))
            .collect();

        Some((words, centre_frame, neighbour_frames))
    }

    /// The front's scene reading, `None` unless the front reads the luma sigma from the scene.
    #[cfg_attr(not(test), expect(dead_code, reason = "legacy CubeCL removed in Wave 4"))]
    pub(crate) fn scene_mut(&mut self) -> Option<&mut SceneReading> {
        self.front.scene_mut()
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn front_for_test(&self) -> &NlmDenoiser {
        &self.front
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn has_scene_map(&self) -> bool {
        matches!(self.luma_map, LumaNoiseMap::Scene)
    }

    /// Reads back the map the filter binds without a scene map.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn fallback_noise_map_for_test(&self) -> Vec<f32> {
        let LumaNoiseMap::Empty(empty) = &self.luma_map else {
            panic!("the denoiser reads the scene map");
        };

        let client = self.front.compute_client();
        let bytes = client.read_one(empty.clone()).expect("readback failed");

        f32::from_bytes(&bytes).to_vec()
    }

    /// The map the filter binds, which the front's scene reading predicts when it is on.
    pub(super) fn luma_map_handle(&self) -> Handle {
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

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn region_clears_for_test(&self) -> u64 {
        self.region_clears
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn uses_f16_search(&self) -> bool {
        self.f16_search
    }

    /// Makes candidate distances read the f32 ring, called before the first push.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn force_f32_search_for_test(&mut self) {
        self.f16_search = false;
    }

    /// How many tail frames [Self::finish_passes] must emit.
    fn flush_target(&self) -> usize {
        let real_pushes = self.front.real_pushes();
        self.tail_region_count(real_pushes, self.passes_run)
    }

    /// The tail regions of a stream whose ring took `pushes` frames and ran `passes` passes.
    ///
    /// A stream that filled its ring holds `2 * temporal_radius` unread regions. A continuation
    /// that ran between 1 and `temporal_radius - 1` passes holds fewer, since the frames before its
    /// first centre are context that no pass centred. A shorter stream holds every frame it pushed.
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

    /// Keeps what the last pass filtered its centre frame with, for the grain measurement.
    ///
    /// It saves the vectors from the centre to the next frame and copies the noise reading and
    /// colour fit the pass read. `centre` is the pass's logical ring position and `last_real` the
    /// last logical position holding a real frame.
    fn keep_pass_grain(&mut self, centre_slot: u32, centre: u32, last_real: u32) {
        let Some(grain) = self.grain.as_mut() else {
            return;
        };

        let fields = self
            .last_fields
            .as_ref()
            .expect("a pass ran before its vectors are saved");
        // The motion field numbers neighbours in logical order and skips the centre, so the
        // frame at `centre + 1` is neighbour `centre`.
        let next_neighbour = (centre < last_real).then_some(centre);
        let client = self.front.compute_client();
        grain.save_vectors(client, fields, centre_slot, next_neighbour);

        let scene = self.front.scene();
        let sources = PassSources {
            history: self.front.reading_history(),
            centre_frame: self.front.slot_frame(centre_slot),
            colour: self.front.colour_fit(),
            scene_sigma: scene.map(SceneReading::sigma_handle),
        };
        grain.keep_snapshots(client, &sources, centre_slot);
    }

    /// Pools the grain into colour cells with the block means `source` holds, and keeps each
    /// frame's colour fit when the grain is measured.
    ///
    /// A chroma grain measurement also bins its one-frame cells by the luma of those blocks.
    pub(crate) fn measure_colour(&mut self, source: ColourSource) {
        let measures_chroma = self.channels == ChannelMode::Chroma;
        if measures_chroma && let Some(grain) = self.grain.as_mut() {
            let luma_source = source.clone();
            grain.keep_luma_means(luma_source);
        }

        self.front.measure_colour(source);

        let planes = self.front.colour_fit().map(ColourFit::planes);
        let client = self.front.compute_client();
        if let (Some(grain), Some(planes)) = (self.grain.as_mut(), planes) {
            grain.keep_colour(client, planes);
        }
    }

    /// Measures the grain of the frame just normalised into `output_slot`.
    fn measure_grain(&mut self, slot_t: u32, slot_next: Option<u32>, output_slot: usize) {
        let Some(grain) = self.grain.as_mut() else {
            return;
        };

        let client = self.front.compute_client();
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
        );
    }

    /// Normalises the accumulator region at `region_slot` into the next output buffer.
    ///
    /// Returns the output buffer and its index. The region is left zeroed for the frame that
    /// reuses it.
    fn normalise_region(&mut self, region_slot: u32) -> (Handle, usize) {
        let client = self.front.compute_client().clone();
        let channels = self.channels.count();
        let pixels = (self.width * self.height) as usize;
        let frame_len = pixels * channels as usize;
        let total_frames = 1 + 2 * self.temporal_radius;
        let (accum_ring_len, wsum_ring_len) = accumulator_lens(pixels, channels, total_frames);
        let agg_cubes_x = self.width.div_ceil(BLOCK_X);
        let agg_cubes_y = self.height.div_ceil(BLOCK_Y);
        let agg_grid = CubeCount::new_2d(agg_cubes_x, agg_cubes_y);
        let agg_dim = CubeDim::new_2d(BLOCK_X, BLOCK_Y);

        let slot = self.next_output_slot;
        self.next_output_slot = (slot + 1) % self.outputs.len();
        let accum = self.accum.clone();
        let wsum = self.wsum.clone();
        let output = self.outputs[slot].clone();

        // Normalise leaves the region zeroed.
        unsafe {
            let accum_arg = BufferArg::from_raw_parts(accum, accum_ring_len);
            let wsum_arg = BufferArg::from_raw_parts(wsum, wsum_ring_len);
            let output_arg = BufferArg::from_raw_parts(output, frame_len);
            let kaiser_arg = BufferArg::from_raw_parts(self.kaiser_buf.clone(), PATCH_SIZE as usize);

            collab_normalise::launch_unchecked(
                &client,
                agg_grid,
                agg_dim,
                channels as usize,
                accum_arg,
                wsum_arg,
                kaiser_arg,
                output_arg,
                region_slot * pixels as u32,
                self.width,
                self.height,
                channels,
            );

            // Normalise reads each weight-map entry from up to 64 pixels, so the map is zeroed in a
            // second launch rather than by the pixel that read it last.
            let zero_dim = 256u32;
            let zero_workgroups = (frame_len as u32).div_ceil(zero_dim).min(MAX_GRID_1D);
            let accum_arg = BufferArg::from_raw_parts(self.accum.clone(), accum_ring_len);
            let wsum_arg = BufferArg::from_raw_parts(self.wsum.clone(), wsum_ring_len);
            collab_zero_accum::launch_unchecked(
                &client,
                CubeCount::new_1d(zero_workgroups),
                CubeDim::new_1d(zero_dim),
                accum_arg,
                wsum_arg,
                region_slot * pixels as u32,
                pixels as u32,
                channels,
                zero_workgroups * zero_dim,
            );
        }

        self.zeroed_regions[region_slot as usize] = true;

        (self.outputs[slot].clone(), slot)
    }
}

/// The element counts of `accum` and `wsum` over a ring of `ring_frames` regions.
pub(super) fn accumulator_lens(pixels: usize, channels: u32, ring_frames: u32) -> (usize, usize) {
    let frames = ring_frames as usize;
    let wsum_len = pixels * frames;
    let accum_len = pixels * channels as usize * frames;

    (accum_len, wsum_len)
}
