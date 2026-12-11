use std::sync::Arc;

use super::grain::{
    GpuGrainFrame,
    GpuPassFields,
    GpuSavedVectors,
    GpuTableBuffers,
    GpuTablePlan,
    run_grain_measure_plan,
    run_grain_save_vectors,
};
use super::persistence::{
    GpuPersistChannel,
    GpuPersistPlan,
    GpuPersistTarget,
    GpuProjectFrame,
    run_grain_persistence,
};
use crate::collab::geometry::ref_count;
use crate::collab::gpu::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::gpu::filter::CollabFilterLaunch;
use crate::collab::gpu::fused::CollabFusedLaunch;
use crate::collab::gpu::search::CollabSearchLaunch;
use crate::collab::grid_frames;
use crate::collab::kernels::fused::{CollabVariant, MEMBER_WORDS};
use crate::gpu::tests::stream::StreamTwin;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::nl4d::grain::consts::{
    CELL,
    CHROMA_LAGS,
    CHROMA_PLANES,
    GROUPED_AUTOCOV_LEN,
    HIST_LEN,
    HISTORY_FRAMES,
    LAG_RECORD_LEN,
    PARTIAL_LEN,
    PERSISTENCE_LAGS,
};
use crate::nl4d::grain::{
    GrainGeometry,
    MeasuredPlanes,
    bucket_edges,
    pattern_words,
    persistence_history_len,
    persistence_partials_len,
};
use crate::nlmeans::gpu::cast::cast_slot_f16;
use crate::noise::gpu::grain_autocov::launch_grain_autocov;
use crate::noise::gpu::history::GpuReadingHistory;
use crate::noise::{GRAIN_AUTOCOV_WORDS, READING_AVDS_WORDS, READING_WORDS, grain_lag_weights};
use crate::tune::sites::SearchVariant;

/// Counts in one plane's histograms of one frame, source grain and then one-frame grain.
pub(crate) const FRAME_HIST_LEN: usize = 2 * HIST_LEN;

/// Bytes of one f16 element in the half-precision search ring.
const HALF_BYTES: u64 = size_of::<half::f16>() as u64;

/// How a pass chain stream opens when its first window fills.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamStart {
    /// Opens a fresh scene and runs the head passes before the first middle pass.
    SceneStart,
    /// Picks up mid-clip and skips the head passes.
    Continuation,
}

/// Which accumulator regions a pass zeroes before scattering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PassClear {
    /// Zeroes every region in the ring.
    WholeRing,
    /// Zeroes the newest region unless normalise already left it empty.
    NewestRegion,
    /// Zeroes nothing.
    Nothing,
}

/// Static geometry and parameters shared by both sides of the pass chain twin.
#[derive(Clone)]
pub(crate) struct PassConfig {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Channels per pixel, 1 for luma and 2 for chroma.
    pub channels: u32,
    /// Temporal radius in frames.
    pub temporal_radius: u32,
    /// Spatial centre search radius in pixels.
    pub spatial_radius: u32,
    /// Whether the search reads the f16 search ring.
    pub f16_search: bool,
    /// Whether the pass runs split search and filter instead of fused.
    pub split_search: bool,
    /// Whether the filter runs the pooled threshold.
    pub pooled: bool,
    /// Whether the search reads the luma grain autocovariance table.
    pub grain_matching: bool,
    /// Whether the pass runs grain vector saving, snapshots, measure and persistence.
    pub grain_data: bool,
    /// Motion block side in pixels.
    pub blksize: u32,
    /// Motion block step in pixels.
    pub blk_step: u32,
    /// Motion blocks across the frame.
    pub blocks_x: u32,
    /// Motion blocks down the frame.
    pub blocks_y: u32,
    /// Words between consecutive neighbours in the motion field.
    pub mv_stride: u32,
    /// Words between consecutive neighbours in the confidence field.
    pub conf_stride: u32,
    /// Minimum motion-block confidence for temporal members.
    pub c_min: f32,
    /// Hard threshold in standard deviations.
    pub lambda_ht: f32,
    /// Fixed-point scale of the accumulator.
    pub accum_scale: f32,
    /// Pooled threshold scale relative to `lambda_ht`.
    pub pool_ratio: f32,
    /// Eight DCT noise profile values.
    pub dct_profile: Vec<f32>,
    /// Eight Kaiser aggregation window taps.
    pub kaiser: Vec<f32>,
}

impl PassConfig {
    /// Total frames held in the ring.
    pub(crate) fn total_frames(&self) -> u32 {
        1 + 2 * self.temporal_radius
    }

    /// Pixels in one frame.
    pub(crate) fn pixels(&self) -> u32 {
        self.width * self.height
    }

    /// Interleaved samples in one frame.
    pub(crate) fn frame_len(&self) -> usize {
        (self.pixels() * self.channels) as usize
    }

    /// Interleaved samples across the whole ring.
    pub(crate) fn ring_len(&self) -> usize {
        self.frame_len() * self.total_frames() as usize
    }

    /// Temporal neighbours per pass.
    pub(crate) fn neighbours(&self) -> u32 {
        2 * self.temporal_radius
    }

    /// Frames per temporal volume in a grid group.
    pub(crate) fn grid_frames(&self) -> u32 {
        grid_frames(self.temporal_radius)
    }

    /// Measured grain planes matching this channel mode.
    pub(crate) fn measured_planes(&self) -> MeasuredPlanes {
        if self.channels == 1 {
            MeasuredPlanes::Luma
        } else {
            MeasuredPlanes::Chroma
        }
    }

    /// Plane count measured by grain export.
    pub(crate) fn measured_plane_count(&self) -> usize {
        if self.channels == 1 { 1 } else { CHROMA_PLANES }
    }

    /// Geometry passed to the grain export kernels.
    pub(crate) fn grain_geometry(&self) -> GrainGeometry {
        GrainGeometry {
            width: self.width,
            height: self.height,
            channels: self.channels,
            blocks_x: self.blocks_x,
            blocks_y: self.blocks_y,
            step: self.blk_step,
            ring_frames: self.total_frames(),
        }
    }
}

/// Host words uploaded identically to both backends for one pass launch.
#[derive(Clone)]
pub(crate) struct PassFrameInputs {
    /// Ring slot holding the centre frame.
    pub centre_slot: u32,
    /// Stream frame index of the centre frame.
    pub centre_frame: u32,
    /// Motion vectors for every neighbour.
    pub mv_field: Vec<i32>,
    /// Block confidences for every neighbour.
    pub confidence: Vec<f32>,
    /// Ring slot index of each temporal neighbour.
    pub neighbour_slots: Vec<u32>,
    /// Derived noise buffer words.
    pub derived_noise: Vec<f32>,
    /// Reading history record words, `capacity * READING_WORDS`.
    pub history_records: Vec<f32>,
    /// Reading history Immerkær result words, `capacity * RESULTS_PER_SLOT`.
    pub history_results: Vec<f32>,
}

/// Pre-recorded front inputs for one push of a stream.
#[derive(Clone)]
pub(crate) struct PushStep {
    /// Head passes for `centre in 0..radius` when a scene opens on this push.
    pub head_passes: Vec<PassFrameInputs>,
    /// The middle pass centred on `radius`, present once the ring is full.
    pub middle_pass: Option<PassFrameInputs>,
}

/// Typed readback from one push of either pass twin.
pub(crate) struct PassReadback {
    /// Normalised output plane when a region completed on this push.
    pub output: Option<Vec<f32>>,
    /// Saved motion vectors across the ring.
    pub saved_mv: Vec<i32>,
    /// Saved motion confidences across the ring.
    pub saved_conf: Vec<f32>,
    /// Grain histograms for the completed frame, across every measured plane.
    pub grain_hist: Option<Vec<i32>>,
    /// Grain grouped autocovariance for the completed frame, across every measured plane.
    pub grain_autocov: Option<Vec<f32>>,
    /// Grain persistence record for the completed frame.
    pub grain_persist: Option<Vec<f32>>,
    /// Noise reading snapshot copied for the completed frame.
    pub noise_snapshot: Option<Vec<f32>>,
}

/// One channel's rust-gpu persistence buffers.
struct GpuPersistChannelBufs {
    /// Channel persistence plan.
    plan: GpuPersistPlan,
    /// Projection and flat-flag history ring.
    history: GpuBuffer,
    /// Per-block lag partials.
    partials: GpuBuffer,
}

/// Rust-gpu grain export buffers held by [GpuCollabPass].
struct GpuGrainState {
    /// Saved motion vectors per ring slot.
    saved_mv: GpuBuffer,
    /// Saved motion confidences per ring slot.
    saved_conf: GpuBuffer,
    /// Whether each ring slot holds saved vectors to a real next frame.
    saved_valid: Vec<bool>,
    /// Std bucket edges for `grain_measure`.
    edges: GpuBuffer,
    /// Per-cell partials refilled by every `grain_measure`.
    partials: GpuBuffer,
    /// Single-frame histogram readback buffer across all measured planes.
    hist: GpuBuffer,
    /// Single-frame grouped autocovariance readback buffer across all measured planes.
    autocov: GpuBuffer,
    /// Projection pattern words for `grain_project`.
    patterns: GpuBuffer,
    /// Per-channel persistence buffers.
    persist_channels: Vec<GpuPersistChannelBufs>,
    /// Single-frame persistence record readback buffer.
    frame_record: GpuBuffer,
    /// Staged noise snapshots per ring slot.
    snapshot_staging: GpuBuffer,
    /// Single-frame noise snapshot readback buffer.
    snapshot_chunk: GpuBuffer,
    /// Completed frames measured in this stream.
    frames_measured: u32,
    /// Next persistence history slot to write.
    history_slot: u32,
}

impl GpuGrainState {
    fn new(client: &GpuClient, config: &PassConfig) -> Result<Self, GpuError> {
        let geometry = config.grain_geometry();
        let blocks = (geometry.blocks_x * geometry.blocks_y) as usize;
        let ring_frames = geometry.ring_frames as usize;
        let planes = config.measured_plane_count();

        let saved_mv_zeros = vec![0i32; ring_frames * blocks * 2];
        let saved_conf_zeros = vec![0.0f32; ring_frames * blocks];
        let saved_mv = client.upload(&saved_mv_zeros)?;
        let saved_conf = client.upload(&saved_conf_zeros)?;

        let edges_host = bucket_edges();
        let edges = client.upload_read_only(&edges_host)?;
        let cells = ((config.width / CELL) * (config.height / CELL)) as usize;
        let partials_len = (cells * PARTIAL_LEN).max(1);
        let partials = client.alloc(partials_len as u64 * WORD_BYTES)?;
        let hist_zeros = vec![0i32; planes * FRAME_HIST_LEN];
        let autocov_zeros = vec![0.0f32; planes * GROUPED_AUTOCOV_LEN];
        let hist = client.upload(&hist_zeros)?;
        let autocov = client.upload(&autocov_zeros)?;

        let pattern_host = pattern_words();
        let patterns = client.upload_read_only(&pattern_host)?;
        let plans = persist_plans(config.measured_planes());
        let mut persist_channels = Vec::with_capacity(plans.len());
        for plan in plans {
            let hist_words = persistence_history_len(config.width, config.height).max(1);
            let part_words = persistence_partials_len(config.width, config.height, plan.lags as usize).max(1);
            let history = client.alloc(hist_words * WORD_BYTES)?;
            let partials = client.alloc(part_words * WORD_BYTES)?;
            persist_channels.push(GpuPersistChannelBufs {
                plan,
                history,
                partials,
            });
        }

        let record_len = config.measured_planes().frame_record_len();
        let record_zeros = vec![0.0f32; record_len];
        let frame_record = client.upload(&record_zeros)?;

        let staging_zeros = vec![0.0f32; ring_frames * READING_AVDS_WORDS as usize];
        let chunk_zeros = vec![0.0f32; READING_AVDS_WORDS as usize];
        let snapshot_staging = client.upload(&staging_zeros)?;
        let snapshot_chunk = client.upload(&chunk_zeros)?;

        Ok(Self {
            saved_mv,
            saved_conf,
            saved_valid: vec![false; ring_frames],
            edges,
            partials,
            hist,
            autocov,
            patterns,
            persist_channels,
            frame_record,
            snapshot_staging,
            snapshot_chunk,
            frames_measured: 0,
            history_slot: 0,
        })
    }

    fn reset_stream(&mut self) {
        self.saved_valid.fill(false);
        self.frames_measured = 0;
        self.history_slot = 0;
    }
}

/// Rust-gpu twin of the nl4d pass chain, driving every kernel in production order.
pub(crate) struct GpuCollabPass {
    /// Rust-gpu client.
    client: GpuClient,
    /// Static pass configuration.
    config: PassConfig,
    /// Pre-recorded front inputs indexed by push number.
    schedule: Arc<Vec<PushStep>>,
    /// Next push index into `schedule`.
    push_index: usize,
    /// Interleaved f32 frame ring.
    ring: GpuBuffer,
    /// Half-precision search ring when `f16_search` is enabled.
    search_ring: Option<GpuBuffer>,
    /// Fixed-point weighted accumulator ring.
    accum: GpuBuffer,
    /// Patch-weight map ring.
    wsum: GpuBuffer,
    /// Per-reference inverse-variance group weights.
    group_weight: GpuBuffer,
    /// Split search member buffer when `split_search` is enabled.
    members: Option<GpuBuffer>,
    /// Double-buffered normalised output planes.
    outputs: [GpuBuffer; 2],
    /// DCT noise profile buffer.
    dct_profile: GpuBuffer,
    /// Kaiser window taps buffer.
    kaiser: GpuBuffer,
    /// Grain autocovariance lag weights buffer.
    grain_weights: GpuBuffer,
    /// Grain autocovariance table written per luma pass.
    grain_table: GpuBuffer,
    /// Grain export buffers when `grain_data` is enabled.
    grain: Option<GpuGrainState>,
    /// Next ring write position.
    ring_head: usize,
    /// Frames currently loaded in the ring for this stream.
    frames_loaded: usize,
    /// Passes executed in this stream.
    passes_run: u32,
    /// How this stream opens.
    stream_start: StreamStart,
    /// Whether each ring region was left zeroed by normalise.
    zeroed_regions: Vec<bool>,
    /// Next output buffer slot to normalise into.
    next_output_slot: usize,
    /// Output slot written on the last push, if a region completed.
    last_completed: Option<usize>,
    /// Count of accumulator region clears queued before scatter.
    region_clears: u64,
}

impl GpuCollabPass {
    /// Allocates every buffer for the pass chain twin on `client`.
    pub(crate) fn new(
        client: GpuClient,
        config: PassConfig,
        schedule: Arc<Vec<PushStep>>,
    ) -> Result<Self, GpuError> {
        let total_frames = config.total_frames() as usize;
        let pixels = config.pixels() as usize;
        let frame_len = config.frame_len();
        let ring_len = config.ring_len();
        let refs = ref_count(config.width, config.height);

        let ring_zeros = vec![0.0f32; ring_len];
        let ring = client.upload(&ring_zeros)?;
        let search_ring = if config.f16_search {
            let buffer = client.alloc(ring_len as u64 * HALF_BYTES)?;
            Some(buffer)
        } else {
            None
        };

        let accum_zeros = vec![0i32; ring_len];
        let wsum_zeros = vec![0i32; pixels * total_frames];
        let accum = client.upload(&accum_zeros)?;
        let wsum = client.upload(&wsum_zeros)?;
        let group_weight = client.alloc(refs as u64 * WORD_BYTES)?;
        let members = if config.split_search {
            let member_bytes = (refs * MEMBER_WORDS as usize) as u64 * WORD_BYTES;
            let buffer = client.alloc(member_bytes)?;
            Some(buffer)
        } else {
            None
        };

        let output_zeros = vec![0.0f32; frame_len];
        let out_first = client.upload(&output_zeros)?;
        let out_second = client.upload(&output_zeros)?;
        let dct_profile = client.upload_read_only(&config.dct_profile)?;
        let kaiser = client.upload_read_only(&config.kaiser)?;

        let weights_host = grain_lag_weights();
        let grain_weights = client.upload_read_only(&weights_host)?;
        let table_zeros = vec![0.0f32; GRAIN_AUTOCOV_WORDS as usize];
        let grain_table = client.upload(&table_zeros)?;

        let grain = if config.grain_data {
            let state = GpuGrainState::new(&client, &config)?;
            Some(state)
        } else {
            None
        };

        Ok(Self {
            client,
            config,
            schedule,
            push_index: 0,
            ring,
            search_ring,
            accum,
            wsum,
            group_weight,
            members,
            outputs: [out_first, out_second],
            dct_profile,
            kaiser,
            grain_weights,
            grain_table,
            grain,
            ring_head: 0,
            frames_loaded: 0,
            passes_run: 0,
            stream_start: StreamStart::SceneStart,
            zeroed_regions: vec![false; total_frames],
            next_output_slot: 0,
            last_completed: None,
            region_clears: 0,
        })
    }

    /// Marks the current stream as a continuation before its first pass runs.
    pub(crate) fn mark_continuation(&mut self) {
        if self.passes_run == 0 {
            self.stream_start = StreamStart::Continuation;
        }
    }

    /// Count of accumulator regions cleared before scatter so far.
    pub(crate) fn region_clears(&self) -> u64 {
        self.region_clears
    }

    /// Fills both accumulator rings with `sentinel` to test stream-start zeroing.
    pub(crate) fn fill_accum_sentinel(&self, sentinel: i32) -> Result<(), GpuError> {
        let accum_len = self.config.ring_len();
        let wsum_len = self.config.pixels() as usize * self.config.total_frames() as usize;
        let accum_fill = vec![sentinel; accum_len];
        let wsum_fill = vec![sentinel; wsum_len];
        let accum_src = self.client.upload(&accum_fill)?;
        let wsum_src = self.client.upload(&wsum_fill)?;

        self.client.copy_range(accum_src.whole(), self.accum.whole())?;
        self.client.copy_range(wsum_src.whole(), self.wsum.whole())
    }

    /// Zeroes every ring region of `accum` and `wsum`, matching stream start.
    pub(crate) fn zero_whole_ring(&mut self) -> Result<(), GpuError> {
        let pixels = self.config.pixels();
        let channels = self.config.channels;
        let total_frames = self.config.total_frames();
        let accumulators = CollabAccumulators {
            accum: &self.accum,
            wsum: &self.wsum,
        };

        for slot in 0..total_frames {
            self.client
                .run_collab_zero_accum(&accumulators, slot * pixels, pixels, channels)?;
        }

        self.zeroed_regions.fill(true);
        self.region_clears += u64::from(total_frames);

        Ok(())
    }

    /// Reads both accumulator rings back for verification.
    pub(crate) fn read_accum_and_wsum(&self) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        let accum = self.client.read(&self.accum)?;
        let wsum = self.client.read(&self.wsum)?;

        Ok((accum, wsum))
    }

    /// Reads the typed outputs produced by the last push.
    pub(crate) fn read_pass_output(&self) -> Result<PassReadback, GpuError> {
        let output = match self.last_completed {
            Some(slot) => {
                let plane = self.client.read(&self.outputs[slot])?;
                Some(plane)
            },
            None => None,
        };

        let Some(grain) = self.grain.as_ref() else {
            return Ok(PassReadback {
                output,
                saved_mv: Vec::new(),
                saved_conf: Vec::new(),
                grain_hist: None,
                grain_autocov: None,
                grain_persist: None,
                noise_snapshot: None,
            });
        };

        let saved_mv = self.client.read(&grain.saved_mv)?;
        let saved_conf = self.client.read(&grain.saved_conf)?;
        if self.last_completed.is_none() {
            return Ok(PassReadback {
                output,
                saved_mv,
                saved_conf,
                grain_hist: None,
                grain_autocov: None,
                grain_persist: None,
                noise_snapshot: None,
            });
        }

        let grain_hist = self.client.read(&grain.hist)?;
        let grain_autocov = self.client.read(&grain.autocov)?;
        let grain_persist = self.client.read(&grain.frame_record)?;
        let noise_snapshot = self.client.read(&grain.snapshot_chunk)?;

        Ok(PassReadback {
            output,
            saved_mv,
            saved_conf,
            grain_hist: Some(grain_hist),
            grain_autocov: Some(grain_autocov),
            grain_persist: Some(grain_persist),
            noise_snapshot: Some(noise_snapshot),
        })
    }

    /// Uploads `frame` into the next ring slot and casts it to f16 when enabled.
    fn ingest_frame(&mut self, frame: &[f32]) -> Result<(), GpuError> {
        let total_frames = self.config.total_frames() as usize;
        let frame_len = self.config.frame_len();
        let slot = self.ring_head % total_frames;

        let staging = self.client.upload(frame)?;
        let frame_bytes = frame_len as u64 * WORD_BYTES;
        let offset_bytes = slot as u64 * frame_bytes;
        let target = self.ring.range(offset_bytes, frame_bytes);
        self.client.copy_range(staging.whole(), target)?;

        if let Some(search_ring) = self.search_ring.as_ref() {
            let offset_samples = (slot * frame_len) as u32;
            cast_slot_f16(
                &self.client,
                &self.ring,
                search_ring,
                offset_samples,
                frame_len as u32,
            )?;
        }

        self.ring_head += 1;
        self.frames_loaded = (self.frames_loaded + 1).min(total_frames);

        Ok(())
    }

    /// Runs one pass centred on `inputs`, followed by grain vector save and snapshot copy.
    fn run_one_pass(
        &mut self,
        inputs: &PassFrameInputs,
        clear: PassClear,
        next_neighbour: Option<u32>,
    ) -> Result<(), GpuError> {
        let mv_buf = self.client.upload_read_only(&inputs.mv_field)?;
        let conf_buf = self.client.upload_read_only(&inputs.confidence)?;
        let slots_buf = self.client.upload_read_only(&inputs.neighbour_slots)?;
        let derived_buf = self.client.upload_read_only(&inputs.derived_noise)?;
        let history = GpuReadingHistory::from_words(
            &self.client,
            self.config.temporal_radius,
            &inputs.history_records,
            &inputs.history_results,
        )?;

        if self.config.grain_matching {
            launch_grain_autocov(
                &self.client,
                &history,
                &derived_buf,
                &self.grain_weights,
                &self.grain_table,
                inputs.centre_frame,
            )?;
        }

        self.clear_accum_regions(inputs.centre_slot, clear)?;

        let grain_table = if self.config.grain_matching {
            Some(&self.grain_table)
        } else {
            None
        };
        self.dispatch_collab(
            inputs.centre_slot,
            &mv_buf,
            &conf_buf,
            &slots_buf,
            &derived_buf,
            grain_table,
        )?;

        self.passes_run += 1;
        self.keep_pass_grain(inputs, &mv_buf, &conf_buf, &history, next_neighbour)?;

        Ok(())
    }

    /// Zeroes the accumulator regions selected by `clear` and updates `zeroed_regions`.
    fn clear_accum_regions(&mut self, centre_slot: u32, clear: PassClear) -> Result<(), GpuError> {
        let total_frames = self.config.total_frames();
        let radius = self.config.temporal_radius;
        let pixels = self.config.pixels();
        let channels = self.config.channels;

        let cleared_slots = match clear {
            PassClear::WholeRing => 0..total_frames,
            PassClear::NewestRegion => {
                let newest_slot = (centre_slot + radius) % total_frames;
                let already_zeroed = self.zeroed_regions[newest_slot as usize];
                if already_zeroed {
                    newest_slot..newest_slot
                } else {
                    newest_slot..newest_slot + 1
                }
            },
            PassClear::Nothing => 0..0,
        };

        let accumulators = CollabAccumulators {
            accum: &self.accum,
            wsum: &self.wsum,
        };
        let count = cleared_slots.len() as u64;
        for slot in cleared_slots {
            self.client
                .run_collab_zero_accum(&accumulators, slot * pixels, pixels, channels)?;
        }

        self.zeroed_regions.fill(false);
        self.region_clears += count;

        Ok(())
    }

    /// Dispatches either fused collab or split search and filter.
    fn dispatch_collab(
        &self,
        centre_slot: u32,
        mv_buf: &GpuBuffer,
        conf_buf: &GpuBuffer,
        slots_buf: &GpuBuffer,
        derived_buf: &GpuBuffer,
        grain_table: Option<&GpuBuffer>,
    ) -> Result<(), GpuError> {
        let config = &self.config;
        let grid_frames = config.grid_frames();

        if let Some(members) = self.members.as_ref() {
            let search = CollabSearchLaunch {
                ring: &self.ring,
                search_ring: self.search_ring.as_ref(),
                mv_field: mv_buf,
                confidence: conf_buf,
                neighbour_slots: slots_buf,
                grain_autocov: grain_table,
                members,
                centre_slot,
                c_min: config.c_min,
                radius: config.temporal_radius,
                grid_frames,
                mv_stride: config.mv_stride,
                conf_stride: config.conf_stride,
                blk_step: config.blk_step,
                blksize: config.blksize,
                blocks_x: config.blocks_x,
                blocks_y: config.blocks_y,
                width: config.width,
                height: config.height,
                channels: config.channels,
                spatial_radius: config.spatial_radius,
            };
            let search_variant = SearchVariant(CollabVariant::BASELINE);
            self.client.run_collab_search(&search, search_variant)?;

            let filter = CollabFilterLaunch {
                ring: &self.ring,
                members,
                neighbour_slots: slots_buf,
                noise: derived_buf,
                colour_gains: None,
                colour_means: None,
                noise_map: None,
                dct_profile: &self.dct_profile,
                kaiser: &self.kaiser,
                accum: &self.accum,
                wsum: &self.wsum,
                group_weight: &self.group_weight,
                centre_slot,
                lambda_ht: config.lambda_ht,
                accum_scale: config.accum_scale,
                pool_ratio: config.pool_ratio,
                colour_scale: 1.0,
                colour_on: false,
                grid_frames,
                width: config.width,
                height: config.height,
                channels: config.channels,
                pooled: config.pooled,
            };
            return self
                .client
                .run_collab_filter(&filter, CollabVariant::BASELINE.groups);
        }

        let fused = CollabFusedLaunch {
            ring: &self.ring,
            search_ring: self.search_ring.as_ref(),
            mv_field: mv_buf,
            confidence: conf_buf,
            neighbour_slots: slots_buf,
            noise: derived_buf,
            colour_gains: None,
            colour_means: None,
            noise_map: None,
            dct_profile: &self.dct_profile,
            kaiser: &self.kaiser,
            grain_autocov: grain_table,
            accum: &self.accum,
            wsum: &self.wsum,
            group_weight: &self.group_weight,
            centre_slot,
            c_min: config.c_min,
            lambda_ht: config.lambda_ht,
            accum_scale: config.accum_scale,
            colour_scale: 1.0,
            colour_on: false,
            pool_ratio: config.pool_ratio,
            radius: config.temporal_radius,
            grid_frames,
            mv_stride: config.mv_stride,
            conf_stride: config.conf_stride,
            blk_step: config.blk_step,
            blksize: config.blksize,
            blocks_x: config.blocks_x,
            blocks_y: config.blocks_y,
            width: config.width,
            height: config.height,
            channels: config.channels,
            spatial_radius: config.spatial_radius,
            pooled: config.pooled,
        };

        self.client.run_collab_fused(&fused, CollabVariant::BASELINE)
    }

    /// Saves the pass's vectors to the next frame and copies its noise snapshot into staging.
    fn keep_pass_grain(
        &mut self,
        inputs: &PassFrameInputs,
        mv_buf: &GpuBuffer,
        conf_buf: &GpuBuffer,
        history: &GpuReadingHistory,
        next_neighbour: Option<u32>,
    ) -> Result<(), GpuError> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(());
        };

        let centre_slot = inputs.centre_slot;
        if let Some(neighbour) = next_neighbour {
            let geometry = self.config.grain_geometry();
            let fields = GpuPassFields {
                mv_field: mv_buf,
                confidence: conf_buf,
                mv_stride: self.config.mv_stride,
                conf_stride: self.config.conf_stride,
                neighbours: self.config.neighbours(),
            };
            let saved = GpuSavedVectors {
                saved_mv: &grain.saved_mv,
                saved_conf: &grain.saved_conf,
            };
            run_grain_save_vectors(&self.client, &geometry, &fields, &saved, centre_slot, neighbour)?;
            grain.saved_valid[centre_slot as usize] = true;
        } else {
            grain.saved_valid[centre_slot as usize] = false;
        }

        let words = u64::from(READING_AVDS_WORDS);
        let copy_bytes = words * WORD_BYTES;
        let history_slot = history.slot_of(inputs.centre_frame);
        let src_offset = u64::from(history_slot * READING_WORDS) * WORD_BYTES;
        let dst_offset = u64::from(centre_slot * READING_AVDS_WORDS) * WORD_BYTES;
        let source = history.records().range(src_offset, copy_bytes);
        let target = grain.snapshot_staging.range(dst_offset, copy_bytes);

        self.client.copy_range(source, target)
    }

    /// Normalises `region_slot`, zeroes it, and runs grain measure and persistence when enabled.
    fn finish_region(&mut self, region_slot: u32, next_slot: u32) -> Result<(), GpuError> {
        let pixels = self.config.pixels();
        let channels = self.config.channels;
        let output_slot = self.next_output_slot;
        self.next_output_slot = (output_slot + 1) % 2;

        let accumulators = CollabAccumulators {
            accum: &self.accum,
            wsum: &self.wsum,
        };
        let frame = CollabFrame {
            width: self.config.width,
            height: self.config.height,
            channels,
        };
        self.client.run_collab_normalise(
            &accumulators,
            &self.kaiser,
            &self.outputs[output_slot],
            region_slot * pixels,
            frame,
        )?;
        self.client
            .run_collab_zero_accum(&accumulators, region_slot * pixels, pixels, channels)?;

        self.zeroed_regions[region_slot as usize] = true;
        self.last_completed = Some(output_slot);

        self.measure_grain(region_slot, next_slot, output_slot)
    }

    /// Runs `grain_measure`, `grain_reduce_partials`, `grain_project`, `grain_persist`,
    /// `grain_persist_reduce` and the noise snapshot copy for the completed region.
    fn measure_grain(
        &mut self,
        region_slot: u32,
        next_slot: u32,
        output_slot: usize,
    ) -> Result<(), GpuError> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(());
        };

        let geometry = self.config.grain_geometry();
        let planes = self.config.measured_plane_count();
        let record_len = self.config.measured_planes().frame_record_len();

        let hist_zeros = vec![0i32; planes * FRAME_HIST_LEN];
        let autocov_zeros = vec![0.0f32; planes * GROUPED_AUTOCOV_LEN];
        let record_zeros = vec![0.0f32; record_len];
        let hist_src = self.client.upload(&hist_zeros)?;
        let autocov_src = self.client.upload(&autocov_zeros)?;
        let record_src = self.client.upload(&record_zeros)?;
        self.client.copy_range(hist_src.whole(), grain.hist.whole())?;
        self.client
            .copy_range(autocov_src.whole(), grain.autocov.whole())?;
        self.client
            .copy_range(record_src.whole(), grain.frame_record.whole())?;

        let has_source = grain.saved_valid[region_slot as usize];
        let next_or_own_slot = if has_source { next_slot } else { region_slot };
        let table_plans = table_plans(self.config.measured_planes());
        let grain_frame = GpuGrainFrame {
            input: &self.ring,
            output: &self.outputs[output_slot],
            frame_slot: region_slot,
            next_or_own_slot,
            has_source,
            luma_means: None,
        };
        let buffers = GpuTableBuffers {
            saved: GpuSavedVectors {
                saved_mv: &grain.saved_mv,
                saved_conf: &grain.saved_conf,
            },
            edges: &grain.edges,
            partials: &grain.partials,
            hist: &grain.hist,
            autocov: &grain.autocov,
        };

        for (plane_index, plan) in table_plans.iter().enumerate() {
            run_grain_measure_plan(
                &self.client,
                &geometry,
                &grain_frame,
                plan,
                &buffers,
                plane_index as u32,
            )?;
        }

        let project_frame = GpuProjectFrame {
            input: &self.ring,
            output: &self.outputs[output_slot],
            frame_slot: region_slot,
        };
        let target = GpuPersistTarget {
            frame_record: grain.frame_record.whole(),
            record_offset: 0,
            history_slot: grain.history_slot,
            frames_in_stream: grain.frames_measured,
        };
        for channel in &grain.persist_channels {
            let persist_channel = GpuPersistChannel {
                plan: channel.plan,
                history: &channel.history,
                partials: &channel.partials,
            };
            run_grain_persistence(
                &self.client,
                &geometry,
                &project_frame,
                &persist_channel,
                &grain.patterns,
                &target,
            )?;
        }

        let copy_bytes = u64::from(READING_AVDS_WORDS) * WORD_BYTES;
        let src_offset = u64::from(region_slot * READING_AVDS_WORDS) * WORD_BYTES;
        let source = grain.snapshot_staging.range(src_offset, copy_bytes);
        self.client.copy_range(source, grain.snapshot_chunk.whole())?;

        grain.frames_measured += 1;
        grain.history_slot = (grain.history_slot + 1) % HISTORY_FRAMES;

        Ok(())
    }
}

impl StreamTwin for GpuCollabPass {
    fn push(&mut self, frame: &[f32]) -> Result<(), anyhow::Error> {
        self.ingest_frame(frame)?;

        let step = self.schedule[self.push_index].clone();
        self.push_index += 1;
        self.last_completed = None;

        let total_frames = self.config.total_frames() as usize;
        if self.frames_loaded < total_frames {
            return Ok(());
        }

        let radius = self.config.temporal_radius;
        let opens_scene = self.passes_run == 0 && self.stream_start == StreamStart::SceneStart;
        let mut clear = if self.passes_run == 0 {
            PassClear::WholeRing
        } else {
            PassClear::NewestRegion
        };

        if opens_scene {
            for (centre, head) in step.head_passes.iter().enumerate() {
                self.run_one_pass(head, clear, Some(centre as u32))?;
                clear = PassClear::Nothing;
            }
        }

        let middle = step
            .middle_pass
            .as_ref()
            .expect("the ring is full whenever a middle pass runs");
        self.run_one_pass(middle, clear, Some(radius))?;

        if self.passes_run <= radius {
            return Ok(());
        }

        let total = self.config.total_frames();
        let region_slot = (middle.centre_slot + total - radius) % total;
        let next_slot = (region_slot + 1) % total;
        self.finish_region(region_slot, next_slot)?;

        Ok(())
    }

    fn reset(&mut self) {
        self.ring_head = 0;
        self.frames_loaded = 0;
        self.passes_run = 0;
        self.stream_start = StreamStart::SceneStart;
        self.zeroed_regions.fill(false);
        self.last_completed = None;

        if let Some(grain) = self.grain.as_mut() {
            grain.reset_stream();
        }
    }

    fn read(&self) -> Vec<u32> {
        let readback = self.read_pass_output().expect("read the rust-gpu pass output");
        pack_readback(&self.config, &readback)
    }
}

/// Table measurement plans matching [MeasuredPlanes].
pub(crate) fn table_plans(planes: MeasuredPlanes) -> Vec<GpuTablePlan> {
    match planes {
        MeasuredPlanes::Luma => {
            let luma = GpuTablePlan {
                channel: 0,
                luma_band: true,
                means_blocks_x: 0,
            };
            vec![luma]
        },
        MeasuredPlanes::Chroma => {
            let plans = (0..CHROMA_PLANES).map(|plane| GpuTablePlan {
                channel: plane as u32,
                luma_band: false,
                means_blocks_x: 0,
            });
            plans.collect()
        },
    }
}

/// Persistence plans matching [MeasuredPlanes].
pub(crate) fn persist_plans(planes: MeasuredPlanes) -> Vec<GpuPersistPlan> {
    match planes {
        MeasuredPlanes::Luma => {
            let luma = GpuPersistPlan {
                channel: 0,
                lags: PERSISTENCE_LAGS as u32,
                luma_band: true,
                record_offset: 0,
            };
            vec![luma]
        },
        MeasuredPlanes::Chroma => {
            let plans = (0..CHROMA_PLANES).map(|plane| GpuPersistPlan {
                channel: plane as u32,
                lags: CHROMA_LAGS as u32,
                luma_band: false,
                record_offset: (plane * CHROMA_LAGS * LAG_RECORD_LEN) as u32,
            });
            plans.collect()
        },
    }
}

/// Packs a [PassReadback] into raw words in a fixed layout for [StreamTwin::read].
pub(crate) fn pack_readback(config: &PassConfig, readback: &PassReadback) -> Vec<u32> {
    let frame_len = config.frame_len();
    let planes = config.measured_plane_count();
    let record_len = config.measured_planes().frame_record_len();
    let mut words = Vec::new();

    match readback.output.as_ref() {
        Some(plane) => {
            let bits = plane.iter().copied().map(f32::to_bits);
            words.extend(bits);
        },
        None => words.resize(words.len() + frame_len, 0),
    }

    if !config.grain_data {
        return words;
    }

    let mv_bits = readback.saved_mv.iter().map(|&value| value as u32);
    words.extend(mv_bits);
    let conf_bits = readback.saved_conf.iter().copied().map(f32::to_bits);
    words.extend(conf_bits);

    match readback.grain_hist.as_ref() {
        Some(hist) => {
            let bits = hist.iter().map(|&value| value as u32);
            words.extend(bits);
        },
        None => words.resize(words.len() + planes * FRAME_HIST_LEN, 0),
    }

    match readback.grain_autocov.as_ref() {
        Some(autocov) => {
            let bits = autocov.iter().copied().map(f32::to_bits);
            words.extend(bits);
        },
        None => words.resize(words.len() + planes * GROUPED_AUTOCOV_LEN, 0),
    }

    match readback.grain_persist.as_ref() {
        Some(persist) => {
            let bits = persist.iter().copied().map(f32::to_bits);
            words.extend(bits);
        },
        None => words.resize(words.len() + record_len, 0),
    }

    match readback.noise_snapshot.as_ref() {
        Some(snapshot) => {
            let bits = snapshot.iter().copied().map(f32::to_bits);
            words.extend(bits);
        },
        None => words.resize(words.len() + READING_AVDS_WORDS as usize, 0),
    }

    words
}
