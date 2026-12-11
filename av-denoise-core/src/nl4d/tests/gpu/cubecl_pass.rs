use std::marker::PhantomData;
use std::sync::Arc;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::collab::PATCH_SIZE;
use crate::collab::geometry::{cell_map_len, ref_count, refs_along};
use crate::collab::kernels::aggregate::{collab_normalise, collab_zero_accum};
use crate::collab::kernels::fused::{CollabVariant, MEMBER_WORDS};
use crate::engine::{BLOCK_1D, MAX_GRID_1D};
use crate::gpu::parity::read_cubecl;
use crate::gpu::tests::stream::StreamTwin;
use crate::nl4d::gpu::grain::GpuTablePlan;
use crate::nl4d::gpu::pass::{
    FRAME_HIST_LEN,
    PassClear,
    PassConfig,
    PassFrameInputs,
    PassReadback,
    PushStep,
    StreamStart,
    pack_readback,
    persist_plans,
    table_plans,
};
use crate::nl4d::gpu::persistence::{GpuPersistPlan, persist_blocks};
use crate::nl4d::grain::consts::{
    AUTOCOV_LEN,
    CELL,
    GROUPED_AUTOCOV_LEN,
    HISTORY_FRAMES,
    PARTIAL_LEN,
    PERSIST_THREADS,
    PROJECTIONS,
    REDUCE_THREADS,
    STD_BUCKETS,
};
use crate::nl4d::grain::{bucket_edges, pattern_words, persistence_history_len, persistence_partials_len};
use crate::nl4d::kernels::{
    grain_measure,
    grain_persist,
    grain_persist_reduce,
    grain_project,
    grain_reduce_partials,
    grain_save_vectors,
};
use crate::nlmeans::kernels::{gpu_cast_f16, gpu_copy};
use crate::nlmeans::{BLOCK_X, BLOCK_Y};
use crate::noise::colour::ColourGainInputs;
use crate::noise::{
    GRAIN_AUTOCOV_WORDS,
    READING_AVDS_WORDS,
    READING_WORDS,
    ReadingHistory,
    grain_lag_weights,
    launch_grain_autocov,
};
use crate::tune::VariantSite;
use crate::tune::gpu::zeroed_words;
use crate::tune::sites::{
    CollabFilterSite,
    CollabInputs,
    CollabOutputs,
    CollabSearchSite,
    CollabShape,
    CollabSite,
    CollabValues,
    FilterCandidate,
    SearchOutputs,
    SearchVariant,
};

/// Threads in one `collab_zero_accum` or `grain_save_vectors` workgroup.
const FLAT_THREADS: u32 = 256;

/// Pattern words read by `grain_project`, two per projection.
const PATTERN_WORDS_LEN: usize = 2 * PROJECTIONS;

/// Bucket edges length for `grain_measure`.
const EDGES_LEN: usize = STD_BUCKETS + 1;

/// One channel's CubeCL persistence buffers.
struct CubeclPersistChannel {
    /// Channel persistence plan.
    plan: GpuPersistPlan,
    /// Projection and flat-flag history ring.
    history: Handle,
    /// Per-block lag partials.
    partials: Handle,
}

/// CubeCL grain export buffers held by [CubeclCollabPass].
struct CubeclGrainState {
    /// Saved motion vectors per ring slot.
    saved_mv: Handle,
    /// Saved motion confidences per ring slot.
    saved_conf: Handle,
    /// Whether each ring slot holds saved vectors to a real next frame.
    saved_valid: Vec<bool>,
    /// Std bucket edges for `grain_measure`.
    edges: Handle,
    /// Per-cell partials refilled by every `grain_measure`.
    partials: Handle,
    /// Single-frame histogram readback buffer across all measured planes.
    hist: Handle,
    /// Single-frame grouped autocovariance readback buffer across all measured planes.
    autocov: Handle,
    /// Placeholder handle for unused luma means.
    means_placeholder: Handle,
    /// Projection pattern words for `grain_project`.
    patterns: Handle,
    /// Per-channel persistence buffers.
    persist_channels: Vec<CubeclPersistChannel>,
    /// Single-frame persistence record readback buffer.
    frame_record: Handle,
    /// Staged noise snapshots per ring slot.
    snapshot_staging: Handle,
    /// Single-frame noise snapshot readback buffer.
    snapshot_chunk: Handle,
    /// Completed frames measured in this stream.
    frames_measured: u32,
    /// Next persistence history slot to write.
    history_slot: u32,
}

impl CubeclGrainState {
    fn new(client: &Client, config: &PassConfig) -> Self {
        let geometry = config.grain_geometry();
        let blocks = (geometry.blocks_x * geometry.blocks_y) as usize;
        let ring_frames = geometry.ring_frames as usize;
        let planes = config.measured_plane_count();

        let saved_mv = zeroed_words(client, ring_frames * blocks * 2);
        let saved_conf = zeroed_words(client, ring_frames * blocks);

        let edges_host = bucket_edges();
        let edges = client.create_from_slice(f32::as_bytes(&edges_host));
        let cells = ((config.width / CELL) * (config.height / CELL)) as usize;
        let partials_len = (cells * PARTIAL_LEN).max(1);
        let partials = client.empty(partials_len * size_of::<f32>());
        let hist = zeroed_words(client, planes * FRAME_HIST_LEN);
        let autocov = zeroed_words(client, planes * GROUPED_AUTOCOV_LEN);
        let means_placeholder = zeroed_words(client, 1);

        let pattern_host = pattern_words();
        let patterns = client.create_from_slice(u32::as_bytes(&pattern_host));
        let plans = persist_plans(config.measured_planes());
        let mut persist_channels = Vec::with_capacity(plans.len());
        for plan in plans {
            let hist_words = persistence_history_len(config.width, config.height).max(1) as usize;
            let part_words =
                persistence_partials_len(config.width, config.height, plan.lags as usize).max(1) as usize;
            let history = client.empty(hist_words * size_of::<f32>());
            let partials = client.empty(part_words * size_of::<f32>());
            persist_channels.push(CubeclPersistChannel {
                plan,
                history,
                partials,
            });
        }

        let record_len = config.measured_planes().frame_record_len();
        let frame_record = zeroed_words(client, record_len);
        let snapshot_staging = zeroed_words(client, ring_frames * READING_AVDS_WORDS as usize);
        let snapshot_chunk = zeroed_words(client, READING_AVDS_WORDS as usize);

        Self {
            saved_mv,
            saved_conf,
            saved_valid: vec![false; ring_frames],
            edges,
            partials,
            hist,
            autocov,
            means_placeholder,
            patterns,
            persist_channels,
            frame_record,
            snapshot_staging,
            snapshot_chunk,
            frames_measured: 0,
            history_slot: 0,
        }
    }

    fn reset_stream(&mut self) {
        self.saved_valid.fill(false);
        self.frames_measured = 0;
        self.history_slot = 0;
    }
}

/// CubeCL counterpart of [GpuCollabPass](crate::nl4d::gpu::pass::GpuCollabPass), driving the
/// CubeCL kernels in identical production order.
pub(super) struct CubeclCollabPass {
    /// CubeCL client.
    client: Client,
    /// Static pass configuration.
    config: PassConfig,
    /// Pre-recorded front inputs indexed by push number.
    schedule: Arc<Vec<PushStep>>,
    /// Next push index into `schedule`.
    push_index: usize,
    /// Interleaved f32 frame ring.
    ring: Handle,
    /// Half-precision search ring when `f16_search` is enabled.
    search_ring: Option<Handle>,
    /// Fixed-point weighted accumulator ring.
    accum: Handle,
    /// Patch-weight map ring.
    wsum: Handle,
    /// Per-reference inverse-variance group weights.
    group_weight: Handle,
    /// Split search member buffer when `split_search` is enabled.
    members: Option<Handle>,
    /// Double-buffered normalised output planes.
    outputs: [Handle; 2],
    /// DCT noise profile buffer.
    dct_profile: Handle,
    /// Kaiser window taps buffer.
    kaiser: Handle,
    /// Grain autocovariance lag weights buffer.
    grain_weights: Handle,
    /// Grain autocovariance table written per luma pass.
    grain_table: Handle,
    /// Fallback noise map placeholder.
    noise_map_placeholder: Handle,
    /// Placeholder handle for unused colour gain buffers.
    placeholder: Handle,
    /// Grain export buffers when `grain_data` is enabled.
    grain: Option<CubeclGrainState>,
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

impl CubeclCollabPass {
    pub(super) fn new(client: Client, config: PassConfig, schedule: Arc<Vec<PushStep>>) -> Self {
        let total_frames = config.total_frames() as usize;
        let pixels = config.pixels() as usize;
        let frame_len = config.frame_len();
        let ring_len = config.ring_len();
        let refs = ref_count(config.width, config.height);

        let ring = zeroed_words(&client, ring_len);
        let search_ring = if config.f16_search {
            let bytes = ring_len * size_of::<half::f16>();
            Some(client.empty(bytes))
        } else {
            None
        };

        let accum = zeroed_words(&client, ring_len);
        let wsum = zeroed_words(&client, pixels * total_frames);
        let group_weight = client.empty(refs * size_of::<f32>());
        let members = if config.split_search {
            let bytes = refs * MEMBER_WORDS as usize * size_of::<u32>();
            Some(client.empty(bytes))
        } else {
            None
        };

        let out_first = zeroed_words(&client, frame_len);
        let out_second = zeroed_words(&client, frame_len);
        let dct_profile = client.create_from_slice(f32::as_bytes(&config.dct_profile));
        let kaiser = client.create_from_slice(f32::as_bytes(&config.kaiser));

        let weights_host = grain_lag_weights();
        let grain_weights = client.create_from_slice(f32::as_bytes(&weights_host));
        let grain_table = zeroed_words(&client, GRAIN_AUTOCOV_WORDS as usize);

        let map_len = cell_map_len(config.width, config.height);
        let noise_map_placeholder = zeroed_words(&client, map_len);
        let placeholder = zeroed_words(&client, 1);

        let grain = if config.grain_data {
            Some(CubeclGrainState::new(&client, &config))
        } else {
            None
        };

        Self {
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
            noise_map_placeholder,
            placeholder,
            grain,
            ring_head: 0,
            frames_loaded: 0,
            passes_run: 0,
            stream_start: StreamStart::SceneStart,
            zeroed_regions: vec![false; total_frames],
            next_output_slot: 0,
            last_completed: None,
            region_clears: 0,
        }
    }

    pub(super) fn mark_continuation(&mut self) {
        if self.passes_run == 0 {
            self.stream_start = StreamStart::Continuation;
        }
    }

    pub(super) fn region_clears(&self) -> u64 {
        self.region_clears
    }

    pub(super) fn fill_accum_sentinel(&mut self, sentinel: i32) {
        let accum_len = self.config.ring_len();
        let wsum_len = self.config.pixels() as usize * self.config.total_frames() as usize;
        let accum_fill = vec![sentinel; accum_len];
        let wsum_fill = vec![sentinel; wsum_len];

        self.accum = self.client.create_from_slice(i32::as_bytes(&accum_fill));
        self.wsum = self.client.create_from_slice(i32::as_bytes(&wsum_fill));
    }

    pub(super) fn zero_whole_ring(&mut self) {
        let total_frames = self.config.total_frames();
        let pixels = self.config.pixels();
        let channels = self.config.channels;
        let accum_len = self.config.ring_len();
        let wsum_len = pixels as usize * total_frames as usize;
        let frame_len = self.config.frame_len() as u32;
        let groups = frame_len.div_ceil(FLAT_THREADS).min(MAX_GRID_1D);
        let total_threads = groups * FLAT_THREADS;

        for slot in 0..total_frames {
            unsafe {
                let accum_arg = BufferArg::from_raw_parts(self.accum.clone(), accum_len);
                let wsum_arg = BufferArg::from_raw_parts(self.wsum.clone(), wsum_len);
                collab_zero_accum::launch_unchecked(
                    &self.client,
                    CubeCount::new_1d(groups),
                    CubeDim::new_1d(FLAT_THREADS),
                    accum_arg,
                    wsum_arg,
                    slot * pixels,
                    pixels,
                    channels,
                    total_threads,
                );
            }
        }

        self.zeroed_regions.fill(true);
        self.region_clears += u64::from(total_frames);
    }

    pub(super) fn read_accum_and_wsum(&self) -> (Vec<i32>, Vec<i32>) {
        let accum_bytes = self
            .client
            .read_one(self.accum.clone())
            .expect("read CubeCL accum");
        let wsum_bytes = self.client.read_one(self.wsum.clone()).expect("read CubeCL wsum");

        (
            i32::from_bytes(&accum_bytes).to_vec(),
            i32::from_bytes(&wsum_bytes).to_vec(),
        )
    }

    pub(super) fn read_pass_output(&self) -> PassReadback {
        let output = self
            .last_completed
            .map(|slot| read_cubecl(&self.client, self.outputs[slot].clone()));

        let Some(grain) = self.grain.as_ref() else {
            return PassReadback {
                output,
                saved_mv: Vec::new(),
                saved_conf: Vec::new(),
                grain_hist: None,
                grain_autocov: None,
                grain_persist: None,
                noise_snapshot: None,
            };
        };

        let mv_bytes = self
            .client
            .read_one(grain.saved_mv.clone())
            .expect("read CubeCL saved_mv");
        let saved_mv = i32::from_bytes(&mv_bytes).to_vec();
        let saved_conf = read_cubecl(&self.client, grain.saved_conf.clone());

        if self.last_completed.is_none() {
            return PassReadback {
                output,
                saved_mv,
                saved_conf,
                grain_hist: None,
                grain_autocov: None,
                grain_persist: None,
                noise_snapshot: None,
            };
        }

        let hist_bytes = self
            .client
            .read_one(grain.hist.clone())
            .expect("read CubeCL grain hist");
        let grain_hist = i32::from_bytes(&hist_bytes).to_vec();
        let grain_autocov = read_cubecl(&self.client, grain.autocov.clone());
        let grain_persist = read_cubecl(&self.client, grain.frame_record.clone());
        let noise_snapshot = read_cubecl(&self.client, grain.snapshot_chunk.clone());

        PassReadback {
            output,
            saved_mv,
            saved_conf,
            grain_hist: Some(grain_hist),
            grain_autocov: Some(grain_autocov),
            grain_persist: Some(grain_persist),
            noise_snapshot: Some(noise_snapshot),
        }
    }

    fn ingest_frame(&mut self, frame: &[f32]) {
        let total_frames = self.config.total_frames() as usize;
        let frame_len = self.config.frame_len();
        let ring_len = self.config.ring_len();
        let slot = self.ring_head % total_frames;

        let staging = self.client.create_from_slice(f32::as_bytes(frame));
        copy_cubecl_words(
            &self.client,
            &staging,
            frame_len,
            0,
            &self.ring,
            ring_len,
            slot * frame_len,
            frame_len,
        );

        if let Some(search_ring) = self.search_ring.as_ref() {
            let offset = (slot * frame_len) as u32;
            let len = frame_len as u32;
            let groups = len.div_ceil(FLAT_THREADS).min(MAX_GRID_1D);
            let total_threads = groups * FLAT_THREADS;
            unsafe {
                let src_arg = BufferArg::from_raw_parts(self.ring.clone(), ring_len);
                let dst_arg = BufferArg::from_raw_parts(search_ring.clone(), ring_len);
                gpu_cast_f16::launch_unchecked(
                    &self.client,
                    CubeCount::new_1d(groups),
                    CubeDim::new_1d(FLAT_THREADS),
                    src_arg,
                    dst_arg,
                    offset,
                    len,
                    total_threads,
                );
            }
        }

        self.ring_head += 1;
        self.frames_loaded = (self.frames_loaded + 1).min(total_frames);
    }

    fn run_one_pass(&mut self, inputs: &PassFrameInputs, clear: PassClear, next_neighbour: Option<u32>) {
        let mv_buf = self.client.create_from_slice(i32::as_bytes(&inputs.mv_field));
        let conf_buf = self.client.create_from_slice(f32::as_bytes(&inputs.confidence));
        let slots_buf = self
            .client
            .create_from_slice(u32::as_bytes(&inputs.neighbour_slots));
        let derived_buf = self
            .client
            .create_from_slice(f32::as_bytes(&inputs.derived_noise));
        let history = ReadingHistory::from_words(
            &self.client,
            self.config.temporal_radius,
            &inputs.history_records,
            &inputs.history_results,
        );

        if self.config.grain_matching {
            launch_grain_autocov(
                &self.client,
                &history,
                &derived_buf,
                &self.grain_weights,
                &self.grain_table,
                inputs.centre_frame,
            );
        }

        self.clear_accum_regions(inputs.centre_slot, clear);

        if self.config.f16_search {
            let search_ring = self
                .search_ring
                .clone()
                .expect("f16 search allocates a search ring");
            let search_len = self.config.ring_len();
            self.dispatch_collab::<half::f16>(
                inputs.centre_slot,
                search_ring,
                search_len,
                &mv_buf,
                &conf_buf,
                &slots_buf,
                &derived_buf,
            );
        } else {
            let placeholder = self.ring.clone();
            let search_len = self.config.channels as usize;
            self.dispatch_collab::<f32>(
                inputs.centre_slot,
                placeholder,
                search_len,
                &mv_buf,
                &conf_buf,
                &slots_buf,
                &derived_buf,
            );
        }

        self.passes_run += 1;
        self.keep_pass_grain(inputs, &mv_buf, &conf_buf, &history, next_neighbour);
    }

    fn clear_accum_regions(&mut self, centre_slot: u32, clear: PassClear) {
        let total_frames = self.config.total_frames();
        let radius = self.config.temporal_radius;
        let pixels = self.config.pixels();
        let channels = self.config.channels;
        let accum_len = self.config.ring_len();
        let wsum_len = pixels as usize * total_frames as usize;
        let frame_len = self.config.frame_len() as u32;
        let groups = frame_len.div_ceil(FLAT_THREADS).min(MAX_GRID_1D);
        let total_threads = groups * FLAT_THREADS;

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

        let count = cleared_slots.len() as u64;
        for slot in cleared_slots {
            unsafe {
                let accum_arg = BufferArg::from_raw_parts(self.accum.clone(), accum_len);
                let wsum_arg = BufferArg::from_raw_parts(self.wsum.clone(), wsum_len);
                collab_zero_accum::launch_unchecked(
                    &self.client,
                    CubeCount::new_1d(groups),
                    CubeDim::new_1d(FLAT_THREADS),
                    accum_arg,
                    wsum_arg,
                    slot * pixels,
                    pixels,
                    channels,
                    total_threads,
                );
            }
        }

        self.zeroed_regions.fill(false);
        self.region_clears += count;
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors CollabInputs handles for the CubeCL dispatch"
    )]
    fn dispatch_collab<S: Float>(
        &self,
        centre_slot: u32,
        search_ring: Handle,
        search_len: usize,
        mv_buf: &Handle,
        conf_buf: &Handle,
        slots_buf: &Handle,
        derived_buf: &Handle,
    ) {
        let config = &self.config;
        let neighbours = config.neighbours();
        let mv_len = (neighbours * config.mv_stride) as usize;
        let conf_len = (neighbours * config.conf_stride) as usize;
        let refs_x = refs_along(config.width);
        let refs_y = refs_along(config.height);
        let refs = ref_count(config.width, config.height);
        let total_frames = config.total_frames() as usize;
        let accum_len = config.ring_len();
        let wsum_len = config.pixels() as usize * total_frames;
        let colour = ColourGainInputs::unread(&self.placeholder);

        let inputs = CollabInputs {
            ring: self.ring.clone(),
            ring_len: config.ring_len(),
            search_ring,
            search_len,
            mv_field: mv_buf.clone(),
            mv_len: mv_len.max(1),
            confidence: conf_buf.clone(),
            conf_len: conf_len.max(1),
            neighbour_slots: slots_buf.clone(),
            neighbour_slots_len: neighbours as usize,
            noise: derived_buf.clone(),
            colour_gains: colour.gains,
            colour_gains_len: colour.gains_len,
            colour_means: colour.means,
            colour_means_len: colour.means_len,
            noise_map: self.noise_map_placeholder.clone(),
            noise_map_len: cell_map_len(config.width, config.height),
            dct_profile: self.dct_profile.clone(),
            kaiser: self.kaiser.clone(),
            grain_autocov: self.grain_table.clone(),
        };
        let values = CollabValues {
            centre_slot,
            c_min: config.c_min,
            lambda_ht: config.lambda_ht,
            accum_scale: config.accum_scale,
            pool_ratio: config.pool_ratio,
            colour_scale: colour.scale,
            colour_on: false,
        };
        let shape = CollabShape {
            f16_search: config.f16_search,
            radius: config.temporal_radius,
            grid_frames: config.grid_frames(),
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
            refs_x,
            refs_y,
            pooled: config.pooled,
            grain_matching: config.grain_matching,
            uniform_walk_only: false,
        };
        let outputs = CollabOutputs {
            accum: self.accum.clone(),
            wsum: self.wsum.clone(),
            group_weight: self.group_weight.clone(),
            accum_len,
            wsum_len,
            refs,
        };

        if let Some(members) = self.members.as_ref() {
            let search_outputs = SearchOutputs {
                members: members.clone(),
                refs,
            };
            let search_site = CollabSearchSite::<S> {
                client: self.client.clone(),
                inputs: inputs.clone(),
                values,
                shape,
                outputs: search_outputs.clone(),
                search: PhantomData,
            };
            let filter_site = CollabFilterSite {
                client: self.client.clone(),
                inputs,
                members: members.clone(),
                values,
                shape,
                outputs: outputs.clone(),
            };
            search_site.launch(SearchVariant(CollabVariant::BASELINE), &search_outputs);
            filter_site.launch(FilterCandidate::Groups8, &outputs);
            return;
        }

        let site = CollabSite::<S> {
            client: self.client.clone(),
            inputs,
            values,
            shape,
            outputs: outputs.clone(),
            search: PhantomData,
        };
        site.launch(CollabVariant::BASELINE, &outputs);
    }

    fn keep_pass_grain(
        &mut self,
        inputs: &PassFrameInputs,
        mv_buf: &Handle,
        conf_buf: &Handle,
        history: &ReadingHistory,
        next_neighbour: Option<u32>,
    ) {
        let Some(grain) = self.grain.as_mut() else {
            return;
        };

        let geometry = self.config.grain_geometry();
        let blocks = geometry.blocks_x * geometry.blocks_y;
        let ring_frames = geometry.ring_frames as usize;
        let centre_slot = inputs.centre_slot;

        if let Some(neighbour) = next_neighbour {
            let grid = blocks.div_ceil(FLAT_THREADS);
            let mv_len = (self.config.neighbours() * self.config.mv_stride) as usize;
            let conf_len = (self.config.neighbours() * self.config.conf_stride) as usize;
            let saved_mv_len = ring_frames * blocks as usize * 2;
            let saved_conf_len = ring_frames * blocks as usize;

            unsafe {
                grain_save_vectors::launch_unchecked(
                    &self.client,
                    CubeCount::new_1d(grid),
                    CubeDim::new_1d(FLAT_THREADS),
                    BufferArg::from_raw_parts(mv_buf.clone(), mv_len),
                    BufferArg::from_raw_parts(conf_buf.clone(), conf_len),
                    BufferArg::from_raw_parts(grain.saved_mv.clone(), saved_mv_len),
                    BufferArg::from_raw_parts(grain.saved_conf.clone(), saved_conf_len),
                    neighbour * self.config.mv_stride,
                    neighbour * self.config.conf_stride,
                    centre_slot,
                    blocks,
                    grid * FLAT_THREADS,
                );
            }
            grain.saved_valid[centre_slot as usize] = true;
        } else {
            grain.saved_valid[centre_slot as usize] = false;
        }

        let words = READING_AVDS_WORDS as usize;
        let reading_words = READING_WORDS as usize;
        let capacity = history.capacity();
        let history_slot = (inputs.centre_frame % capacity) as usize;
        copy_cubecl_words(
            &self.client,
            history.records(),
            capacity as usize * reading_words,
            history_slot * reading_words,
            &grain.snapshot_staging,
            ring_frames * words,
            centre_slot as usize * words,
            words,
        );
    }

    fn finish_region(&mut self, region_slot: u32, next_slot: u32) {
        let pixels = self.config.pixels();
        let channels = self.config.channels;
        let frame_len = self.config.frame_len();
        let total_frames = self.config.total_frames() as usize;
        let accum_len = self.config.ring_len();
        let wsum_len = pixels as usize * total_frames;

        let output_slot = self.next_output_slot;
        self.next_output_slot = (output_slot + 1) % 2;

        let cubes_x = self.config.width.div_ceil(BLOCK_X);
        let cubes_y = self.config.height.div_ceil(BLOCK_Y);
        let zero_groups = (frame_len as u32).div_ceil(FLAT_THREADS).min(MAX_GRID_1D);

        unsafe {
            collab_normalise::launch_unchecked(
                &self.client,
                CubeCount::new_2d(cubes_x, cubes_y),
                CubeDim::new_2d(BLOCK_X, BLOCK_Y),
                channels as usize,
                BufferArg::from_raw_parts(self.accum.clone(), accum_len),
                BufferArg::from_raw_parts(self.wsum.clone(), wsum_len),
                BufferArg::from_raw_parts(self.kaiser.clone(), PATCH_SIZE as usize),
                BufferArg::from_raw_parts(self.outputs[output_slot].clone(), frame_len),
                region_slot * pixels,
                self.config.width,
                self.config.height,
                channels,
            );

            collab_zero_accum::launch_unchecked(
                &self.client,
                CubeCount::new_1d(zero_groups),
                CubeDim::new_1d(FLAT_THREADS),
                BufferArg::from_raw_parts(self.accum.clone(), accum_len),
                BufferArg::from_raw_parts(self.wsum.clone(), wsum_len),
                region_slot * pixels,
                pixels,
                channels,
                zero_groups * FLAT_THREADS,
            );
        }

        self.zeroed_regions[region_slot as usize] = true;
        self.last_completed = Some(output_slot);

        self.measure_grain(region_slot, next_slot, output_slot);
    }

    fn measure_grain(&mut self, region_slot: u32, next_slot: u32, output_slot: usize) {
        let Some(grain) = self.grain.as_mut() else {
            return;
        };

        let geometry = self.config.grain_geometry();
        let planes = self.config.measured_plane_count();
        let record_len = self.config.measured_planes().frame_record_len();
        let hist_len = planes * FRAME_HIST_LEN;
        let autocov_len = planes * GROUPED_AUTOCOV_LEN;

        grain.hist = zeroed_words(&self.client, hist_len);
        grain.autocov = zeroed_words(&self.client, autocov_len);
        grain.frame_record = zeroed_words(&self.client, record_len);

        let cells_x = geometry.width / CELL;
        let cells_y = geometry.height / CELL;
        let cells = cells_x * cells_y;
        let blocks = (geometry.blocks_x * geometry.blocks_y) as usize;
        let saved_mv_len = geometry.ring_frames as usize * blocks * 2;
        let saved_conf_len = geometry.ring_frames as usize * blocks;
        let partials_len = (cells as usize * PARTIAL_LEN).max(1);
        let has_source = grain.saved_valid[region_slot as usize];
        let next_or_own_slot = if has_source { next_slot } else { region_slot };

        let plans: Vec<GpuTablePlan> = table_plans(self.config.measured_planes());
        for (plane_index, plan) in plans.iter().enumerate() {
            let hist_offset = (plane_index * FRAME_HIST_LEN) as u32;
            let record_offset = (plane_index * GROUPED_AUTOCOV_LEN) as u32;
            unsafe {
                grain_measure::launch_unchecked(
                    &self.client,
                    CubeCount::new_2d(cells_x, cells_y),
                    CubeDim::new_2d(CELL, CELL),
                    geometry.channels as usize,
                    BufferArg::from_raw_parts(self.ring.clone(), self.config.ring_len()),
                    BufferArg::from_raw_parts(self.outputs[output_slot].clone(), self.config.frame_len()),
                    BufferArg::from_raw_parts(grain.saved_mv.clone(), saved_mv_len),
                    BufferArg::from_raw_parts(grain.saved_conf.clone(), saved_conf_len),
                    BufferArg::from_raw_parts(grain.edges.clone(), EDGES_LEN),
                    BufferArg::from_raw_parts(grain.means_placeholder.clone(), 1),
                    BufferArg::from_raw_parts(grain.hist.clone(), hist_len),
                    BufferArg::from_raw_parts(grain.partials.clone(), partials_len),
                    region_slot,
                    next_or_own_slot,
                    region_slot,
                    u32::from(has_source),
                    0u32,
                    hist_offset,
                    geometry.width,
                    geometry.height,
                    geometry.channels,
                    geometry.blocks_x,
                    geometry.blocks_y,
                    geometry.step,
                    plan.channel,
                    plan.luma_band,
                    plan.means_blocks_x,
                );

                grain_reduce_partials::launch_unchecked(
                    &self.client,
                    CubeCount::new_1d(AUTOCOV_LEN as u32),
                    CubeDim::new_1d(REDUCE_THREADS),
                    BufferArg::from_raw_parts(grain.partials.clone(), partials_len),
                    BufferArg::from_raw_parts(grain.autocov.clone(), autocov_len),
                    record_offset,
                    cells,
                );
            }
        }

        let history_len = persistence_history_len(geometry.width, geometry.height) as usize;
        let persist_block_count = persist_blocks(geometry.width, geometry.height);
        for channel in &grain.persist_channels {
            let plan = channel.plan;
            let earlier = grain.frames_measured.min(plan.lags);
            let channel_partials_len =
                persistence_partials_len(geometry.width, geometry.height, plan.lags as usize) as usize;

            unsafe {
                grain_project::launch_unchecked(
                    &self.client,
                    CubeCount::new_2d(cells_x, cells_y),
                    CubeDim::new_2d(CELL, CELL),
                    geometry.channels as usize,
                    BufferArg::from_raw_parts(self.ring.clone(), self.config.ring_len()),
                    BufferArg::from_raw_parts(self.outputs[output_slot].clone(), self.config.frame_len()),
                    BufferArg::from_raw_parts(grain.patterns.clone(), PATTERN_WORDS_LEN),
                    BufferArg::from_raw_parts(channel.history.clone(), history_len),
                    region_slot,
                    grain.history_slot,
                    geometry.width,
                    geometry.height,
                    geometry.channels,
                    plan.channel,
                    plan.luma_band,
                );
            }

            if earlier > 0 {
                unsafe {
                    grain_persist::launch_unchecked(
                        &self.client,
                        CubeCount::new_2d(persist_block_count, earlier),
                        CubeDim::new_1d(PERSIST_THREADS),
                        BufferArg::from_raw_parts(channel.history.clone(), history_len),
                        BufferArg::from_raw_parts(channel.partials.clone(), channel_partials_len),
                        grain.history_slot,
                        cells,
                        persist_block_count,
                    );

                    grain_persist_reduce::launch_unchecked(
                        &self.client,
                        CubeCount::new_1d(earlier),
                        CubeDim::new_1d(REDUCE_THREADS),
                        BufferArg::from_raw_parts(channel.partials.clone(), channel_partials_len),
                        BufferArg::from_raw_parts(grain.frame_record.clone(), record_len),
                        plan.record_offset,
                        persist_block_count,
                    );
                }
            }
        }

        let words = READING_AVDS_WORDS as usize;
        copy_cubecl_words(
            &self.client,
            &grain.snapshot_staging,
            geometry.ring_frames as usize * words,
            region_slot as usize * words,
            &grain.snapshot_chunk,
            words,
            0,
            words,
        );

        grain.frames_measured += 1;
        grain.history_slot = (grain.history_slot + 1) % HISTORY_FRAMES;
    }
}

impl StreamTwin for CubeclCollabPass {
    fn push(&mut self, frame: &[f32]) -> Result<(), anyhow::Error> {
        self.ingest_frame(frame);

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
                self.run_one_pass(head, clear, Some(centre as u32));
                clear = PassClear::Nothing;
            }
        }

        let middle = step
            .middle_pass
            .as_ref()
            .expect("the ring is full whenever a middle pass runs");
        self.run_one_pass(middle, clear, Some(radius));

        if self.passes_run <= radius {
            return Ok(());
        }

        let total = self.config.total_frames();
        let region_slot = (middle.centre_slot + total - radius) % total;
        let next_slot = (region_slot + 1) % total;
        self.finish_region(region_slot, next_slot);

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
        let readback = self.read_pass_output();
        pack_readback(&self.config, &readback)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors CubeCL gpu_copy source and destination buffer slices"
)]
fn copy_cubecl_words(
    client: &Client,
    src: &Handle,
    src_len: usize,
    src_offset: usize,
    dst: &Handle,
    dst_len: usize,
    dst_offset: usize,
    len: usize,
) {
    let groups = (len as u32).div_ceil(BLOCK_1D).min(MAX_GRID_1D);
    let total_threads = groups * BLOCK_1D;

    unsafe {
        gpu_copy::launch_unchecked(
            client,
            CubeCount::new_1d(groups),
            CubeDim::new_1d(BLOCK_1D),
            BufferArg::from_raw_parts(src.clone(), src_len),
            BufferArg::from_raw_parts(dst.clone(), dst_len),
            src_offset as u32,
            dst_offset as u32,
            len as u32,
            total_threads,
        );
    }
}
