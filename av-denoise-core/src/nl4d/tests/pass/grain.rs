use super::twin::PassConfig;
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
use crate::nl4d::grain::kernels::{
    GrainFrame,
    PassFields,
    SavedVectors,
    TableBuffers,
    TablePlan,
    run_grain_measure_plan,
    run_grain_save_vectors,
};
use crate::nl4d::grain::persistence::{
    PersistChannel,
    PersistPlan,
    PersistTarget,
    ProjectFrame,
    run_grain_persistence,
};
use crate::nl4d::grain::{
    MeasuredPlanes,
    bucket_edges,
    pattern_words,
    persistence_history_len,
    persistence_partials_len,
};
use crate::noise::history::ReadingHistory;
use crate::noise::{READING_AVDS_WORDS, READING_WORDS};

/// Counts in one plane's histograms of one frame, source grain and then one-frame grain.
pub(super) const FRAME_HIST_LEN: usize = 2 * HIST_LEN;

/// Typed readback from one push of either pass twin.
pub(super) struct PassReadback {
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

/// One channel's persistence buffers.
struct PersistChannelBufs {
    /// Channel persistence plan.
    plan: PersistPlan,
    /// Projection and flat-flag history ring.
    history: GpuBuffer,
    /// Per-block lag partials.
    partials: GpuBuffer,
}

/// Per-pass inputs needed to save grain vectors and noise snapshots.
pub(super) struct PassGrainInputs<'a> {
    pub centre_slot: u32,
    pub centre_frame: u32,
    pub mv_buf: &'a GpuBuffer,
    pub conf_buf: &'a GpuBuffer,
    pub history: &'a ReadingHistory,
    pub next_neighbour: Option<u32>,
}

/// Grain export buffers held by [super::twin::CollabPass].
pub(super) struct GrainState {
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
    persist_channels: Vec<PersistChannelBufs>,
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

impl GrainState {
    pub(super) fn new(client: &GpuClient, config: &PassConfig) -> Result<Self, GpuError> {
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
            persist_channels.push(PersistChannelBufs {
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

    pub(super) fn reset_stream(&mut self) {
        self.saved_valid.fill(false);
        self.frames_measured = 0;
        self.history_slot = 0;
    }

    /// Saves the pass's vectors to the next frame and copies its noise snapshot into staging.
    pub(super) fn keep_pass_grain(
        &mut self,
        client: &GpuClient,
        config: &PassConfig,
        inputs: &PassGrainInputs<'_>,
    ) -> Result<(), GpuError> {
        let centre_slot = inputs.centre_slot;
        if let Some(neighbour) = inputs.next_neighbour {
            let geometry = config.grain_geometry();
            let fields = PassFields {
                mv_field: inputs.mv_buf,
                confidence: inputs.conf_buf,
                mv_stride: config.mv_stride,
                conf_stride: config.conf_stride,
                neighbours: config.neighbours(),
            };
            let saved = SavedVectors {
                saved_mv: &self.saved_mv,
                saved_conf: &self.saved_conf,
            };
            run_grain_save_vectors(client, &geometry, &fields, &saved, centre_slot, neighbour)?;
            self.saved_valid[centre_slot as usize] = true;
        } else {
            self.saved_valid[centre_slot as usize] = false;
        }

        let words = u64::from(READING_AVDS_WORDS);
        let copy_bytes = words * WORD_BYTES;
        let history_slot = inputs.history.slot_of(inputs.centre_frame);
        let src_offset = u64::from(history_slot * READING_WORDS) * WORD_BYTES;
        let dst_offset = u64::from(centre_slot * READING_AVDS_WORDS) * WORD_BYTES;
        let source = inputs.history.records().range(src_offset, copy_bytes);
        let target = self.snapshot_staging.range(dst_offset, copy_bytes);

        client.copy_range(source, target)
    }

    /// Runs `grain_measure`, `grain_reduce_partials`, `grain_project`, `grain_persist`,
    /// `grain_persist_reduce` and the noise snapshot copy for the completed region.
    pub(super) fn measure_grain(
        &mut self,
        client: &GpuClient,
        config: &PassConfig,
        ring: &GpuBuffer,
        output: &GpuBuffer,
        region_slot: u32,
        next_slot: u32,
    ) -> Result<(), GpuError> {
        let geometry = config.grain_geometry();
        let planes = config.measured_plane_count();
        let record_len = config.measured_planes().frame_record_len();

        let hist_zeros = vec![0i32; planes * FRAME_HIST_LEN];
        let autocov_zeros = vec![0.0f32; planes * GROUPED_AUTOCOV_LEN];
        let record_zeros = vec![0.0f32; record_len];
        let hist_src = client.upload(&hist_zeros)?;
        let autocov_src = client.upload(&autocov_zeros)?;
        let record_src = client.upload(&record_zeros)?;
        client.copy_range(hist_src.whole(), self.hist.whole())?;
        client.copy_range(autocov_src.whole(), self.autocov.whole())?;
        client.copy_range(record_src.whole(), self.frame_record.whole())?;

        let has_source = self.saved_valid[region_slot as usize];
        let next_or_own_slot = if has_source { next_slot } else { region_slot };
        let table_plans = table_plans(config.measured_planes());
        let grain_frame = GrainFrame {
            input: ring,
            output,
            frame_slot: region_slot,
            next_or_own_slot,
            has_source,
            luma_means: None,
        };
        let buffers = TableBuffers {
            saved: SavedVectors {
                saved_mv: &self.saved_mv,
                saved_conf: &self.saved_conf,
            },
            edges: &self.edges,
            partials: &self.partials,
            hist: &self.hist,
            autocov: &self.autocov,
        };

        for (plane_index, plan) in table_plans.iter().enumerate() {
            run_grain_measure_plan(
                client,
                &geometry,
                &grain_frame,
                plan,
                &buffers,
                plane_index as u32,
            )?;
        }

        let project_frame = ProjectFrame {
            input: ring,
            output,
            frame_slot: region_slot,
        };
        let target = PersistTarget {
            frame_record: self.frame_record.whole(),
            record_offset: 0,
            history_slot: self.history_slot,
            frames_in_stream: self.frames_measured,
        };
        for channel in &self.persist_channels {
            let persist_channel = PersistChannel {
                plan: channel.plan,
                history: &channel.history,
                partials: &channel.partials,
            };
            run_grain_persistence(
                client,
                &geometry,
                &project_frame,
                &persist_channel,
                &self.patterns,
                &target,
            )?;
        }

        let copy_bytes = u64::from(READING_AVDS_WORDS) * WORD_BYTES;
        let src_offset = u64::from(region_slot * READING_AVDS_WORDS) * WORD_BYTES;
        let source = self.snapshot_staging.range(src_offset, copy_bytes);
        client.copy_range(source, self.snapshot_chunk.whole())?;

        self.frames_measured += 1;
        self.history_slot = (self.history_slot + 1) % HISTORY_FRAMES;

        Ok(())
    }

    /// Reads the grain buffers produced by the last push.
    pub(super) fn read_output(
        &self,
        client: &GpuClient,
        output: Option<Vec<f32>>,
        has_completed: bool,
    ) -> Result<PassReadback, GpuError> {
        let saved_mv = client.read(&self.saved_mv)?;
        let saved_conf = client.read(&self.saved_conf)?;
        if !has_completed {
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

        let grain_hist = client.read(&self.hist)?;
        let grain_autocov = client.read(&self.autocov)?;
        let grain_persist = client.read(&self.frame_record)?;
        let noise_snapshot = client.read(&self.snapshot_chunk)?;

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
}

/// Table measurement plans matching [MeasuredPlanes].
fn table_plans(planes: MeasuredPlanes) -> Vec<TablePlan> {
    match planes {
        MeasuredPlanes::Luma => {
            let luma = TablePlan {
                channel: 0,
                luma_band: true,
                means_blocks_x: 0,
            };
            vec![luma]
        },
        MeasuredPlanes::Chroma => {
            let plans = (0..CHROMA_PLANES).map(|plane| TablePlan {
                channel: plane as u32,
                luma_band: false,
                means_blocks_x: 0,
            });
            plans.collect()
        },
    }
}

/// Persistence plans matching [MeasuredPlanes].
fn persist_plans(planes: MeasuredPlanes) -> Vec<PersistPlan> {
    match planes {
        MeasuredPlanes::Luma => {
            let luma = PersistPlan {
                channel: 0,
                lags: PERSISTENCE_LAGS as u32,
                luma_band: true,
                record_offset: 0,
            };
            vec![luma]
        },
        MeasuredPlanes::Chroma => {
            let plans = (0..CHROMA_PLANES).map(|plane| PersistPlan {
                channel: plane as u32,
                lags: CHROMA_LAGS as u32,
                luma_band: false,
                record_offset: (plane * CHROMA_LAGS * LAG_RECORD_LEN) as u32,
            });
            plans.collect()
        },
    }
}

/// Packs a [PassReadback] into raw words in a fixed layout for [crate::gpu::tests::stream::StreamTwin::read].
pub(super) fn pack_readback(config: &PassConfig, readback: &PassReadback) -> Vec<u32> {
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
