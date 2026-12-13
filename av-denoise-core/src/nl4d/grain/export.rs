use super::consts::{
    CELL,
    CHROMA_LAGS,
    CHROMA_PLANES,
    CHUNK_FRAMES,
    FRAME_TABLE_LEN,
    GROUPED_AUTOCOV_LEN,
    HIST_LEN,
    HISTORY_ENTRY_LEN,
    HISTORY_FRAMES,
    LAG_RECORD_LEN,
    PARTIAL_LEN,
    PATTERNS,
    PERSISTENCE_LAGS,
    PROJECTIONS,
    STD_BUCKETS,
    STD_MAX,
    STD_MIN,
};
use super::kernels::{
    GrainFrame,
    PassFields,
    SavedVectors,
    TableBuffers,
    TablePlan,
    run_grain_measure_plan,
    run_grain_save_vectors,
};
use super::persistence::{
    PersistChannel,
    PersistPlan,
    PersistTarget,
    ProjectFrame,
    persist_blocks,
    run_grain_persistence,
};
use super::snapshot::{GpuSnapshotChunk, GpuSnapshotMeasure, PassSources};
use super::{GrainChunk, GrainGeometry, GrainParts, MeasuredPlanes};
use crate::collab::geometry::cell_map_len;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::nlmeans::zero::zero_words;
use crate::noise::TEMPORAL_NOISE_BLOCK;
use crate::noise::colour_blocks::ColourSource;

/// Counts in one plane's histograms of one frame, source grain and then one-frame grain.
const FRAME_HIST_LEN: usize = 2 * HIST_LEN;

/// Counts in one plane's histograms of one chunk, one slot per frame.
const CHUNK_HIST_LEN: usize = CHUNK_FRAMES as usize * FRAME_HIST_LEN;

/// Values in one plane's grouped records of one chunk, one slot per frame.
const CHUNK_AUTOCOV_LEN: usize = CHUNK_FRAMES as usize * GROUPED_AUTOCOV_LEN;

/// The device buffers one pass handed the collaborative kernel, kept for grain and snapshot reads.
pub(crate) struct LastFields {
    /// Ring slot of the pass's centre frame.
    #[cfg(test)]
    pub centre_slot: u32,
    pub mv_field: GpuBuffer,
    pub confidence: GpuBuffer,
    pub mv_stride: u32,
    pub conf_stride: u32,
    pub neighbours: u32,
}

/// One completed frame's buffers and ring positions.
struct GpuCompletedFrame<'a> {
    input: &'a GpuBuffer,
    outputs: &'a [GpuBuffer; 2],
    frame_slot: u32,
    /// Ring slot of the next real frame, or `None` for a stream's last frame.
    next_slot: Option<u32>,
    output_slot: usize,
    /// Frame index in its stream.
    stream_frame: u32,
}

/// One chunk's table histograms and autocovariance, one slot per plane of each frame.
#[derive(Clone)]
struct GpuTableChunk {
    hist: GpuBuffer,
    autocov: GpuBuffer,
    planes: usize,
}

#[derive(Clone)]
struct GpuChunkBuffers {
    table: GpuTableChunk,
    /// Each frame's persistence sums.
    frame_record: GpuBuffer,
    /// Each frame's noise reading and colour fit, each present when kept.
    snapshots: GpuSnapshotChunk,
    frames: u32,
}

/// Values in one frame of each of a chunk's per-frame buffers.
struct FrameLens {
    record: usize,
    noise: usize,
    colour: usize,
    noise_map: usize,
}

/// Computes the geometric std bucket edges, one more than the bucket count.
fn bucket_edges() -> [f32; STD_BUCKETS + 1] {
    let ratio = (STD_MAX as f64) / (STD_MIN as f64);
    let mut edges = [0.0f32; STD_BUCKETS + 1];
    for (index, edge) in edges.iter_mut().enumerate() {
        let fraction = index as f64 / STD_BUCKETS as f64;
        *edge = (STD_MIN as f64 * ratio.powf(fraction)) as f32;
    }

    edges
}

/// Splits the projection patterns into 32-bit words, low word first.
fn pattern_words() -> Vec<u32> {
    let mut words = Vec::with_capacity(2 * PROJECTIONS);
    for pattern in PATTERNS {
        let low_word = pattern as u32;
        let high_word = (pattern >> 32) as u32;
        words.push(low_word);
        words.push(high_word);
    }

    words
}

fn geometry_blocks(geometry: &GrainGeometry) -> u32 {
    geometry.blocks_x * geometry.blocks_y
}

fn geometry_cells(geometry: &GrainGeometry) -> u64 {
    u64::from(geometry.width / CELL) * u64::from(geometry.height / CELL)
}

fn geometry_means_blocks_x(geometry: &GrainGeometry) -> u32 {
    geometry.width.div_ceil(TEMPORAL_NOISE_BLOCK)
}

fn table_plans_for(planes: MeasuredPlanes, geometry: &GrainGeometry) -> Vec<TablePlan> {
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
            let means_blocks_x = geometry_means_blocks_x(geometry);
            let plans = (0..CHROMA_PLANES).map(|plane| TablePlan {
                channel: plane as u32,
                luma_band: false,
                means_blocks_x,
            });
            plans.collect()
        },
    }
}

fn persist_plans_for(planes: MeasuredPlanes) -> Vec<PersistPlan> {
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

/// The grain table measurement state on the GPU.
struct GpuTableMeasure {
    /// One plan per measured plane, in table order.
    plans: Vec<TablePlan>,
    /// Each frame's vectors to the next frame, keyed by physical ring slot.
    saved_mv: GpuBuffer,
    /// Confidence of each saved vector, keyed by physical ring slot.
    saved_conf: GpuBuffer,
    /// Whether each ring entry holds vectors to a real next frame.
    saved_valid: Vec<bool>,
    edges: GpuBuffer,
    partials: GpuBuffer,
    /// Colour block means chroma cells bin by, present once the colour model measures them.
    luma_means: Option<ColourSource>,
    /// How many measured frames had a saved entry to their next frame.
    #[cfg(test)]
    measured_with_entry: u32,
}

impl GpuTableMeasure {
    fn new(client: &GpuClient, geometry: &GrainGeometry, planes: MeasuredPlanes) -> Result<Self, GpuError> {
        let plans = table_plans_for(planes, geometry);
        let edges_host = bucket_edges();
        let blocks = geometry_blocks(geometry) as usize;
        let ring_frames = geometry.ring_frames as usize;
        let saved_mv_words = (ring_frames * blocks * 2).max(1) as u64;
        let saved_conf_words = (ring_frames * blocks).max(1) as u64;

        let saved_mv = client.alloc(saved_mv_words * WORD_BYTES)?;
        zero_words(client, saved_mv.whole())?;
        let saved_conf = client.alloc(saved_conf_words * WORD_BYTES)?;
        zero_words(client, saved_conf.whole())?;
        let edges = client.upload(&edges_host)?;

        let partials_words = (geometry_cells(geometry) * PARTIAL_LEN as u64).max(1);
        let partials = client.alloc(partials_words * WORD_BYTES)?;

        Ok(Self {
            plans,
            saved_mv,
            saved_conf,
            saved_valid: vec![false; ring_frames],
            edges,
            partials,
            luma_means: None,
            #[cfg(test)]
            measured_with_entry: 0,
        })
    }

    fn save_vectors(
        &mut self,
        client: &GpuClient,
        geometry: &GrainGeometry,
        fields: &LastFields,
        centre_slot: u32,
        next_neighbour: Option<u32>,
    ) -> Result<(), GpuError> {
        let Some(neighbour) = next_neighbour else {
            self.saved_valid[centre_slot as usize] = false;
            return Ok(());
        };

        let pass_fields = PassFields {
            mv_field: &fields.mv_field,
            confidence: &fields.confidence,
            mv_stride: fields.mv_stride,
            conf_stride: fields.conf_stride,
            neighbours: fields.neighbours,
        };
        let saved = SavedVectors {
            saved_mv: &self.saved_mv,
            saved_conf: &self.saved_conf,
        };

        run_grain_save_vectors(client, geometry, &pass_fields, &saved, centre_slot, neighbour)?;
        self.saved_valid[centre_slot as usize] = true;

        Ok(())
    }

    fn measure(
        &mut self,
        client: &GpuClient,
        geometry: &GrainGeometry,
        frame: &GpuCompletedFrame<'_>,
        chunk: &GpuTableChunk,
        chunk_frames: u32,
    ) -> Result<(), GpuError> {
        let frame_slot = frame.frame_slot;
        let has_source = frame.next_slot.is_some() && self.saved_valid[frame_slot as usize];

        #[cfg(test)]
        if self.saved_valid[frame_slot as usize] {
            self.measured_with_entry += 1;
        }

        let next_or_own_slot = frame.next_slot.unwrap_or(frame_slot);
        let source = self.luma_means.as_ref();
        let luma_means = source.and_then(|source| source.held(frame.stream_frame));
        let output = &frame.outputs[frame.output_slot];

        let grain_frame = GrainFrame {
            input: frame.input,
            output,
            frame_slot,
            next_or_own_slot,
            has_source,
            luma_means: luma_means.as_ref(),
        };
        let buffers = TableBuffers {
            saved: SavedVectors {
                saved_mv: &self.saved_mv,
                saved_conf: &self.saved_conf,
            },
            edges: &self.edges,
            partials: &self.partials,
            hist: &chunk.hist,
            autocov: &chunk.autocov,
        };

        let planes = self.plans.len() as u32;
        for (plane, plan) in self.plans.iter().enumerate() {
            let frame_plane = chunk_frames * planes + plane as u32;
            run_grain_measure_plan(client, geometry, &grain_frame, plan, &buffers, frame_plane)?;
        }

        Ok(())
    }

    fn reset_stream(&mut self) {
        self.saved_valid.fill(false);
    }

    fn open_chunk(&self, client: &GpuClient) -> Result<GpuTableChunk, GpuError> {
        let planes = self.plans.len();
        let hist_bytes = (planes * CHUNK_HIST_LEN) as u64 * WORD_BYTES;
        let autocov_bytes = (planes * CHUNK_AUTOCOV_LEN) as u64 * WORD_BYTES;

        let hist = client.alloc(hist_bytes)?;
        zero_words(client, hist.whole())?;
        let autocov = client.alloc(autocov_bytes)?;
        zero_words(client, autocov.whole())?;

        Ok(GpuTableChunk {
            hist,
            autocov,
            planes,
        })
    }
}

/// One channel's persistence buffers.
struct PersistChannelState {
    plan: PersistPlan,
    history: GpuBuffer,
    partials: GpuBuffer,
}

impl PersistChannelState {
    fn new(client: &GpuClient, geometry: &GrainGeometry, plan: PersistPlan) -> Result<Self, GpuError> {
        let cells = geometry_cells(geometry);
        let history_words = (cells * u64::from(HISTORY_FRAMES) * HISTORY_ENTRY_LEN as u64).max(1);
        let blocks = u64::from(persist_blocks(geometry.width, geometry.height));
        let partials_words = (blocks * u64::from(plan.lags) * LAG_RECORD_LEN as u64).max(1);

        let history = client.alloc(history_words * WORD_BYTES)?;
        let partials = client.alloc(partials_words * WORD_BYTES)?;

        Ok(Self {
            plan,
            history,
            partials,
        })
    }
}

/// The grain persistence measurement state on the GPU.
struct GpuPersistenceMeasure {
    patterns: GpuBuffer,
    channels: Vec<PersistChannelState>,
    frame_record_len: usize,
    frames_in_stream: u32,
}

impl GpuPersistenceMeasure {
    fn new(client: &GpuClient, geometry: &GrainGeometry, planes: MeasuredPlanes) -> Result<Self, GpuError> {
        let words = pattern_words();
        let patterns = client.upload(&words)?;
        let plans = persist_plans_for(planes);

        let mut channels = Vec::with_capacity(plans.len());
        for plan in plans {
            let state = PersistChannelState::new(client, geometry, plan)?;
            channels.push(state);
        }

        Ok(Self {
            patterns,
            channels,
            frame_record_len: planes.frame_record_len(),
            frames_in_stream: 0,
        })
    }

    fn frame_record_len(&self) -> usize {
        self.frame_record_len
    }

    fn chunk_record_len(&self) -> usize {
        CHUNK_FRAMES as usize * self.frame_record_len
    }

    fn measure(
        &mut self,
        client: &GpuClient,
        geometry: &GrainGeometry,
        frame: &GpuCompletedFrame<'_>,
        frame_record: &GpuBuffer,
        chunk_frames: u32,
    ) -> Result<(), GpuError> {
        let output = &frame.outputs[frame.output_slot];
        let project_frame = ProjectFrame {
            input: frame.input,
            output,
            frame_slot: frame.frame_slot,
        };
        let record_offset = chunk_frames * self.frame_record_len as u32;
        let target = PersistTarget {
            frame_record: frame_record.whole(),
            record_offset,
            history_slot: self.frames_in_stream % HISTORY_FRAMES,
            frames_in_stream: self.frames_in_stream,
        };

        for channel_state in &self.channels {
            let channel = PersistChannel {
                plan: channel_state.plan,
                history: &channel_state.history,
                partials: &channel_state.partials,
            };
            run_grain_persistence(
                client,
                geometry,
                &project_frame,
                &channel,
                &self.patterns,
                &target,
            )?;
        }

        self.frames_in_stream += 1;
        Ok(())
    }

    fn reset_stream(&mut self) {
        self.frames_in_stream = 0;
    }

    fn open_chunk(&self, client: &GpuClient) -> Result<GpuBuffer, GpuError> {
        let record_bytes = self.chunk_record_len() as u64 * WORD_BYTES;
        let record = client.alloc(record_bytes)?;
        zero_words(client, record.whole())?;

        Ok(record)
    }
}

/// The rust-gpu grain measurement state of one collaborative denoiser.
pub(crate) struct GrainExport {
    geometry: GrainGeometry,
    table: GpuTableMeasure,
    persistence: GpuPersistenceMeasure,
    snapshots: GpuSnapshotMeasure,
    chunks: Vec<GpuChunkBuffers>,
    chunk_open: bool,
}

impl GrainExport {
    pub(crate) fn new(
        client: &GpuClient,
        geometry: GrainGeometry,
        parts: GrainParts,
    ) -> Result<Self, GpuError> {
        let table = GpuTableMeasure::new(client, &geometry, parts.planes)?;
        let persistence = GpuPersistenceMeasure::new(client, &geometry, parts.planes)?;
        let scene_map_len = parts.scene.then(|| cell_map_len(geometry.width, geometry.height));
        let snapshots = GpuSnapshotMeasure::new(client, geometry.ring_frames, parts.noise, scene_map_len)?;

        Ok(Self {
            geometry,
            table,
            persistence,
            snapshots,
            chunks: Vec::new(),
            chunk_open: false,
        })
    }

    /// Keeps each frame's colour fit of `planes` planes from the next pass on.
    pub(crate) fn keep_colour(&mut self, client: &GpuClient, planes: u32) -> Result<(), GpuError> {
        self.snapshots.keep_colour(client, planes)
    }

    /// Bins each chroma frame's one-frame cells by the luma of its colour blocks in `source`.
    pub(crate) fn keep_luma_means(&mut self, source: ColourSource) {
        self.table.luma_means = Some(source);
    }

    /// Copies what a pass filtered its centre frame with into the frame's ring slot `centre_slot`.
    pub(crate) fn keep_snapshots(
        &self,
        client: &GpuClient,
        sources: &PassSources<'_>,
        centre_slot: u32,
    ) -> Result<(), GpuError> {
        self.snapshots.keep(client, sources, centre_slot)
    }

    /// Saves the centre frame's vectors to the next frame, or marks the entry empty.
    pub(crate) fn save_vectors(
        &mut self,
        client: &GpuClient,
        fields: &LastFields,
        centre_slot: u32,
        next_neighbour: Option<u32>,
    ) -> Result<(), GpuError> {
        self.table
            .save_vectors(client, &self.geometry, fields, centre_slot, next_neighbour)
    }

    /// Measures the frame that just completed into the newest chunk.
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a buffer or ring position of the completed frame"
    )]
    pub(crate) fn measure(
        &mut self,
        client: &GpuClient,
        input: &GpuBuffer,
        outputs: &[GpuBuffer; 2],
        frame_slot: u32,
        next_slot: Option<u32>,
        output_slot: usize,
        stream_frame: u32,
    ) -> Result<(), GpuError> {
        let frame = GpuCompletedFrame {
            input,
            outputs,
            frame_slot,
            next_slot,
            output_slot,
            stream_frame,
        };
        let chunk = self.open_chunk(client)?;

        self.table
            .measure(client, &self.geometry, &frame, &chunk.table, chunk.frames)?;

        self.persistence
            .measure(client, &self.geometry, &frame, &chunk.frame_record, chunk.frames)?;

        self.snapshots
            .measure(client, frame_slot, &chunk.snapshots, chunk.frames)?;

        let newest = self.chunks.last_mut().expect("open_chunk pushed a chunk");
        newest.frames += 1;
        if newest.frames == CHUNK_FRAMES {
            self.chunk_open = false;
        }

        Ok(())
    }

    /// Returns a clone of the newest chunk's buffers, opening a chunk when none is open.
    fn open_chunk(&mut self, client: &GpuClient) -> Result<GpuChunkBuffers, GpuError> {
        if !self.chunk_open {
            let table = self.table.open_chunk(client)?;
            let frame_record = self.persistence.open_chunk(client)?;
            let snapshots = self.snapshots.open_chunk(client)?;
            self.chunks.push(GpuChunkBuffers {
                table,
                frame_record,
                snapshots,
                frames: 0,
            });
            self.chunk_open = true;
        }

        let chunk = self.chunks.last().expect("a chunk is open");
        Ok(chunk.clone())
    }

    #[cfg(test)]
    pub(crate) fn measured_with_entry(&self) -> u32 {
        self.table.measured_with_entry
    }

    /// Forgets the stream's saved vectors and history, and closes the open chunk.
    pub(crate) fn reset_stream(&mut self) {
        self.table.reset_stream();
        self.persistence.reset_stream();
        self.chunk_open = false;
    }

    /// Reads every chunk back in order and forgets them.
    pub(crate) fn drain(&mut self, client: &GpuClient) -> Result<Vec<GrainChunk>, anyhow::Error> {
        let buffers = std::mem::take(&mut self.chunks);
        self.chunk_open = false;

        let lens = FrameLens {
            record: self.persistence.frame_record_len(),
            noise: self.snapshots.noise_len(),
            colour: self.snapshots.colour_len(),
            noise_map: self.snapshots.noise_map_len(),
        };

        let mut chunks = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            let chunk = read_chunk(client, buffer, &lens)?;
            chunks.push(chunk);
        }

        Ok(chunks)
    }
}

/// Reads one chunk back, with `lens` values in each frame of each buffer.
fn read_chunk(
    client: &GpuClient,
    buffer: GpuChunkBuffers,
    lens: &FrameLens,
) -> Result<GrainChunk, anyhow::Error> {
    let mut chunk = GrainChunk::empty();
    let frames = buffer.frames;
    chunk.frames = frames;

    chunk.frame_tables = read_table(client, buffer.table, frames)?;

    let records = read_frames(client, &buffer.frame_record, frames, lens.record, "frame record")?;
    let recorded = records.iter().map(|&value| value as f64);
    chunk.frame_records = recorded.collect();

    if let Some(noise) = buffer.snapshots.noise.as_ref() {
        chunk.frame_noise = read_frames(client, noise, frames, lens.noise, "noise snapshot")?;
    }

    if let Some(colour) = buffer.snapshots.colour.as_ref() {
        chunk.frame_colour = read_frames(client, colour, frames, lens.colour, "colour snapshot")?;
    }

    if let Some(frame_sigma) = buffer.snapshots.frame_sigma.as_ref() {
        chunk.frame_sigma = read_frames(client, frame_sigma, frames, 1, "frame sigma snapshot")?;
    }

    if let Some(noise_map) = buffer.snapshots.noise_map.as_ref() {
        chunk.frame_noise_map = read_frames(client, noise_map, frames, lens.noise_map, "noise map snapshot")?;
    }

    Ok(chunk)
}

/// Reads the first `frames` frames of `buffer`, `frame_len` values per frame.
fn read_frames(
    client: &GpuClient,
    buffer: &GpuBuffer,
    frames: u32,
    frame_len: usize,
    what: &str,
) -> Result<Vec<f32>, anyhow::Error> {
    let values: Vec<f32> = client
        .read(buffer)
        .map_err(|error| anyhow::anyhow!("grain {what} readback failed: {error}"))?;
    let kept_len = frames as usize * frame_len;

    Ok(values[..kept_len].to_vec())
}

/// Reads the table slots of a chunk's first `frames` frames.
fn read_table(client: &GpuClient, table: GpuTableChunk, frames: u32) -> Result<Vec<f32>, anyhow::Error> {
    let hist: Vec<i32> = client
        .read(&table.hist)
        .map_err(|error| anyhow::anyhow!("grain histogram readback failed: {error}"))?;
    let autocov: Vec<f32> = client
        .read(&table.autocov)
        .map_err(|error| anyhow::anyhow!("grain autocovariance readback failed: {error}"))?;
    let (frame_hists, _) = hist.as_chunks::<FRAME_HIST_LEN>();
    let (frame_records, _) = autocov.as_chunks::<GROUPED_AUTOCOV_LEN>();
    let slot_count = frames as usize * table.planes;

    let mut frame_tables = Vec::with_capacity(slot_count * FRAME_TABLE_LEN);
    let slots = frame_hists.iter().zip(frame_records).take(slot_count);
    for (frame_hist, frame_record) in slots {
        let counts = frame_hist.iter().map(|&count| count as f32);
        frame_tables.extend(counts);
        frame_tables.extend_from_slice(frame_record);
    }

    Ok(frame_tables)
}
