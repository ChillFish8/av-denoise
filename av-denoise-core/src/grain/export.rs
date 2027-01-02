use super::consts::{
    CELL,
    CHROMA_LAGS,
    CHROMA_PLANES,
    CHUNK_FRAMES,
    FRAME_REMOVED_LEN,
    GROUPED_AUTOCOV_LEN,
    HISTORY_ENTRY_LEN,
    HISTORY_FRAMES,
    LAG_RECORD_LEN,
    PARTIAL_LEN,
    PATTERNS,
    PERSISTENCE_LAGS,
    PROJECTIONS,
    REMOVED_PARTIAL_LEN,
    STD_BUCKETS,
    STD_MAX,
    STD_MIN,
    spatial_cell_count,
};
use super::kernels::{
    GrainFrame,
    PassFields,
    RemovedBuffers,
    RemovedPlan,
    SavedVectors,
    SpatialTableBuffers,
    TableBuffers,
    TablePlan,
    run_grain_measure_plan,
    run_grain_removed_plan,
    run_grain_save_vectors,
    run_grain_spatial_measure_plan,
};
use super::persistence::{
    PersistChannel,
    PersistPlan,
    PersistTarget,
    ProjectFrame,
    persist_blocks,
    run_grain_persistence,
};
use super::snapshot::{CpuCalmRing, CpuSigmaRing};
use super::{GrainChunk, GrainGeometry, IndexedGrainChunk, MeasuredPlanes};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES, zero_words};

/// Values in one plane's grouped records of one chunk, one slot per frame.
const CHUNK_AUTOCOV_LEN: usize = CHUNK_FRAMES as usize * GROUPED_AUTOCOV_LEN;

/// Values in one plane's removed-grain records of one chunk, one slot per frame.
const CHUNK_REMOVED_LEN: usize = CHUNK_FRAMES as usize * FRAME_REMOVED_LEN;

/// The device buffers one pass handed the collaborative kernel, kept for grain reads.
pub(crate) struct LastFields {
    /// Ring slot of the pass's centre frame.
    #[cfg(test)]
    pub centre_slot: u32,
    #[cfg(any(test, feature = "bench-api"))]
    pub mv_field: GpuBuffer,
    pub subpixel_mv: Option<GpuBuffer>,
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
}

struct GpuChunkBuffers {
    /// Each frame's grouped temporal autocovariance records.
    autocov: GpuBuffer,
    /// Each frame's grouped `16x16` spatial autocovariance records.
    spatial_autocov: GpuBuffer,
    /// Each frame's smooth-cell removed-grain bin sums.
    removed: GpuBuffer,
    planes: usize,
    /// Each frame's persistence sums, or `None` when persistence measurement is disabled.
    frame_record: Option<GpuBuffer>,
    /// Each frame's CPU-captured sigma and 5-knot curves.
    frame_sigma: Vec<f32>,
    /// Each frame's CPU-captured motion calm weight (luma only; empty for chroma).
    frame_calm: Vec<f32>,
    /// Stream-local 0-based frame index of the first frame stored in this chunk.
    first_stream_frame: u32,
    frames: u32,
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

fn table_plans_for(planes: MeasuredPlanes) -> Vec<TablePlan> {
    match planes {
        MeasuredPlanes::Luma => {
            let luma = TablePlan {
                channel: 0,
                luma_band: true,
                sigma_hint: 0.0,
            };
            vec![luma]
        },
        MeasuredPlanes::Chroma => {
            let plans = (0..CHROMA_PLANES).map(|plane| TablePlan {
                channel: plane as u32,
                luma_band: false,
                sigma_hint: 0.0,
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
                sigma_hint: 0.0,
            };
            vec![luma]
        },
        MeasuredPlanes::Chroma => {
            let plans = (0..CHROMA_PLANES).map(|plane| PersistPlan {
                channel: plane as u32,
                lags: CHROMA_LAGS as u32,
                luma_band: false,
                record_offset: (plane * CHROMA_LAGS * LAG_RECORD_LEN) as u32,
                sigma_hint: 0.0,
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
    spatial_partials: GpuBuffer,
    removed_partials: GpuBuffer,
    /// How many measured frames had a saved entry to their next frame.
    #[cfg(test)]
    measured_with_entry: u32,
}

impl GpuTableMeasure {
    fn new(client: &GpuClient, geometry: &GrainGeometry, planes: MeasuredPlanes) -> Result<Self, GpuError> {
        let plans = table_plans_for(planes);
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
        let spatial_words = (spatial_cell_count(geometry.width, geometry.height) * PARTIAL_LEN as u64).max(1);
        let spatial_partials = client.alloc(spatial_words * WORD_BYTES)?;
        let removed_words = (geometry_cells(geometry) * REMOVED_PARTIAL_LEN as u64).max(1);
        let removed_partials = client.alloc(removed_words * WORD_BYTES)?;

        Ok(Self {
            plans,
            saved_mv,
            saved_conf,
            saved_valid: vec![false; ring_frames],
            edges,
            partials,
            spatial_partials,
            removed_partials,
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

        let mv_field = fields
            .subpixel_mv
            .as_ref()
            .expect("grain export enables subpixel motion fields");
        let pass_fields = PassFields {
            mv_field,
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

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches temporal, spatial, and removed-grain kernels for one completed frame"
    )]
    fn measure(
        &mut self,
        client: &GpuClient,
        geometry: &GrainGeometry,
        frame: &GpuCompletedFrame<'_>,
        sigma: &CpuSigmaRing,
        autocov: &GpuBuffer,
        spatial_autocov: &GpuBuffer,
        removed: &GpuBuffer,
        chunk_frames: u32,
    ) -> Result<(), GpuError> {
        let frame_slot = frame.frame_slot;
        let has_source = frame.next_slot.is_some() && self.saved_valid[frame_slot as usize];

        #[cfg(test)]
        if self.saved_valid[frame_slot as usize] {
            self.measured_with_entry += 1;
        }

        let next_or_own_slot = frame.next_slot.unwrap_or(frame_slot);
        let output = &frame.outputs[frame.output_slot];

        let grain_frame = GrainFrame {
            input: frame.input,
            output,
            frame_slot,
            next_or_own_slot,
            has_source,
        };
        let buffers = TableBuffers {
            saved: SavedVectors {
                saved_mv: &self.saved_mv,
                saved_conf: &self.saved_conf,
            },
            edges: &self.edges,
            partials: &self.partials,
            autocov,
        };
        let spatial_buffers = SpatialTableBuffers {
            edges: &self.edges,
            partials: &self.spatial_partials,
            autocov: spatial_autocov,
        };
        let removed_buffers = RemovedBuffers {
            partials: &self.removed_partials,
            removed,
        };

        let planes = self.plans.len() as u32;
        for (plane, base_plan) in self.plans.iter().enumerate() {
            let temporal_plan = TablePlan {
                sigma_hint: sigma.plane_sigma(frame.frame_slot, plane),
                ..*base_plan
            };
            let spatial_plan = TablePlan {
                sigma_hint: sigma.persist_hint(frame.frame_slot, plane),
                ..*base_plan
            };
            let frame_plane = chunk_frames * planes + plane as u32;
            run_grain_measure_plan(
                client,
                geometry,
                &grain_frame,
                &temporal_plan,
                &buffers,
                frame_plane,
            )?;
            run_grain_spatial_measure_plan(
                client,
                geometry,
                &grain_frame,
                &spatial_plan,
                &spatial_buffers,
                frame_plane,
            )?;

            let removed_plan = RemovedPlan {
                channel: temporal_plan.channel,
                luma_binned: temporal_plan.luma_band,
            };
            run_grain_removed_plan(
                client,
                geometry,
                &grain_frame,
                &removed_plan,
                &removed_buffers,
                frame_plane,
            )?;
        }

        Ok(())
    }

    fn reset_stream(&mut self) {
        self.saved_valid.fill(false);
    }

    fn open_chunk(&self, client: &GpuClient) -> Result<(GpuBuffer, GpuBuffer, GpuBuffer, usize), GpuError> {
        let planes = self.plans.len();
        let autocov_bytes = (planes * CHUNK_AUTOCOV_LEN) as u64 * WORD_BYTES;
        let removed_bytes = (planes * CHUNK_REMOVED_LEN) as u64 * WORD_BYTES;

        let autocov = client.alloc(autocov_bytes)?;
        zero_words(client, autocov.whole())?;
        let spatial_autocov = client.alloc(autocov_bytes)?;
        zero_words(client, spatial_autocov.whole())?;
        let removed = client.alloc(removed_bytes)?;
        zero_words(client, removed.whole())?;

        Ok((autocov, spatial_autocov, removed, planes))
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
        sigma: &CpuSigmaRing,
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

        for (plane, channel_state) in self.channels.iter().enumerate() {
            let plan = PersistPlan {
                sigma_hint: sigma.persist_hint(frame.frame_slot, plane),
                ..channel_state.plan
            };
            let channel = PersistChannel {
                plan,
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
    planes: MeasuredPlanes,
    table: GpuTableMeasure,
    persistence: Option<GpuPersistenceMeasure>,
    sigma: CpuSigmaRing,
    calm: CpuCalmRing,
    chunks: Vec<GpuChunkBuffers>,
    chunk_open: bool,
}

impl GrainExport {
    pub(crate) fn new(
        client: &GpuClient,
        geometry: GrainGeometry,
        planes: MeasuredPlanes,
        measure_persistence: bool,
    ) -> Result<Self, GpuError> {
        let table = GpuTableMeasure::new(client, &geometry, planes)?;
        let persistence = if measure_persistence {
            Some(GpuPersistenceMeasure::new(client, &geometry, planes)?)
        } else {
            None
        };
        let sigma = CpuSigmaRing::new(geometry.ring_frames, planes.frame_sigma_len());
        let calm = CpuCalmRing::new(geometry.ring_frames);

        Ok(Self {
            geometry,
            planes,
            table,
            persistence,
            sigma,
            calm,
            chunks: Vec::new(),
            chunk_open: false,
        })
    }

    /// Stores the centre frame's sigma and 5-knot curves into ring slot `centre_slot`.
    pub(crate) fn keep_sigma(&mut self, values: &[f32], centre_slot: u32) {
        self.sigma.keep(values, centre_slot);
    }

    /// Stores the centre frame's CPU-only persistence/spatial `sigma_hint` into `centre_slot`.
    pub(crate) fn keep_persist_hints(&mut self, hints: [f32; 2], centre_slot: u32) {
        self.sigma.keep_persist_hints(hints, centre_slot);
    }

    /// Stores the centre frame's motion calm weight into ring slot `centre_slot`.
    pub(crate) fn keep_calm(&mut self, weight: f32, centre_slot: u32) {
        self.calm.keep(weight, centre_slot);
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
        reason = "takes the completed frame's buffers, ring positions, and stream index"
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
        };
        let (autocov, spatial_autocov, removed, frame_record, chunk_frames) =
            self.ensure_open_chunk(client, stream_frame)?;

        self.table.measure(
            client,
            &self.geometry,
            &frame,
            &self.sigma,
            &autocov,
            &spatial_autocov,
            &removed,
            chunk_frames,
        )?;

        if let (Some(persistence), Some(record)) = (self.persistence.as_mut(), frame_record.as_ref()) {
            persistence.measure(client, &self.geometry, &frame, &self.sigma, record, chunk_frames)?;
        }

        let newest = self.chunks.last_mut().expect("ensure_open_chunk pushed a chunk");
        self.sigma.measure(frame_slot, &mut newest.frame_sigma);
        if self.planes == MeasuredPlanes::Luma {
            self.calm.measure(frame_slot, &mut newest.frame_calm);
        }

        newest.frames += 1;
        if newest.frames == CHUNK_FRAMES {
            self.chunk_open = false;
        }

        Ok(())
    }

    /// Ensures a chunk is open and returns handles to its GPU buffers and current frame count.
    fn ensure_open_chunk(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
    ) -> Result<(GpuBuffer, GpuBuffer, GpuBuffer, Option<GpuBuffer>, u32), GpuError> {
        if !self.chunk_open {
            let (autocov, spatial_autocov, removed, planes) = self.table.open_chunk(client)?;
            let frame_record = match self.persistence.as_ref() {
                Some(persistence) => Some(persistence.open_chunk(client)?),
                None => None,
            };
            let frame_sigma = self.sigma.open_chunk();
            let frame_calm = if self.planes == MeasuredPlanes::Luma {
                self.calm.open_chunk()
            } else {
                Vec::new()
            };
            self.chunks.push(GpuChunkBuffers {
                autocov,
                spatial_autocov,
                removed,
                planes,
                frame_record,
                frame_sigma,
                frame_calm,
                first_stream_frame: stream_frame,
                frames: 0,
            });
            self.chunk_open = true;
        } else {
            let chunk = self.chunks.last().expect("a chunk is open");
            debug_assert_eq!(
                stream_frame,
                chunk.first_stream_frame + chunk.frames,
                "grain frames within an open chunk must be contiguous"
            );
        }

        let chunk = self.chunks.last().expect("a chunk is open");
        Ok((
            chunk.autocov.clone(),
            chunk.spatial_autocov.clone(),
            chunk.removed.clone(),
            chunk.frame_record.clone(),
            chunk.frames,
        ))
    }

    #[cfg(test)]
    pub(crate) fn measured_with_entry(&self) -> u32 {
        self.table.measured_with_entry
    }

    /// Forgets the stream's saved vectors and history, and closes the open chunk.
    pub(crate) fn reset_stream(&mut self) {
        self.table.reset_stream();
        if let Some(persistence) = self.persistence.as_mut() {
            persistence.reset_stream();
        }
        self.chunk_open = false;
    }

    /// Reads every non-empty chunk back in order, tagged with its first stream frame, and forgets
    /// them.
    pub(crate) fn drain_indexed(
        &mut self,
        client: &GpuClient,
    ) -> Result<Vec<IndexedGrainChunk>, anyhow::Error> {
        let buffers = std::mem::take(&mut self.chunks);
        self.chunk_open = false;
        let record_len = self
            .persistence
            .as_ref()
            .map_or(0, GpuPersistenceMeasure::frame_record_len);

        let mut chunks = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            if buffer.frames == 0 {
                continue;
            }

            let first_stream_frame = buffer.first_stream_frame;
            let chunk = read_chunk(client, buffer, record_len)?;
            chunks.push(IndexedGrainChunk {
                first_stream_frame,
                chunk,
            });
        }

        Ok(chunks)
    }

    /// Reads every chunk back in order and forgets them.
    pub(crate) fn drain(&mut self, client: &GpuClient) -> Result<Vec<GrainChunk>, anyhow::Error> {
        let indexed = self.drain_indexed(client)?;

        Ok(indexed.into_iter().map(|entry| entry.chunk).collect())
    }

    /// Drops all pending GPU grain chunks without reading them back.
    pub(crate) fn discard(&mut self) {
        self.chunks.clear();
        self.chunk_open = false;
    }
}

/// Reads one chunk's kept frames back in a single batched GPU transfer.
fn read_chunk(
    client: &GpuClient,
    buffer: GpuChunkBuffers,
    record_len: usize,
) -> Result<GrainChunk, anyhow::Error> {
    let frames = buffer.frames;
    if frames == 0 {
        return Ok(GrainChunk::empty());
    }

    let autocov_words = frames as usize * buffer.planes * GROUPED_AUTOCOV_LEN;
    let removed_words = frames as usize * buffer.planes * FRAME_REMOVED_LEN;
    let autocov_bytes = autocov_words as u64 * WORD_BYTES;
    let removed_bytes = removed_words as u64 * WORD_BYTES;

    let (frame_tables, frame_records, frame_spatial_tables, frame_removed) =
        if let Some(frame_record) = buffer.frame_record {
            let record_words = frames as usize * record_len;
            let record_bytes = record_words as u64 * WORD_BYTES;
            let ranges = [
                buffer.autocov.range(0, autocov_bytes),
                frame_record.range(0, record_bytes),
                buffer.spatial_autocov.range(0, autocov_bytes),
                buffer.removed.range(0, removed_bytes),
            ];
            let batch = client
                .read_async_batch(&ranges)
                .map_err(|error| anyhow::anyhow!("grain chunk readback failed: {error}"))?;
            batch
                .finish_with(|slices| {
                    let tables: &[f32] = bytemuck::cast_slice(slices[0]);
                    let records: &[f32] = bytemuck::cast_slice(slices[1]);
                    let spatial: &[f32] = bytemuck::cast_slice(slices[2]);
                    let removed: &[f32] = bytemuck::cast_slice(slices[3]);
                    let frame_tables = tables.to_vec();
                    let frame_records: Vec<f64> = records.iter().map(|&value| value as f64).collect();
                    let frame_spatial_tables = spatial.to_vec();
                    let frame_removed = removed.to_vec();
                    (frame_tables, frame_records, frame_spatial_tables, frame_removed)
                })
                .map_err(|error| anyhow::anyhow!("grain chunk readback failed: {error}"))?
        } else {
            let ranges = [
                buffer.autocov.range(0, autocov_bytes),
                buffer.spatial_autocov.range(0, autocov_bytes),
                buffer.removed.range(0, removed_bytes),
            ];
            let batch = client
                .read_async_batch(&ranges)
                .map_err(|error| anyhow::anyhow!("grain chunk readback failed: {error}"))?;
            batch
                .finish_with(|slices| {
                    let tables: &[f32] = bytemuck::cast_slice(slices[0]);
                    let spatial: &[f32] = bytemuck::cast_slice(slices[1]);
                    let removed: &[f32] = bytemuck::cast_slice(slices[2]);
                    (tables.to_vec(), Vec::new(), spatial.to_vec(), removed.to_vec())
                })
                .map_err(|error| anyhow::anyhow!("grain chunk readback failed: {error}"))?
        };

    Ok(GrainChunk {
        frames,
        frame_tables,
        frame_records,
        frame_sigma: buffer.frame_sigma,
        frame_calm: buffer.frame_calm,
        frame_removed,
        frame_spatial_tables,
    })
}
