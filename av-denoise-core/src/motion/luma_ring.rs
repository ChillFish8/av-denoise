use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::MotionCtx;
use super::chroma_map::{FieldLayout, Subsampling, WindowMapBuffers, map_luma_fields, map_luma_window};
use super::flow::compose::{
    ComposeLagEntry,
    ComposeScratch,
    ComposedSceneLags,
    MAX_COMPOSE_STEPS,
    OffsetMode,
    compose_lags,
};
use super::flow::ring::{FlowRingBuffers, FlowRingLayout};
use super::pass::grid::PassGrid;
use super::pass::ring::{PAIR_STATS_WORDS, lag_slice};
use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};

/// The luma pass's motion fields mapped onto the chroma block grid.
///
/// The luma pass maps its window fields, confidence, and optional sub-pixel fields into the slot
/// of the centre stream frame, and the chroma pass reads them back. Each held look-ahead frame
/// also has a reading slot for the motion its noise reading follows. Each slot carries a frame
/// tag so a read never returns another frame's fields.
#[derive(Clone)]
pub(crate) struct LumaMotionRing {
    fields: Arc<[GpuBuffer]>,
    subpixel_fields: Option<Arc<[GpuBuffer]>>,
    confidence: Arc<[GpuBuffer]>,
    confidence_stride: u32,
    readings: Arc<[GpuBuffer]>,
    reading_stats: Arc<[GpuBuffer]>,
    tags: Arc<Mutex<Tags>>,
    window: FieldLayout,
    subsampling: Subsampling,
}

/// One reading slot of a [LumaMotionRing].
pub(crate) struct SharedReading {
    /// The frame's reading motion, mapped onto the chroma grid.
    pub(crate) motion: GpuBuffer,
    /// The motion pass's stats words for the frame pair the reading measures.
    pub(crate) pair_stats: GpuBuffer,
}

/// One stream frame's luma [FlowRing](super::flow::ring::FlowRing) state, shared for chroma
/// on-demand scene-lag composition.
#[derive(Clone)]
pub(crate) struct SharedScenePass {
    flow_fwd: GpuBuffer,
    flow_bwd: GpuBuffer,
    conf_fwd: GpuBuffer,
    conf_bwd: GpuBuffer,
    flags: GpuBuffer,
    flow_layout: FlowRingLayout,
    pair_slots: Vec<(u64, u32)>,
    centre_pass_frame: u64,
    pub(crate) vector_grid: PassGrid,
    pub(crate) held: Vec<i32>,
}

impl SharedScenePass {
    /// Composes the held scene lags (`±1, ±2`) from the shared luma `FlowRing` into `out`.
    pub(crate) fn compose_into(
        &self,
        client: &GpuClient,
        scratch: &ComposeScratch,
        out: &ComposedSceneLags,
    ) -> Result<(), GpuError> {
        let vec_stride = out.layout.vector_stride();
        let conf_stride = out.layout.confidence_stride();
        let stats_stride = (out.layout.stats_stride_bytes / WORD_BYTES) as u32;
        let span = out.layout.span();

        let lookup_slot = |pair_frame: u64| -> Option<u32> {
            self.pair_slots
                .iter()
                .find_map(|&(frame, slot)| (frame == pair_frame).then_some(slot))
        };

        let mut entries = Vec::new();
        for &lag in &self.held {
            if lag == 0 || lag.unsigned_abs() > 2 {
                continue;
            }
            let slice = lag_slice(lag, span);
            let vec_base = slice * vec_stride;
            let conf_base = slice * conf_stride;
            let stats_base = slice * stats_stride;
            let steps = lag.unsigned_abs() as usize;
            if steps > MAX_COMPOSE_STEPS {
                entries.push(ComposeLagEntry::missing(lag, vec_base, conf_base, stats_base));
                continue;
            }

            let mut slots = Vec::with_capacity(steps);
            let mut ok = true;
            if lag > 0 {
                for step in 1..=(steps as u64) {
                    if let Some(slot) = self.centre_pass_frame.checked_add(step).and_then(lookup_slot) {
                        slots.push(slot);
                    } else {
                        ok = false;
                        break;
                    }
                }
            } else {
                for step in 0..(steps as u64) {
                    let pair_frame = self.centre_pass_frame.checked_sub(step);
                    if let Some(pf) = pair_frame
                        && pf > 0
                        && let Some(slot) = lookup_slot(pf)
                    {
                        slots.push(slot);
                    } else {
                        ok = false;
                        break;
                    }
                }
            }

            if ok {
                entries.push(ComposeLagEntry::present(
                    lag, &slots, vec_base, conf_base, stats_base,
                ));
            } else {
                entries.push(ComposeLagEntry::missing(lag, vec_base, conf_base, stats_base));
            }
        }

        let buffers = FlowRingBuffers {
            layout: &self.flow_layout,
            flow_fwd: &self.flow_fwd,
            flow_bwd: &self.flow_bwd,
            conf_fwd: &self.conf_fwd,
            conf_bwd: &self.conf_bwd,
            flags: &self.flags,
        };

        compose_lags(
            client,
            buffers,
            &entries,
            scratch,
            &out.vectors,
            Some(&out.offsets),
            &out.confidence,
            Some(&out.stats),
            OffsetMode::Fractional,
        )
    }
}

/// One stream frame's composed luma scene lags (`±1, ±2`), shared directly with chroma so chroma
/// reads the [PassRing](super::pass::ring::PassRing) without re-running `flow_compose_lags`.
#[derive(Clone)]
pub(crate) struct SharedComposedSceneLags {
    pub(crate) lags: Arc<ComposedSceneLags>,
    pub(crate) vector_grid: PassGrid,
    pub(crate) held: Vec<i32>,
}

/// The stream frame each slot holds, `None` for an empty slot.
struct Tags {
    window: Vec<Option<u32>>,
    readings: Vec<Option<u32>>,
    scene_passes: Vec<Option<(u64, SharedScenePass)>>,
    composed_scene_slots: Vec<Arc<ComposedSceneLags>>,
    composed_scene_tags: Vec<Option<(u64, PassGrid, Vec<i32>)>>,
}

impl fmt::Debug for LumaMotionRing {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LumaMotionRing")
            .field("slots", &self.fields.len())
            .field("subsampling", &self.subsampling)
            .finish()
    }
}

impl LumaMotionRing {
    /// Window slots required so the luma pass never overwrites a frame's fields before the chroma
    /// pass reads them during lockstep tail flushing.
    pub(crate) const fn window_slots_for(temporal_radius: u32, lockstep_post_stages: u8) -> u32 {
        (2 + lockstep_post_stages.saturating_sub(1) as u32) * temporal_radius + 1
    }

    /// A ring on the chroma motion pass `grid` over a window `temporal_radius` either side, with
    /// `window_slots` window slots and `reading_slots` reading slots.
    ///
    /// When `subpixel` is true, allocates a `2R`-neighbour sub-pixel motion field ring.
    pub(crate) fn new(
        client: &GpuClient,
        grid: &MotionCtx,
        temporal_radius: u32,
        subsampling: Subsampling,
        window_slots: u32,
        reading_slots: u32,
        subpixel: bool,
    ) -> Result<Self, GpuError> {
        let min_slots = 2 * temporal_radius + 1;
        debug_assert!(
            window_slots >= min_slots,
            "window_slots ({window_slots}) must be at least 2R + 1 ({min_slots})"
        );
        let slots = window_slots.max(min_slots);
        let neighbours = u64::from(2 * temporal_radius);
        let field_bytes = (neighbours * grid.mv_field_bytes_per_neighbour()).max(WORD_BYTES);
        let confidence_bytes = (neighbours * grid.confidence_bytes_per_neighbour()).max(WORD_BYTES);
        let reading_bytes = grid.mv_field_bytes_per_neighbour().max(WORD_BYTES);
        let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;

        let fields = alloc_slots(client, slots, field_bytes)?;
        let subpixel_fields = if subpixel {
            let buffers = alloc_slots(client, slots, field_bytes)?;
            Some(buffers)
        } else {
            None
        };
        let confidence = alloc_slots(client, slots, confidence_bytes)?;
        let readings = alloc_slots(client, reading_slots, reading_bytes)?;
        let reading_stats = alloc_slots(client, reading_slots, stats_bytes)?;

        let tags = Tags {
            window: vec![None; slots as usize],
            readings: vec![None; reading_slots as usize],
            scene_passes: vec![None; reading_slots as usize],
            composed_scene_slots: Vec::new(),
            composed_scene_tags: Vec::new(),
        };

        Ok(Self {
            fields,
            subpixel_fields,
            confidence,
            confidence_stride: grid.conf_stride(),
            readings,
            reading_stats,
            tags: Arc::new(Mutex::new(tags)),
            window: FieldLayout::window(grid),
            subsampling,
        })
    }

    /// Whether this ring allocates and maps `2R`-neighbour sub-pixel motion fields.
    pub(crate) fn has_subpixel(&self) -> bool {
        self.subpixel_fields.is_some()
    }

    /// Number of window slots in this ring.
    #[cfg(test)]
    pub(crate) fn window_slots(&self) -> usize {
        self.fields.len()
    }

    /// The chroma subsampling of the ring.
    pub(crate) fn subsampling(&self) -> Subsampling {
        self.subsampling
    }

    /// Records the luma [FlowRing](super::flow::ring::FlowRing) buffers and held lags of stream
    /// frame `centre_stream`.
    pub(crate) fn record_flow_frame(
        &self,
        centre_stream: u64,
        centre_pass_frame: u64,
        ring: FlowRingBuffers<'_>,
        pair_slots: Vec<(u64, u32)>,
        vector_grid: PassGrid,
        held: Vec<i32>,
    ) {
        let shared = SharedScenePass {
            flow_fwd: ring.flow_fwd.clone(),
            flow_bwd: ring.flow_bwd.clone(),
            conf_fwd: ring.conf_fwd.clone(),
            conf_bwd: ring.conf_bwd.clone(),
            flags: ring.flags.clone(),
            flow_layout: ring.layout.clone(),
            pair_slots,
            centre_pass_frame,
            vector_grid,
            held,
        };
        let index = (centre_stream as usize) % self.readings.len();
        let mut tags = self.lock_tags();
        tags.scene_passes[index] = Some((centre_stream, shared));
    }

    /// The luma motion pass ring state recorded for stream frame `centre`, or `None` if its slot
    /// holds another frame.
    pub(crate) fn scene_pass_ring(&self, centre: u64) -> Option<SharedScenePass> {
        let index = (centre as usize) % self.readings.len();
        let tags = self.lock_tags();
        let (tag, pass) = tags.scene_passes[index].as_ref()?;

        (*tag == centre).then(|| pass.clone())
    }

    /// Number of ring slots for shared composed scene lags, sized to cover both look-ahead readings
    /// and lockstep post-stage windows.
    fn scene_lag_slot_count(&self) -> usize {
        self.readings.len().max(self.fields.len())
    }

    /// Returns (lazily allocating on first use) the [ComposedSceneLags] ring slot for
    /// `centre_stream` so the luma pass can compose directly into it and share it with chroma.
    pub(crate) fn acquire_scene_lags_slot(
        &self,
        client: &GpuClient,
        vector_grid: PassGrid,
        centre_stream: u64,
    ) -> Result<Arc<ComposedSceneLags>, GpuError> {
        let slot_count = self.scene_lag_slot_count();
        let index = (centre_stream as usize) % slot_count;

        {
            let tags = self.lock_tags();
            if !tags.composed_scene_slots.is_empty() {
                return Ok(Arc::clone(&tags.composed_scene_slots[index]));
            }
        }

        let align = StorageAlign::from_gpu_client(client);
        let mut allocated = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            let slot = ComposedSceneLags::new(client, &vector_grid, align)?;
            allocated.push(Arc::new(slot));
        }

        let mut tags = self.lock_tags();
        if tags.composed_scene_slots.is_empty() {
            tags.composed_scene_slots = allocated;
            tags.composed_scene_tags = vec![None; slot_count];
        }

        Ok(Arc::clone(&tags.composed_scene_slots[index]))
    }

    /// Marks the [ComposedSceneLags] ring slot of `centre_stream` as ready with `held` lags.
    pub(crate) fn publish_scene_lags(&self, centre_stream: u64, vector_grid: PassGrid, held: Vec<i32>) {
        let mut tags = self.lock_tags();
        if tags.composed_scene_slots.is_empty() {
            return;
        }
        let index = (centre_stream as usize) % tags.composed_scene_slots.len();
        tags.composed_scene_tags[index] = Some((centre_stream, vector_grid, held));
    }

    /// Returns the already-composed luma scene lags for stream frame `centre`, or `None` if not
    /// published or overwritten by another frame.
    pub(crate) fn composed_scene_lags(&self, centre: u64) -> Option<SharedComposedSceneLags> {
        let tags = self.lock_tags();
        if tags.composed_scene_slots.is_empty() {
            return None;
        }
        let index = (centre as usize) % tags.composed_scene_slots.len();
        let (tag, vector_grid, held) = tags.composed_scene_tags[index].as_ref()?;
        if *tag != centre {
            return None;
        }

        Some(SharedComposedSceneLags {
            lags: Arc::clone(&tags.composed_scene_slots[index]),
            vector_grid: *vector_grid,
            held: held.clone(),
        })
    }

    /// The sub-pixel motion fields of the window slot of centre stream frame `frame`, when
    /// allocated.
    pub(crate) fn subpixel_slot(&self, frame: u32) -> Option<GpuBuffer> {
        let index = self.slot_index(frame);

        self.subpixel_fields.as_ref().map(|fields| fields[index].clone())
    }

    /// The confidence planes of the window slot of centre stream frame `frame`.
    pub(crate) fn confidence_slot(&self, frame: u32) -> GpuBuffer {
        let index = self.slot_index(frame);

        self.confidence[index].clone()
    }

    /// The window slot of centre stream frame `frame`, tagged for it, for the luma pass to map
    /// into.
    pub(crate) fn window_slot(&self, frame: u32) -> GpuBuffer {
        let index = self.slot_index(frame);

        {
            let mut tags = self.lock_tags();
            tags.window[index] = Some(frame);
        }

        self.fields[index].clone()
    }

    /// The window fields of centre stream frame `frame`, or `None` if its slot holds another
    /// frame.
    pub(crate) fn read_window(&self, frame: u32) -> Option<GpuBuffer> {
        let index = self.slot_index(frame);
        let holds_frame = {
            let tags = self.lock_tags();
            tags.window[index] == Some(frame)
        };

        holds_frame.then(|| self.fields[index].clone())
    }

    /// The reading slot of stream frame `frame`, tagged for it, for the luma pass to write the
    /// motion and pair stats of the frame's noise reading into.
    pub(crate) fn reading_slot(&self, frame: u32) -> SharedReading {
        let index = self.reading_index(frame);

        {
            let mut tags = self.lock_tags();
            tags.readings[index] = Some(frame);
        }

        self.shared_reading(index)
    }

    /// The motion and pair stats the noise reading of stream frame `frame` follows, or `None` if
    /// its slot holds another frame.
    pub(crate) fn read_reading(&self, frame: u32) -> Option<SharedReading> {
        let index = self.reading_index(frame);
        let holds_frame = {
            let tags = self.lock_tags();
            tags.readings[index] == Some(frame)
        };

        holds_frame.then(|| self.shared_reading(index))
    }

    /// Maps `count` luma window motion fields, confidence planes and optional sub-pixel motion
    /// fields into the slot of `centre_frame` in a single fused dispatch.
    #[expect(
        clippy::too_many_arguments,
        reason = "the window share passes luma buffers, grid, frame and count"
    )]
    pub(crate) fn share_window(
        &self,
        client: &GpuClient,
        luma_vectors: &GpuBuffer,
        luma_confidence: &GpuBuffer,
        luma_subpixel: Option<&GpuBuffer>,
        luma_grid: &MotionCtx,
        centre_frame: u32,
        count: u32,
    ) -> Result<(), GpuError> {
        let luma = FieldLayout::window(luma_grid);
        let chroma = self.window;
        let chroma_vectors = self.window_slot(centre_frame);
        let chroma_confidence = self.confidence_slot(centre_frame);
        let chroma_subpixel = self.subpixel_slot(centre_frame);
        let (luma_sub, chroma_sub) = match (luma_subpixel, chroma_subpixel.as_ref()) {
            (Some(luma_sub), Some(chroma_sub)) => (Some(luma_sub), Some(chroma_sub)),
            _ => (None, None),
        };

        let buffers = WindowMapBuffers {
            luma_vectors,
            chroma_vectors: &chroma_vectors,
            luma_confidence,
            chroma_confidence: &chroma_confidence,
            luma_subpixel: luma_sub,
            chroma_subpixel: chroma_sub,
            luma,
            chroma,
            luma_conf_stride: luma_grid.conf_stride(),
            chroma_conf_stride: self.confidence_stride,
        };

        map_luma_window(client, buffers, self.subsampling, count)
    }

    /// Maps one luma reading motion field and copies its pair stats into the reading slot of
    /// `frame`.
    pub(crate) fn share_reading(
        &self,
        client: &GpuClient,
        luma_vectors: &GpuBuffer,
        pair_stats: &GpuBuffer,
        luma_grid: &MotionCtx,
        frame: u32,
    ) -> Result<(), GpuError> {
        let luma = FieldLayout::window(luma_grid);
        let chroma = self.window;
        let shared = self.reading_slot(frame);

        map_luma_fields(
            client,
            luma_vectors,
            luma,
            &shared.motion,
            chroma,
            self.subsampling,
            1,
        )?;

        let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
        let src = pair_stats.range(0, stats_bytes);
        let dst = shared.pair_stats.range(0, stats_bytes);

        client.copy_range(src, dst)
    }

    /// Empties every reading slot.
    pub(crate) fn clear_readings(&self) {
        let mut tags = self.lock_tags();
        tags.readings.fill(None);
        tags.scene_passes.fill(None);
        tags.composed_scene_tags.fill(None);
    }

    /// Empties every slot.
    pub(crate) fn clear(&self) {
        let mut tags = self.lock_tags();
        tags.window.fill(None);
        tags.readings.fill(None);
        tags.scene_passes.fill(None);
        tags.composed_scene_tags.fill(None);
    }

    fn slot_index(&self, frame: u32) -> usize {
        frame as usize % self.fields.len()
    }

    fn reading_index(&self, frame: u32) -> usize {
        frame as usize % self.readings.len()
    }

    fn shared_reading(&self, index: usize) -> SharedReading {
        SharedReading {
            motion: self.readings[index].clone(),
            pair_stats: self.reading_stats[index].clone(),
        }
    }

    fn lock_tags(&self) -> MutexGuard<'_, Tags> {
        self.tags.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Allocates `count` device buffers of `bytes` each.
fn alloc_slots(client: &GpuClient, count: u32, bytes: u64) -> Result<Arc<[GpuBuffer]>, GpuError> {
    let mut buffers = Vec::with_capacity(count as usize);

    for _ in 0..count {
        let buffer = client.alloc(bytes)?;
        buffers.push(buffer);
    }

    Ok(Arc::from(buffers))
}

/// The part a pass plays in a [LumaMotionRing].
#[derive(Debug, Clone)]
pub(crate) enum RingRole {
    /// The luma pass, which maps its window and reading fields into the ring.
    Writer(LumaMotionRing),
    /// The chroma pass, which refines the ring's fields instead of running its own pass.
    Reader(LumaMotionRing),
}
