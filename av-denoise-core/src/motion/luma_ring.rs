use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::MotionCtx;
use super::chroma_map::{
    ConfidencePlanes,
    FieldLayout,
    Subsampling,
    map_luma_confidence,
    map_luma_fields,
    map_luma_subpixel,
};
use super::pass::PassRingBuffers;
use super::pass::grid::PassGrid;
use super::pass::ring::{PAIR_STATS_WORDS, RingLayout};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, WORD_BYTES};

/// The luma pass's motion fields mapped onto the chroma block grid.
///
/// The luma pass maps its window fields and confidence into the slot of the centre stream frame,
/// and the chroma pass reads them back. Each held look-ahead frame also has a reading slot for
/// the motion its noise reading follows. Each slot carries a frame tag so a read never returns
/// another frame's fields.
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

/// One stream frame's luma motion pass ring state, shared for chroma scene reading.
#[derive(Clone)]
#[cfg_attr(not(test), expect(dead_code, reason = "used by chroma scene reading"))]
pub(crate) struct SharedScenePass {
    pub(crate) vectors: GpuBuffer,
    pub(crate) offsets: GpuBuffer,
    pub(crate) stats: GpuBuffer,
    pub(crate) layout: RingLayout,
    pub(crate) vector_grid: PassGrid,
    pub(crate) centre_slot: u32,
    pub(crate) held: Vec<i32>,
    pair_stats_offset: Option<u64>,
}

impl SharedScenePass {
    /// The lag `-1` pair stats range in the luma motion pass ring, when held.
    #[cfg_attr(not(test), expect(dead_code, reason = "used by chroma scene reading"))]
    pub(crate) fn prev_pair_stats(&self) -> Option<BufferRange<'_>> {
        let offset = self.pair_stats_offset?;
        let bytes = PAIR_STATS_WORDS * WORD_BYTES;

        Some(self.stats.range(offset, bytes))
    }
}

/// The stream frame each slot holds, `None` for an empty slot.
struct Tags {
    window: Vec<Option<u32>>,
    readings: Vec<Option<u32>>,
    scene_passes: Vec<Option<(u64, SharedScenePass)>>,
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
    /// A ring on the chroma motion pass `grid` over a window `temporal_radius` either side, with
    /// `reading_slots` reading slots. When `subpixel` is true, also allocates a matching ring of
    /// sub-pixel motion fields.
    pub(crate) fn new(
        client: &GpuClient,
        grid: &MotionCtx,
        temporal_radius: u32,
        subsampling: Subsampling,
        reading_slots: u32,
        subpixel: bool,
    ) -> Result<Self, GpuError> {
        let slots = 2 * temporal_radius + 1;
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

    /// Whether this ring allocates and maps sub-pixel motion fields.
    pub(crate) fn has_subpixel(&self) -> bool {
        self.subpixel_fields.is_some()
    }

    /// The chroma subsampling of the ring.
    #[cfg_attr(not(test), expect(dead_code, reason = "used by chroma scene reading"))]
    pub(crate) fn subsampling(&self) -> Subsampling {
        self.subsampling
    }

    /// Records the luma motion pass ring buffers and held lags of stream frame `centre`.
    #[cfg_attr(not(test), expect(dead_code, reason = "used by chroma scene reading"))]
    pub(crate) fn record_pass_frame(
        &self,
        centre: u64,
        ring: &PassRingBuffers<'_>,
        vector_grid: PassGrid,
        centre_slot: u32,
        held: Vec<i32>,
    ) {
        let has_prev = centre > 0 && held.contains(&-1);
        let pair_stats_offset = has_prev.then(|| ring.layout.stats_offset(centre_slot, -1) as u64);
        let shared = SharedScenePass {
            vectors: ring.vectors.clone(),
            offsets: ring.offsets.clone(),
            stats: ring.stats.clone(),
            layout: ring.layout.clone(),
            vector_grid,
            centre_slot,
            held,
            pair_stats_offset,
        };
        let index = (centre as usize) % self.readings.len();
        let mut tags = self.lock_tags();
        tags.scene_passes[index] = Some((centre, shared));
    }

    /// The luma motion pass ring state recorded for stream frame `centre`, or `None` if its slot
    /// holds another frame.
    #[cfg_attr(not(test), expect(dead_code, reason = "used by chroma scene reading"))]
    pub(crate) fn scene_pass_ring(&self, centre: u64) -> Option<SharedScenePass> {
        let index = (centre as usize) % self.readings.len();
        let tags = self.lock_tags();
        let (tag, pass) = tags.scene_passes[index].as_ref()?;

        (*tag == centre).then(|| pass.clone())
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
    /// fields into the slot of `centre_frame`.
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

        map_luma_fields(
            client,
            luma_vectors,
            luma,
            &chroma_vectors,
            chroma,
            self.subsampling,
            count,
        )?;

        let chroma_confidence = self.confidence_slot(centre_frame);
        let luma_planes = ConfidencePlanes {
            planes: luma_confidence,
            layout: luma,
            stride: luma_grid.conf_stride(),
        };
        let chroma_planes = ConfidencePlanes {
            planes: &chroma_confidence,
            layout: chroma,
            stride: self.confidence_stride,
        };

        map_luma_confidence(client, luma_planes, chroma_planes, self.subsampling, count)?;

        if let (Some(luma_subpixel), Some(chroma_subpixel)) =
            (luma_subpixel, self.subpixel_slot(centre_frame))
        {
            map_luma_subpixel(
                client,
                luma_subpixel,
                luma,
                &chroma_subpixel,
                chroma,
                self.subsampling,
                count,
            )?;
        }

        Ok(())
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
    }

    /// Empties every slot.
    pub(crate) fn clear(&self) {
        let mut tags = self.lock_tags();
        tags.window.fill(None);
        tags.readings.fill(None);
        tags.scene_passes.fill(None);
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
