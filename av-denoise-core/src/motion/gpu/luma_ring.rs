use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::chroma_map::{GpuConfidencePlanes, map_luma_confidence, map_luma_fields};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;
use crate::motion::chroma_map::{FieldLayout, Subsampling};
use crate::motion::pass::ring::PAIR_STATS_WORDS;

/// The luma pass's motion fields mapped onto the chroma block grid on rust-gpu.
///
/// The luma pass maps its window fields and confidence into the slot of the centre stream frame,
/// and the chroma pass reads them back. Each held look-ahead frame also has a reading slot for
/// the motion its noise reading follows. Each slot carries a frame tag so a read never returns
/// another frame's fields.
#[derive(Clone)]
#[cfg_attr(not(test), expect(dead_code, reason = "no rust-gpu engine calls this yet"))]
pub(crate) struct GpuLumaMotionRing {
    fields: Arc<[GpuBuffer]>,
    confidence: Arc<[GpuBuffer]>,
    confidence_stride: u32,
    readings: Arc<[GpuBuffer]>,
    reading_stats: Arc<[GpuBuffer]>,
    tags: Arc<Mutex<Tags>>,
    window: FieldLayout,
    subsampling: Subsampling,
}

/// One reading slot of a [GpuLumaMotionRing].
#[cfg_attr(not(test), expect(dead_code, reason = "no rust-gpu engine calls this yet"))]
pub(crate) struct GpuSharedReading {
    /// The frame's reading motion, mapped onto the chroma grid.
    pub(crate) motion: GpuBuffer,
    /// The motion pass's stats words for the frame pair the reading measures.
    pub(crate) pair_stats: GpuBuffer,
}

/// The stream frame each slot holds, `None` for an empty slot.
struct Tags {
    window: Vec<Option<u32>>,
    readings: Vec<Option<u32>>,
}

impl fmt::Debug for GpuLumaMotionRing {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuLumaMotionRing")
            .field("slots", &self.fields.len())
            .field("subsampling", &self.subsampling)
            .finish()
    }
}

#[cfg_attr(not(test), expect(dead_code, reason = "no rust-gpu engine calls this yet"))]
impl GpuLumaMotionRing {
    /// A ring on the chroma motion pass `grid` over a window `temporal_radius` either side, with
    /// `reading_slots` reading slots.
    pub(crate) fn new(
        client: &GpuClient,
        grid: &MotionCtx,
        temporal_radius: u32,
        subsampling: Subsampling,
        reading_slots: u32,
    ) -> Result<Self, GpuError> {
        let slots = 2 * temporal_radius + 1;
        let neighbours = u64::from(2 * temporal_radius);
        let field_bytes = (neighbours * grid.mv_field_bytes_per_neighbour()).max(WORD_BYTES);
        let confidence_bytes = (neighbours * grid.confidence_bytes_per_neighbour()).max(WORD_BYTES);
        let reading_bytes = grid.mv_field_bytes_per_neighbour().max(WORD_BYTES);
        let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;

        let fields = alloc_slots(client, slots, field_bytes)?;
        let confidence = alloc_slots(client, slots, confidence_bytes)?;
        let readings = alloc_slots(client, reading_slots, reading_bytes)?;
        let reading_stats = alloc_slots(client, reading_slots, stats_bytes)?;

        let tags = Tags {
            window: vec![None; slots as usize],
            readings: vec![None; reading_slots as usize],
        };

        Ok(Self {
            fields,
            confidence,
            confidence_stride: grid.conf_stride(),
            readings,
            reading_stats,
            tags: Arc::new(Mutex::new(tags)),
            window: FieldLayout::window(grid),
            subsampling,
        })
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
    pub(crate) fn reading_slot(&self, frame: u32) -> GpuSharedReading {
        let index = self.reading_index(frame);

        {
            let mut tags = self.lock_tags();
            tags.readings[index] = Some(frame);
        }

        self.shared_reading(index)
    }

    /// The motion and pair stats the noise reading of stream frame `frame` follows, or `None` if
    /// its slot holds another frame.
    pub(crate) fn read_reading(&self, frame: u32) -> Option<GpuSharedReading> {
        let index = self.reading_index(frame);
        let holds_frame = {
            let tags = self.lock_tags();
            tags.readings[index] == Some(frame)
        };

        holds_frame.then(|| self.shared_reading(index))
    }

    /// Maps `count` luma window motion fields and confidence planes into the slot of
    /// `centre_frame`.
    pub(crate) fn share_window(
        &self,
        client: &GpuClient,
        luma_vectors: &GpuBuffer,
        luma_confidence: &GpuBuffer,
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
        let luma_planes = GpuConfidencePlanes {
            planes: luma_confidence,
            layout: luma,
            stride: luma_grid.conf_stride(),
        };
        let chroma_planes = GpuConfidencePlanes {
            planes: &chroma_confidence,
            layout: chroma,
            stride: self.confidence_stride,
        };

        map_luma_confidence(client, luma_planes, chroma_planes, self.subsampling, count)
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
    }

    /// Empties every slot.
    pub(crate) fn clear(&self) {
        let mut tags = self.lock_tags();
        tags.window.fill(None);
        tags.readings.fill(None);
    }

    /// `f32` values between two neighbours' confidence planes.
    pub(crate) fn confidence_stride(&self) -> u32 {
        self.confidence_stride
    }

    /// The chroma pass's window field layout the window slots hold.
    pub(crate) fn window_layout(&self) -> FieldLayout {
        self.window
    }

    pub(crate) fn subsampling(&self) -> Subsampling {
        self.subsampling
    }

    fn slot_index(&self, frame: u32) -> usize {
        frame as usize % self.fields.len()
    }

    fn reading_index(&self, frame: u32) -> usize {
        frame as usize % self.readings.len()
    }

    fn shared_reading(&self, index: usize) -> GpuSharedReading {
        GpuSharedReading {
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

/// The part a pass plays in a [GpuLumaMotionRing].
#[derive(Debug, Clone)]
#[cfg_attr(not(test), expect(dead_code, reason = "no rust-gpu engine calls this yet"))]
pub(crate) enum GpuRingRole {
    /// The luma pass, which maps its window and reading fields into the ring.
    Writer(GpuLumaMotionRing),
    /// The chroma pass, which refines the ring's fields instead of running its own pass.
    Reader(GpuLumaMotionRing),
}
