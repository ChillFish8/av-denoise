use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::MotionCtx;
use super::chroma_map::{FieldLayout, Subsampling};
use super::pass::ring::PAIR_STATS_WORDS;

/// The luma pass's motion fields, mapped onto the chroma block grid for the chroma pass.
///
/// The luma pass maps its final window fields into the slot of the centre's stream frame, and the
/// chroma pass of the same frame reads them back. One slot per frame of the window is enough,
/// because luma never runs more passes ahead of chroma than that. The noise look-ahead's pair
/// fields share one more slot, since the luma pass writes a pushed frame's pair in the same push the
/// chroma pass reads it.
/// Each slot is tagged with its frame, so a read never returns another frame's fields.
///
/// The fields hold vectors only, unless the ring is built [for the motion pass](Self::for_motion_pass),
/// which adds each block's confidence and one slot per held look-ahead frame for the motion its noise
/// reading follows. Both passes must run the same motion search at the same temporal
/// radius and hold the same frames, so either both have a look-ahead or neither does.
/// [EngineSpec::validate](crate::engine::EngineSpec::validate) enforces both.
#[derive(Clone)]
pub(crate) struct LumaMotionRing {
    fields: Arc<[Handle]>,
    /// One confidence plane per neighbour for each window slot, on a ring for the motion pass.
    confidence: Option<Arc<[Handle]>>,
    /// `f32` values between two neighbours' confidence planes.
    confidence_stride: u32,
    /// Both directions of the newest look-ahead pair.
    lookahead: Handle,
    /// One field per held look-ahead frame on a ring for the motion pass, each the motion the
    /// frame's noise reading follows.
    readings: Option<Arc<[Handle]>>,
    /// The motion pass's stats words for each reading slot's frame pair.
    reading_stats: Option<Arc<[Handle]>>,
    tags: Arc<Mutex<Tags>>,
    window: FieldLayout,
    pair: FieldLayout,
    subsampling: Subsampling,
}

/// One reading slot of a [LumaMotionRing].
pub(crate) struct SharedReading {
    /// The frame's reading motion, mapped onto the chroma grid.
    pub(crate) motion: Handle,
    /// The motion pass's stats words for the frame pair the reading measures.
    pub(crate) pair_stats: Handle,
}

/// The stream frame each slot holds, `None` for an empty slot.
struct Tags {
    window: Vec<Option<u32>>,
    lookahead: Option<u32>,
    readings: Vec<Option<u32>>,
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
    /// A ring for chroma pass motion of `chroma` geometry over a window `temporal_radius` either side.
    pub(crate) fn new(
        client: &Client,
        chroma: &MotionCtx,
        temporal_radius: u32,
        subsampling: Subsampling,
    ) -> Self {
        let slots = 2 * temporal_radius + 1;
        let neighbours = u64::from(2 * temporal_radius);
        let slot_bytes = neighbours * chroma.mv_field_bytes_per_neighbour();
        let fields: Arc<[Handle]> = (0..slots).map(|_| client.empty(slot_bytes as usize)).collect();
        let lookahead_bytes = chroma.pair_slot_bytes() as usize;
        let lookahead = client.empty(lookahead_bytes);
        let tags = Tags {
            window: vec![None; slots as usize],
            lookahead: None,
            readings: Vec::new(),
        };

        Self {
            fields,
            confidence: None,
            confidence_stride: 0,
            lookahead,
            readings: None,
            reading_stats: None,
            tags: Arc::new(Mutex::new(tags)),
            window: FieldLayout::window(chroma),
            pair: FieldLayout::pair(chroma),
            subsampling,
        }
    }

    /// This ring with window slots on the `grid` of the motion pass, each with a confidence plane
    /// per neighbour, and `reading_slots` reading slots on the same grid.
    pub(crate) fn for_motion_pass(self, client: &Client, grid: &MotionCtx, reading_slots: u32) -> Self {
        let slots = self.fields.len();
        let neighbours = (slots - 1) as u64;
        let field_bytes = neighbours * grid.mv_field_bytes_per_neighbour();
        let confidence_bytes = neighbours * grid.confidence_bytes_per_neighbour();
        let fields: Arc<[Handle]> = (0..slots).map(|_| client.empty(field_bytes as usize)).collect();
        let confidence: Arc<[Handle]> = (0..slots)
            .map(|_| client.empty(confidence_bytes as usize))
            .collect();
        let reading_bytes = grid.mv_field_bytes_per_neighbour() as usize;
        let readings: Arc<[Handle]> = (0..reading_slots).map(|_| client.empty(reading_bytes)).collect();
        let stats_bytes = PAIR_STATS_WORDS as usize * size_of::<u32>();
        let reading_stats: Arc<[Handle]> = (0..reading_slots).map(|_| client.empty(stats_bytes)).collect();

        {
            let mut tags = self.lock_tags();
            tags.readings = vec![None; reading_slots as usize];
        }

        Self {
            fields,
            confidence: Some(confidence),
            confidence_stride: grid.conf_stride(),
            readings: Some(readings),
            reading_stats: Some(reading_stats),
            window: FieldLayout::window(grid),
            ..self
        }
    }

    /// Whether the window slots hold the motion pass's fields.
    pub(crate) fn holds_pass_fields(&self) -> bool {
        self.confidence.is_some()
    }

    /// The confidence planes of the window slot of centre stream frame `frame`.
    ///
    /// # Panics
    ///
    /// Panics on a ring not built for the motion pass.
    pub(crate) fn confidence_slot(&self, frame: u32) -> Handle {
        let index = self.slot_index(frame);
        let confidence = self
            .confidence
            .as_ref()
            .expect("only a ring for the motion pass holds confidence");

        confidence[index].clone()
    }

    /// The window slot of centre stream frame `frame`, tagged for it, for the luma pass to map into.
    pub(crate) fn window_slot(&self, frame: u32) -> Handle {
        let index = self.slot_index(frame);
        let mut tags = self.lock_tags();
        tags.window[index] = Some(frame);

        self.fields[index].clone()
    }

    /// The window fields of centre stream frame `frame`, or `None` if its slot holds another frame.
    pub(crate) fn read_window(&self, frame: u32) -> Option<Handle> {
        let index = self.slot_index(frame);
        let tags = self.lock_tags();
        let holds_frame = tags.window[index] == Some(frame);

        holds_frame.then(|| self.fields[index].clone())
    }

    /// The look-ahead slot, tagged for stream frame `frame`, for the luma pass to map its pair into.
    pub(crate) fn lookahead_slot(&self, frame: u32) -> Handle {
        let mut tags = self.lock_tags();
        tags.lookahead = Some(frame);

        self.lookahead.clone()
    }

    /// The look-ahead pair of stream frame `frame`, or `None` if the slot holds another frame.
    pub(crate) fn read_lookahead(&self, frame: u32) -> Option<Handle> {
        let tags = self.lock_tags();
        let holds_frame = tags.lookahead == Some(frame);

        holds_frame.then(|| self.lookahead.clone())
    }

    /// The reading slot of stream frame `frame`, tagged for it, for the luma pass to write the motion
    /// and pair stats of the frame's noise reading into.
    ///
    /// # Panics
    ///
    /// Panics on a ring not built for the motion pass.
    pub(crate) fn reading_slot(&self, frame: u32) -> SharedReading {
        let index = self.reading_index(frame);
        let mut tags = self.lock_tags();
        tags.readings[index] = Some(frame);

        self.shared_reading(index)
    }

    /// The motion and pair stats the noise reading of stream frame `frame` follows, or `None` if its
    /// slot holds another frame.
    pub(crate) fn read_reading(&self, frame: u32) -> Option<SharedReading> {
        self.readings.as_ref()?;

        let index = self.reading_index(frame);
        let tags = self.lock_tags();
        let holds_frame = tags.readings[index] == Some(frame);

        holds_frame.then(|| self.shared_reading(index))
    }

    fn reading_index(&self, frame: u32) -> usize {
        let readings = self
            .readings
            .as_ref()
            .expect("only a ring for the motion pass holds readings");

        frame as usize % readings.len()
    }

    fn shared_reading(&self, index: usize) -> SharedReading {
        let readings = self
            .readings
            .as_ref()
            .expect("only a ring for the motion pass holds readings");
        let reading_stats = self
            .reading_stats
            .as_ref()
            .expect("a ring with readings holds their stats");

        SharedReading {
            motion: readings[index].clone(),
            pair_stats: reading_stats[index].clone(),
        }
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
        tags.lookahead = None;
        tags.readings.fill(None);
    }

    /// `f32` values between two neighbours' confidence planes, on a ring for the motion pass.
    pub(crate) fn confidence_stride(&self) -> u32 {
        self.confidence_stride
    }

    /// The chroma pass's window field layout the window slots hold.
    pub(crate) fn window_layout(&self) -> FieldLayout {
        self.window
    }

    /// The chroma pass's pair field layout the look-ahead slot holds.
    pub(crate) fn pair_layout(&self) -> FieldLayout {
        self.pair
    }

    pub(crate) fn subsampling(&self) -> Subsampling {
        self.subsampling
    }

    fn slot_index(&self, frame: u32) -> usize {
        frame as usize % self.fields.len()
    }

    fn lock_tags(&self) -> MutexGuard<'_, Tags> {
        self.tags.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The part a pass plays in a [LumaMotionRing].
#[derive(Debug, Clone)]
pub(crate) enum RingRole {
    /// The luma pass, which maps its window and look-ahead fields into the ring.
    Writer(LumaMotionRing),
    /// The chroma pass, which refines the ring's fields instead of searching its own.
    Reader(LumaMotionRing),
}
