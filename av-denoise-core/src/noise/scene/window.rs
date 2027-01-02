use std::sync::Arc;

use super::cells::cell_fields;
use super::fit::CellSample;

/// The most cells one frame gives a scene window.
pub(crate) const FRAME_SAMPLE_CELLS: usize = 4096;

/// Entries of a frame-indexed store, each tagged with its stream frame.
///
/// Frame `frame` lives in slot `frame % capacity`, so the store keeps only the latest frames.
struct FrameSlots<T> {
    slots: Vec<Option<(u64, T)>>,
}

impl<T> FrameSlots<T> {
    fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "a frame store holds at least one frame");

        let slots = (0..capacity).map(|_| None).collect();
        Self { slots }
    }

    fn slot(&self, frame: u64) -> usize {
        let capacity = self.slots.len() as u64;
        (frame % capacity) as usize
    }

    fn insert(&mut self, frame: u64, value: T) -> Option<(u64, T)> {
        let slot = self.slot(frame);
        self.slots[slot].replace((frame, value))
    }

    fn get(&self, frame: u64) -> Option<&T> {
        let slot = self.slot(frame);
        match &self.slots[slot] {
            Some((stored, value)) if *stored == frame => Some(value),
            _ => None,
        }
    }

    #[cfg(any(feature = "vulkan", feature = "metal"))]
    fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
    }
}

/// One frame's raw cell readings and pre-converted window samples.
struct FrameRecord {
    #[cfg(test)]
    readings: Arc<[f32]>,
    sampled: Arc<[CellSample]>,
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    sigma_cells: Option<Vec<[f32; 3]>>,
}

/// The cell readings of the latest stream frames.
///
/// Each frame holds [FIELDS](crate::noise::scene::cells::cell_fields::FIELDS) values per cell, cells
/// in row order.
pub(crate) struct CellHistory {
    #[cfg(test)]
    columns: u32,
    #[cfg(test)]
    rows: u32,
    /// The cells a window samples from each frame, the same for every frame.
    #[cfg(test)]
    sampled: Vec<usize>,
    frames: FrameSlots<FrameRecord>,
}

impl CellHistory {
    /// An empty history of a `columns` by `rows` cell grid that keeps the latest `capacity` frames.
    pub(crate) fn new(columns: u32, rows: u32, capacity: usize) -> Self {
        #[cfg(not(test))]
        let _ = (columns, rows);
        let frames = FrameSlots::new(capacity);

        Self {
            #[cfg(test)]
            columns,
            #[cfg(test)]
            rows,
            #[cfg(test)]
            sampled: sampled_cells(columns, rows),
            frames,
        }
    }

    /// Stores the readings of stream frame `frame`.
    ///
    /// # Panics
    ///
    /// Panics when `readings` does not hold one reading per cell.
    #[cfg(test)]
    pub(crate) fn record(&mut self, frame: u64, readings: impl Into<Arc<[f32]>>) {
        let readings: Arc<[f32]> = readings.into();
        let cells = (self.columns * self.rows) as usize;
        let fields = cell_fields::FIELDS as usize;
        let expected = cells * fields;
        assert_eq!(readings.len(), expected, "the readings hold one reading per cell");

        let mut sampled = Vec::with_capacity(self.sampled.len());
        for &cell in &self.sampled {
            let start = cell * fields;
            let reading = &readings[start..start + fields];
            let sample = cell_sample(reading);
            sampled.push(sample);
        }

        let sampled: Arc<[CellSample]> = Arc::from(sampled);
        let entry = FrameRecord {
            readings,
            sampled,
            #[cfg(any(feature = "vulkan", feature = "metal"))]
            sigma_cells: None,
        };
        let _ = self.frames.insert(frame, entry);
    }

    /// Stores pre-sampled cell words and `[luma, cb, cr]` sigma triplets for stream frame `frame`,
    /// returning any evicted `sigma_cells` buffer for reuse.
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    pub(crate) fn record_sampled(
        &mut self,
        frame: u64,
        raw_sampled: &[f32],
        sigma_cells: Vec<[f32; 3]>,
    ) -> Option<Vec<[f32; 3]>> {
        let fields = cell_fields::FIELDS as usize;
        let mut sampled = Vec::with_capacity(raw_sampled.len() / fields);
        for reading in raw_sampled.chunks_exact(fields) {
            sampled.push(cell_sample(reading));
        }

        let sampled: Arc<[CellSample]> = Arc::from(sampled);
        let entry = FrameRecord {
            #[cfg(test)]
            readings: Arc::from([]),
            sampled,
            sigma_cells: Some(sigma_cells),
        };
        let evicted = self.frames.insert(frame, entry);
        evicted.and_then(|(_, record)| record.sigma_cells)
    }

    #[cfg(test)]
    pub(crate) fn readings(&self, frame: u64) -> Option<&[f32]> {
        let entry = self.frames.get(frame)?;
        Some(&entry.readings)
    }

    #[cfg(any(feature = "vulkan", feature = "metal"))]
    pub(crate) fn sigma_cells(&self, frame: u64) -> Option<&[[f32; 3]]> {
        let entry = self.frames.get(frame)?;
        entry.sigma_cells.as_deref()
    }

    pub(crate) fn sampled_arc(&self, frame: u64) -> Option<Arc<[CellSample]>> {
        let entry = self.frames.get(frame)?;
        Some(Arc::clone(&entry.sampled))
    }

    #[cfg(any(feature = "vulkan", feature = "metal"))]
    pub(crate) fn clear(&mut self) {
        self.frames.clear();
    }
}

/// The cut flags of the latest adjacent frame pairs.
pub(crate) struct CutHistory {
    /// Each pair's flag, stored at its later frame.
    pairs: FrameSlots<bool>,
}

impl CutHistory {
    /// An empty history that keeps the pairs ending at the latest `capacity` frames.
    pub(crate) fn new(capacity: usize) -> Self {
        let pairs = FrameSlots::new(capacity);
        Self { pairs }
    }

    /// Stores whether a scene cut sits between frame `later - 1` and frame `later`.
    pub(crate) fn record(&mut self, later: u64, cut: bool) {
        let _ = self.pairs.insert(later, cut);
    }

    #[cfg(any(feature = "vulkan", feature = "metal"))]
    pub(crate) fn clear(&mut self) {
        self.pairs.clear();
    }

    /// Whether frames `later - 1` and `later` are known to be in the same scene.
    fn joins(&self, later: u64) -> bool {
        self.pairs.get(later) == Some(&false)
    }

    /// Returns the first frame in `first..=centre` reachable from `centre` without crossing a cut.
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    pub(crate) fn first_frame_after_cut(&self, centre: u64, first: u64) -> u64 {
        let mut scene_first = centre;
        while scene_first > first {
            if !self.joins(scene_first) {
                break;
            }
            scene_first -= 1;
        }

        scene_first
    }

    /// Returns the last frame in `centre..=last` reachable from `centre` without crossing a cut.
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    pub(crate) fn last_frame_before_cut(&self, centre: u64, last: u64) -> u64 {
        let mut scene_last = centre;
        for frame in centre + 1..=last {
            if !self.joins(frame) {
                break;
            }
            scene_last = frame;
        }

        scene_last
    }
}

/// Shared per-frame sample slices strictly within `scene_first..=scene_last`, in the same
/// centre-first order as [window_sample_slices].
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn window_sample_slices_in(
    centre: u64,
    cells: &CellHistory,
    scene_first: u64,
    scene_last: u64,
) -> Vec<Arc<[CellSample]>> {
    let Some(centre_samples) = cells.sampled_arc(centre) else {
        return Vec::new();
    };

    let max_frames = (scene_last.saturating_sub(scene_first) + 1) as usize;
    let mut frames = Vec::with_capacity(max_frames);
    frames.push(centre_samples);

    for frame in (scene_first..centre).rev() {
        let Some(frame_samples) = cells.sampled_arc(frame) else {
            break;
        };

        frames.push(frame_samples);
    }

    for frame in (centre + 1)..=scene_last {
        let Some(frame_samples) = cells.sampled_arc(frame) else {
            break;
        };

        frames.push(frame_samples);
    }

    frames
}

/// Shared per-frame sample slices within `radius` of `centre` that share its scene.
///
/// The window stops before a scene cut or a pair with no recorded flag. A frame with no readings
/// reads as a stream end.
#[cfg(test)]
pub(crate) fn window_sample_slices(
    centre: u64,
    cells: &CellHistory,
    cuts: &CutHistory,
    radius: u32,
) -> Vec<Arc<[CellSample]>> {
    let Some(centre_samples) = cells.sampled_arc(centre) else {
        return Vec::new();
    };

    let max_frames = (2 * radius + 1) as usize;
    let mut frames = Vec::with_capacity(max_frames);
    frames.push(centre_samples);
    let reach = u64::from(radius);

    let earliest = centre.saturating_sub(reach);
    for frame in (earliest..centre).rev() {
        if !cuts.joins(frame + 1) {
            break;
        }

        let Some(frame_samples) = cells.sampled_arc(frame) else {
            break;
        };

        frames.push(frame_samples);
    }

    let latest = centre.saturating_add(reach);
    for frame in centre + 1..=latest {
        if !cuts.joins(frame) {
            break;
        }

        let Some(frame_samples) = cells.sampled_arc(frame) else {
            break;
        };

        frames.push(frame_samples);
    }

    frames
}

/// The cell samples of the frames within `radius` of `centre` that share its scene.
///
/// The window stops before a scene cut or a pair with no recorded flag. A frame with no readings
/// reads as a stream end. Each frame gives the same cells, at most [FRAME_SAMPLE_CELLS], chosen by a
/// hash of their position.
#[cfg(test)]
pub(crate) fn window_samples(
    centre: u64,
    cells: &CellHistory,
    cuts: &CutHistory,
    radius: u32,
) -> Vec<CellSample> {
    let frames = window_sample_slices(centre, cells, cuts, radius);
    let total: usize = frames.iter().map(|slice| slice.len()).sum();
    let mut samples = Vec::with_capacity(total);

    for frame_samples in &frames {
        samples.extend_from_slice(frame_samples);
    }

    samples
}

/// The sample of one cell reading.
pub(crate) fn cell_sample(reading: &[f32]) -> CellSample {
    let field = |index: u32| reading[index as usize];

    let mut sample = CellSample {
        level: field(cell_fields::LEVEL),
        spatial_mid: field(cell_fields::SPATIAL_MID),
        spatial_fine: field(cell_fields::SPATIAL_FINE),
        motion: field(cell_fields::MOTION),
        conf_mean: field(cell_fields::CONF_MEAN),
        luma: field(cell_fields::LUMA),
        luma_min: field(cell_fields::LUMA_MIN),
        luma_max: field(cell_fields::LUMA_MAX),
        looks: field(cell_fields::LOOKS),
        saturation: 0.0,
        hue_cos: 0.0,
        hue_sin: 0.0,
    };

    let cb = field(cell_fields::CB);
    let cr = field(cell_fields::CR);
    sample.set_chroma(cb, cr);

    sample
}

/// The cells, in row order, whose position hash is a multiple of the grid's stride.
///
/// The stride keeps about [FRAME_SAMPLE_CELLS] cells, and the list stops there.
pub(crate) fn sampled_cells(columns: u32, rows: u32) -> Vec<usize> {
    let cells = (columns * rows) as usize;
    let stride = cells.div_ceil(FRAME_SAMPLE_CELLS).max(1) as u32;
    let mut sampled = Vec::with_capacity(cells.min(FRAME_SAMPLE_CELLS));

    for row in 0..rows {
        for column in 0..columns {
            let hash = position_hash(row, column);
            if !hash.is_multiple_of(stride) {
                continue;
            }

            let index = (row * columns + column) as usize;
            sampled.push(index);
            if sampled.len() == FRAME_SAMPLE_CELLS {
                return sampled;
            }
        }
    }

    sampled
}

/// A well mixed hash of a cell position.
fn position_hash(row: u32, column: u32) -> u32 {
    let row_part = row.wrapping_mul(0x8DA6_B343);
    let column_part = column.wrapping_mul(0xD816_3841);
    let mut hash = row_part ^ column_part;

    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x7FEB_352D);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x846C_A68B);
    hash ^= hash >> 16;

    hash
}
