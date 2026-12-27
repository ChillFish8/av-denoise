use super::consts::{
    AUTOCOV_LEN,
    CHROMA_PLANES,
    FRAME_REMOVED_LEN,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    REMOVED_BIN_WORDS,
    REMOVED_BINS,
    STRENGTH_GROUPS,
};

/// The grain statistics of up to 24 consecutive completed frames of one scene.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GrainChunk {
    /// How many completed frames the chunk covers.
    pub frames: u32,
    /// Each frame's grouped lag sums and pixel counts in frame order, 752 values per luma frame.
    ///
    /// A chroma frame holds the Cb table and then the Cr table, each in the luma layout. Empty
    /// when the table is not measured.
    pub frame_tables: Vec<f32>,
    /// Each frame's persistence sums in frame order, 24 values per luma frame and 6 per chroma
    /// frame.
    pub frame_records: Vec<f64>,
    /// Each frame's sigma and 5-knot curves, 6 values per luma frame and 12 per chroma frame.
    pub frame_sigma: Vec<f32>,
    /// Per-frame motion calm weight in `0.0..=1.0`, one value per luma frame. Empty defaults to
    /// `1.0` per frame.
    pub frame_calm: Vec<f32>,
    /// Each frame's smooth-cell removed-grain bin sums (`[count, sum, sum_sq]` x 16 bins = 48
    /// values per luma frame, 96 per chroma frame). Empty when unmeasured.
    pub frame_removed: Vec<f32>,
    /// Each frame's `16x16` plane-detrended spatial AR grouped lag sums and pixel counts, 752
    /// values per luma frame and 1504 per chroma frame. Empty when unmeasured.
    pub frame_spatial_tables: Vec<f32>,
}

/// Summed table statistics of one or more frames, the inputs the table fit reads.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TableSums {
    /// The 46 source lag sums of each strength group.
    pub autocov: Vec<f64>,
    /// How many source pixels each strength group's sums cover.
    pub pixels: Vec<f64>,
}

/// Summed smooth-cell removed-grain bin statistics across one or more frames.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RemovedSums {
    /// Smooth pixel counts per luma bin (chroma pools into bin 0).
    pub count: [f64; REMOVED_BINS],
    /// Sum of `input - out_t` per bin.
    pub sum: [f64; REMOVED_BINS],
    /// Sum of `(input - out_t)^2` per bin.
    pub sum_sq: [f64; REMOVED_BINS],
}

/// The grain chunks drained from each plane group, in frame order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GrainChunks {
    /// Chunks measured on luma.
    pub luma: Vec<GrainChunk>,
    /// Chunks measured on the two chroma planes.
    pub chroma: Vec<GrainChunk>,
}

/// A [GrainChunk] tagged with the 0-based stream frame index of its first frame.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexedGrainChunk {
    /// Stream-local 0-based frame index of the first frame in `chunk`.
    pub first_stream_frame: u32,
    pub chunk: GrainChunk,
}

/// The indexed grain chunks drained from each plane group, in frame order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IndexedGrainChunks {
    /// Indexed chunks measured on luma.
    pub luma: Vec<IndexedGrainChunk>,
    /// Indexed chunks measured on the two chroma planes.
    pub chroma: Vec<IndexedGrainChunk>,
}

impl GrainChunk {
    pub fn empty() -> Self {
        Self::default()
    }

    /// The chunk's temporal table statistics, the sum of its frames.
    pub(crate) fn summed_table(&self) -> TableSums {
        sum_luma_tables(&self.frame_tables)
    }

    /// The chunk's temporal table statistics of chroma plane `plane`, 0 for Cb and 1 for Cr,
    /// summed over its frames.
    pub(crate) fn summed_chroma_table(&self, plane: usize) -> TableSums {
        sum_chroma_tables(&self.frame_tables, plane)
    }

    /// The chunk's `16x16` spatial AR table statistics, the sum of its frames.
    pub(crate) fn summed_spatial_table(&self) -> TableSums {
        sum_luma_tables(&self.frame_spatial_tables)
    }

    /// The chunk's `16x16` spatial AR table statistics of chroma plane `plane`, 0 for Cb and 1
    /// for Cr, summed over its frames.
    pub(crate) fn summed_chroma_spatial_table(&self, plane: usize) -> TableSums {
        sum_chroma_tables(&self.frame_spatial_tables, plane)
    }

    /// The chunk's luma smooth-cell removed-grain statistics, summed over its frames.
    pub(crate) fn summed_removed(&self) -> RemovedSums {
        let mut sums = RemovedSums::zeroed();
        let (frame_removed, _) = self.frame_removed.as_chunks::<FRAME_REMOVED_LEN>();
        for frame in frame_removed {
            sums.add_frame(frame);
        }

        sums
    }

    /// The chunk's chroma smooth-cell removed-grain statistics for `plane` (0 for Cb, 1 for Cr),
    /// summed over its frames.
    pub(crate) fn summed_chroma_removed(&self, plane: usize) -> RemovedSums {
        let mut sums = RemovedSums::zeroed();
        let (frame_removed, _) = self.frame_removed.as_chunks::<FRAME_REMOVED_LEN>();
        let plane_frames = frame_removed.iter().skip(plane).step_by(CHROMA_PLANES);
        for frame in plane_frames {
            sums.add_frame(frame);
        }

        sums
    }

    /// Per-frame calm weights in `f64`, defaulting to `1.0` for every frame when `frame_calm` is
    /// empty (such as in legacy `.avds` v2.0 files).
    pub(crate) fn frame_calm_weights(&self) -> Vec<f64> {
        if self.frame_calm.is_empty() {
            return vec![1.0_f64; self.frames as usize];
        }

        self.frame_calm.iter().map(|&weight| f64::from(weight)).collect()
    }
}

fn sum_luma_tables(tables: &[f32]) -> TableSums {
    let mut sums = TableSums::zeroed();
    let (frame_tables, _) = tables.as_chunks::<FRAME_TABLE_LEN>();
    for frame_table in frame_tables {
        sums.add_frame(frame_table);
    }

    sums
}

fn sum_chroma_tables(tables: &[f32], plane: usize) -> TableSums {
    let mut sums = TableSums::zeroed();
    let (frame_tables, _) = tables.as_chunks::<FRAME_TABLE_LEN>();
    let plane_tables = frame_tables.iter().skip(plane).step_by(CHROMA_PLANES);
    for plane_table in plane_tables {
        sums.add_frame(plane_table);
    }

    sums
}

impl Default for RemovedSums {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl RemovedSums {
    pub(crate) fn zeroed() -> Self {
        Self {
            count: [0.0; REMOVED_BINS],
            sum: [0.0; REMOVED_BINS],
            sum_sq: [0.0; REMOVED_BINS],
        }
    }

    pub(crate) fn add(&mut self, other: &RemovedSums) {
        add_sums(&mut self.count, &other.count);
        add_sums(&mut self.sum, &other.sum);
        add_sums(&mut self.sum_sq, &other.sum_sq);
    }

    fn add_frame(&mut self, frame_removed: &[f32; FRAME_REMOVED_LEN]) {
        let (bins, _) = frame_removed.as_chunks::<REMOVED_BIN_WORDS>();
        for (bin, values) in bins.iter().enumerate() {
            self.count[bin] += f64::from(values[0]);
            self.sum[bin] += f64::from(values[1]);
            self.sum_sq[bin] += f64::from(values[2]);
        }
    }
}

impl Default for TableSums {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl TableSums {
    pub(crate) fn zeroed() -> Self {
        Self {
            autocov: vec![0.0; STRENGTH_GROUPS * LAG_COUNT],
            pixels: vec![0.0; STRENGTH_GROUPS],
        }
    }

    pub(crate) fn add(&mut self, other: &TableSums) {
        add_sums(&mut self.autocov, &other.autocov);
        add_sums(&mut self.pixels, &other.pixels);
    }

    /// Adds one frame's table statistics, laid out as in [GrainChunk::frame_tables].
    fn add_frame(&mut self, frame_table: &[f32; FRAME_TABLE_LEN]) {
        let (records, _) = frame_table.as_chunks::<AUTOCOV_LEN>();
        let (targets, _) = self.autocov.as_chunks_mut::<LAG_COUNT>();
        let groups = targets.iter_mut().zip(self.pixels.iter_mut());
        for ((target, pixels), record) in groups.zip(records) {
            add_frame_sums(target, &record[..LAG_COUNT]);
            *pixels += record[LAG_COUNT] as f64;
        }
    }

    /// The 46 lag sums of one strength group.
    pub(crate) fn group_autocov(&self, group: usize) -> &[f64] {
        &self.autocov[group * LAG_COUNT..(group + 1) * LAG_COUNT]
    }
}

fn add_sums(target: &mut [f64], extra: &[f64]) {
    for (sum, more) in target.iter_mut().zip(extra.iter()) {
        *sum += more;
    }
}

/// Adds one frame's f32 sums into f64 totals.
fn add_frame_sums(target: &mut [f64], extra: &[f32]) {
    for (sum, &more) in target.iter_mut().zip(extra.iter()) {
        *sum += more as f64;
    }
}
