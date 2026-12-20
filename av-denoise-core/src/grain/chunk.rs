use super::consts::{AUTOCOV_LEN, CHROMA_PLANES, FRAME_TABLE_LEN, LAG_COUNT, STRENGTH_GROUPS};

/// The grain statistics of up to 24 consecutive completed frames of one scene.
#[derive(Debug, Clone, PartialEq)]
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
}

/// Summed table statistics of one or more frames, the inputs the table fit reads.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TableSums {
    /// The 46 source lag sums of each strength group.
    pub autocov: Vec<f64>,
    /// How many source pixels each strength group's sums cover.
    pub pixels: Vec<f64>,
}

/// The grain chunks drained from each plane group, in frame order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GrainChunks {
    /// Chunks measured on luma.
    pub luma: Vec<GrainChunk>,
    /// Chunks measured on the two chroma planes.
    pub chroma: Vec<GrainChunk>,
}

impl GrainChunk {
    pub fn empty() -> Self {
        Self {
            frames: 0,
            frame_tables: Vec::new(),
            frame_records: Vec::new(),
            frame_sigma: Vec::new(),
        }
    }

    /// The chunk's table statistics, the sum of its frames.
    pub(crate) fn summed_table(&self) -> TableSums {
        let mut sums = TableSums::zeroed();
        let (frame_tables, _) = self.frame_tables.as_chunks::<FRAME_TABLE_LEN>();
        for frame_table in frame_tables {
            sums.add_frame(frame_table);
        }

        sums
    }

    /// The chunk's table statistics of chroma plane `plane`, 0 for Cb and 1 for Cr, summed over
    /// its frames.
    pub(crate) fn summed_chroma_table(&self, plane: usize) -> TableSums {
        let mut sums = TableSums::zeroed();
        let (frame_tables, _) = self.frame_tables.as_chunks::<FRAME_TABLE_LEN>();
        let plane_tables = frame_tables.iter().skip(plane).step_by(CHROMA_PLANES);
        for plane_table in plane_tables {
            sums.add_frame(plane_table);
        }

        sums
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
