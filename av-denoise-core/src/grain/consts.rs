/// Side length of a measured block in pixels.
pub(crate) const CELL: u32 = 8;
/// Side length of a `16x16` plane-detrended spatial AR cell in pixels.
pub(crate) const SPATIAL_CELL: u32 = 16;
pub(crate) const STD_BUCKETS: usize = 64;
/// The 46 half-plane autocovariance lags, with `dy` in `0..=3` and `dx` in `-6..=6`.
pub(crate) const LAG_COUNT: usize = 46;
/// The lag sums plus the accepted pixel count.
pub(crate) const AUTOCOV_LEN: usize = LAG_COUNT + 1;
/// Groups of neighbouring std buckets, each with its own autocovariance record.
pub(crate) const STRENGTH_GROUPS: usize = 16;
pub(crate) const BUCKETS_PER_GROUP: usize = STD_BUCKETS / STRENGTH_GROUPS;
/// One autocovariance record per strength group.
pub(crate) const GROUPED_AUTOCOV_LEN: usize = STRENGTH_GROUPS * AUTOCOV_LEN;
/// Values in one frame's table statistics, the grouped lag sums and pixel counts.
pub(crate) const FRAME_TABLE_LEN: usize = GROUPED_AUTOCOV_LEN;
/// Number of luma knots stored per plane sigma curve.
pub(crate) const CURVE_KNOTS: usize = 5;
/// The 8-bit luma values of the five curve knots.
pub(crate) const CURVE_LUMA_KNOTS: [u8; CURVE_KNOTS] = [0, 64, 128, 192, 255];
/// Values in one luma frame's sigma reading, the frame sigma followed by the 5-knot luma curve.
pub(crate) const LUMA_SIGMA_LEN: usize = 1 + CURVE_KNOTS;
/// Values in one chroma frame's sigma reading, Cb/Cr sigmas followed by Cb and Cr 5-knot curves.
pub(crate) const CHROMA_SIGMA_LEN: usize = CHROMA_PLANES + CHROMA_PLANES * CURVE_KNOTS;
/// One cell's autocovariance record followed by its strength group.
pub(crate) const PARTIAL_LEN: usize = AUTOCOV_LEN + 1;
/// Number of luma bins for smooth-cell removed-grain variance measurement.
pub(crate) const REMOVED_BINS: usize = 16;
/// Values per removed-grain bin (`[count, sum, sum_sq]`).
pub(crate) const REMOVED_BIN_WORDS: usize = 3;
/// Values in one frame-plane's removed-grain statistics (`16 * 3 = 48`).
pub(crate) const FRAME_REMOVED_LEN: usize = REMOVED_BINS * REMOVED_BIN_WORDS;
/// Values in one cell's removed-grain partial (`[count, sum, sum_sq, bin]`).
pub(crate) const REMOVED_PARTIAL_LEN: usize = 4;
/// Minimum chunk mean calm weight required to split a scene segment on sigma drift.
pub(crate) const MIN_SPLIT_CALM: f64 = 0.50;
/// Lower clamp on per-frame calm weights in weighted medians.
pub(crate) const MIN_FRAME_CALM_WEIGHT: f64 = 0.20;
/// Minimum smooth `16x16` spatial pixels in a single low-calm chunk to corroborate a segment split.
pub(crate) const MIN_LOW_CALM_SPLIT_SPATIAL_PIXELS: f64 = 10_000.0;
/// Maximum ratio between `chunk_median` and `spatial_anchor` (in the drift direction) allowed for
/// a low-calm chunk to split a segment.
pub(crate) const LOW_CALM_SPATIAL_TOL: f64 = 1.35;
/// Open-segment sigma below which a spatially-corroborated chunk may split as a fade-in exit
/// without requiring a second drifted chunk ahead.
pub(crate) const FADE_EXIT_SIGMA: f64 = 0.50 / 255.0;
/// Headroom multiplier for the smooth-cell removed-grain variance ceiling.
pub(crate) const REMOVED_CEILING_KAPPA: f64 = 1.35;
/// Minimum tent weight at a luma knot for a removed-grain bin to support that knot (`+/-32` codes).
pub(crate) const MIN_REMOVED_KNOT_WEIGHT: f64 = 0.50;
/// Minimum lag-1 persistence before persistence-aware target strength recovery engages.
pub(crate) const PERSIST_RECOVER_MIN_P1: f64 = 0.30;
/// Lag-1 persistence at which persistence-aware strength recovery reaches full theoretical headroom.
pub(crate) const PERSIST_RECOVER_FULL_P1: f64 = 0.45;
/// Maximum persistence value used in `1 / sqrt(1 - p1)` temporal-cancellation recovery.
pub(crate) const PERSIST_RECOVER_MAX_P1: f64 = 0.90;
/// Hard ceiling on the persistence-recovery target multiplier.
pub(crate) const MAX_PERSIST_BOOST: f64 = 2.5;
/// Minimum normalized base sigma (`0.30` 8-bit codes) required before persistence recovery runs.
pub(crate) const MIN_PERSIST_RECOVER_SIGMA: f64 = 0.30 / 255.0;
/// Maximum ratio `spatial_anchor / debiased_temporal_anchor` allowed before a segment treats
/// `SPAT(16x16)` as shading/texture-contaminated and falls back to `TEMP(8x8)`.
pub(crate) const SPATIAL_CONTAM_RATIO: f64 = 2.0;
/// Maximum `TEMP(8x8)` lag-1 correlation at which the non-AR(1) DC-pole contamination check
/// evaluates `SPAT(16x16)`.
pub(crate) const SPATIAL_CONTAM_PEAK_TEMP_MAX_RHO1: f64 = 0.20;
/// Minimum `SPAT(16x16)` spectral `peak_ratio` before non-AR(1) DC-pole excess can reject `SPAT`.
pub(crate) const SPATIAL_CONTAM_PEAK_MIN: f64 = 6.0;
/// Minimum `peak_ratio_spat / peak_ratio_temp` ratio required to reject `SPAT` on low-correlation
/// `TEMP` scenes.
pub(crate) const SPATIAL_CONTAM_PEAK_MULT: f64 = 4.0;
/// Minimum multiple of the isotropic 2D AR(1) peak ratio `((1 + rho1) / (1 - rho1))^2` at which
/// `SPAT(16x16)` is classified as multi-lag artwork/shading DC contamination.
pub(crate) const SPATIAL_CONTAM_AR1_EXCESS: f64 = 2.0;
/// Upper clamp on `rho1_spat` when computing the reference isotropic 2D AR(1) peak ratio.
pub(crate) const SPATIAL_CONTAM_AR1_MAX_RHO1: f64 = 0.85;
/// Maximum bit depth affected by 8-bit dark-shadow quantization AR dilution.
pub(crate) const DARK_SHADOW_SNR_MAX_BITS: u32 = 8;
/// Maximum pixel-weighted median std (`1.25` 8-bit codes) treated as dark-shadow quantization
/// diluted when a higher-SNR midtone/highlight curve exists.
pub(crate) const DARK_SHADOW_MAX_ANCHOR: f64 = 1.25 / 255.0;
/// Minimum ratio `curve_mid_peak / pixel_anchor` required to engage SNR-weighted AR pooling.
pub(crate) const DARK_SHADOW_PEAK_RATIO: f64 = 1.40;
/// Minimum strength-group lower std (`1.0` 8-bit code) eligible for SNR-weighted AR pooling,
/// excluding quantization-diluted shadow groups (`g6` and `g7`).
pub(crate) const DARK_SHADOW_MIN_GROUP_STD: f64 = 1.0 / 255.0;
/// Maximum strength-group upper std as a multiple of `curve_mid_peak` eligible for SNR-weighted
/// AR pooling, rejecting `~2x` textured outliers.
pub(crate) const DARK_SHADOW_MAX_GROUP_HIGH_MULT: f64 = 1.75;
/// Minimum smooth pixels in a luma bin for it to contribute to a knot's removed-grain ceiling.
pub(crate) const MIN_REMOVED_BIN_PIXELS: f64 = 1_024.0;
/// Minimum total smooth pixels supporting a knot (or chroma bin 0) before applying the ceiling.
pub(crate) const MIN_REMOVED_KNOT_PIXELS: f64 = 4_096.0;
/// Threads per cube that reduce one lane of every cell's partial.
pub(crate) const REDUCE_THREADS: u32 = 128;
pub(crate) const MAX_LAG_Y: i32 = 3;
pub(crate) const MAX_LAG_X: i32 = 6;
pub(crate) const AR_COEFFS: usize = 24;

/// The measured lags in record order, `dy` first and then `dx`.
pub(crate) const LAGS: [(i32, i32); LAG_COUNT] = lag_table();

/// AV1's 24 causal lag-3 offsets in coefficient order, as `(dy, dx)`.
pub(crate) const AR_OFFSETS: [(i32, i32); AR_COEFFS] = ar_offset_table();

// A measured block needs a motion confidence of at least CONF_MIN, a denoised range below
// FLAT_RANGE, a denoised mean between LUMA_LOW and LUMA_HIGH, no pixel past CLIP_LOW or CLIP_HIGH,
// and a grain std above STD_MIN. A chroma persistence cell skips the luma band.
#[cfg(test)]
pub(crate) const FLAT_RANGE: f32 = 5.0 / 255.0;
#[cfg(test)]
pub(crate) const LUMA_LOW: f32 = 20.0 / 255.0;
#[cfg(test)]
pub(crate) const LUMA_HIGH: f32 = 235.0 / 255.0;
#[cfg(test)]
pub(crate) const CLIP_LOW: f32 = 4.0 / 255.0;
#[cfg(test)]
pub(crate) const CLIP_HIGH: f32 = 251.0 / 255.0;
#[cfg(test)]
pub(crate) const CONF_MIN: f32 = 0.5;
pub(crate) const STD_MIN: f32 = 0.05 / 255.0;
/// The top std bucket edge.
pub(crate) const STD_MAX: f32 = 32.0 / 255.0;

/// The furthest frame back a persistence reading compares. Every lag from 1 to this is measured.
pub(crate) const PERSISTENCE_LAGS: usize = 8;
/// Values in one lag's part of a frame record, the cell count, the auto sum and the cross sum.
pub(crate) const LAG_RECORD_LEN: usize = 3;
/// Values in one frame's record, one part per lag.
pub(crate) const FRAME_RECORD_LEN: usize = LAG_RECORD_LEN * PERSISTENCE_LAGS;
/// The furthest frame back a chroma persistence reading compares, lag 1 only.
pub(crate) const CHROMA_LAGS: usize = 1;
/// The chroma planes a chroma record holds, Cb then Cr.
pub(crate) const CHROMA_PLANES: usize = 2;
/// Values in one chroma frame's record, each chroma plane's lag parts in turn.
pub(crate) const CHROMA_RECORD_LEN: usize = CHROMA_PLANES * CHROMA_LAGS * LAG_RECORD_LEN;
/// Fewest cells for a frame to give a reading.
pub(crate) const MIN_FRAME_CELLS: f64 = 200.0;
/// Projections kept of each cell's source pixels.
pub(crate) const PROJECTIONS: usize = 8;
/// Completed frames the persistence history holds.
pub(crate) const HISTORY_FRAMES: u32 = 9;
/// Values kept of each cell per history frame, the projections and then the flat flag.
pub(crate) const HISTORY_ENTRY_LEN: usize = PROJECTIONS + 1;
/// Threads per cube that add one block of cells at one lag.
pub(crate) const PERSIST_THREADS: u32 = 256;
/// Cells each persisting thread adds.
pub(crate) const PERSIST_CELLS_PER_THREAD: u32 = 4;
/// Cells one persisting cube adds.
pub(crate) const PERSIST_BLOCK_CELLS: u32 = PERSIST_CELLS_PER_THREAD * PERSIST_THREADS;
/// The sign of each pixel in each projection, bit `y * 8 + x` set where the pixel counts plus one.
///
/// Each pattern is an 8x8 Walsh function that changes sign at least 4 times along each axis. Each
/// ignores a cell's mean, slopes and curves, so the smooth shading of a held drawing barely counts
/// as grain that persists.
pub(crate) const PATTERNS: [u64; PROJECTIONS] = [
    0x9966_6699_9966_6699,
    0x9669_6996_6996_9669,
    0xA55A_A55A_5AA5_5AA5,
    0xAA55_AA55_AA55_AA55,
    0xA55A_5AA5_A55A_5AA5,
    0x9966_9966_6699_6699,
    0xAA55_55AA_55AA_AA55,
    0x9669_9669_9669_9669,
];

/// Fewest source pixels for a segment to solve its own texture.
pub(crate) const MIN_AR_PIXELS: f64 = 50_000.0;
/// Most completed frames per [GrainChunk](crate::grain::GrainChunk).
pub(crate) const CHUNK_FRAMES: u32 = 24;
/// The median frame sigma ratio, either way, past which a chunk starts a new segment.
pub(crate) const DRIFT: f64 = 1.15;

const fn lag_table() -> [(i32, i32); LAG_COUNT] {
    let mut table = [(0, 0); LAG_COUNT];
    let mut next = 0;
    let mut dy = 0;
    while dy <= MAX_LAG_Y {
        let mut dx = -MAX_LAG_X;
        while dx <= MAX_LAG_X {
            if dy > 0 || dx >= 0 {
                table[next] = (dy, dx);
                next += 1;
            }

            dx += 1;
        }

        dy += 1;
    }

    table
}

const fn ar_offset_table() -> [(i32, i32); AR_COEFFS] {
    let mut table = [(0, 0); AR_COEFFS];
    let mut next = 0;
    let mut dy = -3;
    while dy <= 0 {
        let mut dx = -3;
        while dx <= 3 {
            if dy < 0 || dx < 0 {
                table[next] = (dy, dx);
                next += 1;
            }

            dx += 1;
        }

        dy += 1;
    }

    table
}

/// The projection patterns split into words, the low 32 bits of each pattern first.
#[cfg(test)]
pub(crate) fn pattern_words() -> Vec<u32> {
    let mut words = Vec::with_capacity(2 * PROJECTIONS);
    for pattern in PATTERNS {
        let low_word = pattern as u32;
        let high_word = (pattern >> 32) as u32;
        words.push(low_word);
        words.push(high_word);
    }

    words
}

/// The whole 8x8 cells of a `width` by `height` plane.
pub(crate) fn cell_count(width: u32, height: u32) -> u64 {
    u64::from(width / CELL) * u64::from(height / CELL)
}

/// The whole 16x16 spatial AR cells of a `width` by `height` plane.
pub(crate) fn spatial_cell_count(width: u32, height: u32) -> u64 {
    u64::from(width / SPATIAL_CELL) * u64::from(height / SPATIAL_CELL)
}

/// Blocks of cells the persist kernel covers.
pub(crate) fn persist_blocks(width: u32, height: u32) -> u64 {
    let cells = cell_count(width, height);
    cells.div_ceil(u64::from(PERSIST_BLOCK_CELLS))
}

/// Values in the persistence history of one channel, an entry per cell for each history frame.
pub(crate) fn persistence_history_len(width: u32, height: u32) -> u64 {
    let cells = cell_count(width, height);
    cells * u64::from(HISTORY_FRAMES) * HISTORY_ENTRY_LEN as u64
}

/// Values in the persistence partials of one channel, one lag record part per block and lag.
pub(crate) fn persistence_partials_len(width: u32, height: u32, lags: usize) -> u64 {
    let blocks = persist_blocks(width, height);
    blocks * (lags * LAG_RECORD_LEN) as u64
}

/// The planes a persistence measurement reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MeasuredPlanes {
    /// The luma plane, every lag from 1 to [PERSISTENCE_LAGS].
    Luma,
    /// Both chroma planes, lag 1 only.
    Chroma,
}

impl MeasuredPlanes {
    /// Values in one frame's record.
    pub(crate) fn frame_record_len(self) -> usize {
        match self {
            MeasuredPlanes::Luma => FRAME_RECORD_LEN,
            MeasuredPlanes::Chroma => CHROMA_RECORD_LEN,
        }
    }

    /// Values in one frame's sigma reading.
    pub(crate) fn frame_sigma_len(self) -> usize {
        match self {
            MeasuredPlanes::Luma => LUMA_SIGMA_LEN,
            MeasuredPlanes::Chroma => CHROMA_SIGMA_LEN,
        }
    }

    /// The history and partials values the measurement holds over every channel it reads.
    pub(crate) fn buffer_lens(self, width: u32, height: u32) -> (u64, u64) {
        let history_len = persistence_history_len(width, height);

        match self {
            MeasuredPlanes::Luma => {
                let partials = persistence_partials_len(width, height, PERSISTENCE_LAGS);
                (history_len, partials)
            },
            MeasuredPlanes::Chroma => {
                let history = history_len * CHROMA_PLANES as u64;
                let partials = persistence_partials_len(width, height, CHROMA_LAGS) * CHROMA_PLANES as u64;
                (history, partials)
            },
        }
    }
}

/// The geometry a grain export is built for.
pub(crate) struct GrainGeometry {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    /// The motion grid's step.
    ///
    /// A cell reads the block whose step cell holds the cell's first pixel.
    pub step: u32,
    pub ring_frames: u32,
}
