/// The least grain variance the cut flags, grouping confidence and recalculation read, one 8-bit
/// code value squared.
///
/// A clean clip reads a variance near zero, which would treat every residual as a mismatch.
#[cfg(test)]
pub(crate) const V_FLOOR: f32 = (1.0 / 255.0) * (1.0 / 255.0);

/// The knobs of the hierarchical motion pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PassParams {
    pub lambda_flat: f32,
    pub ratio_knee: f32,
    pub lambda_min: f32,
    pub recalc_k: f32,
    pub recalc_radius: u32,
    pub lk_rounds: u32,
    pub lk_edge_px: u32,
    pub lk_clip: f32,
    pub guide_quantile: f32,
    pub cut_share: f32,
    pub cut_factor: f32,
    /// The share of its unrelated energy a level-1 block's cost must pass to count toward a cut.
    pub cut_mismatch: f32,
    /// The share of `v` per pixel that every part of a level-1 block must pass in unrelated energy
    /// for the block to count toward a cut.
    pub cut_part_factor: f32,
}

impl Default for PassParams {
    fn default() -> Self {
        Self {
            lambda_flat: 2.0,
            ratio_knee: 4.0,
            lambda_min: 0.5,
            recalc_k: 3.0,
            recalc_radius: 2,
            lk_rounds: 3,
            lk_edge_px: 2,
            lk_clip: 1.5,
            guide_quantile: 0.25,
            cut_share: 0.5,
            cut_factor: 8.0,
            cut_mismatch: 0.5,
            cut_part_factor: 0.0,
        }
    }
}

/// One level of the motion search.
///
/// `block`, `step` and `radius` are in pixels. The level searches the frame blurred by `blur`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LevelSpec {
    pub block: u32,
    pub step: u32,
    pub radius: u32,
    pub blur: f32,
}

/// The coarse to fine levels of the search, finest last.
pub(crate) const LEVELS: [LevelSpec; 3] = [
    LevelSpec {
        block: 64,
        step: 32,
        radius: 12,
        blur: 2.0,
    },
    LevelSpec {
        block: 32,
        step: 16,
        radius: 2,
        blur: 1.5,
    },
    LevelSpec {
        block: 16,
        step: 8,
        radius: 2,
        blur: 1.0,
    },
];

/// How many frame pixels along each axis one pixel of the coarse level's guide averages.
pub(crate) const COARSE_SCALE: u32 = 4;

/// The level before level 1, which finds fast motion the camera does not predict.
///
/// It searches the level-1 guide averaged over [COARSE_SCALE] squares, so its sizes are in
/// coarse pixels. Its block covers 128 frame pixels and its radius reaches 96.
pub(crate) const COARSE: LevelSpec = LevelSpec {
    block: 32,
    step: 16,
    radius: 24,
    blur: LEVELS[0].blur,
};

/// The coarse level of adjacent frames, whose shorter reach keeps far matches from hiding a cut.
pub(crate) const COARSE_STEP: LevelSpec = LevelSpec { radius: 12, ..COARSE };

// A coarse block under 16 pixels matches grain rather than the picture.
const _: () = assert!(COARSE.block >= 16);

// Level 1 reads the coarse grid as its parent at half its resolution.
const _: () = assert!(COARSE.step * COARSE_SCALE == 2 * LEVELS[0].step);

/// The last level of the search, whose field the grain stats and the fine level read.
pub(crate) const LEVEL3: LevelSpec = LEVELS[LEVELS.len() - 1];

/// The final level, whose grid the ring stores.
pub(crate) const FINE: LevelSpec = LevelSpec {
    block: 8,
    step: 4,
    radius: 2,
    blur: 1.0,
};

// The recalculation reads the level-3 grid as the fine grid at half its resolution.
const _: () = assert!(LEVEL3.step == 2 * FINE.step);
