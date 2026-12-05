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
        }
    }
}

/// One level of the motion search.
///
/// `block`, `step` and `radius` are in full-resolution pixels. The level searches a plane reduced
/// by `decimation` in each direction, so on that plane a block spans `block / decimation` samples
/// and the search reaches `radius / decimation` samples, rounded up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LevelSpec {
    pub block: u32,
    pub step: u32,
    pub radius: u32,
    pub blur: f32,
    pub decimation: u32,
}

impl LevelSpec {
    /// The block size on the decimated plane.
    pub(crate) fn decimated_block(&self) -> u32 {
        self.block / self.decimation
    }

    /// The block step on the decimated plane.
    pub(crate) fn decimated_step(&self) -> u32 {
        self.step / self.decimation
    }

    /// The search radius on the decimated plane.
    pub(crate) fn decimated_radius(&self) -> u32 {
        self.radius.div_ceil(self.decimation)
    }
}

/// The coarse to fine levels of the search, finest last.
pub(crate) const LEVELS: [LevelSpec; 3] = [
    LevelSpec {
        block: 64,
        step: 32,
        radius: 12,
        blur: 2.0,
        decimation: 4,
    },
    LevelSpec {
        block: 32,
        step: 16,
        radius: 2,
        blur: 1.5,
        decimation: 2,
    },
    LevelSpec {
        block: 16,
        step: 8,
        radius: 2,
        blur: 1.0,
        decimation: 1,
    },
];

/// The final level, whose grid the ring stores.
pub(crate) const FINE: LevelSpec = LevelSpec {
    block: 8,
    step: 4,
    radius: 2,
    blur: 1.0,
    decimation: 1,
};
