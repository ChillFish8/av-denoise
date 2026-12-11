use super::params::LevelSpec;

/// The blocks of the quick estimate's search, touching without overlap.
pub(crate) const QUICK_LEVEL: LevelSpec = LevelSpec {
    block: 16,
    step: 16,
    radius: 3,
    blur: 1.0,
};

/// The blocks of the quick estimate's grain area, touching without overlap.
pub(crate) const AREA_LEVEL: LevelSpec = LevelSpec {
    block: 8,
    step: 8,
    radius: 0,
    blur: 1.0,
};
