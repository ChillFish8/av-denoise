/// One level of the motion grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LevelSpec {
    pub block: u32,
    pub step: u32,
}

/// The final motion level, whose grid the ring and flow fields store.
pub(crate) const FINE: LevelSpec = LevelSpec { block: 8, step: 4 };
