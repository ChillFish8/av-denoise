pub mod clear;
mod common;
pub mod cut;
pub mod gather;
pub mod guide;
pub mod plane;
mod quantile;
pub mod search;
pub mod seed;
pub mod stats;

/// The pair stats word holding `quick_v`.
const STATS_QUICK_V: u32 = 0;

/// The pair stats word holding `quick_area`.
const STATS_QUICK_AREA: u32 = 1;

/// The pair stats word holding the level-3 `v`.
const STATS_V: u32 = 2;

/// The pair stats word holding the level-3 `area`.
const STATS_AREA: u32 = 3;
