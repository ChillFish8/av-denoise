pub mod clear;
mod common;
pub mod cut;
pub mod gather;
pub mod guide;
pub mod plane;
mod quantile;
pub mod quick_search_warp32;
pub mod recalc;
pub mod recalc_warp32;
pub mod search;
mod search_coarse;
pub mod search_coarse_warp32;
mod search_fine_levels;
pub mod search_level1_warp32;
pub mod search_level2_warp32;
pub mod search_level3_warp32;
mod search_wide_f16;
mod search_wide_levels;
pub mod seed;
pub mod stats;
pub mod subpixel;
pub mod subpixel_warp32;
pub mod unrelated;

/// The least `v` a block's recalculation threshold or confidence reads, one code value in 8 bits
/// squared.
const V_FLOOR: f32 = (1.0 / 255.0) * (1.0 / 255.0);

/// The pair stats word holding `quick_v`.
const STATS_QUICK_V: u32 = 0;

/// The pair stats word holding `quick_area`.
const STATS_QUICK_AREA: u32 = 1;

/// The pair stats word holding the level-3 `v`.
const STATS_V: u32 = 2;

/// The pair stats word holding the level-3 `area`.
const STATS_AREA: u32 = 3;
