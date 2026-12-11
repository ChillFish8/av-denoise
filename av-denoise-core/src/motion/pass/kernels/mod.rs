mod clear;
mod confidence;
mod cut;
mod gather;
mod guide;
mod plane;
mod quantile;
mod recalc;
mod search;
mod seed;
mod stats;
mod subpixel;
mod unrelated;

pub use self::clear::{CLEAR_UNITS, pass_clear_lag};
#[cfg(test)]
pub(crate) use self::confidence::block_confidence_host;
pub use self::cut::{CUT_UNITS, MAX_WINDOW_STEPS, POOLED_WORDS, STATS_CUT, pass_cut_flags, pass_pool_quick};
#[cfg(test)]
pub(crate) use self::cut::{REPEAT_QUANTILE, REPEAT_SHARE};
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub use self::gather::{GATHER_WORDS, pass_gather_lags};
pub use self::guide::{pass_downsample, pass_guide_cols, pass_guide_rows};
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub use self::plane::pass_frame_plane;
pub use self::recalc::pass_recalculate;
#[cfg(test)]
pub(crate) use self::search::{COARSE_AREA_SHARE, COARSE_V_SHARE, MIN_NOISE_ENERGY, NO_MATCH_COST};
pub use self::search::{SEARCH_UNITS, pass_level_search};
pub use self::seed::{SEED_UNITS, pass_extrapolate_seeds};
#[cfg(test)]
pub(crate) use self::stats::MAX_RHO;
pub use self::stats::{pass_quick_search, pass_residual_stats, pass_stats_finish, pass_stats_scope};
#[cfg(test)]
pub(crate) use self::subpixel::{LK_NARROW, LK_WIDE};
pub use self::subpixel::{LK_UNITS, pass_subpixel};
pub use self::unrelated::{UNRELATED_PART, UNRELATED_UNITS, pass_unrelated_energy};

const _: () = {
    assert!(CLEAR_UNITS == crate::motion::pass::constants::CLEAR_UNITS);
    assert!(CUT_UNITS == crate::motion::pass::constants::CUT_UNITS);
    assert!(MAX_WINDOW_STEPS == crate::motion::pass::constants::MAX_WINDOW_STEPS);
    assert!(STATS_CUT == crate::motion::pass::constants::STATS_CUT);
    assert!(POOLED_WORDS == crate::motion::pass::constants::POOLED_WORDS);
    assert!(GATHER_WORDS == crate::motion::pass::constants::GATHER_WORDS);
    assert!(SEARCH_UNITS == crate::motion::pass::constants::SEARCH_UNITS);
    assert!(SEED_UNITS == crate::motion::pass::constants::SEED_UNITS);
    assert!(LK_UNITS == crate::motion::pass::constants::LK_UNITS);
    assert!(UNRELATED_UNITS == crate::motion::pass::constants::UNRELATED_UNITS);
    assert!(UNRELATED_PART == crate::motion::pass::constants::UNRELATED_PART);
};
