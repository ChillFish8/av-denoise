use crate::collab::MAX_TEMPORAL_RADIUS;

/// Units in one cube of `pass_clear_lag`.
pub const CLEAR_UNITS: u32 = 256;

/// Units in the one cube of `pass_cut_flags`.
pub const CUT_UNITS: u32 = 256;

/// The most adjacent pairs one window holds.
pub const MAX_WINDOW_STEPS: u32 = 2 * MAX_TEMPORAL_RADIUS;

/// The [PAIR_STATS_WORDS](crate::motion::pass::ring::PAIR_STATS_WORDS) word holding accumulated pair flags.
#[expect(dead_code, reason = "mirrored from FlowPass stats layout")]
pub const STATS_PAIR_FLAGS: u32 = 0;

/// The [PAIR_STATS_WORDS](crate::motion::pass::ring::PAIR_STATS_WORDS) word holding `cut`.
pub const STATS_CUT: u32 = 4;

/// The words of the pooled quick stats, `quick_v`, `quick_area` and 1 when any pair pooled.
pub const POOLED_WORDS: u32 = 3;

/// Words per lag entry in the gather table.
pub const GATHER_WORDS: u32 = 4;

/// Units in one cube of `pass_level_search`.
pub const SEARCH_UNITS: u32 = 128;

/// Units in one cube of `pass_extrapolate_seeds`.
pub const SEED_UNITS: u32 = 64;

/// Units in one cube of `pass_subpixel`.
pub const LK_UNITS: u32 = 256;

/// Units in one cube of `pass_unrelated_energy`.
pub const UNRELATED_UNITS: u32 = 256;

/// Partial sums per pair written by `pass_unrelated_energy`.
pub const UNRELATED_PART: u32 = 8;
