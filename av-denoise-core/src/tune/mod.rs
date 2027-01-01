//! Picks the fastest correct kernel variant for each launch site on the device in use
//!
//! Generic tuning primitives, storage, locking and selection live in [av_gpu_client::tune] and
//! are re-exported here alongside the `av-denoise`-specific launch sites, device-family
//! priority tables, profile keys, engine setup and tuning driver.

mod driver;
mod engine_set;
mod frame;
mod group;
mod priority;
mod profile_key;
mod setup;
pub(crate) mod sites;

#[cfg(test)]
pub(crate) mod tests;

pub use av_gpu_client::tune::*;

pub use self::driver::pass::{KeyValue, WarmUpState, WarmUpTracker, key_values, pending_keys, tuning_order};
pub use self::driver::{TuneOutcome, TuneReport, TuneRequest, is_tuned, tune_frames};
pub use self::frame::TuningFrame;
pub use self::group::TunedGroup;
pub use self::priority::priority_for;
#[cfg(test)]
pub(crate) use self::profile_key::profile_key;
pub use self::profile_key::tuning_frame_count;
pub use self::setup::build_engine;
