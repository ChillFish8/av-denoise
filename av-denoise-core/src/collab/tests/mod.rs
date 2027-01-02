mod helpers;

mod aggregate;
mod aggregate_math;
mod behaviour;
mod entries;
mod f16;
mod filter;
mod fused;
mod grid;
mod group;
mod grouping;
mod normalise_shape;
mod plane_ops;
mod probes;
mod search;
mod search_exact;
mod spectrum;
mod transforms;
mod walks;

/// Width and height of each collab parity case.
///
/// Variant sweeps run at the two small sizes and 1080p runs the baseline variant only. 41x23 is
/// shorter than one search window at the default radius, so every walk clips.
pub(crate) const COLLAB_PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (41, 23)];
