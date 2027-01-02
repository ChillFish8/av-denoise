pub mod aggregate;
pub mod batched;
pub mod cell_map;
pub mod centre;
pub mod distance;
pub mod filter;
#[cfg(any(feature = "collab-fused-f32", feature = "collab-fused-f16"))]
pub mod fused;
pub mod grain_distance;
pub mod grid;
pub mod group;
pub mod motion_members;
pub mod plane_ops;
pub mod pooled;
#[cfg(feature = "core-collab")]
pub mod probe;
pub mod search;
pub mod sliding;
pub mod sliding_box;
#[cfg(feature = "core-collab")]
pub mod sliding_box_exact;
#[cfg(feature = "core-collab")]
mod sliding_box_exchange;
#[cfg(feature = "core-collab")]
mod sliding_box_grid;
#[cfg(feature = "core-collab")]
pub mod sliding_box_tiled;
#[cfg(feature = "core-collab")]
pub mod sliding_box_wide;
#[cfg(feature = "core-collab")]
pub mod split_filter;
#[cfg(feature = "core-collab")]
pub mod split_search;
#[cfg(feature = "core-collab")]
mod split_search_box;
pub mod strip_shared;
pub mod tile;
pub mod transforms;

use crate::noise::GRAIN_LAGS;
use crate::shared::transpose::TRANSPOSE_REGION;

/// The side of a collaborative patch in pixels.
pub const PATCH_SIZE: u32 = 8;

/// The pixels of one collaborative patch.
pub const PATCH_AREA: u32 = PATCH_SIZE * PATCH_SIZE;

/// The stride of the reference patch grid in pixels.
pub const STEP: u32 = 4;

/// The most members one group holds.
pub const MAX_K: u32 = 8;

/// The widest temporal radius a cross-frame denoiser runs.
pub const MAX_TEMPORAL_RADIUS: u32 = 8;

/// The lanes of one group, one per patch column.
pub const GROUP_LANES: u32 = 8;

/// The floats of each group's transpose region, one past 64 so lanes never collide on a bank.
pub const TRANSPOSE_REGION_FLOATS: u32 = 65;

/// The groups of one workgroup in the untuned variant.
pub const BASELINE_GROUPS: u32 = 8;

/// The words of one reference in the member buffer, the eight members and the group word.
pub const MEMBER_WORDS: u32 = MAX_K + 1;

/// The bits of a group word that hold the member count.
pub const GROUP_SIZE_MASK: u32 = 0xFF;

/// The group word bit set when the group is a volume grid.
pub const GROUP_USES_GRID: u32 = 0x100;

/// The distance an unfilled match slot holds.
///
/// It sits far above the largest real distance of 192 and below `f32::MAX`, so any real candidate
/// displaces it.
pub const UNFILLED_DISTANCE: f32 = 3.0e38;

/// The floor a retained variance sum takes before it turns into a group weight.
pub const RECIPROCAL_FLOOR: f32 = 1e-12;

/// The fixed-point scale a single-frame accumulator counts in.
pub const ACCUM_SCALE: f32 = 524_288.0;

/// The magnitude a filtered value is clamped to before it enters the accumulator.
pub const ACCUM_CLAMP: f32 = 5.0;

/// The largest weight one member patch adds.
pub const WEIGHT_CLAMP: f32 = 1.0;

/// The gain that scales a weight up to the accumulator's range.
pub const WEIGHT_GAIN: f32 = ACCUM_CLAMP / WEIGHT_CLAMP;

const _: () = assert!(
    (MAX_K == PATCH_SIZE) & (PATCH_SIZE == 8),
    "the per-lane group array and the three-level stack transform are written for \
     MAX_K == PATCH_SIZE == 8"
);

const _: () = assert!(
    2 * MAX_TEMPORAL_RADIUS < 64,
    "the 6-bit neighbour field of a packed member must hold every neighbour index"
);

const _: () = assert!(
    TRANSPOSE_REGION_FLOATS == TRANSPOSE_REGION,
    "the collab kernels share the transpose8 region layout"
);

/// The words of the centre tile for `groups` references, sized for a spatial radius up to
/// `radius_max`.
///
/// The tile holds the union of the groups' search windows, `channels` words per pixel.
pub const fn tile_words(groups: u32, radius_max: u32, channels: u32) -> u32 {
    let width = (groups - 1) * STEP + 2 * radius_max + PATCH_SIZE;
    let height = 2 * radius_max + PATCH_SIZE;

    width * height * channels
}

/// The words of the grain rows, one row of [GRAIN_LAGS] per candidate row up to `radius_max`.
pub const fn grain_rows_words(radius_max: u32) -> u32 {
    (2 * radius_max + 1) * GRAIN_LAGS
}

/// The distance scale of a frame with `channels` channels, 3 for luma and 1.5 for chroma.
///
/// Scaling this way lets both channel modes share one `h2_inv_norm`.
pub const fn channel_scale(channels: u32) -> f32 {
    if channels == 1 { 3.0 } else { 1.5 }
}
