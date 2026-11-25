use cubecl::prelude::*;

use crate::collab::geometry::CELL_SIZE;

/// The lowest luma threshold scale a cell map sets.
const MAP_SCALE_MIN: f32 = 0.1;

/// The highest luma threshold scale a cell map sets.
const MAP_SCALE_MAX: f32 = 6.0;

/// The 8-bit scale of the map's values.
const MAP_CODE_RANGE: f32 = 255.0;

/// One tap of the bilinear read, as its weighted value and its weight.
///
/// A tap with no value, NaN or at or below 0, adds nothing.
#[cube]
fn weighted_tap(value: f32, weight: f32) -> (f32, f32) {
    let has_value = value > 0.0f32;
    let used_weight = select(has_value, weight, 0.0f32);
    let used_value = select(has_value, value, 0.0f32);

    (used_value * used_weight, used_weight)
}

/// The cell map read bilinearly between cell centres at the centre of the patch at `ref_x, ref_y`.
///
/// Cell `c` is centred on pixel `8c + 4` and the patch is centred 4 pixels in from its corner, so
/// the position in cells is `ref_x / 8`. The last cell serves as its own neighbour past the edge.
/// Taps with no value are skipped and the weights renormalise over the rest. Returns 0 when no tap
/// has a value.
#[cube]
pub(crate) fn cell_map_value(
    noise_map: &[f32],
    ref_x: u32,
    ref_y: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
) -> f32 {
    let cells_x = comptime!(width.div_ceil(CELL_SIZE));
    let cells_y = comptime!(height.div_ceil(CELL_SIZE));

    let cell_x = ref_x / CELL_SIZE;
    let cell_y = ref_y / CELL_SIZE;
    let next_x = u32::min(cell_x + 1u32, cells_x - 1u32);
    let next_y = u32::min(cell_y + 1u32, cells_y - 1u32);
    let cell_width = comptime!(CELL_SIZE as f32);
    let fraction_x = (ref_x % CELL_SIZE) as f32 / cell_width;
    let fraction_y = (ref_y % CELL_SIZE) as f32 / cell_width;

    let top_left = noise_map[(cell_y * cells_x + cell_x) as usize];
    let top_right = noise_map[(cell_y * cells_x + next_x) as usize];
    let bottom_left = noise_map[(next_y * cells_x + cell_x) as usize];
    let bottom_right = noise_map[(next_y * cells_x + next_x) as usize];

    let inverse_x = 1.0f32 - fraction_x;
    let inverse_y = 1.0f32 - fraction_y;
    let (top_left_sum, top_left_weight) = weighted_tap(top_left, inverse_x * inverse_y);
    let (top_right_sum, top_right_weight) = weighted_tap(top_right, fraction_x * inverse_y);
    let (bottom_left_sum, bottom_left_weight) = weighted_tap(bottom_left, inverse_x * fraction_y);
    let (bottom_right_sum, bottom_right_weight) = weighted_tap(bottom_right, fraction_x * fraction_y);

    let total = top_left_sum + top_right_sum + bottom_left_sum + bottom_right_sum;
    let weight = top_left_weight + top_right_weight + bottom_left_weight + bottom_right_weight;
    let has_weight = weight > 0.0f32;
    let divisor = select(has_weight, weight, 1.0f32);

    select(has_weight, total / divisor, 0.0f32)
}

/// The derived sigma without `sigma_scale`, or 0 when `sigma_scale` is at or below 0.
#[cube]
pub(crate) fn raw_sigma(derived_sigma: f32, sigma_scale: f32) -> f32 {
    let scale_valid = sigma_scale > 0.0f32;
    let safe_scale = select(scale_valid, sigma_scale, 1.0f32);

    select(scale_valid, derived_sigma / safe_scale, 0.0f32)
}

/// The luma threshold scale a cell map value sets, or `fallback` where the map has no value.
///
/// The scale is the map value over the frame's raw sigma in 8-bit codes. The raw sigma is the
/// derived sigma without `sigma_scale`, so that scale still multiplies the threshold afterwards.
/// A raw sigma at or below 0, including a `sigma_scale` of 0, leaves `fallback`.
#[cube]
pub(crate) fn mapped_luma_scale(map_value: f32, derived_sigma: f32, sigma_scale: f32, fallback: f32) -> f32 {
    let frame_sigma = raw_sigma(derived_sigma, sigma_scale);

    let has_value = map_value > 0.0f32;
    let sigma_valid = frame_sigma > 0.0f32;
    let sigma_codes = select(sigma_valid, frame_sigma * MAP_CODE_RANGE, 1.0f32);
    let mapped = f32::clamp(map_value / sigma_codes, MAP_SCALE_MIN, MAP_SCALE_MAX);
    let sigma_checked = select(sigma_valid, mapped, fallback);

    select(has_value, sigma_checked, fallback)
}
