use crate::helpers::{ffma, read_unchecked};
use crate::noise::CELL_SIZE;

/// The 8-bit scale of the map's values.
const MAP_CODE_RANGE: f32 = 255.0;

/// One tap of the bilinear read, returning the usable value and weight.
///
/// A tap with no value, NaN or at or below 0, returns zero for both.
#[inline(always)]
fn usable_tap(value: f32, weight: f32) -> (f32, f32) {
    let has_value = value > 0.0;
    let used_weight = if has_value { weight } else { 0.0 };
    let used_value = if has_value { value } else { 0.0 };

    (used_value, used_weight)
}

/// The cell map read bilinearly between cell centres at the centre of the patch at `ref_x, ref_y`.
///
/// Taps with no value are skipped and weights renormalise over the rest. Returns 0 when no tap has
/// a value.
#[inline(always)]
pub fn cell_map_value(noise_map: &[f32], ref_x: u32, ref_y: u32, width: u32, height: u32) -> f32 {
    cell_map_value_offset(noise_map, 0, ref_x, ref_y, width, height)
}

/// The cell map at element `offset` read bilinearly between cell centres at `(ref_x, ref_y)`.
///
/// Taps with no value are skipped and weights renormalise over the rest. Returns 0 when no tap has
/// a value.
#[inline(always)]
pub fn cell_map_value_offset(
    noise_map: &[f32],
    offset: u32,
    ref_x: u32,
    ref_y: u32,
    width: u32,
    height: u32,
) -> f32 {
    let cells_x = width.div_ceil(CELL_SIZE);
    let cells_y = height.div_ceil(CELL_SIZE);

    let cell_x = ref_x / CELL_SIZE;
    let cell_y = ref_y / CELL_SIZE;
    let next_x = (cell_x + 1).min(cells_x - 1);
    let next_y = (cell_y + 1).min(cells_y - 1);
    let cell_width = CELL_SIZE as f32;
    let fraction_x = (ref_x % CELL_SIZE) as f32 / cell_width;
    let fraction_y = (ref_y % CELL_SIZE) as f32 / cell_width;

    let top_left = read_unchecked(noise_map, offset + cell_y * cells_x + cell_x);
    let top_right = read_unchecked(noise_map, offset + cell_y * cells_x + next_x);
    let bottom_left = read_unchecked(noise_map, offset + next_y * cells_x + cell_x);
    let bottom_right = read_unchecked(noise_map, offset + next_y * cells_x + next_x);

    let inverse_x = 1.0 - fraction_x;
    let inverse_y = 1.0 - fraction_y;
    let (tl_val, tl_w) = usable_tap(top_left, inverse_x * inverse_y);
    let (tr_val, tr_w) = usable_tap(top_right, fraction_x * inverse_y);
    let (bl_val, bl_w) = usable_tap(bottom_left, inverse_x * fraction_y);
    let (br_val, br_w) = usable_tap(bottom_right, fraction_x * fraction_y);

    let mut total = tl_val * tl_w;
    total = ffma(tr_val, tr_w, total);
    total = ffma(bl_val, bl_w, total);
    total = ffma(br_val, br_w, total);

    let weight = tl_w + tr_w + bl_w + br_w;
    let has_weight = weight > 0.0;
    let divisor = if has_weight { weight } else { 1.0 };

    if has_weight { total / divisor } else { 0.0 }
}

/// The derived sigma without `sigma_scale`, or 0 when `sigma_scale` is at or below 0.
#[inline(always)]
fn raw_sigma(derived_sigma: f32, sigma_scale: f32) -> f32 {
    let scale_valid = sigma_scale > 0.0;
    let safe_scale = if scale_valid { sigma_scale } else { 1.0 };

    if scale_valid {
        derived_sigma / safe_scale
    } else {
        0.0
    }
}

/// The luma threshold scale a cell map value sets, or 1 where the map has no value.
///
/// The scale is the map value over the frame's raw sigma in 8-bit codes. A raw sigma at or below
/// 0, including a `sigma_scale` of 0, leaves 1.
#[inline(always)]
pub fn mapped_luma_scale(map_value: f32, derived_sigma: f32, sigma_scale: f32) -> f32 {
    let frame_sigma = raw_sigma(derived_sigma, sigma_scale);

    let has_value = map_value > 0.0;
    let sigma_valid = frame_sigma > 0.0;
    let sigma_codes = if sigma_valid {
        frame_sigma * MAP_CODE_RANGE
    } else {
        1.0
    };
    let mapped = map_value / sigma_codes;
    let sigma_checked = if sigma_valid { mapped } else { 1.0 };

    if has_value { sigma_checked } else { 1.0 }
}
