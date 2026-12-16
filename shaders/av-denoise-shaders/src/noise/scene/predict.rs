use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{CB, CR, FIELDS, LUMA};
use crate::helpers::{clamp_fast, fexp, fmin, fsqrt, read_unchecked, write_unchecked};
use crate::noise::CHROMA_CENTRE;

/// The coefficient word that is 1 for a flat fit.
const COEFF_FLAT: u32 = 0;

/// The coefficient word holding a flat fit's level.
const COEFF_FLAT_LEVEL: u32 = 1;

/// The coefficient word that is 1 when the fit keeps the luma hats.
const COEFF_LUMA: u32 = 2;

/// The coefficient word that is 1 when the fit keeps the saturation terms.
const COEFF_SATURATION: u32 = 3;

/// The coefficient word that is 1 when the fit keeps the hue terms.
const COEFF_HUE: u32 = 4;

/// The coefficient word holding the maximum predicted level, or 0 when uncapped.
const COEFF_MAX_LEVEL: u32 = 5;

/// The first coefficient word of the design column weights.
const COEFF_BETA: u32 = 6;

/// The luma hat functions a fit with the luma group keeps.
const LUMA_HATS: u32 = 5;

/// The luma knots of the hat functions, in 8-bit codes.
const KNOT_0: f32 = 0.0;
const KNOT_1: f32 = 64.0;
const KNOT_2: f32 = 128.0;
const KNOT_3: f32 = 192.0;
const KNOT_4: f32 = 255.0;

/// The distance between the inner luma knots.
const KNOT_SPAN: f32 = KNOT_1 - KNOT_0;

/// The span of the outer edge of the first and last hats.
const EDGE_SPAN: f32 = 1.0;

/// Push constants for [scene_map_predict].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct MapPredictParams {
    /// The cells of the frame, each with one reading and one map value.
    pub cells: u32,
    /// Word offset into `map` where this channel's predictions start.
    pub map_offset: u32,
}

/// Writes each cell's predicted grain level into `map`, as a standard deviation in 8-bit codes.
///
/// The level is `exp(eta)` at the cell's luma and its Cb and Cr from `readings`, with `eta` the
/// weighted design columns the coefficients keep. A flat fit gives its level to every cell. A
/// level that is not above 0 writes 0.
///
/// Each thread reads for a clamped cell before its bounds check, so the descriptors load ahead of
/// any branch. `cells` is at least 1.
///
/// `chroma_range_bits` holds the Cb and Cr distance from grey that reads as full saturation, and
/// `top_span_bits` the distance between the last two luma knots, both as `f32` bits. They come in
/// as spec values so each stays a true division by a divisor with no exact reciprocal.
#[spirv(compute(threads(64)))]
pub fn scene_map_predict(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] chroma_range_bits: u32,
    #[spirv(spec_constant(id = 1))] top_span_bits: u32,
    #[spirv(push_constant)] params: &MapPredictParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] readings: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] coefficients: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] map: &mut [f32],
) {
    let chroma_range = f32::from_bits(chroma_range_bits);
    let top_span = f32::from_bits(top_span_bits);

    let cell = global_id.x;
    let source_cell = cell.min(params.cells - 1);
    let base = source_cell * FIELDS;
    let luma = read_unchecked(readings, base + LUMA);
    let blue_code = read_unchecked(readings, base + CB);
    let red_code = read_unchecked(readings, base + CR);

    let blue = blue_code - CHROMA_CENTRE;
    let red = red_code - CHROMA_CENTRE;
    // The red square comes first so RADV fuses it into an FMA.
    let red_square = red * red;
    let blue_square = blue * blue;
    let distance = fsqrt(blue_square + red_square);
    let saturation_ratio = distance / chroma_range;
    let saturation = clamp_fast(saturation_ratio, 0.0, 1.0);
    let has_hue = distance > 0.0;
    let safe_distance = if has_hue { distance } else { 1.0 };
    let cosine_ratio = blue / safe_distance;
    let sine_ratio = red / safe_distance;
    let cosine = if has_hue { cosine_ratio } else { 1.0 };
    let sine = if has_hue { sine_ratio } else { 0.0 };

    let luma_on = read_unchecked(coefficients, COEFF_LUMA) != 0.0;
    let saturation_on = read_unchecked(coefficients, COEFF_SATURATION) != 0.0;
    let hue_on = read_unchecked(coefficients, COEFF_HUE) != 0.0;

    let constant_eta = read_unchecked(coefficients, COEFF_BETA);
    let hat_eta = luma_eta(coefficients, luma, top_span);
    let luma_columns = if luma_on { LUMA_HATS } else { 1 };
    let mut eta = if luma_on { hat_eta } else { constant_eta };
    let mut column = COEFF_BETA + luma_columns;

    if saturation_on {
        let mid_weight = read_unchecked(coefficients, column);
        let high_weight = read_unchecked(coefficients, column + 1);
        let doubled = 2.0 * saturation - 1.0;
        let mid_raw = 1.0 - doubled.abs();
        let mid_hat = clamp_fast(mid_raw, 0.0, 1.0);
        let high_hat = clamp_fast(doubled, 0.0, 1.0);
        eta += mid_hat * mid_weight + high_hat * high_weight;
        column += 2;
    }

    if hue_on {
        let cosine_weight = read_unchecked(coefficients, column);
        let sine_weight = read_unchecked(coefficients, column + 1);
        eta += saturation * cosine * cosine_weight + saturation * sine * sine_weight;
    }

    let flat = read_unchecked(coefficients, COEFF_FLAT) != 0.0;
    let flat_level = read_unchecked(coefficients, COEFF_FLAT_LEVEL);
    let max_level = read_unchecked(coefficients, COEFF_MAX_LEVEL);
    let fitted = fexp(eta);
    let capped = if max_level > 0.0 {
        fmin(fitted, max_level)
    } else {
        fitted
    };
    let level = if flat { flat_level } else { capped };
    let usable = (level > 0.0) & !level.is_infinite();
    let safe_level = if usable { level } else { 0.0 };
    let deviation = fsqrt(safe_level);

    if cell < params.cells {
        write_unchecked(map, params.map_offset + cell, deviation);
    }
}

/// The hat function between `left` and `right`, 1 at its knot.
///
/// The knot sits `rising_span` after `left` and `falling_span` before `right`.
#[inline(always)]
fn luma_hat(luma: f32, left: f32, right: f32, rising_span: f32, falling_span: f32) -> f32 {
    let rising = (luma - left) / rising_span;
    let falling = (right - luma) / falling_span;
    let peak = fmin(rising, falling);

    clamp_fast(peak, 0.0, 1.0)
}

/// The log level of the luma part of the fit at `luma`, one hat weight per knot.
///
/// `top_span` is the distance between the last two knots.
#[inline(always)]
fn luma_eta(coefficients: &[f32], luma: f32, top_span: f32) -> f32 {
    let first = luma_hat(luma, KNOT_0 - EDGE_SPAN, KNOT_1, EDGE_SPAN, KNOT_SPAN);
    let second = luma_hat(luma, KNOT_0, KNOT_2, KNOT_SPAN, KNOT_SPAN);
    let third = luma_hat(luma, KNOT_1, KNOT_3, KNOT_SPAN, KNOT_SPAN);
    let fourth = luma_hat(luma, KNOT_2, KNOT_4, KNOT_SPAN, top_span);
    let fifth = luma_hat(luma, KNOT_3, KNOT_4 + EDGE_SPAN, top_span, EDGE_SPAN);

    let first_weight = read_unchecked(coefficients, COEFF_BETA);
    let second_weight = read_unchecked(coefficients, COEFF_BETA + 1);
    let third_weight = read_unchecked(coefficients, COEFF_BETA + 2);
    let fourth_weight = read_unchecked(coefficients, COEFF_BETA + 3);
    let fifth_weight = read_unchecked(coefficients, COEFF_BETA + 4);

    // The second term comes first so RADV fuses the first one into an FMA.
    let second_term = second * second_weight;
    let first_term = first * first_weight;

    first_term + second_term + third * third_weight + fourth * fourth_weight + fifth * fifth_weight
}
