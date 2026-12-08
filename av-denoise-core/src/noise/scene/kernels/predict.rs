use cubecl::prelude::*;

use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS, LUMA};

/// Units in one cube of [scene_map_predict], one per cell.
pub const PREDICT_UNITS: u32 = 64;

/// The coefficient word that is 1 for a flat fit.
pub const COEFF_FLAT: u32 = 0;
/// The coefficient word holding a flat fit's level.
pub const COEFF_FLAT_LEVEL: u32 = 1;
/// The coefficient word that is 1 when the fit keeps the luma hats.
pub const COEFF_LUMA: u32 = 2;
/// The coefficient word that is 1 when the fit keeps the saturation terms.
pub const COEFF_SATURATION: u32 = 3;
/// The coefficient word that is 1 when the fit keeps the hue terms.
pub const COEFF_HUE: u32 = 4;
/// The first coefficient word of the design column weights.
pub const COEFF_BETA: u32 = 5;
/// The most design columns a fit holds, 5 luma hats, 2 saturation and 2 hue terms.
pub const COEFF_COLUMNS: u32 = 9;
/// The words of the coefficient buffer.
pub const COEFF_WORDS: u32 = COEFF_BETA + COEFF_COLUMNS;

/// The luma hat functions a fit with the luma group keeps.
const LUMA_HATS: u32 = 5;

/// The luma knots of the hat functions, in 8-bit codes.
const KNOT_0: f32 = 0.0;
const KNOT_1: f32 = 64.0;
const KNOT_2: f32 = 128.0;
const KNOT_3: f32 = 192.0;
const KNOT_4: f32 = 255.0;

/// The Cb and Cr code of a neutral grey.
const CHROMA_CENTRE: f32 = 128.0;

/// The Cb and Cr distance from grey that reads as full saturation.
const CHROMA_RANGE: f32 = 112.0;

/// The hat function of the knot at `knot` between `left` and `right`, 1 at its knot.
#[cube]
fn luma_hat(luma: f32, left: f32, knot: f32, right: f32) -> f32 {
    let rising = (luma - left) / (knot - left);
    let falling = (right - luma) / (right - knot);
    let peak = f32::min(rising, falling);

    f32::clamp(peak, 0.0f32, 1.0f32)
}

/// The log level of the luma part of the fit at `luma`, one hat weight per knot.
#[cube]
fn luma_eta(coefficients: &[f32], luma: f32) -> f32 {
    let base = COEFF_BETA as usize;
    let first = luma_hat(luma, KNOT_0 - 1.0f32, KNOT_0, KNOT_1);
    let second = luma_hat(luma, KNOT_0, KNOT_1, KNOT_2);
    let third = luma_hat(luma, KNOT_1, KNOT_2, KNOT_3);
    let fourth = luma_hat(luma, KNOT_2, KNOT_3, KNOT_4);
    let fifth = luma_hat(luma, KNOT_3, KNOT_4, KNOT_4 + 1.0f32);

    first * coefficients[base]
        + second * coefficients[base + 1]
        + third * coefficients[base + 2]
        + fourth * coefficients[base + 3]
        + fifth * coefficients[base + 4]
}

/// Writes each cell's predicted grain level into `map`, as a standard deviation in 8-bit codes.
///
/// The level is `exp(eta)` at the cell's luma and its Cb and Cr from `readings`, with `eta` the
/// weighted design columns the coefficients keep. A flat fit gives its level to every cell. A
/// level that is not above 0 writes 0.
#[cube(launch_unchecked)]
pub fn scene_map_predict(readings: &[f32], coefficients: &[f32], map: &mut [f32], cells: u32) {
    let cell = ABSOLUTE_POS_X;
    if cell >= cells {
        terminate!();
    }

    let base = (cell * FIELDS) as usize;
    let luma = readings[base + LUMA as usize];
    let blue = readings[base + CB as usize] - CHROMA_CENTRE;
    let red = readings[base + CR as usize] - CHROMA_CENTRE;
    let distance = f32::sqrt(blue * blue + red * red);
    let saturation = f32::clamp(distance / CHROMA_RANGE, 0.0f32, 1.0f32);
    let has_hue = distance > 0.0f32;
    let safe_distance = select(has_hue, distance, 1.0f32);
    let cosine = select(has_hue, blue / safe_distance, 1.0f32);
    let sine = select(has_hue, red / safe_distance, 0.0f32);

    let luma_on = coefficients[COEFF_LUMA as usize] != 0.0f32;
    let saturation_on = coefficients[COEFF_SATURATION as usize] != 0.0f32;
    let hue_on = coefficients[COEFF_HUE as usize] != 0.0f32;

    let constant_eta = coefficients[COEFF_BETA as usize];
    let hat_eta = luma_eta(coefficients, luma);
    let luma_columns = select(luma_on, LUMA_HATS, 1u32);
    let mut eta = select(luma_on, hat_eta, constant_eta);
    let mut column = COEFF_BETA + luma_columns;

    if saturation_on {
        let linear = coefficients[column as usize];
        let square = coefficients[(column + 1u32) as usize];
        eta += saturation * linear + saturation * saturation * square;
        column += 2u32;
    }

    if hue_on {
        let cosine_weight = coefficients[column as usize];
        let sine_weight = coefficients[(column + 1u32) as usize];
        eta += saturation * cosine * cosine_weight + saturation * sine * sine_weight;
    }

    let flat = coefficients[COEFF_FLAT as usize] != 0.0f32;
    let fitted = f32::exp(eta);
    let level = select(flat, coefficients[COEFF_FLAT_LEVEL as usize], fitted);
    let usable = level > 0.0f32 && !level.is_inf();
    let safe_level = select(usable, level, 0.0f32);

    map[cell as usize] = f32::sqrt(safe_level);
}
