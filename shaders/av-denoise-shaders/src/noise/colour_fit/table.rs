use core::f32::consts::PI;

use crate::helpers::{clamp_fast, fatan2, fexp, ffloor, ffma, fsqrt, read_unchecked, to_u32_fast, unroll};
use crate::noise::colour::{
    COLOUR_BRIGHTNESS_BINS,
    COLOUR_BRIGHTNESS_STEP,
    COLOUR_HUE_BINS,
    HUE_SECTORS,
    LAST_BRIGHTNESS,
    table_index,
};

/// The chroma magnitudes the table's saturation centres sit at, on the 8-bit scale.
pub(super) const COLOUR_SATURATION_CENTRES: [f32; 6] = [3.0, 9.0, 16.0, 25.0, 37.0, 51.0];

/// The saturation centres of the table.
pub(super) const SATURATION_LEVELS: u32 = COLOUR_SATURATION_CENTRES.len() as u32;

/// The highest saturation centre.
const LAST_SATURATION: f32 = (SATURATION_LEVELS - 1) as f32;

/// The inexact divisors a colour table lookup takes from the host, as spec constants.
#[derive(Copy, Clone)]
pub struct ColourTableDivisors {
    /// A full turn in radians.
    pub tau: f32,
    /// The chroma magnitude between each pair of neighbouring saturation centres, 6, 7, 9, 12 and
    /// 14.
    pub saturation_spans: [f32; 5],
}

impl ColourTableDivisors {
    /// The divisors whose `f32` bits are `tau_bits` and `span_bits`.
    #[inline(always)]
    pub fn from_bits(tau_bits: u32, span_bits: [u32; 5]) -> Self {
        let tau = f32::from_bits(tau_bits);
        let span_1 = f32::from_bits(span_bits[0]);
        let span_2 = f32::from_bits(span_bits[1]);
        let span_3 = f32::from_bits(span_bits[2]);
        let span_4 = f32::from_bits(span_bits[3]);
        let span_5 = f32::from_bits(span_bits[4]);

        Self {
            tau,
            saturation_spans: [span_1, span_2, span_3, span_4, span_5],
        }
    }
}

/// The position of `value` past the centre `low`, as a fraction of the `span` to the next centre.
#[inline(always)]
fn between(value: f32, low: f32, span: f32) -> f32 {
    (value - low) / span
}

/// The fractional index of chroma magnitude `saturation` along the saturation centres.
///
/// Magnitudes outside the centres clamp to the first or last.
#[inline(always)]
fn saturation_position(saturation: f32, spans: [f32; 5]) -> f32 {
    let centres = COLOUR_SATURATION_CENTRES;
    let step_1 = between(saturation, centres[0], spans[0]);
    let step_2 = 1.0 + between(saturation, centres[1], spans[1]);
    let step_3 = 2.0 + between(saturation, centres[2], spans[2]);
    let step_4 = 3.0 + between(saturation, centres[3], spans[3]);
    let step_5 = 4.0 + between(saturation, centres[4], spans[4]);

    let upper_4 = if saturation < centres[4] { step_4 } else { step_5 };
    let upper_3 = if saturation < centres[3] { step_3 } else { upper_4 };
    let upper_2 = if saturation < centres[2] { step_2 } else { upper_3 };
    let position = if saturation < centres[1] { step_1 } else { upper_2 };

    clamp_fast(position, 0.0, LAST_SATURATION)
}

/// Where a colour falls between the table's cell centres, as the lower centre and the fraction
/// towards the next along brightness, saturation and hue.
#[derive(Copy, Clone)]
struct TablePosition {
    /// The lower brightness centre.
    brightness_low: u32,
    /// The fraction towards the next brightness centre.
    brightness_fraction: f32,
    /// The lower saturation centre.
    level_low: u32,
    /// The fraction towards the next saturation centre.
    level_fraction: f32,
    /// The lower hue sector.
    sector_low: u32,
    /// The fraction towards the next hue sector.
    hue_fraction: f32,
}

/// The position of mean luma `luma` and chroma `cb` and `cr`, centred on 0, between the table's
/// cell centres.
///
/// Hue wraps around, and colours past the outer centres clamp to them.
#[inline(always)]
fn table_position(luma: f32, cb: f32, cr: f32, divisors: ColourTableDivisors) -> TablePosition {
    let raw_brightness = luma / COLOUR_BRIGHTNESS_STEP - 0.5;
    let brightness_position = clamp_fast(raw_brightness, 0.0, LAST_BRIGHTNESS);
    let brightness_floor = ffloor(brightness_position);
    let brightness_index = to_u32_fast(brightness_floor);
    let brightness_low = brightness_index.min(COLOUR_BRIGHTNESS_BINS - 2);
    let brightness_fraction = brightness_position - brightness_low as f32;

    // The blue square fuses into the red, which fixes how the driver rounds the sum.
    let cr_square = cr * cr;
    let squared_saturation = ffma(cb, cb, cr_square);
    let saturation = fsqrt(squared_saturation);
    let level_position = saturation_position(saturation, divisors.saturation_spans);
    let level_floor = ffloor(level_position);
    let level_index = to_u32_fast(level_floor);
    let level_low = level_index.min(SATURATION_LEVELS - 2);
    let level_fraction = level_position - level_low as f32;

    let hue = fatan2(cr, cb);
    let turn = (hue + PI) / divisors.tau;
    let hue_position = ffma(turn, HUE_SECTORS, -0.5);
    let hue_floor = ffloor(hue_position);
    let hue_fraction = hue_position - hue_floor;
    let wrapped_floor = hue_floor + HUE_SECTORS;
    let wrapped_index = to_u32_fast(wrapped_floor);
    let sector_low = wrapped_index % COLOUR_HUE_BINS;

    TablePosition {
        brightness_low,
        brightness_fraction,
        level_low,
        level_fraction,
        sector_low,
        hue_fraction,
    }
}

/// `fraction` for the upper of two corners and its complement for the lower.
#[inline(always)]
fn corner_weight(fraction: f32, upper: bool) -> f32 {
    if upper { fraction } else { 1.0 - fraction }
}

/// The cell index and interpolation weight of corner `CORNER` of the 8 centres around `position`.
#[inline(always)]
fn table_corner<const CORNER: u32>(position: TablePosition) -> (u32, f32) {
    let brightness_step = CORNER / 4;
    let level_step = (CORNER / 2) % 2;
    let sector_step = CORNER % 2;

    let brightness_weight = corner_weight(position.brightness_fraction, brightness_step == 1);
    let level_weight = corner_weight(position.level_fraction, level_step == 1);
    let sector_weight = corner_weight(position.hue_fraction, sector_step == 1);
    let sector = (position.sector_low + sector_step) % COLOUR_HUE_BINS;
    let brightness = position.brightness_low + brightness_step;
    let level = position.level_low + level_step;
    let index = table_index(brightness, level, sector);
    let weight = brightness_weight * level_weight * sector_weight;

    (index, weight)
}

/// The value of the table that starts at word `base` of `table`, at mean luma `luma` and chroma
/// `cb` and `cr`, centred on 0.
///
/// Every value is on the 8-bit scale. The table holds one value per colour cell, at the cell's
/// centre. The value is interpolated between the 8 nearest centres in brightness, saturation and
/// hue. Hue wraps around, and colours past the outer centres clamp to them.
#[inline(always)]
pub fn colour_table_value(
    table: &[f32],
    base: u32,
    luma: f32,
    cb: f32,
    cr: f32,
    divisors: ColourTableDivisors,
) -> f32 {
    let position = table_position(luma, cb, cr, divisors);

    let mut value = 0.0;
    unroll!(CORNER in 0..8 => {
        let (index, weight) = table_corner::<CORNER>(position);
        let entry = read_unchecked(table, base + index);
        value = ffma(weight, entry, value);
    });

    value
}

/// [colour_table_value] of the two tables that start at the words `bases` names, at one colour,
/// which shares the interpolation weights between them.
#[inline(always)]
fn colour_table_values(
    table: &[f32],
    bases: (u32, u32),
    luma: f32,
    cb: f32,
    cr: f32,
    divisors: ColourTableDivisors,
) -> (f32, f32) {
    let (first_base, second_base) = bases;
    let position = table_position(luma, cb, cr, divisors);

    let mut first_value = 0.0;
    let mut second_value = 0.0;
    unroll!(CORNER in 0..8 => {
        let (index, weight) = table_corner::<CORNER>(position);
        let first_entry = read_unchecked(table, first_base + index);
        let second_entry = read_unchecked(table, second_base + index);
        first_value = ffma(weight, first_entry, first_value);
        second_value = ffma(weight, second_entry, second_value);
    });

    (first_value, second_value)
}

/// The gains the two log-gain tables that start at the words `bases` names in `table` give a patch
/// of mean luma `luma` and chroma `cb` and `cr`, centred on 0, all on the 8-bit scale.
#[inline(always)]
pub fn colour_gain_pair(
    table: &[f32],
    bases: (u32, u32),
    luma: f32,
    cb: f32,
    cr: f32,
    divisors: ColourTableDivisors,
) -> (f32, f32) {
    let (first_log_gain, second_log_gain) = colour_table_values(table, bases, luma, cb, cr, divisors);
    let first_gain = fexp(first_log_gain);
    let second_gain = fexp(second_log_gain);

    (first_gain, second_gain)
}
