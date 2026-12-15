use super::cells::cell_fields::{FIELDS, LEVEL, LUMA_MAX, LUMA_MIN};
use super::constants::{
    COEFF_BETA,
    COEFF_FLAT,
    COEFF_FLAT_LEVEL,
    COEFF_HUE,
    COEFF_LUMA,
    COEFF_MAX_LEVEL,
    COEFF_SATURATION,
    COEFF_WORDS,
};
use super::fit::SceneFit;
use super::fit_math::{f32_total_key, median_u32_in_place};
use super::window::cell_sample;

/// The largest 8-bit code, which turns a level in codes into a normalised sigma.
const CODE_RANGE: f32 = 255.0;

/// The coefficient buffer words of `fit`.
pub(crate) fn coefficient_words(fit: &SceneFit) -> [f32; COEFF_WORDS as usize] {
    let mut words = [0.0f32; COEFF_WORDS as usize];
    let flag = |on: bool| if on { 1.0 } else { 0.0 };

    if let Some(level) = fit.flat_level {
        words[COEFF_FLAT as usize] = 1.0;
        words[COEFF_FLAT_LEVEL as usize] = level;
        return words;
    }

    words[COEFF_LUMA as usize] = flag(fit.groups.luma);
    words[COEFF_SATURATION as usize] = flag(fit.groups.saturation);
    words[COEFF_HUE as usize] = flag(fit.groups.hue);
    words[COEFF_MAX_LEVEL as usize] = fit.max_level.unwrap_or(0.0);

    let beta_start = COEFF_BETA as usize;
    let beta_end = beta_start + fit.beta.len();
    words[beta_start..beta_end].copy_from_slice(&fit.beta);

    words
}

/// The map value of one cell `reading` under `fit`, its predicted level as a standard deviation in
/// 8-bit codes, 0 for a level not above 0.
pub(crate) fn predicted_deviation(fit: &SceneFit, reading: &[f32]) -> f32 {
    let sample = cell_sample(reading);
    let level = fit.predict(sample.luma, sample.saturation, sample.hue_cos, sample.hue_sin);
    let usable = level > 0.0 && level.is_finite();

    if usable { level.sqrt() } else { 0.0 }
}

/// Whether a cell reading takes part in the fit, a finite level above 0 inside the clip `limits`.
fn fitted_cell(reading: &[f32], limits: (f32, f32)) -> bool {
    let (low, high) = limits;
    let level = reading[LEVEL as usize];
    let inside = reading[LUMA_MIN as usize] > low && reading[LUMA_MAX as usize] < high;

    level.is_finite() && level > 0.0 && inside
}

/// The frame sigma of one frame's `readings` under `fit`, normalised so 1 is 255 codes.
///
/// It is the median map value over the frame's fitted cells, or over every cell when none is
/// fitted.
pub(crate) fn frame_sigma(fit: &SceneFit, readings: &[f32], limits: (f32, f32)) -> f32 {
    let fields = FIELDS as usize;
    let cell_count = readings.len() / fields;
    let mut fitted: Vec<u32> = Vec::with_capacity(cell_count);

    for reading in readings.chunks_exact(fields) {
        if fitted_cell(reading, limits) {
            let deviation = predicted_deviation(fit, reading);
            fitted.push(f32_total_key(deviation));
        }
    }

    if fitted.is_empty() {
        for reading in readings.chunks_exact(fields) {
            let deviation = predicted_deviation(fit, reading);
            fitted.push(f32_total_key(deviation));
        }
    }

    let median = median_u32_in_place(&mut fitted);

    median / CODE_RANGE
}

/// The median of `values`, the mean of the middle two for an even count and 0 when empty.
#[cfg(test)]
pub(crate) fn median_of(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }

    let count = values.len();
    let upper_index = count / 2;
    let cmp = |left: &f32, right: &f32| f32_total_key(*left).cmp(&f32_total_key(*right));
    let (below, upper_ref, _) = values.select_nth_unstable_by(upper_index, cmp);
    let upper = *upper_ref;

    if !count.is_multiple_of(2) {
        return (upper + upper) * 0.5;
    }

    let lower = below.iter().copied().max_by(cmp).unwrap_or(upper);

    (lower + upper) * 0.5
}
