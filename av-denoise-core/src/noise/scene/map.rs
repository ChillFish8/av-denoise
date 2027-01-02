#[cfg(test)]
use super::cells::cell_fields::FIELDS;
use super::cells::cell_fields::{LEVEL, LUMA_MAX, LUMA_MIN};
use super::constants::{
    COEFF_BETA,
    COEFF_FLAT,
    COEFF_FLAT_SIGMA,
    COEFF_HUE,
    COEFF_LUMA,
    COEFF_MAX_SIGMA,
    COEFF_SATURATION,
    COEFF_WORDS,
};
use super::fit::{CODE_RANGE, CellSample, SceneFit};
use super::fit_math::{f32_total_key, median_u32_in_place};
#[cfg(test)]
use super::window::cell_sample;

fn bool_flag(on: bool) -> f32 {
    if on { 1.0 } else { 0.0 }
}

/// The coefficient buffer words of `fit`.
pub(crate) fn coefficient_words(fit: &SceneFit) -> [f32; COEFF_WORDS as usize] {
    let mut words = [0.0f32; COEFF_WORDS as usize];

    if let Some(sigma) = fit.flat_sigma {
        words[COEFF_FLAT as usize] = 1.0;
        words[COEFF_FLAT_SIGMA as usize] = sigma;
        return words;
    }

    words[COEFF_LUMA as usize] = bool_flag(fit.groups.luma);
    words[COEFF_SATURATION as usize] = bool_flag(fit.groups.saturation);
    words[COEFF_HUE as usize] = bool_flag(fit.groups.hue);
    words[COEFF_MAX_SIGMA as usize] = fit.max_sigma.unwrap_or(0.0);

    let beta_start = COEFF_BETA as usize;
    let beta_end = beta_start + fit.beta.len();
    words[beta_start..beta_end].copy_from_slice(&fit.beta);

    words
}

/// The map value of one cell `reading` under `fit`, its predicted standard deviation in 8-bit
/// codes, 0 when not above 0 or not finite.
#[cfg(test)]
pub(crate) fn predicted_deviation(fit: &SceneFit, reading: &[f32]) -> f32 {
    let sample = cell_sample(reading);
    let sigma = fit.predict_sigma(sample.luma, sample.saturation, sample.hue_cos, sample.hue_sin);
    let usable = sigma > 0.0 && sigma.is_finite();

    if usable { sigma } else { 0.0 }
}

/// Whether a cell reading takes part in the fit, a finite level above 0 inside the clip `limits`.
pub(crate) fn fitted_cell(reading: &[f32], limits: (f32, f32)) -> bool {
    let (low, high) = limits;
    let level = reading[LEVEL as usize];
    let inside = reading[LUMA_MIN as usize] > low && reading[LUMA_MAX as usize] < high;

    level.is_finite() && level > 0.0 && inside
}

fn predicted_deviation_triplet(fit: &SceneFit, triplet: [f32; 3]) -> f32 {
    let mut sample = CellSample {
        level: 0.0,
        spatial_mid: 0.0,
        spatial_fine: 0.0,
        motion: 0.0,
        conf_mean: 0.0,
        luma: triplet[0],
        luma_min: 0.0,
        luma_max: 0.0,
        looks: 0.0,
        saturation: 0.0,
        hue_cos: 0.0,
        hue_sin: 0.0,
    };
    sample.set_chroma(triplet[1], triplet[2]);

    let sigma = fit.predict_sigma(sample.luma, sample.saturation, sample.hue_cos, sample.hue_sin);
    let usable = sigma > 0.0 && sigma.is_finite();

    if usable { sigma } else { 0.0 }
}

/// The frame sigma from pre-extracted `[luma, cb, cr]` triplets under `fit`, normalised so 1 is
/// 255 codes.
pub(crate) fn frame_sigma_from_triplets(fit: &SceneFit, triplets: &[[f32; 3]]) -> f32 {
    let mut fitted: Vec<u32> = Vec::with_capacity(triplets.len());

    for &triplet in triplets {
        let deviation = predicted_deviation_triplet(fit, triplet);
        fitted.push(f32_total_key(deviation));
    }

    let median = median_u32_in_place(&mut fitted);

    median / CODE_RANGE
}

/// The frame sigma of one frame's `readings` under `fit`, normalised so 1 is 255 codes.
///
/// It is the median map value over the frame's fitted cells, or over every cell when none is
/// fitted.
#[cfg(test)]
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

#[cfg(test)]
fn cmp_f32_total(left: &f32, right: &f32) -> std::cmp::Ordering {
    f32_total_key(*left).cmp(&f32_total_key(*right))
}

/// The median of `values`, the mean of the middle two for an even count and 0 when empty.
#[cfg(test)]
pub(crate) fn median_of(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }

    let count = values.len();
    let upper_index = count / 2;
    let (below, upper_ref, _) = values.select_nth_unstable_by(upper_index, cmp_f32_total);
    let upper = *upper_ref;

    if !count.is_multiple_of(2) {
        return (upper + upper) * 0.5;
    }

    let lower = below.iter().copied().max_by(cmp_f32_total).unwrap_or(upper);

    (lower + upper) * 0.5
}
