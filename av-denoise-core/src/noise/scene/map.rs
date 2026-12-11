#![cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::cells::cell_fields::{LEVEL, LUMA_MAX, LUMA_MIN};
use super::cells::cell_readings_len;
use super::fit::SceneFit;
use super::kernels::{
    COEFF_BETA,
    COEFF_FLAT,
    COEFF_FLAT_LEVEL,
    COEFF_HUE,
    COEFF_LUMA,
    COEFF_SATURATION,
    COEFF_WORDS,
    PREDICT_UNITS,
    scene_map_predict,
};
use super::window::cell_sample;
use crate::collab::geometry::cell_map_len;
use crate::noise::scene::cells::cell_fields::FIELDS;

/// The largest 8-bit code, which turns a level in codes into a normalised sigma.
const CODE_RANGE: f32 = 255.0;

/// The coefficient buffer words of `fit`, which [scene_map_predict] reads.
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

    let beta_start = COEFF_BETA as usize;
    let beta_end = beta_start + fit.beta.len();
    words[beta_start..beta_end].copy_from_slice(&fit.beta);

    words
}

/// Predicts the map of a `width` by `height` frame from its cell `readings` into `map`.
///
/// `coefficients` holds [coefficient_words] of the fit. Each cell gets its predicted level as a
/// standard deviation in 8-bit codes.
pub(crate) fn run_map_predict(
    client: &Client,
    readings: &Handle,
    coefficients: &Handle,
    map: &Handle,
    width: u32,
    height: u32,
) {
    let cells = cell_map_len(width, height) as u32;
    let readings_len = cell_readings_len(width, height);
    let cubes = cells.div_ceil(PREDICT_UNITS);

    unsafe {
        let readings_arg = BufferArg::from_raw_parts(readings.clone(), readings_len);
        let coefficients_arg = BufferArg::from_raw_parts(coefficients.clone(), COEFF_WORDS as usize);
        let map_arg = BufferArg::from_raw_parts(map.clone(), cells as usize);

        scene_map_predict::launch_unchecked(
            client,
            CubeCount::new_1d(cubes),
            CubeDim::new_1d(PREDICT_UNITS),
            readings_arg,
            coefficients_arg,
            map_arg,
            cells,
        );
    }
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
    let cells = readings.chunks_exact(fields);
    let mut fitted: Vec<f32> = cells
        .clone()
        .filter(|reading| fitted_cell(reading, limits))
        .map(|reading| predicted_deviation(fit, reading))
        .collect();

    if fitted.is_empty() {
        fitted = cells.map(|reading| predicted_deviation(fit, reading)).collect();
    }

    let median = median_of(&mut fitted);

    median / CODE_RANGE
}

/// The median of `values`, the mean of the middle two for an even count and 0 when empty.
fn median_of(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }

    values.sort_unstable_by(f32::total_cmp);

    let count = values.len();
    let upper = values[count / 2];
    let lower = values[(count - 1) / 2];

    (lower + upper) * 0.5
}
