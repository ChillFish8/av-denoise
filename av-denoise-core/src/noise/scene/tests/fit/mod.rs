mod basic;
mod colour;
mod math;

use super::samples::{Noise, plain_sample};
use crate::noise::scene::fit::CellSample;

/// The cells of a well-filled synthetic window.
pub(super) const CELLS: usize = 20_000;

/// The spread of the log level noise.
pub(super) const LOG_NOISE: f64 = 0.1;

/// How far a prediction may sit from the true level, relative to it.
pub(super) const TOLERANCE: f64 = 0.03;

/// How far a prediction near the edge of the cells' luma range may sit from the true level, relative to it.
pub(super) const EDGE_TOLERANCE: f64 = 0.1;

/// How far a saturation curve prediction may sit from the true level, relative to it.
///
/// The prior's saturated pseudo-cells bend the curve a little inside the cells' saturations.
pub(super) const SATURATION_TOLERANCE: f64 = 0.06;

/// How far a saturation curve prediction at the cells' highest saturation may sit from the true level.
///
/// Few cells reach it, so the saturated pseudo-cells pull it further.
pub(super) const SATURATION_EDGE_TOLERANCE: f64 = 0.18;

/// How far a colour without calm support may sit from the level it falls back to, relative to it.
pub(super) const FALLBACK_TOLERANCE: f64 = 0.25;

/// How far a colour with plenty of calm cells may sit from their level, relative to it.
pub(super) const SUPPORTED_TOLERANCE: f64 = 0.1;

/// The luma range of synthetic cells, inside [super::samples::LIMITS] with room for their spread.
pub(super) const LUMA_RANGE: (f64, f64) = (22.0, 228.0);

/// The grain level of the flat synthetic scenes, in 8-bit codes squared.
pub(super) const FLAT_LEVEL: f64 = 16.0;

pub(super) const KNOTS: [f64; 5] = [0.0, 64.0, 128.0, 192.0, 255.0];

/// The highest saturation of the low-saturation synthetic scenes.
pub(super) const LOW_SATURATION: f64 = 0.3;

pub(super) fn assert_near(predicted: f32, expected: f64, tolerance: f64, context: &str) {
    let relative = (f64::from(predicted) - expected).abs() / expected;
    assert!(
        relative < tolerance,
        "{context}: predicted {predicted}, expected {expected}"
    );
}

/// The log level of the known luma curve, linear between its knots.
pub(super) fn curve_log_level(luma: f64) -> f64 {
    let levels = [6.0f64, 10.0, 16.0, 12.0, 8.0];
    let segment = ((luma / 64.0).floor() as usize).min(3);
    let left = KNOTS[segment];
    let right = KNOTS[segment + 1];
    let blend = (luma - left) / (right - left);
    let left_log = levels[segment].ln();
    let right_log = levels[segment + 1].ln();

    left_log + (right_log - left_log) * blend
}

/// Draws one approximate normalized chi-squared sample `chi2(dof) / dof`.
pub(super) fn chi2_ratio(noise: &mut Noise, dof: f64) -> f64 {
    let z = noise.gaussian();
    let term = 2.0 / (9.0 * dof);
    (1.0 - term + z * term.sqrt()).max(0.1).powi(3)
}

/// A cell of random luma and chroma reading `level` times log noise.
pub(super) fn coloured_sample(noise: &mut Noise, level: impl Fn(f64, &CellSample) -> f64) -> CellSample {
    let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
    let cb = noise.uniform(80.0, 176.0) as f32;
    let cr = noise.uniform(80.0, 176.0) as f32;

    let mut sample = plain_sample(1.0, luma);
    sample.set_chroma(cb, cr);

    let wobble = (LOG_NOISE * noise.gaussian()).exp();
    let true_level = level(luma, &sample);
    sample.level = (true_level * wobble) as f32;
    sample.spatial_mid = (true_level * chi2_ratio(noise, 18.0)) as f32;
    sample.spatial_fine = (true_level * chi2_ratio(noise, 40.0)) as f32;

    sample
}

/// A cell at `luma` with `saturation` at `hue`, reading `level` times log noise, with no leak.
pub(super) fn chroma_sample(
    noise: &mut Noise,
    level: f64,
    luma: f64,
    saturation: f64,
    hue: f64,
) -> CellSample {
    let distance = 112.0 * saturation;
    let cb = 128.0 + distance * hue.cos();
    let cr = 128.0 + distance * hue.sin();
    let wobble = (LOG_NOISE * noise.gaussian()).exp();

    let mut sample = plain_sample(level * wobble, luma);
    sample.set_chroma(cb as f32, cr as f32);

    sample
}

/// A grey cell at a luma between `low` and `high` reading `level` times log noise, with no leak.
pub(super) fn calm_sample(noise: &mut Noise, level: f64, low: f64, high: f64) -> CellSample {
    let luma = noise.uniform(low, high);
    let wobble = (LOG_NOISE * noise.gaussian()).exp();

    plain_sample(level * wobble, luma)
}
