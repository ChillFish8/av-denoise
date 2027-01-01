use std::collections::VecDeque;

use super::fit::{
    CONFIRMED_ZERO_LEVEL,
    CellSample,
    LOWER_ENVELOPE_Q,
    LUMA_BINS,
    MIN_BIN_CELLS,
    luma_bin_index,
};
use super::fit_math::{
    chi2_quantile_factor,
    effective_temporal_dof,
    f32_total_key,
    median_u32_in_place,
    quantile_u32_in_place,
};
use crate::noise::NOISE_WINDOW_RADIUS;

/// Upper tolerance multiplier on calibrated spatial sigma inside [softmin_log].
pub(crate) const GAMMA_TOL: f64 = 1.15;

/// Log-space smoothing half-width for [softmin_log].
///
/// With [GAMMA_TOL] = `1.15` and `SOFTMIN_BAND = 0.05`, `GAMMA_TOL * exp(-SOFTMIN_BAND) = 1.094`,
/// keeping [softmin_log] bit-exact temporal across normal per-bin sampling jitter on calm clips.
pub(crate) const SOFTMIN_BAND: f64 = 0.05;

/// Maximum upward multiplier above the scene's rolling calm baseline on degraded frames.
pub(crate) const CALM_CLAMP_RATIO: f64 = 1.35;

/// Ratio change in `r_coarse` across a cut that resets clip-level spatial calibration.
pub(crate) const STOCK_RESET_RATIO: f64 = 1.80;

/// Minimum frame calm weight required to update clip-level `alpha_spatial`.
const CALM_CALIBRATE_MIN: f32 = 0.65;

/// Minimum median `conf_mean` required to update clip-level `alpha_spatial`.
const CALM_CONF_MIN: f32 = 0.50;

/// Minimum frame calm weight required to update the intra-scene calm baseline.
pub(crate) const CALM_BASELINE_MIN: f32 = 0.50;

/// Rolling ring capacity for `alpha_spatial` and calm baseline trackers.
const RING_CAPACITY: usize = 32;

const _: () = assert!(
    2 * RING_CAPACITY >= NOISE_WINDOW_RADIUS as usize + 8 + crate::front::lookahead_frames(8) as usize
);

/// Number of `8x8` DCT coefficients in the mid-band (`u + v` in `2..=5`).
const MID_BAND_COEFFS: f64 = 18.0;

/// Number of `8x8` DCT coefficients in the fine-band (`u + v` in `6..=12`).
const FINE_BAND_COEFFS: f64 = 40.0;

/// Total DCT coefficients across mid and fine bands.
const TOTAL_BAND_COEFFS: f64 = MID_BAND_COEFFS + FINE_BAND_COEFFS;

/// Minimum combined or band spatial DCT energy (8-bit codes squared) treated as non-constant,
/// excluding `f32` `dct8_reg_fwd` round-off on constant graphic blocks.
pub(crate) const SPATIAL_ENERGY_FLOOR: f64 = 1.0e-4;

/// Minimum calibrated `sigma_temporal / sigma_spatial` ratio, preventing textured bins from
/// dragging `alpha_spatial` below physical grain bounds and halving smooth-region readings.
const ALPHA_SPATIAL_MIN: f64 = 0.85;

/// Maximum calibrated `sigma_temporal / sigma_spatial` ratio.
const ALPHA_SPATIAL_MAX: f64 = 2.50;

/// Minimum fine-band spatial sigma (8-bit codes) required for spatial-only grain plausibility.
const CLEAN_SPATIAL_FINE_FLOOR: f64 = 0.35;

/// Maximum raw `Q_0.15(E_mid) / Q_0.15(E_fine)` ratio considered plausible physical film grain.
const MAX_SPATIAL_GRAIN_R_COARSE: f64 = 11.0;

/// Exact 17-point 2D separable AR(1) `8x8` DCT-II calibration table for `rho = 0.00..=0.80` in
/// `0.05` steps: `(r_coarse, alpha_ar1, spatial_dof_ar1, dc_boost_ar1)`.
const AR1_TABLE: [(f64, f64, f64, f64); 17] = [
    (1.000, 1.0000, 58.00, 1.0000),
    (1.139, 1.0004, 57.66, 1.0015),
    (1.297, 1.0021, 56.65, 1.0033),
    (1.478, 1.0053, 55.01, 1.0055),
    (1.684, 1.0100, 52.80, 1.0082),
    (1.920, 1.0166, 50.11, 1.0115),
    (2.191, 1.0252, 47.06, 1.0155),
    (2.502, 1.0363, 43.75, 1.0204),
    (2.860, 1.0505, 40.30, 1.0266),
    (3.272, 1.0685, 36.81, 1.0345),
    (3.747, 1.0914, 33.37, 1.0446),
    (4.295, 1.1207, 30.05, 1.0576),
    (4.926, 1.1586, 26.91, 1.0749),
    (5.652, 1.2084, 23.98, 1.0982),
    (6.484, 1.2754, 21.27, 1.1305),
    (7.434, 1.3684, 18.78, 1.1766),
    (8.506, 1.5000, 16.48, 1.2459),
];

fn interp_ar1_table(r_coarse: f64, column: fn(&(f64, f64, f64, f64)) -> f64) -> f64 {
    if !r_coarse.is_finite() || r_coarse <= AR1_TABLE[0].0 {
        return column(&AR1_TABLE[0]);
    }

    let last = AR1_TABLE.len() - 1;
    if r_coarse >= AR1_TABLE[last].0 {
        return column(&AR1_TABLE[last]);
    }

    for pair in AR1_TABLE.windows(2) {
        let low = &pair[0];
        let high = &pair[1];
        if r_coarse <= high.0 {
            let weight = (r_coarse - low.0) / (high.0 - low.0);
            return column(low) + weight * (column(high) - column(low));
        }
    }

    column(&AR1_TABLE[last])
}

/// Snapshot of clip-level spatial calibration and intra-scene calm baseline for one window fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CalibrationSnapshot {
    pub alpha_spatial: f64,
    pub scene_calm_sigma: Option<f64>,
}

/// Combined multi-scale spatial DCT energy (8-bit codes squared) of one cell.
#[inline]
pub(crate) fn spatial_energy(sample: &CellSample) -> f64 {
    if !sample.spatial_mid.is_finite() || !sample.spatial_fine.is_finite() {
        return 0.0;
    }

    let mid = f64::from(sample.spatial_mid).max(0.0);
    let fine = f64::from(sample.spatial_fine).max(0.0);

    (MID_BAND_COEFFS * mid + FINE_BAND_COEFFS * fine) / TOTAL_BAND_COEFFS
}

/// Satterthwaite effective degrees of freedom of [spatial_energy] for spectral slope `r_coarse`.
pub(crate) fn spatial_dof(r_coarse: f64) -> f64 {
    interp_ar1_table(r_coarse, |row| row.2)
}

/// Analytical cold-start spatial-to-temporal calibration factor from `r_coarse = E_mid / E_fine`.
pub(crate) fn cold_start_alpha(r_coarse: f64) -> f64 {
    interp_ar1_table(r_coarse, |row| row.1).clamp(1.0, 1.50)
}

/// Texture-gated `8x8` temporal DC-removal attenuation correction for coarse AR(1) grain.
pub(crate) fn temporal_dc_boost(r_coarse: f64, sigma_t_raw: f64, sigma_s_raw: Option<f64>) -> f64 {
    let base_boost = interp_ar1_table(r_coarse, |row| row.3).clamp(1.0, 1.25);
    if base_boost <= 1.0 || sigma_t_raw <= 0.0 || !sigma_t_raw.is_finite() {
        return 1.0;
    }

    let Some(sigma_s) = sigma_s_raw.filter(|value| value.is_finite() && *value > 0.0) else {
        return 1.0;
    };

    let ratio = sigma_s / sigma_t_raw;
    let t = ((1.25 - ratio) / 0.20).clamp(0.0, 1.0);
    let weight = t * t * (3.0 - 2.0 * t);

    1.0 + weight * (base_boost - 1.0)
}

/// Evaluates spatial grain plausibility from precomputed lower-envelope mid and fine quantiles.
pub(super) fn spatial_plausible_from_quantiles(q_mid: f64, q_fine: f64) -> bool {
    if !q_fine.is_finite() || q_fine <= 0.0 || !q_mid.is_finite() {
        return false;
    }

    let fine_factor = chi2_quantile_factor(FINE_BAND_COEFFS, LOWER_ENVELOPE_Q);
    let sigma_fine_est = (q_fine / fine_factor).sqrt();

    sigma_fine_est >= CLEAN_SPATIAL_FINE_FLOOR && (q_mid / q_fine) <= MAX_SPATIAL_GRAIN_R_COARSE
}

/// Evaluates the normalised (`0..1`) spatial grain standard deviation hint from precomputed
/// lower-envelope quantiles and spectral slope `r_coarse`.
pub(super) fn spatial_hint_from_quantiles(q_mid: f64, q_fine: f64, q_sp: f64, r_coarse: f64) -> f32 {
    if !spatial_plausible_from_quantiles(q_mid, q_fine) {
        return 0.0;
    }

    let sp_factor = chi2_quantile_factor(spatial_dof(r_coarse), LOWER_ENVELOPE_Q);
    let sigma_codes = cold_start_alpha(r_coarse) * (q_sp / sp_factor).max(0.0).sqrt();
    let sigma_norm = (sigma_codes / 255.0) as f32;
    if sigma_norm.is_finite() && sigma_norm > 0.0 {
        sigma_norm
    } else {
        0.0
    }
}

/// Evaluates spectral coarseness `r_coarse` from precomputed lower-envelope mid and fine quantiles.
pub(super) fn r_coarse_from_quantiles(q_mid: f64, q_fine: f64) -> f64 {
    if !q_mid.is_finite() || !q_fine.is_finite() || q_fine <= 0.0 {
        return 1.0;
    }

    let mid_mean_est = q_mid / chi2_quantile_factor(MID_BAND_COEFFS, LOWER_ENVELOPE_Q);
    let fine_mean_est = q_fine / chi2_quantile_factor(FINE_BAND_COEFFS, LOWER_ENVELOPE_Q);

    (mid_mean_est / fine_mean_est).clamp(0.25, 25.0)
}

/// C1-continuous log-space soft minimum between positive `temporal` and `spatial_guard`.
pub(crate) fn softmin_log(temporal: f64, spatial_guard: f64) -> f64 {
    if temporal <= 0.0 || !temporal.is_finite() {
        return spatial_guard.max(0.0);
    }

    if spatial_guard <= 0.0 || !spatial_guard.is_finite() {
        return temporal;
    }

    let log_t = temporal.ln();
    let log_s = spatial_guard.ln();
    let blend = ((SOFTMIN_BAND - (log_t - log_s).abs()) / SOFTMIN_BAND).max(0.0);
    if blend == 0.0 {
        return if temporal <= spatial_guard {
            temporal
        } else {
            spatial_guard
        };
    }

    (log_t.min(log_s) - 0.25 * SOFTMIN_BAND * blend * blend).exp()
}

fn estimate_r_coarse_with(
    samples: &[CellSample],
    limits: (f32, f32),
    mid_keys: &mut Vec<u32>,
    fine_keys: &mut Vec<u32>,
) -> f64 {
    let (low, high) = limits;
    mid_keys.clear();
    fine_keys.clear();

    for sample in samples {
        let inside = sample.luma_min > low && sample.luma_max < high;
        if !inside {
            continue;
        }

        if sample.spatial_mid.is_finite()
            && sample.spatial_fine.is_finite()
            && f64::from(sample.spatial_mid) > SPATIAL_ENERGY_FLOOR
            && f64::from(sample.spatial_fine) > SPATIAL_ENERGY_FLOOR
        {
            mid_keys.push(f32_total_key(sample.spatial_mid));
            fine_keys.push(f32_total_key(sample.spatial_fine));
        }
    }

    if mid_keys.len() < MIN_BIN_CELLS {
        return 1.0;
    }

    let q_mid = quantile_u32_in_place(mid_keys, LOWER_ENVELOPE_Q);
    let q_fine = quantile_u32_in_place(fine_keys, LOWER_ENVELOPE_Q);

    r_coarse_from_quantiles(q_mid, q_fine)
}

/// Estimates spectral coarseness `r_coarse = Q_0.15(E_mid) / Q_0.15(E_fine)` over unclipped cells.
pub(crate) fn estimate_r_coarse(samples: &[CellSample], limits: (f32, f32)) -> f64 {
    let mut mid_keys = Vec::new();
    let mut fine_keys = Vec::new();

    estimate_r_coarse_with(samples, limits, &mut mid_keys, &mut fine_keys)
}

fn frame_calm_weight_with(samples: &[CellSample], limits: (f32, f32), motion_keys: &mut Vec<u32>) -> f32 {
    let (low, high) = limits;
    let mut unclipped = 0usize;
    let mut temporal_valid = 0usize;
    motion_keys.clear();

    for sample in samples {
        let inside = sample.luma_min > low && sample.luma_max < high;
        if !inside {
            continue;
        }

        unclipped += 1;
        if sample.level.is_finite() && sample.level > 0.0 && sample.looks >= 2.0 {
            temporal_valid += 1;
        }

        if sample.motion.is_finite() && sample.motion >= 0.0 {
            motion_keys.push(f32_total_key(sample.motion));
        }
    }

    if unclipped == 0 || motion_keys.is_empty() {
        return 0.0;
    }

    let valid_frac = temporal_valid as f64 / unclipped as f64;
    let med_motion = f64::from(median_u32_in_place(motion_keys));
    let still_weight = 1.0 / (1.0 + (med_motion / 2.0).powi(2));

    (valid_frac * still_weight).clamp(0.0, 1.0) as f32
}

/// Computes a frame's calm weight in `0.0..=1.0` from valid temporal coverage and median motion.
pub(crate) fn frame_calm_weight(samples: &[CellSample], limits: (f32, f32)) -> f32 {
    let mut motion_keys = Vec::new();

    frame_calm_weight_with(samples, limits, &mut motion_keys)
}

fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

/// Reusable scratch buffers for [SpatialCalibrator::observe_frame].
struct CalibrateScratch {
    mid_keys: Vec<u32>,
    fine_keys: Vec<u32>,
    motion_keys: Vec<u32>,
    conf_keys: Vec<u32>,
    temporal_bins: [Vec<u32>; LUMA_BINS],
    looks_bins: [Vec<u32>; LUMA_BINS],
    spatial_bins: [Vec<u32>; LUMA_BINS],
    ratios: Vec<f64>,
    temporal_sigmas: Vec<f64>,
}

impl CalibrateScratch {
    fn new() -> Self {
        Self {
            mid_keys: Vec::new(),
            fine_keys: Vec::new(),
            motion_keys: Vec::new(),
            conf_keys: Vec::new(),
            temporal_bins: std::array::from_fn(|_| Vec::new()),
            looks_bins: std::array::from_fn(|_| Vec::new()),
            spatial_bins: std::array::from_fn(|_| Vec::new()),
            ratios: Vec::with_capacity(LUMA_BINS),
            temporal_sigmas: Vec::with_capacity(LUMA_BINS),
        }
    }
}

/// Clip-level rolling calibration of `alpha_spatial = sigma_temporal / sigma_spatial` and
/// calm-frame temporal sigma keyed by frame index.
pub(crate) struct SpatialCalibrator {
    entries: VecDeque<(u64, f64, f64)>,
    reset_frames: VecDeque<u64>,
    last_r_coarse: Option<f64>,
    scratch: CalibrateScratch,
}

impl SpatialCalibrator {
    pub(crate) fn new() -> Self {
        Self {
            entries: VecDeque::with_capacity(2 * RING_CAPACITY),
            reset_frames: VecDeque::with_capacity(RING_CAPACITY),
            last_r_coarse: None,
            scratch: CalibrateScratch::new(),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.entries.clear();
        self.reset_frames.clear();
        self.last_r_coarse = None;
    }

    /// Observes one frame's sampled cells, updating `alpha_spatial` on calm, high-FB-conf frames
    /// and resetting on stock changes across a scene cut.
    pub(crate) fn observe_frame(
        &mut self,
        frame: u64,
        samples: &[CellSample],
        limits: (f32, f32),
        cut: bool,
    ) {
        let (low, high) = limits;
        let has_spatial = samples.iter().any(|sample| {
            sample.luma_min > low && sample.luma_max < high && spatial_energy(sample) > SPATIAL_ENERGY_FLOOR
        });
        if !has_spatial {
            return;
        }

        let r_coarse = estimate_r_coarse_with(
            samples,
            limits,
            &mut self.scratch.mid_keys,
            &mut self.scratch.fine_keys,
        );
        if cut
            && let Some(prev_r) = self.last_r_coarse
            && (r_coarse / prev_r).max(prev_r / r_coarse) > STOCK_RESET_RATIO
        {
            if self.reset_frames.len() == RING_CAPACITY {
                self.reset_frames.pop_front();
            }
            self.reset_frames.push_back(frame);
        }
        self.last_r_coarse = Some(r_coarse);

        if frame_calm_weight_with(samples, limits, &mut self.scratch.motion_keys) < CALM_CALIBRATE_MIN {
            return;
        }

        let conf_keys = &mut self.scratch.conf_keys;
        conf_keys.clear();
        for sample in samples {
            let inside = sample.luma_min > low && sample.luma_max < high;
            if inside && sample.conf_mean.is_finite() {
                conf_keys.push(f32_total_key(sample.conf_mean));
            }
        }

        if conf_keys.is_empty() || median_u32_in_place(conf_keys) < CALM_CONF_MIN {
            return;
        }

        let temporal_bins = &mut self.scratch.temporal_bins;
        let looks_bins = &mut self.scratch.looks_bins;
        let spatial_bins = &mut self.scratch.spatial_bins;
        for bin in 0..LUMA_BINS {
            temporal_bins[bin].clear();
            looks_bins[bin].clear();
            spatial_bins[bin].clear();
        }

        for sample in samples {
            let inside = sample.luma_min > low && sample.luma_max < high;
            if !inside {
                continue;
            }

            let bin = luma_bin_index(sample.luma);
            if sample.level.is_finite()
                && f64::from(sample.level) > CONFIRMED_ZERO_LEVEL
                && sample.looks >= 2.0
            {
                temporal_bins[bin].push(f32_total_key(sample.level));
                looks_bins[bin].push(f32_total_key(sample.looks));
            }

            let sp_energy = spatial_energy(sample);
            if sp_energy > SPATIAL_ENERGY_FLOOR {
                spatial_bins[bin].push(f32_total_key(sp_energy as f32));
            }
        }

        let sp_factor = chi2_quantile_factor(spatial_dof(r_coarse), LOWER_ENVELOPE_Q);
        let ratios = &mut self.scratch.ratios;
        let temporal_sigmas = &mut self.scratch.temporal_sigmas;
        ratios.clear();
        temporal_sigmas.clear();
        for bin in 0..LUMA_BINS {
            if temporal_bins[bin].len() < MIN_BIN_CELLS || spatial_bins[bin].len() < MIN_BIN_CELLS {
                continue;
            }

            let q_t = quantile_u32_in_place(&mut temporal_bins[bin], LOWER_ENVELOPE_Q);
            let med_looks = median_u32_in_place(&mut looks_bins[bin]);
            let t_dof = effective_temporal_dof(f64::from(med_looks), r_coarse);
            let t_factor = chi2_quantile_factor(t_dof, LOWER_ENVELOPE_Q);
            let sigma_t_raw = (q_t / t_factor).max(0.0).sqrt();

            let q_s = quantile_u32_in_place(&mut spatial_bins[bin], LOWER_ENVELOPE_Q);
            let sigma_s = (q_s / sp_factor).max(0.0).sqrt();
            let sigma_t = sigma_t_raw * temporal_dc_boost(r_coarse, sigma_t_raw, Some(sigma_s));

            if sigma_t > 0.0 && sigma_s > 0.0 {
                ratios.push((sigma_t / sigma_s).clamp(ALPHA_SPATIAL_MIN, ALPHA_SPATIAL_MAX));
                temporal_sigmas.push(sigma_t);
            }
        }

        if ratios.is_empty() {
            return;
        }

        let alpha = median_f64(ratios);
        let calm_sigma = median_f64(temporal_sigmas);
        if self.entries.len() == 2 * RING_CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back((frame, alpha, calm_sigma));
    }

    /// Returns the rolling median `alpha_spatial` over entries in `first_frame..=last_frame`
    /// within the active stock segment, falling back to [cold_start_alpha] when none exist.
    pub(crate) fn alpha_spatial_in_window(
        &self,
        first_frame: u64,
        last_frame: u64,
        fallback_r_coarse: impl FnOnce() -> f64,
    ) -> f64 {
        let reset_min = self
            .reset_frames
            .iter()
            .copied()
            .filter(|&reset_frame| reset_frame <= last_frame)
            .max()
            .unwrap_or(0);
        let min_frame = reset_min.max(first_frame);

        let mut eligible = [0.0_f64; RING_CAPACITY];
        let mut count = 0_usize;
        for &(_, alpha, _) in self
            .entries
            .iter()
            .rev()
            .filter(|(entry_frame, _, _)| *entry_frame >= min_frame && *entry_frame <= last_frame)
            .take(RING_CAPACITY)
        {
            eligible[count] = alpha;
            count += 1;
        }

        if count == 0 {
            cold_start_alpha(fallback_r_coarse())
        } else {
            median_f64(&mut eligible[..count])
        }
    }

    /// Returns the rolling median calm-frame temporal sigma (in 8-bit codes) over entries in
    /// `first_frame..=last_frame` within the active stock segment.
    pub(crate) fn calm_sigma_in_window(&self, first_frame: u64, last_frame: u64) -> Option<f64> {
        let reset_min = self
            .reset_frames
            .iter()
            .copied()
            .filter(|&reset_frame| reset_frame <= last_frame)
            .max()
            .unwrap_or(0);
        let min_frame = reset_min.max(first_frame);

        let mut eligible = [0.0_f64; RING_CAPACITY];
        let mut count = 0_usize;
        for &(_, _, sigma_t) in self
            .entries
            .iter()
            .rev()
            .filter(|(entry_frame, _, _)| *entry_frame >= min_frame && *entry_frame <= last_frame)
            .take(RING_CAPACITY)
        {
            eligible[count] = sigma_t;
            count += 1;
        }

        if count == 0 {
            None
        } else {
            Some(median_f64(&mut eligible[..count]))
        }
    }

    /// Returns the rolling median `alpha_spatial` over the newest [RING_CAPACITY] entries in the
    /// active stock segment up to `max_frame`, falling back to [cold_start_alpha] when none exist.
    #[cfg(test)]
    pub(crate) fn alpha_spatial_at(&self, max_frame: u64, fallback_r_coarse: f64) -> f64 {
        self.alpha_spatial_in_window(0, max_frame, || fallback_r_coarse)
    }

    #[cfg(test)]
    pub(crate) fn scratch_capacity_for_test(&self) -> usize {
        self.scratch.mid_keys.capacity()
    }
}

/// Rolling intra-scene calm sigma baseline, reset on scene cuts.
#[cfg(test)]
pub(crate) struct SceneCalmTracker {
    sigmas: VecDeque<f64>,
}

#[cfg(test)]
impl SceneCalmTracker {
    pub(crate) fn new() -> Self {
        Self {
            sigmas: VecDeque::with_capacity(RING_CAPACITY),
        }
    }

    /// Records a fitted frame sigma (in 8-bit codes), resetting on a cut and keeping calm frames.
    pub(crate) fn observe_fit(&mut self, sigma_codes: f64, calm_weight: f32, cut_since_last: bool) {
        if cut_since_last {
            self.sigmas.clear();
        }

        if calm_weight >= CALM_BASELINE_MIN && sigma_codes.is_finite() && sigma_codes > 0.0 {
            if self.sigmas.len() == RING_CAPACITY {
                self.sigmas.pop_front();
            }
            self.sigmas.push_back(sigma_codes);
        }
    }

    /// Rolling median calm sigma in 8-bit codes, or `None` when no calm frame has been observed.
    pub(crate) fn baseline_sigma(&self) -> Option<f64> {
        if self.sigmas.is_empty() {
            return None;
        }

        let mut values: Vec<f64> = self.sigmas.iter().copied().collect();
        Some(median_f64(&mut values))
    }
}

/// Returns whether unclipped spatial DCT energies look like plausible physical film grain rather
/// than clean rich texture or 8-bit quantization noise.
#[cfg(test)]
pub(crate) fn spatial_grain_plausible(samples: &[CellSample], limits: (f32, f32)) -> bool {
    let (low, high) = limits;
    let mut mid_keys: Vec<u32> = Vec::new();
    let mut fine_keys: Vec<u32> = Vec::new();

    for sample in samples {
        let inside = sample.luma_min > low && sample.luma_max < high;
        if !inside {
            continue;
        }

        if sample.spatial_mid.is_finite()
            && sample.spatial_fine.is_finite()
            && sample.spatial_mid >= 0.0
            && sample.spatial_fine >= 0.0
        {
            mid_keys.push(f32_total_key(sample.spatial_mid));
            fine_keys.push(f32_total_key(sample.spatial_fine));
        }
    }

    if fine_keys.is_empty() {
        return false;
    }

    let q_mid = quantile_u32_in_place(&mut mid_keys, LOWER_ENVELOPE_Q);
    let q_fine = quantile_u32_in_place(&mut fine_keys, LOWER_ENVELOPE_Q);

    spatial_plausible_from_quantiles(q_mid, q_fine)
}

/// Estimates the normalised (`0..1`) spatial grain standard deviation from unclipped cell
/// energies when [spatial_grain_plausible] holds, or `0.0` otherwise.
#[cfg(test)]
pub(crate) fn spatial_grain_sigma_hint(samples: &[CellSample], limits: (f32, f32)) -> f32 {
    let (low, high) = limits;
    let mut plausible_mid_keys: Vec<u32> = Vec::new();
    let mut plausible_fine_keys: Vec<u32> = Vec::new();
    let mut sp_keys: Vec<u32> = Vec::new();

    for sample in samples {
        let inside = sample.luma_min > low && sample.luma_max < high;
        if !inside {
            continue;
        }

        if sample.spatial_mid.is_finite()
            && sample.spatial_fine.is_finite()
            && sample.spatial_mid >= 0.0
            && sample.spatial_fine >= 0.0
        {
            plausible_mid_keys.push(f32_total_key(sample.spatial_mid));
            plausible_fine_keys.push(f32_total_key(sample.spatial_fine));
        }

        let sp_energy = spatial_energy(sample);
        if sp_energy > SPATIAL_ENERGY_FLOOR {
            sp_keys.push(f32_total_key(sp_energy as f32));
        }
    }

    if plausible_fine_keys.is_empty() || sp_keys.is_empty() {
        return 0.0;
    }

    let q_mid = quantile_u32_in_place(&mut plausible_mid_keys, LOWER_ENVELOPE_Q);
    let q_fine = quantile_u32_in_place(&mut plausible_fine_keys, LOWER_ENVELOPE_Q);
    if !spatial_plausible_from_quantiles(q_mid, q_fine) {
        return 0.0;
    }

    let r_coarse = estimate_r_coarse(samples, limits);
    let q_sp = quantile_u32_in_place(&mut sp_keys, LOWER_ENVELOPE_Q);

    spatial_hint_from_quantiles(q_mid, q_fine, q_sp, r_coarse)
}
