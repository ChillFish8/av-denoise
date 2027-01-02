use std::collections::HashMap;

use super::nl4d_pass::parse_unit_measurement;
use super::spectrum::{log_spectral_distance, spectrum_from_unbiased_autocov};
use super::update::{
    build_pass_summary,
    check_unit_ar_converged,
    check_unit_curves_converged,
    compute_delivered_eff,
    compute_scalar_error_curves,
    unit_has_nonzero_cmd,
    update_diff_scaling_curve,
};
use super::{
    BASE_SIGMA_FLOOR,
    BASE_SPAT_GRAIN_RHO1_FULL,
    BASE_SPAT_GRAIN_RHO1_ZERO,
    BASE_TEMP_GRAIN_RHO1_FULL,
    BASE_TEMP_GRAIN_RHO1_ZERO,
    BASE_WHITE_FALLBACK_FLOOR,
    ClosedLoopFitter,
    FrozenGroupKey,
    PassSummary,
    REGRESSION_FACTOR,
    TargetUnit,
    UnitMeasurement,
};
use crate::grain::chunk::{RemovedSums, TableSums};
use crate::grain::consts::{CHROMA_PLANES, CURVE_KNOTS, LAG_COUNT, LAGS, MIN_AR_PIXELS};
use crate::grain::diff_measure::DiffUnitMeasurement;
use crate::grain::fit::{unbiased_autocov, unbiased_spatial_autocov_16};
use crate::grain::repeat::SeedScorer;
use crate::grain::segment::{
    apply_removed_ceiling_chroma,
    apply_removed_ceiling_luma,
    pooled_record,
    slice_median,
};

const LANE_LAG_01: usize = 1;
const LANE_LAG_10: usize = 13;
const _: () = assert!(LAGS[LANE_LAG_01].0 == 0 && LAGS[LANE_LAG_01].1 == 1);
const _: () = assert!(LAGS[LANE_LAG_10].0 == 1 && LAGS[LANE_LAG_10].1 == 0);

fn rho1_grain_weight(cov: &[f64; LAG_COUNT], full: f64, zero: f64) -> f64 {
    let lag0 = cov[0];
    if !lag0.is_finite() || lag0 <= 0.0 {
        return 1.0;
    }

    let rho1 = 0.5 * (cov[LANE_LAG_01] + cov[LANE_LAG_10]) / lag0;
    if !rho1.is_finite() {
        return 1.0;
    }

    ((zero - rho1) / (zero - full)).clamp(0.0, 1.0)
}

/// Sanitizes a Pass-0 base measurement plane, rejecting clean sub-floor `TEMP`, non-grain
/// smooth-gradient residuals, unpopulated extrapolated knots, and removed-grain ceiling outliers.
#[expect(
    clippy::too_many_arguments,
    reason = "sanitizes one Pass-0 base plane using dual-table autocovariance, removed ceiling, and knot population"
)]
fn sanitize_base_plane(
    meas_curve: Option<[f64; CURVE_KNOTS]>,
    populated: &[bool; CURVE_KNOTS],
    sigmas: &[f64],
    temporal_table: Option<&TableSums>,
    spatial_table: Option<&TableSums>,
    removed: Option<&RemovedSums>,
    is_luma: bool,
    edges: &[f32],
) -> ([f64; CURVE_KNOTS], [f64; LAG_COUNT]) {
    let temp_cov = temporal_table
        .and_then(|table| pooled_record(table, edges))
        .and_then(|rec| unbiased_autocov(&rec))
        .filter(|cov| cov[0].is_finite() && cov[0] > 0.0);

    let Some((grain_weight, base_autocov, frozen_spat_rescue)) =
        select_base_autocov(temp_cov, spatial_table, sigmas, edges)
    else {
        return ([0.0_f64; CURVE_KNOTS], [0.0_f64; LAG_COUNT]);
    };

    let capped_curve = meas_curve.map(|curve| {
        if frozen_spat_rescue {
            curve
        } else if let Some(rem) = removed {
            if is_luma {
                apply_removed_ceiling_luma(curve, rem)
            } else {
                apply_removed_ceiling_chroma(curve, rem)
            }
        } else {
            curve
        }
    });

    let any_populated = populated.iter().any(|&pop| pop);
    let mut base_curve = [0.0_f64; CURVE_KNOTS];
    if let Some(curve) = capped_curve {
        for knot in 0..CURVE_KNOTS {
            if any_populated && !populated[knot] {
                continue;
            }
            let value = curve[knot] * grain_weight;
            if value.is_finite() && value >= BASE_SIGMA_FLOOR {
                base_curve[knot] = value;
            }
        }
    }

    let final_autocov = if base_curve.iter().any(|&val| val > 0.0) {
        base_autocov
    } else {
        [0.0_f64; LAG_COUNT]
    };

    (base_curve, final_autocov)
}

fn spatial_base_autocov(spatial_table: Option<&TableSums>, edges: &[f32]) -> Option<[f64; LAG_COUNT]> {
    spatial_table
        .and_then(|table| pooled_record(table, edges))
        .and_then(|rec| unbiased_spatial_autocov_16(&rec))
        .filter(|cov| cov[0].is_finite() && cov[0] > 0.0)
}

fn select_base_autocov(
    temp_cov: Option<[f64; LAG_COUNT]>,
    spatial_table: Option<&TableSums>,
    sigmas: &[f64],
    edges: &[f32],
) -> Option<(f64, [f64; LAG_COUNT], bool)> {
    if let Some(mut cov) = temp_cov {
        if cov[0].sqrt() >= BASE_SIGMA_FLOOR {
            let weight = rho1_grain_weight(&cov, BASE_TEMP_GRAIN_RHO1_FULL, BASE_TEMP_GRAIN_RHO1_ZERO);
            let weight_sq = weight * weight;
            for lane in &mut cov {
                *lane *= weight_sq;
            }

            return Some((weight, cov, false));
        }

        // Flat TEMP(8x8) cells are sub-floor clean; only accept a base if SPAT(16x16)
        // independently measures real above-floor frozen grain (not smooth gradients).
        let mut spat_cov = spatial_base_autocov(spatial_table, edges)?;
        let spat_sigma = spat_cov[0].sqrt();
        let spat_weight = rho1_grain_weight(&spat_cov, BASE_SPAT_GRAIN_RHO1_FULL, BASE_SPAT_GRAIN_RHO1_ZERO);
        if spat_sigma < BASE_SIGMA_FLOOR || spat_weight <= 0.0 {
            return None;
        }

        let weight_sq = spat_weight * spat_weight;
        for lane in &mut spat_cov {
            *lane *= weight_sq;
        }

        return Some((spat_weight, spat_cov, true));
    }

    if let Some(mut cov) = spatial_base_autocov(spatial_table, edges) {
        if cov[0].sqrt() < BASE_SIGMA_FLOOR {
            return None;
        }

        let weight = rho1_grain_weight(&cov, BASE_SPAT_GRAIN_RHO1_FULL, BASE_SPAT_GRAIN_RHO1_ZERO);
        let weight_sq = weight * weight;
        for lane in &mut cov {
            *lane *= weight_sq;
        }

        return Some((weight, cov, true));
    }

    let med = slice_median(sigmas).unwrap_or(0.0);
    let mut cov = [0.0_f64; LAG_COUNT];
    if med.is_finite() && med >= BASE_WHITE_FALLBACK_FLOOR {
        cov[0] = med * med;
    }

    Some((1.0, cov, false))
}

fn apply_unit_base_measurement(unit: &mut TargetUnit, measurement: &UnitMeasurement, edges: &[f32]) {
    let parsed = parse_unit_measurement(measurement, edges);

    let (base_luma, base_luma_autocov) = sanitize_base_plane(
        parsed.meas_luma,
        &parsed.populated_luma,
        &parsed.luma_sigmas,
        Some(&parsed.luma_table),
        Some(&parsed.luma_spatial_table),
        Some(&parsed.luma_removed),
        true,
        edges,
    );

    unit.base_luma = base_luma;
    unit.base_luma_autocov = base_luma_autocov;
    if unit.luma_absent {
        unit.cmd_luma = [0.0; CURVE_KNOTS];
    } else {
        for (dst, (&target, &base)) in unit
            .cmd_luma
            .iter_mut()
            .zip(unit.target_luma.iter().zip(&base_luma))
        {
            *dst = (target * target - base * base).max(0.0).sqrt();
        }
    }

    if let Some(target_c) = unit.target_chroma {
        let mut base_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
        let mut base_c_cov = [[0.0f64; LAG_COUNT]; CHROMA_PLANES];
        for plane in 0..CHROMA_PLANES {
            let (curve_p, cov_p) = sanitize_base_plane(
                parsed.meas_chroma.map(|mc| mc[plane]),
                &parsed.populated_chroma[plane],
                &parsed.chroma_sigmas[plane],
                parsed.chroma_tables.as_ref().map(|tables| &tables[plane]),
                parsed.chroma_spatial_tables.as_ref().map(|tables| &tables[plane]),
                parsed.chroma_removed.as_ref().map(|rem| &rem[plane]),
                false,
                edges,
            );
            base_c[plane] = curve_p;
            base_c_cov[plane] = cov_p;
        }
        unit.base_chroma = Some(base_c);
        unit.base_chroma_autocov = Some(base_c_cov);

        let mut next_cmd_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
        for plane in 0..CHROMA_PLANES {
            if !unit.chroma_active[plane] {
                continue;
            }

            for knot in 0..CURVE_KNOTS {
                next_cmd_c[plane][knot] = (target_c[plane][knot].powi(2) - base_c[plane][knot].powi(2))
                    .max(0.0)
                    .sqrt();
            }
        }
        unit.cmd_chroma = Some(next_cmd_c);
    }

    unit.best_state = unit.snapshot();

    if !unit_has_nonzero_cmd(unit) {
        unit.converged = true;
        let overshoot = compute_scalar_error_curves(
            unit.luma_absent,
            unit.chroma_active,
            &unit.target_luma,
            Some(&unit.base_luma),
            &parsed.populated_luma,
            unit.target_chroma.as_ref(),
            unit.base_chroma.as_ref(),
            &parsed.populated_chroma,
            None,
            [None, None],
        );
        unit.latest_error = Some(overshoot);
        unit.best_error = overshoot;
    }
}

impl ClosedLoopFitter {
    /// Applies one-time Pass-0 `nl4d` base-grain measurements from `decoded_without_fgs`,
    /// initializing Pass-1 commanded curves from the exact variance deficit and marking
    /// floor-saturated (zero-FGS) units converged immediately.
    pub fn apply_base_measurements(&mut self, measurements: &[UnitMeasurement]) -> PassSummary {
        for measurement in measurements {
            let Some(unit) = self.units.get_mut(measurement.unit_id) else {
                continue;
            };
            apply_unit_base_measurement(unit, measurement, &self.edges);
        }

        build_pass_summary(0, measurements.len(), &self.units)
    }

    /// Processes direct-diff (`decoded_with_fgs - decoded_without_fgs`) measurements from
    /// `pass >= 1`, combining them with Pass-0 base grain via variance and autocovariance
    /// additivity without double-applying `undo_mean_removal`.
    pub fn apply_diff_pass_measurements(
        &mut self,
        pass: u32,
        measurements: &[DiffUnitMeasurement],
        scorer: &mut dyn SeedScorer,
    ) -> Result<PassSummary, anyhow::Error> {
        struct DiffEval {
            total_luma: [f64; CURVE_KNOTS],
            fgs_luma: [f64; CURVE_KNOTS],
            populated_luma: [bool; CURVE_KNOTS],
            luma_meas_spec: Option<Vec<f64>>,
            total_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
            fgs_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
            populated_chroma: [[bool; CURVE_KNOTS]; CHROMA_PLANES],
            chroma_meas_spec: [Option<Vec<f64>>; CHROMA_PLANES],
        }

        let active_units = measurements.len();
        let mut eval_map: HashMap<usize, DiffEval> = HashMap::with_capacity(measurements.len());
        let mut measured_frozen_runs: Vec<FrozenGroupKey> = Vec::new();

        // Combine base + FGS via variance/autocovariance additivity; handle Pass-1 unmeasurable.
        for m in measurements {
            let Some(unit) = self.units.get_mut(m.unit_id) else {
                continue;
            };

            let luma_measured = !unit.luma_absent && m.luma.populated.iter().any(|&populated| populated);
            let chroma_measured = m.chroma.as_ref().is_some_and(|mc| {
                (0..CHROMA_PLANES).any(|p| unit.chroma_active[p] && mc[p].populated.iter().any(|&pop| pop))
            });
            if pass == 1 && !luma_measured && !chroma_measured {
                unit.converged = true;
                unit.latest_error = Some(0.0);
                continue;
            }

            let mut total_luma = [0.0f64; CURVE_KNOTS];
            for (dst, (&b, &f)) in total_luma
                .iter_mut()
                .zip(unit.base_luma.iter().zip(&m.luma.sigma_curve))
            {
                *dst = (b * b + f * f).sqrt();
            }

            let mut c_total_y = [0.0f64; LAG_COUNT];
            for (dst, (&b, &f)) in c_total_y
                .iter_mut()
                .zip(unit.base_luma_autocov.iter().zip(&m.luma.autocov))
            {
                *dst = b + f;
            }
            let luma_meas_spec = if m.luma.autocov_pixels >= MIN_AR_PIXELS && c_total_y[0] > 0.0 {
                spectrum_from_unbiased_autocov(&c_total_y)
            } else {
                None
            };
            unit.latest_luma_autocov =
                (m.luma.autocov_pixels >= MIN_AR_PIXELS).then_some((c_total_y, m.luma.autocov_pixels));

            let (total_chroma, fgs_chroma, populated_chroma, chroma_meas_spec) =
                if unit.target_chroma.is_some()
                    && let Some(mc) = &m.chroma
                {
                    let base_c = unit.base_chroma.unwrap_or([[0.0; CURVE_KNOTS]; CHROMA_PLANES]);
                    let base_c_cov = unit
                        .base_chroma_autocov
                        .unwrap_or([[0.0; LAG_COUNT]; CHROMA_PLANES]);
                    let mut tot_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
                    let mut fgs_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
                    let mut pop_c = [[false; CURVE_KNOTS]; CHROMA_PLANES];
                    let mut specs_c = [None, None];
                    for p in 0..CHROMA_PLANES {
                        fgs_c[p] = mc[p].sigma_curve;
                        pop_c[p] = mc[p].populated;
                        for k in 0..CURVE_KNOTS {
                            tot_c[p][k] = (base_c[p][k].powi(2) + mc[p].sigma_curve[k].powi(2)).sqrt();
                        }
                        let mut c_tot = [0.0f64; LAG_COUNT];
                        for l in 0..LAG_COUNT {
                            c_tot[l] = base_c_cov[p][l] + mc[p].autocov[l];
                        }

                        if mc[p].autocov_pixels >= MIN_AR_PIXELS && c_tot[0] > 0.0 {
                            specs_c[p] = spectrum_from_unbiased_autocov(&c_tot);
                        }

                        unit.latest_chroma_autocov[p] =
                            (mc[p].autocov_pixels >= MIN_AR_PIXELS).then_some((c_tot, mc[p].autocov_pixels));
                    }

                    (Some(tot_c), Some(fgs_c), pop_c, specs_c)
                } else {
                    (None, None, [[false; CURVE_KNOTS]; CHROMA_PLANES], [None, None])
                };

            if let Some(run_id) = unit.frozen_run_id
                && !measured_frozen_runs.contains(&run_id)
            {
                measured_frozen_runs.push(run_id);
            }

            eval_map.insert(
                m.unit_id,
                DiffEval {
                    total_luma,
                    fgs_luma: m.luma.sigma_curve,
                    populated_luma: m.luma.populated,
                    luma_meas_spec,
                    total_chroma,
                    fgs_chroma,
                    populated_chroma,
                    chroma_meas_spec,
                },
            );
        }

        // Error, best-state tracking, and regression rollback BEFORE Step 3 mutates frozen runs.
        let mut eff_luma_map: HashMap<usize, [f64; CURVE_KNOTS]> = HashMap::new();
        let mut eff_chroma_map: HashMap<usize, [[f64; CURVE_KNOTS]; CHROMA_PLANES]> = HashMap::new();
        let mut luma_sat_ceil_map: HashMap<usize, [bool; CURVE_KNOTS]> = HashMap::new();
        let mut chroma_sat_ceil_map: HashMap<usize, [[bool; CURVE_KNOTS]; CHROMA_PLANES]> = HashMap::new();
        let mut lsd_y_map: HashMap<usize, Option<f64>> = HashMap::new();
        let mut lsd_c_map: HashMap<usize, [Option<f64>; CHROMA_PLANES]> = HashMap::new();
        let mut rolled_back_map: HashMap<usize, bool> = HashMap::new();

        for (&unit_id, eval) in &eval_map {
            let unit = &self.units[unit_id];
            let sigmas = self.sigmas.get_mut().expect("seed sigma cache lock poisoned");
            let (eff_luma, eff_chroma, luma_ceil, chroma_ceil) =
                compute_delivered_eff(unit, &self.frozen_runs, sigmas);

            let lsd_y = eval.luma_meas_spec.as_ref().map(|meas_spec| {
                let target_spec = unit
                    .frozen_run_id
                    .map(|id| self.frozen_runs[&id].target_luma_spec.as_slice())
                    .unwrap_or(unit.target_luma_spec.as_slice());
                log_spectral_distance(meas_spec, target_spec)
            });

            let mut lsd_c = [None, None];
            if let Some(target_c_specs) = unit
                .frozen_run_id
                .and_then(|id| self.frozen_runs[&id].target_chroma_spec.as_ref())
                .or(unit.target_chroma_spec.as_ref())
            {
                for p in 0..CHROMA_PLANES {
                    if let Some(meas_spec) = &eval.chroma_meas_spec[p] {
                        lsd_c[p] = Some(log_spectral_distance(meas_spec, &target_c_specs[p]));
                    }
                }
            }

            let error = compute_scalar_error_curves(
                unit.luma_absent,
                unit.chroma_active,
                &unit.target_luma,
                Some(&eval.total_luma),
                &eval.populated_luma,
                unit.target_chroma.as_ref(),
                eval.total_chroma.as_ref(),
                &eval.populated_chroma,
                lsd_y,
                lsd_c,
            );
            let unit_mut = &mut self.units[unit_id];
            unit_mut.latest_error = Some(error);
            let mut rolled_back = false;
            if error <= unit_mut.best_error {
                unit_mut.best_error = error;
                unit_mut.best_state = unit_mut.snapshot();
            } else if error > REGRESSION_FACTOR * unit_mut.best_error {
                let best = unit_mut.best_state.clone();
                unit_mut.restore(&best);
                unit_mut.step_scale = (unit_mut.step_scale * 0.5).max(0.125);
                rolled_back = true;
            }

            eff_luma_map.insert(unit_id, eff_luma);
            if let Some(ec) = eff_chroma {
                eff_chroma_map.insert(unit_id, ec);
            }
            luma_sat_ceil_map.insert(unit_id, luma_ceil);
            if let Some(cc) = chroma_ceil {
                chroma_sat_ceil_map.insert(unit_id, cc);
            }
            lsd_y_map.insert(unit_id, lsd_y);
            lsd_c_map.insert(unit_id, lsd_c);
            rolled_back_map.insert(unit_id, rolled_back);
        }

        // Update best-observed frozen-run AR/seed snapshot from aggregate error across its segments.
        measured_frozen_runs.sort_unstable();
        for &run_id in &measured_frozen_runs {
            let mut err_sum = 0.0f64;
            let mut err_cnt = 0usize;
            for unit in &self.units {
                if unit.frozen_run_id == Some(run_id)
                    && let Some(e) = unit.latest_error
                    && e.is_finite()
                {
                    err_sum += e;
                    err_cnt += 1;
                }
            }

            if err_cnt > 0
                && let Some(rs) = self.frozen_runs.get_mut(&run_id)
            {
                let run_error = err_sum / err_cnt as f64;
                if run_error <= rs.best_run_error {
                    rs.best_run_error = run_error;
                    rs.best_state = rs.snapshot();
                }
            }
        }

        // Frozen-run pooled unbiased AR refinement, anomaly blacklisting, and reopening.
        let mut frozen_run_changed: HashMap<FrozenGroupKey, bool> = HashMap::new();
        for run_id in measured_frozen_runs {
            let changed = self.update_frozen_run_diff(run_id, scorer)?;
            frozen_run_changed.insert(run_id, changed);
            if changed {
                for unit in &mut self.units {
                    if unit.frozen_run_id == Some(run_id) {
                        let rs = &self.frozen_runs[&run_id];
                        unit.ar_coeffs = rs.ar_coeffs;
                        unit.luma_weights = rs.luma_weights;
                        unit.ar_shift = rs.ar_shift;
                        unit.grain_scale_shift = rs.grain_scale_shift;
                        if unit.target_chroma.is_some() {
                            unit.chroma_coeffs = rs.chroma_coeffs;
                            unit.chroma_weights = rs.chroma_weights;
                        }

                        if unit_has_nonzero_cmd(unit) {
                            unit.converged = false;
                        }
                    }
                }
            }
        }

        // Per-unit convergence check, fresh AR update, and direct-gain scaling update.
        let mut unit_ids: Vec<usize> = eval_map.keys().copied().collect();
        unit_ids.sort_unstable();
        let mut ar_stagnated = 0usize;
        for unit_id in unit_ids {
            let eval = &eval_map[&unit_id];
            let eff_luma = eff_luma_map[&unit_id];
            let eff_chroma = eff_chroma_map.get(&unit_id).copied();
            let luma_ceil = luma_sat_ceil_map[&unit_id];
            let chroma_ceil = chroma_sat_ceil_map.get(&unit_id).copied();
            let lsd_y = lsd_y_map[&unit_id];
            let lsd_c = lsd_c_map[&unit_id];
            let rolled_back = rolled_back_map[&unit_id];

            let run_changed = self.units[unit_id]
                .frozen_run_id
                .and_then(|id| frozen_run_changed.get(&id).copied())
                .unwrap_or(false);

            let curves_ok = check_unit_curves_converged(
                &self.units[unit_id],
                Some(&eval.total_luma),
                &eval.populated_luma,
                eval.total_chroma.as_ref(),
                &eval.populated_chroma,
                &eff_luma,
                eff_chroma.as_ref(),
                &luma_ceil,
                chroma_ceil.as_ref(),
                self.refine.tolerance,
            );
            let ar_ok = check_unit_ar_converged(&self.units[unit_id], lsd_y, lsd_c);

            if !run_changed && curves_ok && ar_ok {
                self.units[unit_id].converged = true;
                continue;
            }

            if self.units[unit_id].frozen_run_id.is_none() {
                let ar_changed = self.update_fresh_unit_ar_from_specs(
                    unit_id,
                    eval.luma_meas_spec.as_deref(),
                    [
                        eval.chroma_meas_spec[0].as_deref(),
                        eval.chroma_meas_spec[1].as_deref(),
                    ],
                    scorer,
                )?;
                if curves_ok && !rolled_back && !ar_changed {
                    self.units[unit_id].converged = true;
                    ar_stagnated += 1;
                    continue;
                }
            } else if !run_changed && curves_ok && !rolled_back {
                self.units[unit_id].converged = true;
                ar_stagnated += 1;
                continue;
            }

            let unit = &mut self.units[unit_id];
            let step_scale = unit.step_scale;
            if !unit.luma_absent {
                unit.cmd_luma = update_diff_scaling_curve(
                    &unit.target_luma,
                    &unit.base_luma,
                    &unit.cmd_luma,
                    &eff_luma,
                    &eval.fgs_luma,
                    &eval.populated_luma,
                    rolled_back,
                    step_scale,
                );
            }

            if let (Some(target_c), Some(cmd_c), Some(eff_c), Some(fgs_c)) =
                (unit.target_chroma, unit.cmd_chroma, eff_chroma, eval.fgs_chroma)
            {
                let base_c = unit.base_chroma.unwrap_or([[0.0; CURVE_KNOTS]; CHROMA_PLANES]);
                let mut next_c = cmd_c;
                for p in 0..CHROMA_PLANES {
                    if !unit.chroma_active[p] {
                        next_c[p] = [0.0; CURVE_KNOTS];
                        continue;
                    }

                    next_c[p] = update_diff_scaling_curve(
                        &target_c[p],
                        &base_c[p],
                        &cmd_c[p],
                        &eff_c[p],
                        &fgs_c[p],
                        &eval.populated_chroma[p],
                        rolled_back,
                        step_scale,
                    );
                }
                unit.cmd_chroma = Some(next_c);
            }
        }

        if ar_stagnated > 0 {
            tracing::debug!(
                pass,
                ar_stagnated,
                "units converged via AR quantization stagnation guard"
            );
        }

        Ok(build_pass_summary(pass, active_units, &self.units))
    }
}
