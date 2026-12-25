use std::collections::HashMap;

use super::nl4d_pass::parse_unit_measurement;
use super::spectrum::{log_spectral_distance, spectrum_from_unbiased_autocov};
use super::update::{
    build_pass_summary,
    check_unit_converged_curves,
    compute_delivered_eff,
    compute_scalar_error_curves,
    unit_has_nonzero_cmd,
    update_diff_scaling_curve,
};
use super::{ClosedLoopFitter, FrozenGroupKey, PassSummary, REGRESSION_FACTOR, SIGMA_FLOOR, UnitMeasurement};
use crate::grain::consts::{CHROMA_PLANES, CURVE_KNOTS, LAG_COUNT, MIN_AR_PIXELS};
use crate::grain::diff_measure::DiffUnitMeasurement;
use crate::grain::fit::unbiased_autocov;
use crate::grain::repeat::SeedScorer;
use crate::grain::segment::{pooled_record, slice_median};

impl ClosedLoopFitter {
    /// Applies one-time Pass-0 `nl4d` base-grain measurements from `decoded_without_fgs`,
    /// initializing Pass-1 commanded curves from the exact variance deficit and marking
    /// floor-saturated (zero-FGS) units converged immediately.
    pub fn apply_base_measurements(&mut self, measurements: &[UnitMeasurement]) -> PassSummary {
        for m in measurements {
            let Some(unit) = self.units.get_mut(m.unit_id) else {
                continue;
            };
            let parsed = parse_unit_measurement(m, &self.edges);

            let mut base_luma = [0.0f64; CURVE_KNOTS];
            if let Some(ml) = parsed.meas_luma {
                for (dst, &v) in base_luma.iter_mut().zip(&ml) {
                    if v.is_finite() && v > 0.0 {
                        *dst = v;
                    }
                }
            }
            let med_base_y = slice_median(&parsed.luma_sigmas).unwrap_or(0.0);
            let base_luma_autocov = pooled_record(&parsed.luma_table, &self.edges)
                .and_then(|rec| unbiased_autocov(&rec))
                .unwrap_or_else(|| {
                    let mut cov = [0.0f64; LAG_COUNT];
                    if med_base_y.is_finite() && med_base_y >= SIGMA_FLOOR {
                        cov[0] = med_base_y * med_base_y;
                    }
                    cov
                });

            unit.base_luma = base_luma;
            unit.base_luma_autocov = base_luma_autocov;
            if unit.luma_absent {
                unit.cmd_luma = [0.0; CURVE_KNOTS];
            } else {
                for (dst, (&t, &b)) in unit
                    .cmd_luma
                    .iter_mut()
                    .zip(unit.target_luma.iter().zip(&base_luma))
                {
                    *dst = (t * t - b * b).max(0.0).sqrt();
                }
            }

            if let Some(target_c) = unit.target_chroma {
                let mut base_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
                if let Some(mc) = parsed.meas_chroma {
                    for p in 0..CHROMA_PLANES {
                        for k in 0..CURVE_KNOTS {
                            let v = mc[p][k];
                            if v.is_finite() && v > 0.0 {
                                base_c[p][k] = v;
                            }
                        }
                    }
                }
                let mut base_c_cov = [[0.0f64; LAG_COUNT]; CHROMA_PLANES];
                for p in 0..CHROMA_PLANES {
                    let med_c = slice_median(&parsed.chroma_sigmas[p]).unwrap_or(0.0);
                    let cov = parsed
                        .chroma_tables
                        .as_ref()
                        .and_then(|tables| {
                            pooled_record(&tables[p], &self.edges).and_then(|rec| unbiased_autocov(&rec))
                        })
                        .unwrap_or_else(|| {
                            let mut c = [0.0f64; LAG_COUNT];
                            if med_c.is_finite() && med_c >= SIGMA_FLOOR {
                                c[0] = med_c * med_c;
                            }
                            c
                        });
                    base_c_cov[p] = cov;
                }
                unit.base_chroma = Some(base_c);
                unit.base_chroma_autocov = Some(base_c_cov);

                let mut next_cmd_c = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
                for p in 0..CHROMA_PLANES {
                    if !unit.chroma_active[p] {
                        continue;
                    }
                    for k in 0..CURVE_KNOTS {
                        next_cmd_c[p][k] = (target_c[p][k].powi(2) - base_c[p][k].powi(2)).max(0.0).sqrt();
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

            let luma_measured = !unit.luma_absent && m.luma.populated.iter().any(|&p| p);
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
            let (eff_luma, eff_chroma, luma_ceil, chroma_ceil) =
                compute_delivered_eff(unit, &self.frozen_runs, &mut self.sigmas);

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

            let is_converged = !run_changed
                && check_unit_converged_curves(
                    &self.units[unit_id],
                    Some(&eval.total_luma),
                    &eval.populated_luma,
                    eval.total_chroma.as_ref(),
                    &eval.populated_chroma,
                    &eff_luma,
                    eff_chroma.as_ref(),
                    &luma_ceil,
                    chroma_ceil.as_ref(),
                    lsd_y,
                    lsd_c,
                    self.refine.tolerance,
                );

            if is_converged {
                self.units[unit_id].converged = true;
                continue;
            }

            if self.units[unit_id].frozen_run_id.is_none() {
                self.update_fresh_unit_ar_from_specs(
                    unit_id,
                    eval.luma_meas_spec.as_deref(),
                    [
                        eval.chroma_meas_spec[0].as_deref(),
                        eval.chroma_meas_spec[1].as_deref(),
                    ],
                    scorer,
                )?;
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

        Ok(build_pass_summary(pass, active_units, &self.units))
    }
}
