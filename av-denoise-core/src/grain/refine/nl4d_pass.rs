use std::collections::HashMap;

use super::spectrum::{log_spectral_distance, normalized_ar_spectrum, spectrum_from_record};
use super::update::{
    build_pass_summary,
    check_unit_ar_converged,
    check_unit_curves_converged,
    compute_delivered_eff,
    compute_scalar_error,
    update_scaling_curve,
};
use super::{
    ClosedLoopFitter,
    FrozenGroupKey,
    MIN_KNOT_FRAC,
    PassSummary,
    REGRESSION_FACTOR,
    UnitMeasurement,
};
use crate::grain::chunk::{GrainChunk, RemovedSums, TableSums};
use crate::grain::consts::{CHROMA_PLANES, CHROMA_SIGMA_LEN, CURVE_KNOTS, CURVE_LUMA_KNOTS};
use crate::grain::repeat::SeedScorer;
use crate::grain::segment::{chunk_luma_sigmas_with_calm, pooled_record, weighted_curve_median};

pub(super) struct ParsedMeasurement {
    pub(super) luma_table: TableSums,
    pub(super) luma_spatial_table: TableSums,
    pub(super) luma_removed: RemovedSums,
    pub(super) luma_sigmas: Vec<f64>,
    pub(super) meas_luma: Option<[f64; CURVE_KNOTS]>,
    pub(super) populated_luma: [bool; CURVE_KNOTS],
    pub(super) luma_meas_spec: Option<Vec<f64>>,
    pub(super) chroma_tables: Option<[TableSums; CHROMA_PLANES]>,
    pub(super) chroma_spatial_tables: Option<[TableSums; CHROMA_PLANES]>,
    pub(super) chroma_removed: Option<[RemovedSums; CHROMA_PLANES]>,
    pub(super) chroma_sigmas: [Vec<f64>; CHROMA_PLANES],
    pub(super) meas_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    pub(super) populated_chroma: [[bool; CURVE_KNOTS]; CHROMA_PLANES],
    pub(super) chroma_meas_spec: [Option<Vec<f64>>; CHROMA_PLANES],
}

impl ClosedLoopFitter {
    /// Processes `nl4d` measurements from `pass`, updating scaling curves, AR spectra, seeds,
    /// convergence flags, and best-observed snapshots.
    pub fn apply_pass_measurements(
        &mut self,
        pass: u32,
        measurements: &[UnitMeasurement],
        scorer: &mut dyn SeedScorer,
    ) -> Result<PassSummary, anyhow::Error> {
        let active_units = measurements.len();
        let mut parsed_map: HashMap<usize, ParsedMeasurement> = HashMap::with_capacity(measurements.len());
        let mut measured_frozen_runs: Vec<FrozenGroupKey> = Vec::new();

        // Aggregate multi-chunk measurements and handle unmeasurable units on Pass 1.
        for m in measurements {
            let Some(unit) = self.units.get_mut(m.unit_id) else {
                continue;
            };
            let parsed = parse_unit_measurement(m, &self.edges);

            unit.latest_luma_table = Some(parsed.luma_table.clone());
            unit.latest_luma_sigmas = parsed.luma_sigmas.clone();
            if let Some(chroma_tables) = &parsed.chroma_tables {
                unit.latest_chroma_tables = Some(chroma_tables.clone());
                unit.latest_chroma_sigmas = parsed.chroma_sigmas.clone();
            }

            let luma_measured = !unit.luma_absent
                && !parsed.luma_sigmas.is_empty()
                && parsed.populated_luma.iter().any(|&populated| populated);
            let chroma_measured = (0..CHROMA_PLANES).any(|p| {
                unit.chroma_active[p]
                    && !parsed.chroma_sigmas[p].is_empty()
                    && parsed.populated_chroma[p].iter().any(|&populated| populated)
            });
            let unmeasurable = !luma_measured && !chroma_measured;
            if pass == 1 && unmeasurable {
                unit.converged = true;
                unit.latest_error = Some(0.0);
                continue;
            }

            if let Some(run_id) = unit.frozen_run_id
                && !measured_frozen_runs.contains(&run_id)
            {
                measured_frozen_runs.push(run_id);
            }
            parsed_map.insert(m.unit_id, parsed);
        }

        // Compute actual delivered sigma_eff, rendered AR spectra S_cmd^(t), error E^(pass)(u),
        //    best-state updates, and regression rollback BEFORE Step 3 mutates frozen runs.
        let mut eff_luma_map: HashMap<usize, [f64; CURVE_KNOTS]> = HashMap::new();
        let mut eff_chroma_map: HashMap<usize, [[f64; CURVE_KNOTS]; CHROMA_PLANES]> = HashMap::new();
        let mut luma_sat_ceil_map: HashMap<usize, [bool; CURVE_KNOTS]> = HashMap::new();
        let mut chroma_sat_ceil_map: HashMap<usize, [[bool; CURVE_KNOTS]; CHROMA_PLANES]> = HashMap::new();
        let mut lsd_y_map: HashMap<usize, Option<f64>> = HashMap::new();
        let mut lsd_c_map: HashMap<usize, [Option<f64>; CHROMA_PLANES]> = HashMap::new();
        let mut rolled_back_map: HashMap<usize, bool> = HashMap::new();
        let mut rendered_luma_spec_map: HashMap<usize, Vec<f64>> = HashMap::new();
        let mut rendered_chroma_spec_map: HashMap<usize, Option<[Vec<f64>; CHROMA_PLANES]>> = HashMap::new();

        for (&unit_id, parsed) in &parsed_map {
            let unit = &self.units[unit_id];
            let sigmas = self.sigmas.get_mut().expect("seed sigma cache lock poisoned");
            let (eff_luma, eff_chroma, luma_ceil, chroma_ceil) =
                compute_delivered_eff(unit, &self.frozen_runs, sigmas);

            let rendered_luma_w = unit
                .frozen_run_id
                .map(|id| self.frozen_runs[&id].luma_weights)
                .unwrap_or(unit.luma_weights);
            rendered_luma_spec_map.insert(unit_id, normalized_ar_spectrum(&rendered_luma_w));

            let rendered_chroma_w = unit
                .frozen_run_id
                .and_then(|id| self.frozen_runs[&id].chroma_weights)
                .or(unit.chroma_weights);
            rendered_chroma_spec_map.insert(
                unit_id,
                rendered_chroma_w.map(|[cb, cr]| [normalized_ar_spectrum(&cb), normalized_ar_spectrum(&cr)]),
            );

            let lsd_y = parsed.luma_meas_spec.as_ref().map(|meas_spec| {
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
                    if let Some(meas_spec) = &parsed.chroma_meas_spec[p] {
                        lsd_c[p] = Some(log_spectral_distance(meas_spec, &target_c_specs[p]));
                    }
                }
            }

            let error = compute_scalar_error(unit, parsed, lsd_y, lsd_c);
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

        // Frozen-run pooled AR refinement, directional anomaly seed blacklisting, and reopening.
        let mut frozen_run_changed: HashMap<FrozenGroupKey, bool> = HashMap::new();
        for run_id in measured_frozen_runs {
            let changed = self.update_frozen_run(run_id, scorer)?;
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
                        unit.converged = false;
                    }
                }
            }
        }

        // Per-unit convergence check, fresh AR update, and scaling update.
        let mut unit_ids: Vec<usize> = parsed_map.keys().copied().collect();
        unit_ids.sort_unstable();
        let mut ar_stagnated = 0usize;
        for unit_id in unit_ids {
            let parsed = &parsed_map[&unit_id];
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
                parsed.meas_luma.as_ref(),
                &parsed.populated_luma,
                parsed.meas_chroma.as_ref(),
                &parsed.populated_chroma,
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

            // Use the rendered spectrum S_cmd^(t) snapshotted BEFORE Step 3 / fresh AR update.
            let rendered_luma_spec = rendered_luma_spec_map
                .remove(&unit_id)
                .expect("rendered luma spectrum snapshotted");
            let ar_lsd_cmd_luma = self.units[unit_id]
                .prev_cmd_luma_spec
                .as_ref()
                .map_or(0.0, |prev| log_spectral_distance(&rendered_luma_spec, prev));

            let rendered_chroma_spec = rendered_chroma_spec_map
                .remove(&unit_id)
                .expect("rendered chroma spectrum snapshotted");
            let ar_lsd_cmd_chroma = match (
                rendered_chroma_spec.as_ref(),
                self.units[unit_id].prev_cmd_chroma_spec.as_ref(),
            ) {
                (Some([cb, cr]), Some([pcb, pcr])) => {
                    [log_spectral_distance(cb, pcb), log_spectral_distance(cr, pcr)]
                },
                _ => [0.0, 0.0],
            };

            // Fresh-unit AR update (Y, and Cb/Cr if chroma) + joint reconciliation + fresh pool refresh.
            if self.units[unit_id].frozen_run_id.is_none() {
                let ar_changed = self.update_fresh_unit_ar(unit_id, parsed, scorer)?;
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

            // Scaling curve updates (luma and chroma).
            let unit = &mut self.units[unit_id];
            let step_scale = unit.step_scale;
            if !unit.luma_absent
                && let Some(meas_luma) = parsed.meas_luma
            {
                unit.cmd_luma = update_scaling_curve(
                    pass,
                    &unit.target_luma,
                    &unit.cmd_luma,
                    &eff_luma,
                    &meas_luma,
                    &parsed.populated_luma,
                    unit.prev_eff_luma.as_ref(),
                    unit.prev_meas_luma.as_ref(),
                    ar_lsd_cmd_luma,
                    step_scale,
                );
                unit.prev_eff_luma = Some(eff_luma);
                unit.prev_meas_luma = Some(meas_luma);
            }

            if let (Some(target_c), Some(cmd_c), Some(eff_c), Some(meas_c)) = (
                unit.target_chroma,
                unit.cmd_chroma,
                eff_chroma,
                parsed.meas_chroma,
            ) {
                let mut next_c = cmd_c;
                for p in 0..CHROMA_PLANES {
                    if !unit.chroma_active[p] {
                        next_c[p] = [0.0; CURVE_KNOTS];
                        continue;
                    }

                    next_c[p] = update_scaling_curve(
                        pass,
                        &target_c[p],
                        &cmd_c[p],
                        &eff_c[p],
                        &meas_c[p],
                        &parsed.populated_chroma[p],
                        unit.prev_eff_chroma.as_ref().map(|eff| &eff[p]),
                        unit.prev_meas_chroma.as_ref().map(|meas| &meas[p]),
                        ar_lsd_cmd_chroma[p],
                        step_scale,
                    );
                }
                unit.cmd_chroma = Some(next_c);
                unit.prev_eff_chroma = Some(eff_c);
                unit.prev_meas_chroma = Some(meas_c);
            }

            unit.prev_cmd_luma_spec = Some(rendered_luma_spec);
            unit.prev_cmd_chroma_spec = rendered_chroma_spec;
        }

        if ar_stagnated > 0 {
            tracing::debug!(
                pass,
                ar_stagnated,
                "units converged via AR quantization stagnation guard"
            );
        }

        // Build PassSummary.
        Ok(build_pass_summary(pass, active_units, &self.units))
    }
}

struct ParsedChromaMeasurement {
    tables: Option<[TableSums; CHROMA_PLANES]>,
    spatial_tables: Option<[TableSums; CHROMA_PLANES]>,
    removed: Option<[RemovedSums; CHROMA_PLANES]>,
    sigmas: [Vec<f64>; CHROMA_PLANES],
    meas_chroma: Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    populated_chroma: [[bool; CURVE_KNOTS]; CHROMA_PLANES],
    chroma_meas_spec: [Option<Vec<f64>>; CHROMA_PLANES],
}

impl ParsedChromaMeasurement {
    fn empty() -> Self {
        Self {
            tables: None,
            spatial_tables: None,
            removed: None,
            sigmas: [Vec::new(), Vec::new()],
            meas_chroma: None,
            populated_chroma: [[false; CURVE_KNOTS]; CHROMA_PLANES],
            chroma_meas_spec: [None, None],
        }
    }
}

fn parse_chroma_measurement(
    measurement: &UnitMeasurement,
    knot_hist_ok: &[bool; CURVE_KNOTS],
    edges: &[f32],
) -> ParsedChromaMeasurement {
    if measurement.chroma_chunks.is_empty() {
        return ParsedChromaMeasurement::empty();
    }

    let mut tables = [TableSums::zeroed(), TableSums::zeroed()];
    let mut spatial_tables = [TableSums::zeroed(), TableSums::zeroed()];
    let mut removed = [RemovedSums::zeroed(), RemovedSums::zeroed()];
    let mut sigmas = [Vec::new(), Vec::new()];
    let mut sigma_weights = [Vec::new(), Vec::new()];
    let mut curves = [Vec::new(), Vec::new()];
    let mut curve_weights = [Vec::new(), Vec::new()];

    for (chunk_idx, chunk) in measurement.chroma_chunks.iter().enumerate() {
        for (plane, table) in tables.iter_mut().enumerate() {
            table.add(&chunk.summed_chroma_table(plane));
        }

        for (plane, spatial_table) in spatial_tables.iter_mut().enumerate() {
            spatial_table.add(&chunk.summed_chroma_spatial_table(plane));
        }

        for (plane, rem) in removed.iter_mut().enumerate() {
            rem.add(&chunk.summed_chroma_removed(plane));
        }

        let calm = measurement
            .luma_chunks
            .get(chunk_idx)
            .map(GrainChunk::frame_calm_weights)
            .unwrap_or_default();
        let (frames, _) = chunk.frame_sigma.as_chunks::<CHROMA_SIGMA_LEN>();
        for (frame_idx, frame) in frames.iter().enumerate() {
            let weight = calm.get(frame_idx).copied().unwrap_or(1.0);
            for plane in 0..CHROMA_PLANES {
                let sigma = f64::from(frame[plane]);
                let start = CHROMA_PLANES + plane * CURVE_KNOTS;
                let mut curve = [0.0f64; CURVE_KNOTS];
                for (slot, &value) in curve.iter_mut().zip(&frame[start..start + CURVE_KNOTS]) {
                    *slot = f64::from(value);
                }

                let sigma_pos = sigma.is_finite() && sigma > 0.0;
                let curve_pos =
                    curve.iter().all(|value| value.is_finite()) && curve.iter().any(|&value| value > 0.0);
                if sigma_pos {
                    sigmas[plane].push(sigma);
                    sigma_weights[plane].push(weight);
                }

                if sigma_pos || curve_pos {
                    curves[plane].push(curve);
                    curve_weights[plane].push(weight);
                }
            }
        }
    }

    let cb_med = weighted_curve_median(&curves[0], &curve_weights[0], &sigmas[0], &sigma_weights[0]);
    let cr_med = weighted_curve_median(&curves[1], &curve_weights[1], &sigmas[1], &sigma_weights[1]);
    let plane_meds = [cb_med, cr_med];
    let meas_chroma = (cb_med.is_some() || cr_med.is_some()).then(|| {
        [
            cb_med.unwrap_or([0.0; CURVE_KNOTS]),
            cr_med.unwrap_or([0.0; CURVE_KNOTS]),
        ]
    });

    let mut populated_chroma = [[false; CURVE_KNOTS]; CHROMA_PLANES];
    for (plane, med) in plane_meds.iter().enumerate() {
        if let Some(curve) = med {
            for knot in 0..CURVE_KNOTS {
                populated_chroma[plane][knot] =
                    knot_hist_ok[knot] && curve[knot].is_finite() && curve[knot] > 0.0;
            }
        }
    }

    let mut chroma_meas_spec = [None, None];
    for plane in 0..CHROMA_PLANES {
        chroma_meas_spec[plane] =
            pooled_record(&tables[plane], edges).and_then(|rec| spectrum_from_record(&rec));
    }

    ParsedChromaMeasurement {
        tables: Some(tables),
        spatial_tables: Some(spatial_tables),
        removed: Some(removed),
        sigmas,
        meas_chroma,
        populated_chroma,
        chroma_meas_spec,
    }
}

pub(super) fn parse_unit_measurement(measurement: &UnitMeasurement, edges: &[f32]) -> ParsedMeasurement {
    let mut luma_table = TableSums::zeroed();
    let mut luma_spatial_table = TableSums::zeroed();
    let mut luma_removed = RemovedSums::zeroed();
    let mut luma_sigmas = Vec::new();
    let mut luma_sigma_weights = Vec::new();
    let mut luma_curves = Vec::new();
    let mut luma_curve_weights = Vec::new();
    for chunk in &measurement.luma_chunks {
        luma_table.add(&chunk.summed_table());
        luma_spatial_table.add(&chunk.summed_spatial_table());
        luma_removed.add(&chunk.summed_removed());
        let (sigmas, sigma_weights, curves, curve_weights) = chunk_luma_sigmas_with_calm(chunk);
        luma_sigmas.extend(sigmas);
        luma_sigma_weights.extend(sigma_weights);
        luma_curves.extend(curves);
        luma_curve_weights.extend(curve_weights);
    }

    let meas_luma = weighted_curve_median(
        &luma_curves,
        &luma_curve_weights,
        &luma_sigmas,
        &luma_sigma_weights,
    );
    let luma_meas_spec = pooled_record(&luma_table, edges).and_then(|rec| spectrum_from_record(&rec));

    let hist_total: u64 = measurement.luma_histogram.iter().sum();
    let mut knot_hist_ok = [false; CURVE_KNOTS];
    if hist_total > 0 {
        for (knot, &luma) in CURVE_LUMA_KNOTS.iter().enumerate() {
            let lo = usize::from(luma.saturating_sub(32));
            let hi = usize::from(luma.saturating_add(32));
            let count: u64 = measurement.luma_histogram[lo..=hi].iter().sum();
            knot_hist_ok[knot] = (count as f64 / hist_total as f64) >= MIN_KNOT_FRAC;
        }
    }

    let mut populated_luma = [false; CURVE_KNOTS];
    if let Some(measured_luma) = meas_luma {
        for knot in 0..CURVE_KNOTS {
            populated_luma[knot] =
                knot_hist_ok[knot] && measured_luma[knot].is_finite() && measured_luma[knot] > 0.0;
        }
    }

    let chroma = parse_chroma_measurement(measurement, &knot_hist_ok, edges);

    ParsedMeasurement {
        luma_table,
        luma_spatial_table,
        luma_removed,
        luma_sigmas,
        meas_luma,
        populated_luma,
        luma_meas_spec,
        chroma_tables: chroma.tables,
        chroma_spatial_tables: chroma.spatial_tables,
        chroma_removed: chroma.removed,
        chroma_sigmas: chroma.sigmas,
        meas_chroma: chroma.meas_chroma,
        populated_chroma: chroma.populated_chroma,
        chroma_meas_spec: chroma.chroma_meas_spec,
    }
}
