use super::init::{active_chroma_coeffs, chroma_pass_mask, unpack_reconciled_chroma};
use super::nl4d_pass::ParsedMeasurement;
use super::spectrum::{
    hv_lag_ratio,
    log_spectral_distance,
    spectral_ratio_ar_update,
    spectrum_from_record,
    spectrum_from_unbiased_autocov,
};
use super::update::{curve_median_val, curve_targets};
use super::{
    ANOMALY_HV_RATIO_LIMIT,
    AR_ETA,
    AR_LSD_TOL,
    CHROMA_AR_LSD_TOL,
    ClosedLoopFitter,
    FrozenGroupKey,
};
use crate::grain::chunk::TableSums;
use crate::grain::consts::{AR_COEFFS, CHROMA_PLANES, CURVE_KNOTS, LAG_COUNT, MIN_AR_PIXELS};
use crate::grain::guard::reconcile_ar_and_shift;
use crate::grain::repeat::SeedScorer;
use crate::grain::segment::pooled_record;

impl ClosedLoopFitter {
    pub(super) fn update_fresh_unit_ar(
        &mut self,
        unit_id: usize,
        parsed: &ParsedMeasurement,
        scorer: &mut dyn SeedScorer,
    ) -> Result<bool, anyhow::Error> {
        self.update_fresh_unit_ar_from_specs(
            unit_id,
            parsed.luma_meas_spec.as_deref(),
            [
                parsed.chroma_meas_spec[0].as_deref(),
                parsed.chroma_meas_spec[1].as_deref(),
            ],
            scorer,
        )
    }

    pub(super) fn update_fresh_unit_ar_from_specs(
        &mut self,
        unit_id: usize,
        luma_meas_spec: Option<&[f64]>,
        chroma_meas_spec: [Option<&[f64]>; CHROMA_PLANES],
        scorer: &mut dyn SeedScorer,
    ) -> Result<bool, anyhow::Error> {
        let unit = &self.units[unit_id];
        let eta = AR_ETA * unit.step_scale;
        let luma_active = !unit.luma_absent
            && curve_median_val(&unit.cmd_luma) >= 0.25 * curve_median_val(&unit.target_luma);
        let next_luma_w = if luma_active
            && let Some(meas_spec) = luma_meas_spec
            && log_spectral_distance(meas_spec, &unit.target_luma_spec) > AR_LSD_TOL
        {
            spectral_ratio_ar_update(&unit.luma_weights, &unit.target_luma_spec, meas_spec, eta)
                .unwrap_or(unit.luma_weights)
        } else {
            unit.luma_weights
        };

        let next_chroma_w = update_unit_chroma_weights(unit, chroma_meas_spec, eta);

        let luma_t = curve_targets(&unit.cmd_luma);
        let reconciled = if let (Some(cw), Some(cmd_c)) = (next_chroma_w, unit.cmd_chroma) {
            let cb_t = curve_targets(&cmd_c[0]);
            let cr_t = curve_targets(&cmd_c[1]);
            let chroma_input = [
                unit.chroma_active[0].then_some((&cw[0], cb_t.as_slice())),
                unit.chroma_active[1].then_some((&cw[1], cr_t.as_slice())),
            ];
            reconcile_ar_and_shift(&next_luma_w, &luma_t, chroma_input)
        } else {
            reconcile_ar_and_shift(&next_luma_w, &luma_t, [None, None])
        };

        let (new_chroma_coeffs, new_chroma_weights) = unpack_reconciled_chroma(reconciled.chroma);
        let ar_changed = reconciled.luma_coeffs != unit.ar_coeffs
            || reconciled.ar_shift != unit.ar_shift
            || reconciled.grain_scale_shift != unit.grain_scale_shift
            || new_chroma_coeffs != unit.chroma_coeffs;

        let new_pool = if ar_changed {
            let mask = chroma_pass_mask(
                active_chroma_coeffs(new_chroma_coeffs.as_ref(), unit.chroma_active),
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                &mut self.chroma_cache,
            );
            Some(self.scores.vetted_fresh_pool(
                &reconciled.luma_coeffs,
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                mask.as_ref().map(|values| values.as_slice()),
                scorer,
            )?)
        } else {
            None
        };

        let unit = &mut self.units[unit_id];
        unit.luma_weights = reconciled.luma_weights;
        unit.ar_coeffs = reconciled.luma_coeffs;
        unit.ar_shift = reconciled.ar_shift;
        unit.grain_scale_shift = reconciled.grain_scale_shift;
        unit.chroma_coeffs = new_chroma_coeffs;
        unit.chroma_weights = new_chroma_weights;
        if let Some(pool) = new_pool {
            unit.fresh_pool = pool;
        }

        Ok(ar_changed)
    }

    pub(super) fn update_frozen_run(
        &mut self,
        run_id: FrozenGroupKey,
        scorer: &mut dyn SeedScorer,
    ) -> Result<bool, anyhow::Error> {
        // Pool latest measurements across ALL segments of `run_id`.
        let mut pooled_luma = TableSums::zeroed();
        let mut pooled_luma_sigmas = Vec::new();
        let mut pooled_chroma = [TableSums::zeroed(), TableSums::zeroed()];
        let mut pooled_chroma_sigmas: [Vec<f64>; CHROMA_PLANES] = [Vec::new(), Vec::new()];
        let mut max_luma_cmd = [0.0f64; CURVE_KNOTS];
        let mut max_cb_cmd = [0.0f64; CURVE_KNOTS];
        let mut max_cr_cmd = [0.0f64; CURVE_KNOTS];
        let mut has_chroma = false;
        let mut any_luma_active = false;
        let mut any_chroma_active = [false; CHROMA_PLANES];
        let mut min_step_scale = 1.0f64;

        let mut pooled_luma_acc: Option<Vec<f64>> = None;
        let mut pooled_chroma_acc: [Option<Vec<f64>>; CHROMA_PLANES] = [None, None];
        for unit in &self.units {
            if unit.frozen_run_id != Some(run_id) {
                continue;
            }
            min_step_scale = min_step_scale.min(unit.step_scale);
            if !unit.luma_absent
                && curve_median_val(&unit.cmd_luma) >= 0.25 * curve_median_val(&unit.target_luma)
            {
                any_luma_active = true;
            }

            for (slot, &v) in max_luma_cmd.iter_mut().zip(&unit.cmd_luma) {
                *slot = slot.max(v);
            }

            if let Some(tbl) = &unit.latest_luma_table {
                pooled_luma.add(tbl);
                if let Some(rec) = pooled_record(tbl, &self.edges) {
                    match &mut pooled_luma_acc {
                        Some(acc) => {
                            for (dst, src) in acc.iter_mut().zip(&rec) {
                                *dst += *src;
                            }
                        },
                        None => pooled_luma_acc = Some(rec),
                    }
                }
            }
            pooled_luma_sigmas.extend_from_slice(&unit.latest_luma_sigmas);

            if let (Some(tc), Some(cc)) = (unit.target_chroma, unit.cmd_chroma) {
                has_chroma = true;
                for p in 0..CHROMA_PLANES {
                    if unit.chroma_active[p] && curve_median_val(&cc[p]) >= 0.25 * curve_median_val(&tc[p]) {
                        any_chroma_active[p] = true;
                    }
                }

                for (slot, &v) in max_cb_cmd.iter_mut().zip(&cc[0]) {
                    *slot = slot.max(v);
                }

                for (slot, &v) in max_cr_cmd.iter_mut().zip(&cc[1]) {
                    *slot = slot.max(v);
                }
            }

            if let Some(ct) = &unit.latest_chroma_tables {
                for p in 0..CHROMA_PLANES {
                    pooled_chroma[p].add(&ct[p]);
                    pooled_chroma_sigmas[p].extend_from_slice(&unit.latest_chroma_sigmas[p]);
                    if let Some(rec) = pooled_record(&ct[p], &self.edges) {
                        match &mut pooled_chroma_acc[p] {
                            Some(acc) => {
                                for (dst, src) in acc.iter_mut().zip(&rec) {
                                    *dst += *src;
                                }
                            },
                            None => pooled_chroma_acc[p] = Some(rec),
                        }
                    }
                }
            }
        }

        let Some(run_state) = self.frozen_runs.get(&run_id).cloned() else {
            return Ok(false);
        };

        let mut seed_blacklisted = false;
        let mut new_blacklist = run_state.blacklisted_seeds.clone();

        let pooled_luma_record = pooled_luma_acc.or_else(|| pooled_record(&pooled_luma, &self.edges));

        // Closed-loop directional anomaly check on pooled luma autocovariance.
        if any_luma_active && let Some(ref rec) = pooled_luma_record {
            let meas_hv = hv_lag_ratio(rec);
            let target_hv = run_state.target_luma_hv_ratio;
            let distortion = (meas_hv / target_hv).max(target_hv / meas_hv);
            if distortion.is_finite() && distortion > ANOMALY_HV_RATIO_LIMIT {
                if !new_blacklist.contains(&run_state.seed) {
                    new_blacklist.push(run_state.seed);
                }
                seed_blacklisted = true;
            }
        }

        let eta = AR_ETA * min_step_scale;
        let next_luma_w = if any_luma_active
            && let Some(ref rec) = pooled_luma_record
            && let Some(meas_spec) = spectrum_from_record(rec)
            && log_spectral_distance(&meas_spec, &run_state.target_luma_spec) > AR_LSD_TOL
        {
            spectral_ratio_ar_update(
                &run_state.luma_weights,
                &run_state.target_luma_spec,
                &meas_spec,
                eta,
            )
            .unwrap_or(run_state.luma_weights)
        } else {
            run_state.luma_weights
        };

        let next_chroma_w = update_frozen_chroma_weights(
            has_chroma,
            &run_state,
            any_chroma_active,
            &pooled_chroma_acc,
            &pooled_chroma,
            &self.edges,
            eta,
        );

        let luma_t = curve_targets(&max_luma_cmd);
        let reconciled = if has_chroma && let Some(cw) = next_chroma_w {
            let cb_t = curve_targets(&max_cb_cmd);
            let cr_t = curve_targets(&max_cr_cmd);
            let chroma_input = [
                run_state.chroma_active[0].then_some((&cw[0], cb_t.as_slice())),
                run_state.chroma_active[1].then_some((&cw[1], cr_t.as_slice())),
            ];
            reconcile_ar_and_shift(&next_luma_w, &luma_t, chroma_input)
        } else {
            reconcile_ar_and_shift(&next_luma_w, &luma_t, [None, None])
        };

        let (new_chroma_coeffs, new_chroma_weights) = unpack_reconciled_chroma(reconciled.chroma);
        let ar_changed = reconciled.luma_coeffs != run_state.ar_coeffs
            || reconciled.ar_shift != run_state.ar_shift
            || reconciled.grain_scale_shift != run_state.grain_scale_shift
            || new_chroma_coeffs != run_state.chroma_coeffs;

        let mut new_seed = run_state.seed;
        if seed_blacklisted || ar_changed {
            let mask = chroma_pass_mask(
                active_chroma_coeffs(new_chroma_coeffs.as_ref(), run_state.chroma_active),
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                &mut self.chroma_cache,
            );
            let mut held_by_others: Vec<u16> = self
                .frozen_runs
                .iter()
                .filter(|&(&other_id, _)| other_id != run_id)
                .map(|(_, st)| st.seed)
                .collect();
            held_by_others.extend_from_slice(&new_blacklist);

            // Keep current seed if not blacklisted and still passes under new weights.
            let keep_current = !seed_blacklisted
                && self.seed_still_passes(
                    run_state.seed,
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    mask.as_ref().map(|values| values.as_slice()),
                    scorer,
                )?;

            if !keep_current {
                new_seed = self.pick_frozen_seed(
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    &held_by_others,
                    &new_blacklist,
                    mask.as_ref().map(|values| values.as_slice()),
                    scorer,
                )?;
            }
        }

        let seed_changed = new_seed != run_state.seed;
        let changed = ar_changed || seed_changed;

        let rs = self.frozen_runs.get_mut(&run_id).expect("frozen run exists");
        rs.ar_coeffs = reconciled.luma_coeffs;
        rs.luma_weights = reconciled.luma_weights;
        rs.chroma_coeffs = new_chroma_coeffs;
        rs.chroma_weights = new_chroma_weights;
        rs.ar_shift = reconciled.ar_shift;
        rs.grain_scale_shift = reconciled.grain_scale_shift;
        rs.seed = new_seed;
        rs.blacklisted_seeds = new_blacklist;

        Ok(changed)
    }

    pub(super) fn update_frozen_run_diff(
        &mut self,
        run_id: FrozenGroupKey,
        scorer: &mut dyn SeedScorer,
    ) -> Result<bool, anyhow::Error> {
        let mut luma_cov_sum = [0.0f64; LAG_COUNT];
        let mut luma_weight_sum = 0.0f64;
        let mut chroma_cov_sum = [[0.0f64; LAG_COUNT]; CHROMA_PLANES];
        let mut chroma_weight_sum = [0.0f64; CHROMA_PLANES];
        let mut max_luma_cmd = [0.0f64; CURVE_KNOTS];
        let mut max_cb_cmd = [0.0f64; CURVE_KNOTS];
        let mut max_cr_cmd = [0.0f64; CURVE_KNOTS];
        let mut has_chroma = false;
        let mut min_step_scale = 1.0f64;

        for unit in &self.units {
            if unit.frozen_run_id != Some(run_id) {
                continue;
            }
            min_step_scale = min_step_scale.min(unit.step_scale);
            for (slot, &v) in max_luma_cmd.iter_mut().zip(&unit.cmd_luma) {
                *slot = slot.max(v);
            }
            let luma_active = !unit.luma_absent
                && curve_median_val(&unit.cmd_luma) >= 0.25 * curve_median_val(&unit.target_luma);
            if luma_active && let Some((cov, px)) = unit.latest_luma_autocov {
                for l in 0..LAG_COUNT {
                    luma_cov_sum[l] += cov[l] * px;
                }
                luma_weight_sum += px;
            }

            if let (Some(tc), Some(cc)) = (unit.target_chroma, unit.cmd_chroma) {
                has_chroma = true;
                for (slot, &v) in max_cb_cmd.iter_mut().zip(&cc[0]) {
                    *slot = slot.max(v);
                }

                for (slot, &v) in max_cr_cmd.iter_mut().zip(&cc[1]) {
                    *slot = slot.max(v);
                }

                for p in 0..CHROMA_PLANES {
                    let c_active =
                        unit.chroma_active[p] && curve_median_val(&cc[p]) >= 0.25 * curve_median_val(&tc[p]);
                    if c_active && let Some((cov, px)) = unit.latest_chroma_autocov[p] {
                        for l in 0..LAG_COUNT {
                            chroma_cov_sum[p][l] += cov[l] * px;
                        }
                        chroma_weight_sum[p] += px;
                    }
                }
            }
        }

        let Some(run_state) = self.frozen_runs.get(&run_id).cloned() else {
            return Ok(false);
        };

        let pooled_luma_cov =
            (luma_weight_sum >= MIN_AR_PIXELS).then(|| luma_cov_sum.map(|val| val / luma_weight_sum));

        let mut seed_blacklisted = false;
        let mut new_blacklist = run_state.blacklisted_seeds.clone();

        if let Some(ref cov) = pooled_luma_cov {
            let meas_hv = hv_lag_ratio(cov);
            let target_hv = run_state.target_luma_hv_ratio;
            let distortion = (meas_hv / target_hv).max(target_hv / meas_hv);
            if distortion.is_finite() && distortion > ANOMALY_HV_RATIO_LIMIT {
                if !new_blacklist.contains(&run_state.seed) {
                    new_blacklist.push(run_state.seed);
                }
                seed_blacklisted = true;
            }
        }

        let eta = AR_ETA * min_step_scale;
        let next_luma_w = if let Some(ref cov) = pooled_luma_cov
            && let Some(meas_spec) = spectrum_from_unbiased_autocov(cov)
            && log_spectral_distance(&meas_spec, &run_state.target_luma_spec) > AR_LSD_TOL
        {
            spectral_ratio_ar_update(
                &run_state.luma_weights,
                &run_state.target_luma_spec,
                &meas_spec,
                eta,
            )
            .unwrap_or(run_state.luma_weights)
        } else {
            run_state.luma_weights
        };

        let next_chroma_w = update_frozen_diff_chroma_weights(
            has_chroma,
            &run_state,
            &chroma_cov_sum,
            &chroma_weight_sum,
            eta,
        );

        let luma_t = curve_targets(&max_luma_cmd);
        let reconciled = if has_chroma && let Some(cw) = next_chroma_w {
            let cb_t = curve_targets(&max_cb_cmd);
            let cr_t = curve_targets(&max_cr_cmd);
            let chroma_input = [
                run_state.chroma_active[0].then_some((&cw[0], cb_t.as_slice())),
                run_state.chroma_active[1].then_some((&cw[1], cr_t.as_slice())),
            ];
            reconcile_ar_and_shift(&next_luma_w, &luma_t, chroma_input)
        } else {
            reconcile_ar_and_shift(&next_luma_w, &luma_t, [None, None])
        };

        let (new_chroma_coeffs, new_chroma_weights) = unpack_reconciled_chroma(reconciled.chroma);
        let ar_changed = reconciled.luma_coeffs != run_state.ar_coeffs
            || reconciled.ar_shift != run_state.ar_shift
            || reconciled.grain_scale_shift != run_state.grain_scale_shift
            || new_chroma_coeffs != run_state.chroma_coeffs;

        let mut new_seed = run_state.seed;
        if seed_blacklisted || ar_changed {
            let mask = chroma_pass_mask(
                active_chroma_coeffs(new_chroma_coeffs.as_ref(), run_state.chroma_active),
                reconciled.ar_shift,
                reconciled.grain_scale_shift,
                &mut self.chroma_cache,
            );
            let mut held_by_others: Vec<u16> = self
                .frozen_runs
                .iter()
                .filter(|&(&other_id, _)| other_id != run_id)
                .map(|(_, st)| st.seed)
                .collect();
            held_by_others.extend_from_slice(&new_blacklist);

            let keep_current = !seed_blacklisted
                && self.seed_still_passes(
                    run_state.seed,
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    mask.as_ref().map(|values| values.as_slice()),
                    scorer,
                )?;

            if !keep_current {
                new_seed = self.pick_frozen_seed(
                    &reconciled.luma_coeffs,
                    reconciled.ar_shift,
                    reconciled.grain_scale_shift,
                    &held_by_others,
                    &new_blacklist,
                    mask.as_ref().map(|values| values.as_slice()),
                    scorer,
                )?;
            }
        }

        let seed_changed = new_seed != run_state.seed;
        let changed = ar_changed || seed_changed;

        let rs = self.frozen_runs.get_mut(&run_id).expect("frozen run exists");
        rs.ar_coeffs = reconciled.luma_coeffs;
        rs.luma_weights = reconciled.luma_weights;
        rs.chroma_coeffs = new_chroma_coeffs;
        rs.chroma_weights = new_chroma_weights;
        rs.ar_shift = reconciled.ar_shift;
        rs.grain_scale_shift = reconciled.grain_scale_shift;
        rs.seed = new_seed;
        rs.blacklisted_seeds = new_blacklist;

        Ok(changed)
    }

    fn seed_still_passes(
        &mut self,
        seed: u16,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        chroma_mask: Option<&[bool]>,
        scorer: &mut dyn SeedScorer,
    ) -> Result<bool, anyhow::Error> {
        self.scores
            .seed_passes(seed, coeffs, ar_shift, grain_scale_shift, chroma_mask, scorer)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards reconciled AR keys, exclusions, and scorer to SeedScores::calmest"
    )]
    fn pick_frozen_seed(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        excluded: &[u16],
        blacklist: &[u16],
        chroma_mask: Option<&[bool]>,
        scorer: &mut dyn SeedScorer,
    ) -> Result<u16, anyhow::Error> {
        if let Some(seed) =
            self.scores
                .calmest(coeffs, ar_shift, grain_scale_shift, excluded, chroma_mask, scorer)?
        {
            return Ok(seed);
        }

        if let Some(seed) = self.scores.calmest(
            coeffs,
            ar_shift,
            grain_scale_shift,
            blacklist,
            chroma_mask,
            scorer,
        )? {
            return Ok(seed);
        }

        Ok(self
            .scores
            .calmest(coeffs, ar_shift, grain_scale_shift, &[], chroma_mask, scorer)?
            .expect("FGSE_SEEDS is non-empty"))
    }
}

fn update_unit_chroma_weights(
    unit: &super::TargetUnit,
    chroma_meas_spec: [Option<&[f64]>; CHROMA_PLANES],
    eta: f64,
) -> Option<[[f64; AR_COEFFS]; CHROMA_PLANES]> {
    let (Some(target_c), Some(cmd_c), Some(cur_cw), Some(target_cs)) = (
        unit.target_chroma,
        unit.cmd_chroma,
        unit.chroma_weights,
        unit.target_chroma_spec.as_ref(),
    ) else {
        return None;
    };

    let mut updated = cur_cw;
    for plane in 0..CHROMA_PLANES {
        if !unit.chroma_active[plane] {
            continue;
        }
        let chroma_active = curve_median_val(&cmd_c[plane]) >= 0.25 * curve_median_val(&target_c[plane]);
        if chroma_active
            && let Some(meas_spec) = chroma_meas_spec[plane]
            && log_spectral_distance(meas_spec, &target_cs[plane]) > CHROMA_AR_LSD_TOL
            && let Some(weights) = spectral_ratio_ar_update(&cur_cw[plane], &target_cs[plane], meas_spec, eta)
        {
            updated[plane] = weights;
        }
    }

    Some(updated)
}

fn update_frozen_chroma_weights(
    has_chroma: bool,
    run_state: &super::FrozenRunState,
    any_chroma_active: [bool; CHROMA_PLANES],
    pooled_chroma_acc: &[Option<Vec<f64>>; CHROMA_PLANES],
    pooled_chroma: &[TableSums; CHROMA_PLANES],
    edges: &[f32],
    eta: f64,
) -> Option<[[f64; AR_COEFFS]; CHROMA_PLANES]> {
    if !has_chroma {
        return run_state.chroma_weights;
    }

    let (Some(cur_cw), Some(target_cs)) = (run_state.chroma_weights, run_state.target_chroma_spec.as_ref())
    else {
        return run_state.chroma_weights;
    };

    let mut updated = cur_cw;
    for plane in 0..CHROMA_PLANES {
        if !any_chroma_active[plane] {
            continue;
        }
        let record = pooled_chroma_acc[plane]
            .as_ref()
            .cloned()
            .or_else(|| pooled_record(&pooled_chroma[plane], edges));
        if let Some(rec) = record
            && let Some(meas_spec) = spectrum_from_record(&rec)
            && log_spectral_distance(&meas_spec, &target_cs[plane]) > CHROMA_AR_LSD_TOL
            && let Some(weights) =
                spectral_ratio_ar_update(&cur_cw[plane], &target_cs[plane], &meas_spec, eta)
        {
            updated[plane] = weights;
        }
    }

    Some(updated)
}

fn update_frozen_diff_chroma_weights(
    has_chroma: bool,
    run_state: &super::FrozenRunState,
    chroma_cov_sum: &[[f64; LAG_COUNT]; CHROMA_PLANES],
    chroma_weight_sum: &[f64; CHROMA_PLANES],
    eta: f64,
) -> Option<[[f64; AR_COEFFS]; CHROMA_PLANES]> {
    if !has_chroma {
        return run_state.chroma_weights;
    }

    let (Some(cur_cw), Some(target_cs)) = (run_state.chroma_weights, run_state.target_chroma_spec.as_ref())
    else {
        return run_state.chroma_weights;
    };

    let mut updated = cur_cw;
    for plane in 0..CHROMA_PLANES {
        if chroma_weight_sum[plane] < MIN_AR_PIXELS {
            continue;
        }
        let cov = chroma_cov_sum[plane].map(|val| val / chroma_weight_sum[plane]);
        if let Some(meas_spec) = spectrum_from_unbiased_autocov(&cov)
            && log_spectral_distance(&meas_spec, &target_cs[plane]) > CHROMA_AR_LSD_TOL
            && let Some(weights) =
                spectral_ratio_ar_update(&cur_cw[plane], &target_cs[plane], &meas_spec, eta)
        {
            updated[plane] = weights;
        }
    }

    Some(updated)
}
