use std::collections::HashMap;

use super::nl4d_pass::ParsedMeasurement;
use super::{
    ABS_SIGMA_TOL,
    AR_LSD_TOL,
    DIFF_BETA,
    DIFF_GAIN_MAX,
    DIFF_GAIN_MIN,
    FALLBACK_ALPHA,
    FrozenGroupKey,
    FrozenRunState,
    PASS1_ALPHA,
    PassSummary,
    SECANT_BETA,
    SECANT_GAIN_MAX,
    SECANT_GAIN_MIN,
    SECANT_MAX_AR_LSD,
    SECANT_MIN_REL_STEP,
    SIGMA_FLOOR,
    TargetUnit,
    ZERO_TRAP_ALPHA,
};
use crate::grain::consts::{AR_COEFFS, CHROMA_PLANES, CURVE_KNOTS, CURVE_LUMA_KNOTS};
use crate::grain::fit::{finest_scaling_shift, scaling_peak, scaling_points, scaling_points_at};
use crate::grain::seeds::SeedSigmas;
use crate::grain::segment::{FittedEntry, PlaneEntry};
use crate::grain::template::{ChromaPlane, TemplatePlane, median_of};

#[expect(
    clippy::type_complexity,
    reason = "internal helper returning delivered luma/chroma sigma curves and ceiling flags"
)]
pub(super) fn compute_delivered_eff(
    unit: &TargetUnit,
    frozen_runs: &HashMap<FrozenGroupKey, FrozenRunState>,
    sigmas: &mut SeedSigmas,
) -> (
    [f64; CURVE_KNOTS],
    Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    [bool; CURVE_KNOTS],
    Option<[[bool; CURVE_KNOTS]; CHROMA_PLANES]>,
) {
    if let Some(run_id) = unit.frozen_run_id {
        let rs = &frozen_runs[&run_id];
        let entry = make_fitted_entry(
            unit.first_frame,
            unit.last_frame,
            rs.seed,
            rs.ar_coeffs,
            rs.ar_shift,
            rs.grain_scale_shift,
            unit.luma_absent,
            unit.chroma_active,
            &unit.cmd_luma,
            rs.chroma_coeffs.as_ref().zip(unit.cmd_chroma.as_ref()),
            sigmas,
        );
        return entry_delivered_eff(&entry, sigmas);
    }

    let mut luma_per_knot: [Vec<f64>; CURVE_KNOTS] = std::array::from_fn(|_| Vec::new());
    let mut cb_per_knot: [Vec<f64>; CURVE_KNOTS] = std::array::from_fn(|_| Vec::new());
    let mut cr_per_knot: [Vec<f64>; CURVE_KNOTS] = std::array::from_fn(|_| Vec::new());
    let mut luma_ceil = [true; CURVE_KNOTS];
    let mut chroma_ceil = [[true; CURVE_KNOTS]; CHROMA_PLANES];
    let has_chroma = unit.chroma_coeffs.is_some()
        && unit.cmd_chroma.is_some()
        && (unit.chroma_active[0] || unit.chroma_active[1]);

    for frame in unit.window_first..=unit.window_last {
        let seed = unit.fresh_pool[(frame as usize) % unit.fresh_pool.len()];
        let entry = make_fitted_entry(
            frame,
            frame,
            seed,
            unit.ar_coeffs,
            unit.ar_shift,
            unit.grain_scale_shift,
            unit.luma_absent,
            unit.chroma_active,
            &unit.cmd_luma,
            unit.chroma_coeffs.as_ref().zip(unit.cmd_chroma.as_ref()),
            sigmas,
        );
        let (el, ec, lc, cc) = entry_delivered_eff(&entry, sigmas);
        for k in 0..CURVE_KNOTS {
            luma_per_knot[k].push(el[k]);
            luma_ceil[k] &= lc[k];
        }

        if let (Some(ec), Some(cc)) = (ec, cc) {
            for k in 0..CURVE_KNOTS {
                cb_per_knot[k].push(ec[0][k]);
                cr_per_knot[k].push(ec[1][k]);
                chroma_ceil[0][k] &= cc[0][k];
                chroma_ceil[1][k] &= cc[1][k];
            }
        }
    }

    let mut eff_luma = [0.0f64; CURVE_KNOTS];
    for k in 0..CURVE_KNOTS {
        eff_luma[k] = median_of(&mut luma_per_knot[k]);
    }
    let eff_chroma = if has_chroma {
        let mut cb = [0.0f64; CURVE_KNOTS];
        let mut cr = [0.0f64; CURVE_KNOTS];
        for k in 0..CURVE_KNOTS {
            cb[k] = median_of(&mut cb_per_knot[k]);
            cr[k] = median_of(&mut cr_per_knot[k]);
        }

        Some([cb, cr])
    } else {
        None
    };

    (eff_luma, eff_chroma, luma_ceil, has_chroma.then_some(chroma_ceil))
}

#[expect(
    clippy::type_complexity,
    reason = "internal helper returning delivered luma/chroma sigma curves and ceiling flags"
)]
fn entry_delivered_eff(
    entry: &FittedEntry,
    sigmas: &mut SeedSigmas,
) -> (
    [f64; CURVE_KNOTS],
    Option<[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    [bool; CURVE_KNOTS],
    Option<[[bool; CURVE_KNOTS]; CHROMA_PLANES]>,
) {
    let denom = 255.0 * (1u32 << entry.scaling_shift) as f64;
    let luma_tmpl = sigmas.sigma(
        &entry.ar_coeffs,
        entry.ar_shift,
        entry.grain_scale_shift,
        TemplatePlane::Luma,
        entry.seed,
    );
    let mut eff_luma = [0.0f64; CURVE_KNOTS];
    let mut luma_ceil = [false; CURVE_KNOTS];
    if entry.points.len() == CURVE_KNOTS {
        for (k, &(_, s)) in entry.points.iter().enumerate() {
            eff_luma[k] = f64::from(s) * luma_tmpl / denom;
            luma_ceil[k] = s == 255 && entry.scaling_shift == 8;
        }
    }

    let Some(chroma) = &entry.chroma else {
        return (eff_luma, None, luma_ceil, None);
    };

    let mut eff_chroma = [[0.0f64; CURVE_KNOTS]; CHROMA_PLANES];
    let mut chroma_ceil = [[false; CURVE_KNOTS]; CHROMA_PLANES];
    for (p, plane) in [ChromaPlane::Cb, ChromaPlane::Cr].into_iter().enumerate() {
        if chroma[p].points.len() != CURVE_KNOTS {
            continue;
        }
        let tmpl = sigmas.sigma(
            &chroma[p].ar_coeffs,
            entry.ar_shift,
            entry.grain_scale_shift,
            TemplatePlane::Chroma(plane),
            entry.seed,
        );
        for (k, &(_, s)) in chroma[p].points.iter().enumerate() {
            eff_chroma[p][k] = f64::from(s) * tmpl / denom;
            chroma_ceil[p][k] = s == 255 && entry.scaling_shift == 8;
        }
    }

    (eff_luma, Some(eff_chroma), luma_ceil, Some(chroma_ceil))
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks all convergence criteria defined in Section 5.4.6"
)]
pub(super) fn check_unit_converged(
    unit: &TargetUnit,
    parsed: &ParsedMeasurement,
    eff_luma: &[f64; CURVE_KNOTS],
    eff_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    luma_ceil: &[bool; CURVE_KNOTS],
    chroma_ceil: Option<&[[bool; CURVE_KNOTS]; CHROMA_PLANES]>,
    lsd_y: Option<f64>,
    lsd_c: [Option<f64>; CHROMA_PLANES],
    tol: f64,
) -> bool {
    check_unit_converged_curves(
        unit,
        parsed.meas_luma.as_ref(),
        &parsed.populated_luma,
        parsed.meas_chroma.as_ref(),
        &parsed.populated_chroma,
        eff_luma,
        eff_chroma,
        luma_ceil,
        chroma_ceil,
        lsd_y,
        lsd_c,
        tol,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared convergence check across nl4d and direct-diff measurement paths"
)]
pub(super) fn check_unit_converged_curves(
    unit: &TargetUnit,
    meas_luma: Option<&[f64; CURVE_KNOTS]>,
    populated_luma: &[bool; CURVE_KNOTS],
    meas_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    populated_chroma: &[[bool; CURVE_KNOTS]; CHROMA_PLANES],
    eff_luma: &[f64; CURVE_KNOTS],
    eff_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    luma_ceil: &[bool; CURVE_KNOTS],
    chroma_ceil: Option<&[[bool; CURVE_KNOTS]; CHROMA_PLANES]>,
    lsd_y: Option<f64>,
    lsd_c: [Option<f64>; CHROMA_PLANES],
    tol: f64,
) -> bool {
    if !unit.luma_absent {
        let Some(meas_luma) = meas_luma else {
            return false;
        };

        if !curve_converged(
            &unit.target_luma,
            meas_luma,
            eff_luma,
            populated_luma,
            luma_ceil,
            tol,
        ) {
            return false;
        }
    }

    if let (Some(target_c), Some(meas_c), Some(eff_c), Some(ceil_c)) =
        (unit.target_chroma, meas_chroma, eff_chroma, chroma_ceil)
    {
        let tol_c = (1.6 * tol).max(0.08);
        for p in 0..CHROMA_PLANES {
            if !unit.chroma_active[p] {
                continue;
            }

            if !curve_converged(
                &target_c[p],
                &meas_c[p],
                &eff_c[p],
                &populated_chroma[p],
                &ceil_c[p],
                tol_c,
            ) {
                return false;
            }
        }
    }

    let luma_active =
        !unit.luma_absent && curve_median_val(&unit.cmd_luma) >= 0.25 * curve_median_val(&unit.target_luma);
    if luma_active
        && let Some(lsd) = lsd_y
        && lsd > AR_LSD_TOL
    {
        return false;
    }

    if let (Some(target_c), Some(cmd_c)) = (unit.target_chroma, unit.cmd_chroma) {
        for p in 0..CHROMA_PLANES {
            if !unit.chroma_active[p] {
                continue;
            }
            let active = curve_median_val(&cmd_c[p]) >= 0.25 * curve_median_val(&target_c[p]);
            if active
                && let Some(lsd) = lsd_c[p]
                && lsd > AR_LSD_TOL
            {
                return false;
            }
        }
    }

    true
}

fn curve_converged(
    target: &[f64; CURVE_KNOTS],
    meas: &[f64; CURVE_KNOTS],
    eff: &[f64; CURVE_KNOTS],
    populated: &[bool; CURVE_KNOTS],
    at_ceiling: &[bool; CURVE_KNOTS],
    tol: f64,
) -> bool {
    for k in 0..CURVE_KNOTS {
        if !populated[k] || target[k] < SIGMA_FLOOR {
            continue;
        }
        // Saturated at floor or ceiling counts as converged.
        if eff[k] == 0.0 && meas[k] > target[k] {
            continue;
        }

        if at_ceiling[k] && meas[k] < target[k] {
            continue;
        }

        let abs_err = (meas[k] - target[k]).abs();
        let rel_err = abs_err / target[k].max(SIGMA_FLOOR);
        if rel_err > tol && abs_err > ABS_SIGMA_TOL {
            return false;
        }
    }

    true
}

pub(super) fn compute_scalar_error(
    unit: &TargetUnit,
    parsed: &ParsedMeasurement,
    lsd_y: Option<f64>,
    lsd_c: [Option<f64>; CHROMA_PLANES],
) -> f64 {
    compute_scalar_error_curves(
        unit.luma_absent,
        unit.chroma_active,
        &unit.target_luma,
        parsed.meas_luma.as_ref(),
        &parsed.populated_luma,
        unit.target_chroma.as_ref(),
        parsed.meas_chroma.as_ref(),
        &parsed.populated_chroma,
        lsd_y,
        lsd_c,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared scalar error computation across nl4d, Pass-0 base, and direct-diff paths"
)]
pub(super) fn compute_scalar_error_curves(
    luma_absent: bool,
    chroma_active: [bool; CHROMA_PLANES],
    target_luma: &[f64; CURVE_KNOTS],
    meas_luma: Option<&[f64; CURVE_KNOTS]>,
    populated_luma: &[bool; CURVE_KNOTS],
    target_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    meas_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    populated_chroma: &[[bool; CURVE_KNOTS]; CHROMA_PLANES],
    lsd_y: Option<f64>,
    lsd_c: [Option<f64>; CHROMA_PLANES],
) -> f64 {
    let rms_y = if luma_absent {
        0.0
    } else {
        meas_luma.map_or(0.0, |ml| curve_rms_rel(target_luma, ml, populated_luma))
    };

    let rms_cbcr = chroma_curve_rms_rel(chroma_active, target_chroma, meas_chroma, populated_chroma);
    let lsd_y_val = if luma_absent { 0.0 } else { lsd_y.unwrap_or(0.0) };
    let mut lsd_c_sum = 0.0;
    let mut lsd_c_cnt = 0.0;
    for p in 0..CHROMA_PLANES {
        if chroma_active[p]
            && let Some(val) = lsd_c[p]
        {
            lsd_c_sum += val;
            lsd_c_cnt += 1.0;
        }
    }
    let lsd_c_val = if lsd_c_cnt > 0.0 {
        lsd_c_sum / lsd_c_cnt
    } else {
        0.0
    };

    rms_y + 0.5 * rms_cbcr + 0.35 * lsd_y_val + 0.15 * lsd_c_val
}

pub(super) fn unit_has_nonzero_cmd(unit: &TargetUnit) -> bool {
    if !unit.luma_absent && unit.cmd_luma.iter().any(|&value| value > 0.0) {
        return true;
    }

    if let Some(cmd_c) = unit.cmd_chroma {
        for (active, curve) in unit.chroma_active.iter().zip(cmd_c.iter()) {
            if *active && curve.iter().any(|&value| value > 0.0) {
                return true;
            }
        }
    }

    false
}

pub(super) fn build_pass_summary(pass: u32, active_units: usize, units: &[TargetUnit]) -> PassSummary {
    let total_units = units.len();
    let converged_units = units.iter().filter(|unit| unit.converged).count();
    let mut errors: Vec<f64> = units
        .iter()
        .filter_map(|unit| unit.latest_error.filter(|err| err.is_finite()))
        .collect();
    let max_error = errors.iter().copied().fold(0.0f64, f64::max);
    let median_error = if errors.is_empty() {
        0.0
    } else {
        median_of(&mut errors)
    };

    PassSummary {
        pass,
        active_units,
        converged_units,
        total_units,
        median_error,
        max_error,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "implements direct per-knot gain scaling with rollback anchor and knot propagation"
)]
pub(super) fn update_diff_scaling_curve(
    target: &[f64; CURVE_KNOTS],
    base: &[f64; CURVE_KNOTS],
    cmd: &[f64; CURVE_KNOTS],
    eff: &[f64; CURVE_KNOTS],
    fgs: &[f64; CURVE_KNOTS],
    populated: &[bool; CURVE_KNOTS],
    rolled_back: bool,
    step_scale: f64,
) -> [f64; CURVE_KNOTS] {
    let mut next = *cmd;
    let mut ratios = Vec::with_capacity(CURVE_KNOTS);

    for k in 0..CURVE_KNOTS {
        if !populated[k] {
            continue;
        }
        let target_sigma = target[k];
        let want = (target_sigma * target_sigma - base[k] * base[k]).max(0.0).sqrt();
        let anchor = if rolled_back { cmd[k] } else { eff[k] };

        let updated = if want == 0.0 {
            0.0
        } else if anchor == 0.0 || eff[k] == 0.0 {
            (ZERO_TRAP_ALPHA * step_scale) * want
        } else if fgs[k] > 1e-5 {
            let g_hat = (fgs[k] / eff[k]).clamp(DIFF_GAIN_MIN, DIFF_GAIN_MAX);
            let cmd_star = want / g_hat;
            let beta = DIFF_BETA * step_scale;
            ((1.0 - beta) * anchor + beta * cmd_star).clamp(0.0, 2.5 * target_sigma)
        } else {
            damped_ratio_update(anchor, want, fgs[k], FALLBACK_ALPHA * step_scale)
        };

        next[k] = updated;
        if anchor > 1e-5 {
            ratios.push(updated / anchor);
        }
    }

    if !ratios.is_empty() {
        let med_ratio = median_of(&mut ratios);
        for k in 0..CURVE_KNOTS {
            if !populated[k] {
                next[k] = (cmd[k] * med_ratio).clamp(0.0, 2.5 * target[k]);
            }
        }
    }

    next
}

fn curve_rms_rel(
    target: &[f64; CURVE_KNOTS],
    meas: &[f64; CURVE_KNOTS],
    populated: &[bool; CURVE_KNOTS],
) -> f64 {
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    for k in 0..CURVE_KNOTS {
        if !populated[k] || target[k] < SIGMA_FLOOR {
            continue;
        }
        let rel = (meas[k] - target[k]).abs() / target[k].max(SIGMA_FLOOR);
        sum_sq += rel * rel;
        count += 1;
    }

    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt()
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "implements quantized-sigma_eff variance-secant, zero-trap recovery, and knot propagation"
)]
pub(super) fn update_scaling_curve(
    pass: u32,
    target: &[f64; CURVE_KNOTS],
    cmd: &[f64; CURVE_KNOTS],
    eff: &[f64; CURVE_KNOTS],
    meas: &[f64; CURVE_KNOTS],
    populated: &[bool; CURVE_KNOTS],
    prev_eff: Option<&[f64; CURVE_KNOTS]>,
    prev_meas: Option<&[f64; CURVE_KNOTS]>,
    ar_lsd_cmd: f64,
    step_scale: f64,
) -> [f64; CURVE_KNOTS] {
    let mut next = *cmd;
    let mut ratios = Vec::with_capacity(CURVE_KNOTS);

    for k in 0..CURVE_KNOTS {
        if !populated[k] {
            continue;
        }
        let updated = compute_knot_secant_update(
            pass,
            target[k],
            cmd[k],
            eff[k],
            meas[k],
            prev_eff.map(|prev| prev[k]),
            prev_meas.map(|prev| prev[k]),
            ar_lsd_cmd,
            step_scale,
        );

        next[k] = updated;
        if cmd[k] > 1e-5 {
            ratios.push(updated / cmd[k]);
        }
    }

    // Propagate median effective ratio to unpopulated knots.
    if !ratios.is_empty() {
        let med_ratio = median_of(&mut ratios);
        for k in 0..CURVE_KNOTS {
            if !populated[k] {
                next[k] = (cmd[k] * med_ratio).clamp(0.0, 2.5 * target[k]);
            }
        }
    }

    next
}

fn damped_ratio_update(cmd: f64, target: f64, meas: f64, alpha: f64) -> f64 {
    let ratio = (target / meas.max(1e-5)).clamp(0.25, 2.5).powf(alpha);
    (cmd * ratio).clamp(0.0, 2.5 * target)
}

pub(super) fn scale_curve(curve: &[f64; CURVE_KNOTS], strength: f64) -> [f64; CURVE_KNOTS] {
    curve.map(|v| v * strength)
}

pub(super) fn curve_targets(curve: &[f64; CURVE_KNOTS]) -> Vec<(u8, f64)> {
    CURVE_LUMA_KNOTS
        .iter()
        .zip(curve.iter())
        .map(|(&luma, &sigma)| (luma, sigma))
        .collect()
}

pub(super) fn curve_median_val(curve: &[f64; CURVE_KNOTS]) -> f64 {
    let mut copy = *curve;
    median_of(&mut copy)
}

pub(super) type ChromaEntryInput<'a> = (
    &'a [[i32; AR_COEFFS]; CHROMA_PLANES],
    &'a [[f64; CURVE_KNOTS]; CHROMA_PLANES],
);

#[expect(
    clippy::too_many_arguments,
    reason = "constructs one FittedEntry from reconciled AR params and commanded sigma curves"
)]
pub(super) fn make_fitted_entry(
    first_frame: u64,
    last_frame: u64,
    seed: u16,
    ar_coeffs: [i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    luma_absent: bool,
    chroma_active: [bool; CHROMA_PLANES],
    cmd_luma: &[f64; CURVE_KNOTS],
    chroma: Option<ChromaEntryInput<'_>>,
    sigmas: &mut SeedSigmas,
) -> FittedEntry {
    let luma_targets = curve_targets(cmd_luma);
    let luma_sigma = sigmas.sigma(&ar_coeffs, ar_shift, grain_scale_shift, TemplatePlane::Luma, seed);

    let Some((c_coeffs, c_curves)) = chroma.filter(|_| chroma_active[0] || chroma_active[1]) else {
        let (points, scaling_shift) = if luma_absent {
            (vec![(0, 0), (255, 0)], 8)
        } else {
            scaling_points(&luma_targets, luma_sigma)
        };

        return FittedEntry {
            first_frame,
            last_frame,
            seed,
            ar_coeffs,
            ar_shift,
            grain_scale_shift,
            scaling_shift,
            points,
            chroma: None,
        };
    };

    let c_targets = [curve_targets(&c_curves[0]), curve_targets(&c_curves[1])];
    let planes = [ChromaPlane::Cb, ChromaPlane::Cr];
    let mut peak = if luma_absent {
        0.0
    } else {
        scaling_peak(&luma_targets, luma_sigma)
    };
    let mut c_sigmas = [0.0f64; CHROMA_PLANES];
    for (p, plane) in planes.iter().enumerate() {
        if chroma_active[p] {
            let s = sigmas.sigma(
                &c_coeffs[p],
                ar_shift,
                grain_scale_shift,
                TemplatePlane::Chroma(*plane),
                seed,
            );
            c_sigmas[p] = s;
            peak = peak.max(scaling_peak(&c_targets[p], s));
        }
    }

    let scaling_shift = finest_scaling_shift(peak);
    let points = if luma_absent {
        vec![(0, 0), (255, 0)]
    } else {
        scaling_points_at(&luma_targets, luma_sigma, scaling_shift)
    };
    let make_chroma_plane = |p: usize| {
        if chroma_active[p] {
            PlaneEntry {
                ar_coeffs: c_coeffs[p],
                points: scaling_points_at(&c_targets[p], c_sigmas[p], scaling_shift),
            }
        } else {
            PlaneEntry {
                ar_coeffs: [0; AR_COEFFS],
                points: vec![(0, 0), (255, 0)],
            }
        }
    };

    FittedEntry {
        first_frame,
        last_frame,
        seed,
        ar_coeffs,
        ar_shift,
        grain_scale_shift,
        scaling_shift,
        points,
        chroma: Some([make_chroma_plane(0), make_chroma_plane(1)]),
    }
}

fn chroma_curve_rms_rel(
    chroma_active: [bool; CHROMA_PLANES],
    target_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    meas_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    populated_chroma: &[[bool; CURVE_KNOTS]; CHROMA_PLANES],
) -> f64 {
    let (Some(target_c), Some(meas_c)) = (target_chroma, meas_chroma) else {
        return 0.0;
    };

    let mut sum = 0.0;
    let mut count = 0.0;
    for plane in 0..CHROMA_PLANES {
        if chroma_active[plane] {
            sum += curve_rms_rel(&target_c[plane], &meas_c[plane], &populated_chroma[plane]);
            count += 1.0;
        }
    }

    if count > 0.0 { sum / count } else { 0.0 }
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes a single knot update with zero-trap recovery and variance-secant fallback"
)]
fn compute_knot_secant_update(
    pass: u32,
    target_sigma: f64,
    cmd_sigma: f64,
    eff_sigma: f64,
    meas_sigma: f64,
    prev_eff_sigma: Option<f64>,
    prev_meas_sigma: Option<f64>,
    ar_lsd_cmd: f64,
    step_scale: f64,
) -> f64 {
    if (cmd_sigma == 0.0 || eff_sigma == 0.0) && meas_sigma < target_sigma {
        // Zero-trap recovery directly from variance deficit.
        let deficit = (target_sigma * target_sigma - meas_sigma * meas_sigma).max(0.0);
        return (ZERO_TRAP_ALPHA * step_scale) * deficit.sqrt();
    }

    if pass >= 2
        && ar_lsd_cmd <= SECANT_MAX_AR_LSD
        && let (Some(prev_eff), Some(prev_meas)) = (prev_eff_sigma, prev_meas_sigma)
        && ((eff_sigma - prev_eff).abs() / eff_sigma.max(prev_eff).max(SIGMA_FLOOR)) >= SECANT_MIN_REL_STEP
    {
        let denom = eff_sigma * eff_sigma - prev_eff * prev_eff;
        let g2 = if denom.abs() > 1e-18 {
            (meas_sigma * meas_sigma - prev_meas * prev_meas) / denom
        } else {
            f64::NAN
        };

        if g2.is_finite() && (SECANT_GAIN_MIN..=SECANT_GAIN_MAX).contains(&g2) {
            let base2 = (meas_sigma * meas_sigma - g2 * eff_sigma * eff_sigma).max(0.0);
            let cmd_star = ((target_sigma * target_sigma - base2).max(0.0) / g2).sqrt();
            let beta = SECANT_BETA * step_scale;
            let blended = ((1.0 - beta) * eff_sigma + beta * cmd_star).clamp(0.0, 2.5 * target_sigma);
            if cmd_star == 0.0 && blended < 0.5 * SIGMA_FLOOR {
                return 0.0;
            }

            return blended;
        }

        return damped_ratio_update(cmd_sigma, target_sigma, meas_sigma, FALLBACK_ALPHA * step_scale);
    }

    let alpha = if pass == 1 {
        PASS1_ALPHA * step_scale
    } else {
        FALLBACK_ALPHA * step_scale
    };

    damped_ratio_update(cmd_sigma, target_sigma, meas_sigma, alpha)
}
