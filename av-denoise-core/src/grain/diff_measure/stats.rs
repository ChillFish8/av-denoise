use super::{
    DiffPlaneMeasurement,
    MIN_BIN_PIXELS,
    MIN_KNOT_FRAC,
    MIN_KNOT_PIXELS,
    PlaneStats,
    WLS_FLAT_RIDGE,
    WLS_SMOOTH_PRIOR,
};
use crate::grain::consts::{CURVE_KNOTS, CURVE_LUMA_KNOTS, LAG_COUNT, MIN_AR_PIXELS};

fn luma_hat(y: u8, knot: usize) -> f64 {
    let y_f = f64::from(y);
    let x_k = f64::from(CURVE_LUMA_KNOTS[knot]);

    if y_f == x_k {
        return 1.0;
    }

    if y_f < x_k {
        if knot == 0 {
            return 0.0;
        }
        let x_prev = f64::from(CURVE_LUMA_KNOTS[knot - 1]);
        if y_f <= x_prev {
            0.0
        } else {
            (y_f - x_prev) / (x_k - x_prev)
        }
    } else {
        if knot + 1 == CURVE_KNOTS {
            return 0.0;
        }
        let x_next = f64::from(CURVE_LUMA_KNOTS[knot + 1]);
        if y_f >= x_next {
            0.0
        } else {
            (x_next - y_f) / (x_next - x_k)
        }
    }
}

fn solve_5x5(
    mut a: [[f64; CURVE_KNOTS]; CURVE_KNOTS],
    mut b: [f64; CURVE_KNOTS],
) -> Option<[f64; CURVE_KNOTS]> {
    for col in 0..CURVE_KNOTS {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (row, row_vals) in a.iter().enumerate().skip(col + 1) {
            let cand = row_vals[col].abs();
            if cand > best {
                best = cand;
                pivot = row;
            }
        }

        if !best.is_finite() || best < 1e-18 {
            return None;
        }

        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }

        let diag = a[col][col];
        let pivot_row = a[col];
        for row in col + 1..CURVE_KNOTS {
            let factor = a[row][col] / diag;
            for (dst, &src) in a[row][col..].iter_mut().zip(&pivot_row[col..]) {
                *dst -= factor * src;
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0f64; CURVE_KNOTS];
    for row in (0..CURVE_KNOTS).rev() {
        let mut rhs = b[row];
        for k in row + 1..CURVE_KNOTS {
            rhs -= a[row][k] * x[k];
        }
        let val = rhs / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }

    Some(x)
}

struct WlsNormalEquations {
    normal: [[f64; CURVE_KNOTS]; CURVE_KNOTS],
    rhs: [f64; CURVE_KNOTS],
    hat_weight: [f64; CURVE_KNOTS],
    core_count: [u64; CURVE_KNOTS],
    total_binned: u64,
}

fn accumulate_wls_normal_equations(stats: &PlaneStats, inv_max_sq: f64) -> WlsNormalEquations {
    let mut normal = [[0.0f64; CURVE_KNOTS]; CURVE_KNOTS];
    let mut rhs = [0.0f64; CURVE_KNOTS];
    let mut hat_weight = [0.0f64; CURVE_KNOTS];
    let mut core_count = [0u64; CURVE_KNOTS];
    let mut total_binned = 0u64;

    for (y_idx, bin) in stats.bins.iter().enumerate() {
        if bin.count < MIN_BIN_PIXELS {
            continue;
        }
        let n = bin.count as f64;
        total_binned += bin.count;

        let var_y = ((bin.sum_sq as f64 - (bin.sum as f64).powi(2) / n).max(0.0) / (n - 1.0)) * inv_max_sq;
        let c4 = 1.0 - 1.0 / (4.0 * (n - 1.0));
        let sigma_y = var_y.sqrt() / c4;

        let y_u8 = y_idx as u8;
        let mut phi = [0.0f64; CURVE_KNOTS];
        for (k, slot) in phi.iter_mut().enumerate() {
            let weight = luma_hat(y_u8, k);
            *slot = weight;
            hat_weight[k] += n * weight;
            if weight >= 0.25 {
                core_count[k] += bin.count;
            }
        }

        for j in 0..CURVE_KNOTS {
            if phi[j] == 0.0 {
                continue;
            }
            rhs[j] += n * phi[j] * sigma_y;
            for k in 0..CURVE_KNOTS {
                if phi[k] != 0.0 {
                    normal[j][k] += n * phi[j] * phi[k];
                }
            }
        }
    }

    WlsNormalEquations {
        normal,
        rhs,
        hat_weight,
        core_count,
        total_binned,
    }
}

pub(super) fn finalize_plane(stats: &PlaneStats, max_val: f64) -> DiffPlaneMeasurement {
    let inv_max_sq = 1.0 / (max_val * max_val);

    // Pooled scalar sigma across all bins with count >= 2.
    let mut pooled_ss = 0.0f64;
    let mut pooled_dof = 0.0f64;
    for bin in &stats.bins {
        if bin.count >= 2 {
            let n = bin.count as f64;
            let ss = (bin.sum_sq as f64 - (bin.sum as f64).powi(2) / n).max(0.0);
            pooled_ss += ss;
            pooled_dof += n - 1.0;
        }
    }
    let frame_sigma = if pooled_dof > 0.0 {
        ((pooled_ss / pooled_dof) * inv_max_sq).max(0.0).sqrt()
    } else {
        0.0
    };

    // 5-knot piecewise-linear WLS fit over bins with count >= MIN_BIN_PIXELS.
    let WlsNormalEquations {
        mut normal,
        mut rhs,
        hat_weight,
        core_count,
        total_binned,
    } = accumulate_wls_normal_equations(stats, inv_max_sq);

    // Minimal fixed rank-deficiency regularization: first-difference smoothness + weak flat anchor.
    for k in 0..CURVE_KNOTS - 1 {
        normal[k][k] += WLS_SMOOTH_PRIOR;
        normal[k + 1][k + 1] += WLS_SMOOTH_PRIOR;
        normal[k][k + 1] -= WLS_SMOOTH_PRIOR;
        normal[k + 1][k] -= WLS_SMOOTH_PRIOR;
    }

    for k in 0..CURVE_KNOTS {
        normal[k][k] += WLS_FLAT_RIDGE;
        rhs[k] += WLS_FLAT_RIDGE * frame_sigma;
    }

    let mut sigma_curve = solve_5x5(normal, rhs).unwrap_or([frame_sigma; CURVE_KNOTS]);
    for val in &mut sigma_curve {
        *val = val.max(0.0);
    }

    let mut populated = [false; CURVE_KNOTS];
    if total_binned > 0 {
        let total_f = total_binned as f64;
        for k in 0..CURVE_KNOTS {
            populated[k] = core_count[k] >= MIN_KNOT_PIXELS
                && (hat_weight[k] / total_f) >= MIN_KNOT_FRAC
                && sigma_curve[k].is_finite();
        }
    }

    // Unbiased 46-lag autocovariance with automatic nonsmooth fallback.
    let chosen = if (stats.smooth.pixels as f64) >= MIN_AR_PIXELS {
        stats.smooth
    } else {
        let mut combined = stats.smooth;
        combined.merge(&stats.nonsmooth);
        combined
    };

    let autocov_pixels = chosen.pixels as f64;
    let mut autocov = [0.0f64; LAG_COUNT];
    if autocov_pixels >= MIN_AR_PIXELS {
        let mean_center = chosen.sum_center as f64 / autocov_pixels;
        for (lag, slot) in autocov.iter_mut().enumerate() {
            let mean_nbr = chosen.sum_neighbor[lag] as f64 / autocov_pixels;
            let raw = chosen.lag_sum[lag] as f64 / autocov_pixels;
            *slot = (raw - mean_center * mean_nbr) * inv_max_sq;
        }
    }

    DiffPlaneMeasurement {
        frame_sigma,
        sigma_curve,
        populated,
        autocov,
        autocov_pixels,
    }
}
