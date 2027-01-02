use std::sync::OnceLock;

use super::consts::{
    AR_COEFFS,
    AR_OFFSETS,
    CELL,
    LAG_COUNT,
    LAGS,
    MAX_LAG_X,
    MAX_LAG_Y,
    STD_BUCKETS,
    STD_MAX,
    STD_MIN,
};

/// Rounds of the fixed-point solve in [undo_mean_removal].
const MEAN_REMOVAL_ROUNDS: usize = 20;
/// The largest offset between two pixels of one cell, on either axis.
const CELL_SPAN: i32 = CELL as i32 - 1;
/// Frequencies on each axis of the grid [ar_spectrum] and [ar_denominators] read.
pub(crate) const SPECTRUM_STEPS: usize = 64;

/// The 65 std bucket edges, log-spaced between `STD_MIN` and `STD_MAX`.
pub(crate) fn bucket_edges() -> [f32; STD_BUCKETS + 1] {
    let ratio = (STD_MAX as f64) / (STD_MIN as f64);
    let mut edges = [0.0f32; STD_BUCKETS + 1];
    for (index, edge) in edges.iter_mut().enumerate() {
        let fraction = index as f64 / STD_BUCKETS as f64;
        *edge = (STD_MIN as f64 * ratio.powf(fraction)) as f32;
    }

    edges
}

/// The bucket a std falls in, with anything at or above the top edge in the last bucket.
#[cfg(test)]
pub(crate) fn bucket_of(std: f32, edges: &[f32]) -> usize {
    let mut bucket = 0;
    for (index, &edge) in edges.iter().enumerate().take(STD_BUCKETS).skip(1) {
        if std >= edge {
            bucket = index;
        }
    }

    bucket
}

/// The record lane of a lag folded onto the measured half-plane, `None` past the measured lags.
pub(crate) fn measured_lane(dy: i32, dx: i32) -> Option<usize> {
    let flip = dy < 0 || (dy == 0 && dx < 0);
    let (dy, dx) = if flip { (-dy, -dx) } else { (dy, dx) };
    if dy > MAX_LAG_Y || dx.abs() > MAX_LAG_X {
        return None;
    }

    let row_width = 2 * MAX_LAG_X + 1;
    let lane = if dy == 0 {
        dx
    } else {
        (MAX_LAG_X + 1) + (dy - 1) * row_width + dx + MAX_LAG_X
    };

    Some(lane as usize)
}

fn lag_index(dy: i32, dx: i32) -> usize {
    measured_lane(dy, dx).expect("every AR lag difference is measured")
}

/// The correlation at lag `dy, dx` averaged over every pixel pair of one cell.
///
/// This is how much a cell's mean removal takes off that lag, in units of the zero lag.
fn cell_mean_term(rho: &[f64], dy: i32, dx: i32) -> f64 {
    let cell_pairs = (CELL * CELL * CELL * CELL) as f64;
    let mut total = 0.0;

    for offset_y in -CELL_SPAN..=CELL_SPAN {
        for offset_x in -CELL_SPAN..=CELL_SPAN {
            let Some(lane) = measured_lane(dy + offset_y, dx + offset_x) else {
                continue;
            };

            let overlap_y = CELL as i32 - offset_y.abs();
            let overlap_x = CELL as i32 - offset_x.abs();
            let pairs = (overlap_y * overlap_x) as f64;
            total += pairs / cell_pairs * rho[lane];
        }
    }

    total
}

/// Fixed-point solver for the unbiased correlation `rho` given a cell-mean-removed record.
///
/// The mean-removed products average `R(l) - a(l)`. Normalised by the zero lag, the true
/// correlation solves `rho(l) = m(l) * (1 - a(0)) + a(l)` for the measured `m`, found by
/// fixed-point iteration from `rho = m`. Lags past the measured set count as zero.
fn solve_unbiased_rho(record: &[f64]) -> Option<[f64; LAG_COUNT]> {
    if record.len() < LAG_COUNT {
        return None;
    }

    let zero_lag = record[0];
    if !zero_lag.is_finite() || zero_lag <= 0.0 {
        return None;
    }

    let mut measured = [0.0f64; LAG_COUNT];
    for (dst, &sum) in measured.iter_mut().zip(&record[..LAG_COUNT]) {
        if !sum.is_finite() {
            return None;
        }
        *dst = sum / zero_lag;
    }

    let mut rho = measured;
    rho[0] = 1.0;

    for _ in 0..MEAN_REMOVAL_ROUNDS {
        let zero_term = cell_mean_term(&rho, 0, 0);
        let mut next = [0.0f64; LAG_COUNT];
        for (dst, (&(dy, dx), &measured_lag)) in next.iter_mut().zip(LAGS.iter().zip(&measured)) {
            let lag_term = cell_mean_term(&rho, dy, dx);
            *dst = measured_lag * (1.0 - zero_term) + lag_term;
        }

        rho = next;
    }

    rho.iter().all(|value| value.is_finite()).then_some(rho)
}

/// Undoes the bias that removing each cell's mean puts in a measured record.
///
/// The result holds `rho` scaled by the measured zero-lag sum, then the unchanged pixel count.
pub(crate) fn undo_mean_removal(record: &[f64]) -> Vec<f64> {
    let mut corrected = record.to_vec();
    let Some(rho) = solve_unbiased_rho(record) else {
        return corrected;
    };

    let zero_lag = record[0];
    for (sum, &value) in corrected.iter_mut().zip(&rho) {
        *sum = value * zero_lag;
    }

    corrected
}

const PLANE_SIDE: i32 = 16;
const PLANE_AREA: f64 = 256.0;
const PLANE_COORD_SS: f64 = 5440.0;

fn plane_projection_kernel(rx: f64, ry: f64, qx: f64, qy: f64) -> f64 {
    1.0 / PLANE_AREA + (rx * qx + ry * qy) / PLANE_COORD_SS
}

fn accumulate_halo_cross_terms(row: &mut [f64; LAG_COUNT], dx: i32, dy: i32) {
    let dx_f = f64::from(dx);
    let dy_f = f64::from(dy);

    // Term 1a & 1b: mean_{p in C} sum_{q in C} [K(p, q) R(q - p - d) + K(p + d, q) R(q - p)].
    for py in 0..PLANE_SIDE {
        let vp = f64::from(py) - 7.5;
        let qy_min = (py - 6).max(0);
        let qy_max = (py + 6).min(PLANE_SIDE - 1);
        for px in 0..PLANE_SIDE {
            let up = f64::from(px) - 7.5;
            let qx_min = (px - 12).max(0);
            let qx_max = (px + 12).min(PLANE_SIDE - 1);
            accumulate_halo_pixel(
                row,
                (px, py, up, vp),
                (dx, dy, dx_f, dy_f),
                (qx_min..=qx_max, qy_min..=qy_max),
            );
        }
    }
}

fn accumulate_halo_pixel(
    row: &mut [f64; LAG_COUNT],
    point: (i32, i32, f64, f64),
    lag: (i32, i32, f64, f64),
    ranges: (std::ops::RangeInclusive<i32>, std::ops::RangeInclusive<i32>),
) {
    let (px, py, up, vp) = point;
    let (dx, dy, dx_f, dy_f) = lag;
    let (qx_range, qy_range) = ranges;

    for qy in qy_range {
        let oy = qy - py;
        let vq = f64::from(qy) - 7.5;
        for qx in qx_range.clone() {
            let ox = qx - px;
            let uq = f64::from(qx) - 7.5;

            if let Some(lane) = measured_lane(oy - dy, ox - dx) {
                row[lane] += plane_projection_kernel(up, vp, uq, vq) / PLANE_AREA;
            }

            if let Some(lane) = measured_lane(oy, ox) {
                row[lane] += plane_projection_kernel(up + dx_f, vp + dy_f, uq, vq) / PLANE_AREA;
            }
        }
    }
}

fn subtract_projection_cross_terms(row: &mut [f64; LAG_COUNT], dx: i32, dy: i32) {
    let dx_f = f64::from(dx);
    let dy_f = f64::from(dy);

    // Term 2: -sum_{q1, q2 in C} W_d(q1, q2) R(q2 - q1).
    for q1y in 0..PLANE_SIDE {
        let v1 = f64::from(q1y) - 7.5;
        let q2y_range = (q1y - 3).max(0)..=(q1y + 3).min(PLANE_SIDE - 1);
        for q1x in 0..PLANE_SIDE {
            let u1 = f64::from(q1x) - 7.5;
            let q2x_range = (q1x - 6).max(0)..=(q1x + 6).min(PLANE_SIDE - 1);
            subtract_projection_pixel(
                row,
                (q1x, q1y, u1, v1),
                (dx_f, dy_f),
                (q2x_range, q2y_range.clone()),
            );
        }
    }
}

fn subtract_projection_pixel(
    row: &mut [f64; LAG_COUNT],
    point: (i32, i32, f64, f64),
    lag: (f64, f64),
    ranges: (std::ops::RangeInclusive<i32>, std::ops::RangeInclusive<i32>),
) {
    let (q1x, q1y, u1, v1) = point;
    let (dx_f, dy_f) = lag;
    let (q2x_range, q2y_range) = ranges;

    for q2y in q2y_range {
        let v2 = f64::from(q2y) - 7.5;
        for q2x in q2x_range.clone() {
            let Some(lane) = measured_lane(q2y - q1y, q2x - q1x) else {
                continue;
            };
            let u2 = f64::from(q2x) - 7.5;
            let w_d = (1.0 / PLANE_AREA) * (1.0 / PLANE_AREA + (dx_f * u2 + dy_f * v2) / PLANE_COORD_SS)
                + (u1 * u2 + v1 * v2) / (PLANE_AREA * PLANE_COORD_SS);
            row[lane] -= w_d;
        }
    }
}

/// Exact `46 x 46` plane-projection bias matrix for `16x16` plane-detrended autocovariance,
/// including non-orthogonal shifted halo cross-terms `K(p + d, q)`.
fn plane_bias_matrix_16() -> &'static [[f64; LAG_COUNT]; LAG_COUNT] {
    static MATRIX: OnceLock<[[f64; LAG_COUNT]; LAG_COUNT]> = OnceLock::new();
    MATRIX.get_or_init(|| {
        let mut matrix = [[0.0_f64; LAG_COUNT]; LAG_COUNT];

        for (lag_idx, &(dy, dx)) in LAGS.iter().enumerate() {
            let row = &mut matrix[lag_idx];
            accumulate_halo_cross_terms(row, dx, dy);
            subtract_projection_cross_terms(row, dx, dy);
        }

        matrix
    })
}

/// Fixed-point solver for the unbiased correlation `rho` and converged zero-lag plane-detrending
/// bias `bias_0` from a `16x16` plane-detrended spatial AR record.
fn solve_unbiased_rho_16(record: &[f64]) -> Option<([f64; LAG_COUNT], f64)> {
    if record.len() < LAG_COUNT {
        return None;
    }

    let zero_lag = record[0];
    if !zero_lag.is_finite() || zero_lag <= 0.0 {
        return None;
    }

    let mut measured = [0.0_f64; LAG_COUNT];
    for (dst, &sum) in measured.iter_mut().zip(&record[..LAG_COUNT]) {
        if !sum.is_finite() {
            return None;
        }
        *dst = sum / zero_lag;
    }

    let bias_matrix = plane_bias_matrix_16();
    let mut rho = measured;
    rho[0] = 1.0;

    for _ in 0..MEAN_REMOVAL_ROUNDS {
        let mut bias_0 = 0.0;
        for (coeff, &rho_val) in bias_matrix[0].iter().zip(&rho) {
            bias_0 += coeff * rho_val;
        }
        let mut next = [0.0_f64; LAG_COUNT];
        for (lag, (dst, &measured_lag)) in next.iter_mut().zip(&measured).enumerate() {
            let mut bias_lag = 0.0;
            for (coeff, &rho_val) in bias_matrix[lag].iter().zip(&rho) {
                bias_lag += coeff * rho_val;
            }
            *dst = measured_lag * (1.0 - bias_0) + bias_lag;
        }
        rho = next;
    }

    let bias_0: f64 = bias_matrix[0]
        .iter()
        .zip(&rho)
        .map(|(coeff, &rho_val)| coeff * rho_val)
        .sum();
    let all_finite = bias_0.is_finite() && rho.iter().all(|value| value.is_finite());
    all_finite.then_some((rho, bias_0))
}

/// Undoes the plane-detrending bias of `16x16` spatial AR autocovariance records.
///
/// The result holds unbiased `rho` scaled by the measured zero-lag sum, then the unchanged pixel
/// count.
pub(crate) fn undo_plane_removal_16(record: &[f64]) -> Vec<f64> {
    let mut corrected = record.to_vec();
    let Some((rho, _)) = solve_unbiased_rho_16(record) else {
        return corrected;
    };

    let zero_lag = record[0];
    for (sum, &value) in corrected.iter_mut().zip(&rho) {
        *sum = value * zero_lag;
    }

    corrected
}

/// Recovers the unbiased per-pixel 46-lag autocovariance from a `16x16` plane-detrended spatial
/// AR record (`[lag_0..lag_45, pixels]`).
pub(crate) fn unbiased_spatial_autocov_16(record: &[f64]) -> Option<[f64; LAG_COUNT]> {
    if record.len() <= LAG_COUNT {
        return None;
    }

    let zero_lag = record[0];
    let pixels = record[LAG_COUNT];
    if !zero_lag.is_finite() || zero_lag <= 0.0 || !pixels.is_finite() || pixels <= 0.0 {
        return None;
    }

    let (rho, bias_0) = solve_unbiased_rho_16(record)?;
    let r0_true = (zero_lag / pixels) / (1.0 - bias_0).max(0.25);
    if !r0_true.is_finite() || r0_true <= 0.0 {
        return None;
    }

    let cov = rho.map(|corr| r0_true * corr);
    cov.iter().all(|value| value.is_finite()).then_some(cov)
}

/// Recovers the unbiased per-pixel variance from a `16x16` plane-detrended spatial AR record
/// (`[lag_0..lag_45, pixels]`).
pub(crate) fn unbiased_spatial_variance_16(record: &[f64]) -> Option<f64> {
    unbiased_spatial_autocov_16(record).map(|cov| cov[0])
}

/// Recovers the unbiased per-pixel 46-lag autocovariance `C_base` from a cell-mean-removed
/// `nl4d` record (`[lag_0..lag_45, pixels]`).
///
/// Unlike [undo_mean_removal], which leaves the `(1 - a(0))` cell-mean attenuation in lag 0,
/// this also divides the zero-lag per-pixel variance by `(1 - a(0))` so `C_base` is on the exact
/// same per-pixel variance scale as direct-diff `C_fgs` and can be added directly.
pub(crate) fn unbiased_autocov(record: &[f64]) -> Option<[f64; LAG_COUNT]> {
    if record.len() <= LAG_COUNT {
        return None;
    }

    let zero_lag = record[0];
    let pixels = record[LAG_COUNT];
    if !zero_lag.is_finite() || zero_lag <= 0.0 || !pixels.is_finite() || pixels <= 0.0 {
        return None;
    }

    let rho = solve_unbiased_rho(record)?;
    let zero_term = cell_mean_term(&rho, 0, 0);
    let r0_true = (zero_lag / pixels) / (1.0 - zero_term).max(0.25);
    if !r0_true.is_finite() || r0_true <= 0.0 {
        return None;
    }

    let cov = rho.map(|corr| r0_true * corr);
    cov.iter().all(|value| value.is_finite()).then_some(cov)
}

/// Solves AV1's 24 lag-3 weights from the summed autocovariance.
///
/// `autocov` holds the 46 lag sums and then the pixel count. Returns `None` for an empty or
/// singular system.
#[cfg(test)]
pub(crate) fn yule_walker(autocov: &[f64]) -> Option<[f64; AR_COEFFS]> {
    yule_walker_ridge(autocov, 0.0)
}

/// Solves AV1's 24 lag-3 weights with diagonal ridge loading `R(0) * (1 + ridge)`.
pub(crate) fn yule_walker_ridge(autocov: &[f64], ridge: f64) -> Option<[f64; AR_COEFFS]> {
    let pixels = autocov[LAG_COUNT];
    if pixels <= 0.0 {
        return None;
    }

    let mut matrix = vec![[0.0f64; AR_COEFFS + 1]; AR_COEFFS];
    for (row, &(row_y, row_x)) in AR_OFFSETS.iter().enumerate() {
        for (col, &(col_y, col_x)) in AR_OFFSETS.iter().enumerate() {
            let lag = lag_index(row_y - col_y, row_x - col_x);
            matrix[row][col] = autocov[lag] / pixels;
        }

        if ridge > 0.0 {
            matrix[row][row] *= 1.0 + ridge;
        }

        let target = lag_index(row_y, row_x);
        matrix[row][AR_COEFFS] = autocov[target] / pixels;
    }

    solve(matrix)
}

/// Gaussian elimination with partial pivoting on an augmented 24x25 system.
fn solve(mut matrix: Vec<[f64; AR_COEFFS + 1]>) -> Option<[f64; AR_COEFFS]> {
    for col in 0..AR_COEFFS {
        let pivot = (col..AR_COEFFS).max_by(|&first, &second| {
            let first_size = matrix[first][col].abs();
            let second_size = matrix[second][col].abs();
            first_size.total_cmp(&second_size)
        })?;
        if matrix[pivot][col].abs() < 1e-18 {
            return None;
        }

        matrix.swap(col, pivot);

        for row in col + 1..AR_COEFFS {
            let pivot_row = matrix[col];
            let factor = matrix[row][col] / pivot_row[col];
            let targets = matrix[row][col..].iter_mut();
            for (target, &source) in targets.zip(&pivot_row[col..]) {
                *target -= factor * source;
            }
        }
    }

    let mut solution = [0.0f64; AR_COEFFS];
    for row in (0..AR_COEFFS).rev() {
        let mut value = matrix[row][AR_COEFFS];
        for entry in row + 1..AR_COEFFS {
            value -= matrix[row][entry] * solution[entry];
        }

        solution[row] = value / matrix[row][row];
    }

    let finite = solution.iter().all(|value| value.is_finite());
    finite.then_some(solution)
}

/// The share of a texture's variance a flat, white floor accounts for, between 0 and 1.
///
/// White noise adds the same power at every frequency, so the floor is the lowest point of the
/// weights' [ar_spectrum]. The share is that floor over the spectrum's mean. Coarse grain has almost
/// no power at the finest frequencies, so its lowest point and share are close to 0.
pub(crate) fn floor_fraction(coeffs: &[f64; AR_COEFFS]) -> f64 {
    let mut denoms = [0.0f64; SPECTRUM_STEPS * SPECTRUM_STEPS];
    ar_denominators_into(coeffs, &mut denoms);

    let mut lowest = f64::INFINITY;
    let mut total = 0.0f64;
    for &denom in &denoms {
        let power = 1.0 / denom;
        if power < lowest {
            lowest = power;
        }
        total += power;
    }

    let mean = total / denoms.len() as f64;
    let fraction = lowest / mean;
    if !fraction.is_finite() {
        return 0.0;
    }

    fraction.clamp(0.0, 1.0)
}

fn ar_trig_lut() -> &'static [(f64, f64); SPECTRUM_STEPS] {
    static LUT: OnceLock<[(f64, f64); SPECTRUM_STEPS]> = OnceLock::new();
    LUT.get_or_init(|| {
        let step = std::f64::consts::TAU / SPECTRUM_STEPS as f64;
        std::array::from_fn(|idx| {
            let phase = idx as f64 * step;
            (phase.cos(), phase.sin())
        })
    })
}

/// Fills `out` with `|1 - H(omega)|^2` of the AR filter on a grid of [SPECTRUM_STEPS] by
/// [SPECTRUM_STEPS] frequencies, row by row, without allocating.
pub(crate) fn ar_denominators_into(
    coeffs: &[f64; AR_COEFFS],
    out: &mut [f64; SPECTRUM_STEPS * SPECTRUM_STEPS],
) {
    const MASK: i32 = (SPECTRUM_STEPS as i32) - 1;
    let lut = ar_trig_lut();

    for row in 0..SPECTRUM_STEPS {
        let row_i = row as i32;
        let row_base = row * SPECTRUM_STEPS;
        for col in 0..SPECTRUM_STEPS {
            let col_i = col as i32;
            let mut real = 1.0;
            let mut imaginary = 0.0;
            for (&(dy, dx), &coeff) in AR_OFFSETS.iter().zip(coeffs) {
                let idx = ((row_i * dy + col_i * dx) & MASK) as usize;
                let (cos, sin) = lut[idx];
                real -= coeff * cos;
                imaginary -= coeff * sin;
            }
            out[row_base + col] = real * real + imaginary * imaginary;
        }
    }
}

/// The denominator `|1 - H(omega)|^2` of the AR filter on a grid of [SPECTRUM_STEPS] by
/// [SPECTRUM_STEPS] frequencies, row by row.
pub(crate) fn ar_denominators(coeffs: &[f64; AR_COEFFS]) -> Vec<f64> {
    let mut denoms = [0.0f64; SPECTRUM_STEPS * SPECTRUM_STEPS];
    ar_denominators_into(coeffs, &mut denoms);
    denoms.to_vec()
}

/// The power of unit noise through the AR filter on a grid of [SPECTRUM_STEPS] by
/// [SPECTRUM_STEPS] frequencies, row by row.
pub(crate) fn ar_spectrum(coeffs: &[f64; AR_COEFFS]) -> Vec<f64> {
    let mut denoms = [0.0f64; SPECTRUM_STEPS * SPECTRUM_STEPS];
    ar_denominators_into(coeffs, &mut denoms);
    denoms.into_iter().map(|denom| 1.0 / denom).collect()
}

/// Rounds the weights to AV1 integers with the finest shift that keeps each in a signed byte.
///
/// AV1 allows an AR shift between 6 and 9. Weights that overflow at a shift of 6 are clamped.
#[cfg(test)]
pub(crate) fn quantise_ar(coeffs: &[f64; AR_COEFFS]) -> ([i32; AR_COEFFS], u32) {
    let shift = finest_ar_shift(coeffs);
    let quantised = quantise_at(coeffs, shift);

    (quantised, shift)
}

/// The finest AR shift between 6 and 9 at which every rounded weight fits a signed byte.
///
/// Weights that overflow at every shift give 6.
pub(crate) fn finest_ar_shift(coeffs: &[f64; AR_COEFFS]) -> u32 {
    for shift in [9u32, 8, 7] {
        let scale = (1u32 << shift) as f64;
        let fits = coeffs.iter().all(|&coeff| {
            let rounded = (coeff * scale).round() as i32;
            (-128..=127).contains(&rounded)
        });
        if fits {
            return shift;
        }
    }

    6
}

/// Rounds the weights to AV1 integers at `shift`, clamped to a signed byte.
pub(crate) fn quantise_at(coeffs: &[f64; AR_COEFFS], shift: u32) -> [i32; AR_COEFFS] {
    let scale = (1u32 << shift) as f64;

    coeffs.map(|coeff| {
        let rounded = (coeff * scale).round() as i32;
        rounded.clamp(-128, 127)
    })
}

/// Turns per-bin target sigmas into AV1 scaling points and the scaling shift.
///
/// `points` holds `(luma, sigma)` with luma in 8-bit codes and sigma in normalised units.
/// `sigma_template` is the template std in 8-bit units. AV1 allows a scaling shift between 8 and
/// 11 and a byte per scaling value, so the finest shift that fits the largest value wins and
/// values past 255 are capped.
pub(crate) fn scaling_points(points: &[(u8, f64)], sigma_template: f64) -> (Vec<(u8, u8)>, u32) {
    let peak = scaling_peak(points, sigma_template);
    let shift = finest_scaling_shift(peak);
    let scaled = scaling_points_at(points, sigma_template, shift);

    (scaled, shift)
}

/// The scaling value one sigma needs before the scaling shift.
fn raw_scaling(sigma: f64, sigma_template: f64) -> f64 {
    sigma * 255.0 / sigma_template
}

/// The largest scaling value the points need before the scaling shift, at least 0.
pub(crate) fn scaling_peak(points: &[(u8, f64)], sigma_template: f64) -> f64 {
    points
        .iter()
        .map(|&(_, sigma)| raw_scaling(sigma, sigma_template))
        .fold(0.0f64, f64::max)
}

/// The finest scaling shift between 8 and 11 at which `peak` stays within a byte.
///
/// A peak past a byte at every shift gives 8.
pub(crate) fn finest_scaling_shift(peak: f64) -> u32 {
    for shift in [11u32, 10, 9] {
        if peak * (1u32 << shift) as f64 <= 255.0 {
            return shift;
        }
    }

    8
}

/// The scaling points at `shift`, with values past 255 capped.
pub(crate) fn scaling_points_at(points: &[(u8, f64)], sigma_template: f64, shift: u32) -> Vec<(u8, u8)> {
    let factor = (1u32 << shift) as f64;

    points
        .iter()
        .map(|&(luma, sigma)| {
            let value = raw_scaling(sigma, sigma_template);
            let scaled = (value * factor).round().min(255.0) as u8;
            (luma, scaled)
        })
        .collect()
}
