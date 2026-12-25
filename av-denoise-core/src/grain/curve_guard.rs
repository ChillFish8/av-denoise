use super::consts::CURVE_KNOTS;
#[cfg(test)]
use super::segment::{curve_median, slice_median};

/// Minimum boundary-to-adjacent log-sigma jump before the lever-arm guard engages (`1.5x`).
const LEVER_MIN_LOG_RATIO: f64 = 0.405_465_108_108_164_4; // 1.5_f64.ln()

/// Boundary-to-adjacent log-sigma jump at which the edge ramp reaches 1.0 (`2.0x`).
const LEVER_FULL_LOG_RATIO: f64 = core::f64::consts::LN_2; // 2.0_f64.ln()

/// Local-extremum protrusion `ln(k_adj / k_mid)` (signed with `d_edge`) at which the protrusion
/// ramp reaches 1.0 (`1.15x`), eliminating any jump discontinuity at `k_adj == k_mid`.
const LEVER_FULL_PROTRUSION: f64 = 0.139_761_942_375_158_63; // 1.15_f64.ln()

/// C1-continuous cubic Hermite smoothstep mapping `x` from `edge0..=edge1` into `0.0..=1.0`.
fn smoothstep(x: f64, edge0: f64, edge1: f64) -> f64 {
    let unit = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    unit * unit * (3.0 - 2.0 * unit)
}

/// Guards one boundary pair `(edge, adj)` against an unsupported lever-arm dipole anchored at
/// `mid` and `frame_log`.
fn guard_boundary(
    curve: &mut [f64; CURVE_KNOTS],
    edge: usize,
    adj: usize,
    mid: usize,
    frame_log: Option<f64>,
) {
    let k_edge = curve[edge];
    let k_adj = curve[adj];
    let k_mid = curve[mid];
    if !k_edge.is_finite()
        || !k_adj.is_finite()
        || !k_mid.is_finite()
        || k_edge <= 0.0
        || k_adj <= 0.0
        || k_mid <= 0.0
    {
        return;
    }

    let l_edge = k_edge.ln();
    let l_adj = k_adj.ln();
    let l_mid = k_mid.ln();
    let d_edge = l_adj - l_edge;
    let d_mid = l_adj - l_mid;
    let protrusion = d_mid * d_edge.signum();

    let alpha = smoothstep(d_edge.abs(), LEVER_MIN_LOG_RATIO, LEVER_FULL_LOG_RATIO)
        * smoothstep(protrusion, 0.0, LEVER_FULL_PROTRUSION);
    if alpha == 0.0 {
        return;
    }

    let l_fulc = 0.5 * (l_edge + l_adj);
    let target = match frame_log {
        Some(l_f) => l_fulc.clamp(l_f.min(l_mid), l_f.max(l_mid)),
        None => l_mid,
    };

    curve[edge] = ((1.0 - alpha) * l_edge + alpha * target).exp();
    curve[adj] = ((1.0 - alpha) * l_adj + alpha * target).exp();
}

/// Guards a 5-knot sigma curve `[k0, k1, k2, k3, k4]` against unsupported boundary lever-arm
/// sawtooth spikes at `(k0, k1)` and `(k4, k3)`, anchored against `k2` and `frame_sigma`.
///
/// Strictly a C1-continuous no-op on flat, monotonic, midtone-peaked, or gently varying curves.
pub(crate) fn guard_leveraged_curve(
    mut curve: [f64; CURVE_KNOTS],
    frame_sigma: Option<f64>,
) -> [f64; CURVE_KNOTS] {
    let frame_log = frame_sigma
        .filter(|sigma| sigma.is_finite() && *sigma > 0.0)
        .map(f64::ln);
    guard_boundary(&mut curve, 0, 1, 2, frame_log);
    guard_boundary(&mut curve, 4, 3, 2, frame_log);
    curve
}

/// Computes the per-knot median of `curves` and applies [guard_leveraged_curve] anchored by the
/// median of `sigmas`.
#[cfg(test)]
pub(crate) fn guarded_curve_median(
    curves: &[[f64; CURVE_KNOTS]],
    sigmas: &[f64],
) -> Option<[f64; CURVE_KNOTS]> {
    curve_median(curves).map(|curve| guard_leveraged_curve(curve, slice_median(sigmas)))
}
