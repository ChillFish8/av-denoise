use crate::helpers::{fsqrt, read_unchecked, sync_cube, write_unchecked};

/// Threads per 64-lane IC-GN workgroup (`8 x 8` or `64 x 1`).
pub(crate) const IC_THREADS: usize = 64;

/// Shared reduction scratch length for fused 3-component 64-lane reductions (`3 * 64`).
pub(crate) const IC_RED_LEN: usize = IC_THREADS * 3;

/// Workgroup sum reduction over 64 threads using shared memory (subgroup-size independent).
#[inline(always)]
pub(crate) fn reduce_sum_64_x1(local_idx: u32, value: f32, scratch: &mut [f32; IC_RED_LEN]) -> f32 {
    write_unchecked(scratch, local_idx, value);
    sync_cube();

    let mut stride = 32_u32;
    while stride > 0 {
        if local_idx < stride {
            let sum = read_unchecked(scratch, local_idx) + read_unchecked(scratch, local_idx + stride);
            write_unchecked(scratch, local_idx, sum);
        }
        sync_cube();
        stride >>= 1;
    }

    let total = read_unchecked(scratch, 0);
    sync_cube();

    total
}

/// Fused 2-component workgroup sum reduction over 64 threads with identical per-component tree order.
#[inline(always)]
pub(crate) fn reduce_sum_64_x2(
    local_idx: u32,
    v0: f32,
    v1: f32,
    scratch: &mut [f32; IC_RED_LEN],
) -> (f32, f32) {
    let base1 = IC_THREADS as u32;
    write_unchecked(scratch, local_idx, v0);
    write_unchecked(scratch, base1 + local_idx, v1);
    sync_cube();

    let mut stride = 32_u32;
    while stride > 0 {
        if local_idx < stride {
            let sum0 = read_unchecked(scratch, local_idx) + read_unchecked(scratch, local_idx + stride);
            let sum1 = read_unchecked(scratch, base1 + local_idx)
                + read_unchecked(scratch, base1 + local_idx + stride);
            write_unchecked(scratch, local_idx, sum0);
            write_unchecked(scratch, base1 + local_idx, sum1);
        }
        sync_cube();
        stride >>= 1;
    }

    let total0 = read_unchecked(scratch, 0);
    let total1 = read_unchecked(scratch, base1);
    sync_cube();

    (total0, total1)
}

/// Fused 3-component workgroup sum reduction over 64 threads with identical per-component tree order.
#[inline(always)]
pub(crate) fn reduce_sum_64_x3(
    local_idx: u32,
    v0: f32,
    v1: f32,
    v2: f32,
    scratch: &mut [f32; IC_RED_LEN],
) -> (f32, f32, f32) {
    let base1 = IC_THREADS as u32;
    let base2 = (IC_THREADS * 2) as u32;
    write_unchecked(scratch, local_idx, v0);
    write_unchecked(scratch, base1 + local_idx, v1);
    write_unchecked(scratch, base2 + local_idx, v2);
    sync_cube();

    let mut stride = 32_u32;
    while stride > 0 {
        if local_idx < stride {
            let sum0 = read_unchecked(scratch, local_idx) + read_unchecked(scratch, local_idx + stride);
            let sum1 = read_unchecked(scratch, base1 + local_idx)
                + read_unchecked(scratch, base1 + local_idx + stride);
            let sum2 = read_unchecked(scratch, base2 + local_idx)
                + read_unchecked(scratch, base2 + local_idx + stride);
            write_unchecked(scratch, local_idx, sum0);
            write_unchecked(scratch, base1 + local_idx, sum1);
            write_unchecked(scratch, base2 + local_idx, sum2);
        }
        sync_cube();
        stride >>= 1;
    }

    let total0 = read_unchecked(scratch, 0);
    let total1 = read_unchecked(scratch, base1);
    let total2 = read_unchecked(scratch, base2);
    sync_cube();

    (total0, total1, total2)
}

/// Computes the unit principal eigenvector of a 2x2 symmetric Hessian matrix.
#[inline(always)]
pub(crate) fn principal_eigenvector_2x2(h00: f32, h01: f32, h11: f32, l_max: f32) -> (f32, f32) {
    if h00 >= h11 {
        let vx = l_max - h11;
        let vy = h01;
        let norm = fsqrt(vx * vx + vy * vy);
        if norm > 1.0e-7 {
            return (vx / norm, vy / norm);
        }

        return (1.0, 0.0);
    }

    let vx = h01;
    let vy = l_max - h00;
    let norm = fsqrt(vx * vx + vy * vy);
    if norm > 1.0e-7 {
        return (vx / norm, vy / norm);
    }

    (0.0, 1.0)
}

/// Solves one regularized inverse-compositional update step `(dvx, dvy)`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a scalar Hessian entry, eigenvector, or right-hand-side component"
)]
#[inline(always)]
pub(crate) fn solve_ic_step(
    h00: f32,
    h01: f32,
    h11: f32,
    reg: f32,
    l_max: f32,
    is_1d: bool,
    eig_x: f32,
    eig_y: f32,
    rhs_x: f32,
    rhs_y: f32,
) -> (f32, f32) {
    if l_max <= 1.0e-7 {
        return (0.0, 0.0);
    }

    if is_1d {
        let proj = -(rhs_x * eig_x + rhs_y * eig_y) / (l_max + reg);
        return (proj * eig_x, proj * eig_y);
    }

    let a00 = h00 + reg;
    let a11 = h11 + reg;
    let det = a00 * a11 - h01 * h01;
    if det <= 1.0e-12 {
        return (0.0, 0.0);
    }

    let inv_det = 1.0 / det;
    (
        -(a11 * rhs_x - h01 * rhs_y) * inv_det,
        -(-h01 * rhs_x + a00 * rhs_y) * inv_det,
    )
}
