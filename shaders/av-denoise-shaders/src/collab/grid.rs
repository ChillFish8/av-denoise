use core::f32::consts::FRAC_1_SQRT_2;

use super::PATCH_SIZE;
use crate::helpers::unroll;

/// One forward Haar level over 2 values of `vals`, spaced `STRIDE` apart from `START`.
#[inline(always)]
fn haar_strided_level_fwd_2<const START: u32, const STRIDE: u32>(vals: &mut [f32; 8]) {
    let first = vals[START as usize];
    let second = vals[(START + STRIDE) as usize];
    vals[START as usize] = (first + second) * FRAC_1_SQRT_2;
    vals[(START + STRIDE) as usize] = (first - second) * FRAC_1_SQRT_2;
}

/// One forward Haar level over 4 values of `vals`, spaced `STRIDE` apart from `START`.
#[inline(always)]
fn haar_strided_level_fwd_4<const START: u32, const STRIDE: u32>(vals: &mut [f32; 8]) {
    let v0 = vals[START as usize];
    let v1 = vals[(START + STRIDE) as usize];
    let v2 = vals[(START + 2 * STRIDE) as usize];
    let v3 = vals[(START + 3 * STRIDE) as usize];
    vals[START as usize] = (v0 + v1) * FRAC_1_SQRT_2;
    vals[(START + STRIDE) as usize] = (v2 + v3) * FRAC_1_SQRT_2;
    vals[(START + 2 * STRIDE) as usize] = (v0 - v1) * FRAC_1_SQRT_2;
    vals[(START + 3 * STRIDE) as usize] = (v2 - v3) * FRAC_1_SQRT_2;
}

/// One inverse Haar level over 2 values of `vals`, spaced `STRIDE` apart from `START`.
#[inline(always)]
fn haar_strided_level_inv_2<const START: u32, const STRIDE: u32>(vals: &mut [f32; 8]) {
    let low = vals[START as usize];
    let high = vals[(START + STRIDE) as usize];
    vals[START as usize] = (low + high) * FRAC_1_SQRT_2;
    vals[(START + STRIDE) as usize] = (low - high) * FRAC_1_SQRT_2;
}

/// One inverse Haar level over 4 values of `vals`, spaced `STRIDE` apart from `START`.
#[inline(always)]
fn haar_strided_level_inv_4<const START: u32, const STRIDE: u32>(vals: &mut [f32; 8]) {
    let low0 = vals[START as usize];
    let low1 = vals[(START + STRIDE) as usize];
    let high0 = vals[(START + 2 * STRIDE) as usize];
    let high1 = vals[(START + 3 * STRIDE) as usize];
    vals[START as usize] = (low0 + high0) * FRAC_1_SQRT_2;
    vals[(START + STRIDE) as usize] = (low0 - high0) * FRAC_1_SQRT_2;
    vals[(START + 2 * STRIDE) as usize] = (low1 + high1) * FRAC_1_SQRT_2;
    vals[(START + 3 * STRIDE) as usize] = (low1 - high1) * FRAC_1_SQRT_2;
}

/// Forward dyadic Haar over `LEN` values of `vals`, spaced `STRIDE` apart from `START`.
#[inline(always)]
fn strided_fwd<const START: u32, const STRIDE: u32, const LEN: u32>(vals: &mut [f32; 8]) {
    if LEN == 4 {
        haar_strided_level_fwd_4::<START, STRIDE>(vals);
        haar_strided_level_fwd_2::<START, STRIDE>(vals);
    } else if LEN == 2 {
        haar_strided_level_fwd_2::<START, STRIDE>(vals);
    }
}

/// Inverse dyadic Haar over `LEN` values of `vals`, spaced `STRIDE` apart from `START`.
#[inline(always)]
fn strided_inv<const START: u32, const STRIDE: u32, const LEN: u32>(vals: &mut [f32; 8]) {
    if LEN == 4 {
        haar_strided_level_inv_2::<START, STRIDE>(vals);
        haar_strided_level_inv_4::<START, STRIDE>(vals);
    } else if LEN == 2 {
        haar_strided_level_inv_2::<START, STRIDE>(vals);
    }
}

/// The separable time-by-volume Haar over a group of `8 / GRID` volumes.
///
/// Member `s * GRID + t` is frame `t` of volume `s`. `GRID` must be 2 or 4.
#[inline(always)]
pub fn grid_fwd<const GRID: u32>(stack: &mut [f32; 64]) {
    unroll!(POS in 0..8 => {
        let mut vals = [0.0_f32; 8];
        unroll!(M in 0..8 => {
            vals[M as usize] = stack[(M * PATCH_SIZE + POS) as usize];
        });

        if GRID == 2 {
            strided_fwd::<0, 1, 2>(&mut vals);
            strided_fwd::<2, 1, 2>(&mut vals);
            strided_fwd::<4, 1, 2>(&mut vals);
            strided_fwd::<6, 1, 2>(&mut vals);
            strided_fwd::<0, 2, 4>(&mut vals);
            strided_fwd::<1, 2, 4>(&mut vals);
        } else if GRID == 4 {
            strided_fwd::<0, 1, 4>(&mut vals);
            strided_fwd::<4, 1, 4>(&mut vals);
            strided_fwd::<0, 4, 2>(&mut vals);
            strided_fwd::<1, 4, 2>(&mut vals);
            strided_fwd::<2, 4, 2>(&mut vals);
            strided_fwd::<3, 4, 2>(&mut vals);
        }

        unroll!(M in 0..8 => {
            stack[(M * PATCH_SIZE + POS) as usize] = vals[M as usize];
        });
    });
}

/// The inverse of [grid_fwd].
#[inline(always)]
pub fn grid_inv<const GRID: u32>(stack: &mut [f32; 64]) {
    unroll!(POS in 0..8 => {
        let mut vals = [0.0_f32; 8];
        unroll!(M in 0..8 => {
            vals[M as usize] = stack[(M * PATCH_SIZE + POS) as usize];
        });

        if GRID == 2 {
            strided_inv::<0, 2, 4>(&mut vals);
            strided_inv::<1, 2, 4>(&mut vals);
            strided_inv::<0, 1, 2>(&mut vals);
            strided_inv::<2, 1, 2>(&mut vals);
            strided_inv::<4, 1, 2>(&mut vals);
            strided_inv::<6, 1, 2>(&mut vals);
        } else if GRID == 4 {
            strided_inv::<0, 4, 2>(&mut vals);
            strided_inv::<1, 4, 2>(&mut vals);
            strided_inv::<2, 4, 2>(&mut vals);
            strided_inv::<3, 4, 2>(&mut vals);
            strided_inv::<0, 1, 4>(&mut vals);
            strided_inv::<4, 1, 4>(&mut vals);
        }

        unroll!(M in 0..8 => {
            stack[(M * PATCH_SIZE + POS) as usize] = vals[M as usize];
        });
    });
}
