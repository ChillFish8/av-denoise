use crate::helpers::{ffma, unroll};

/// The orthonormal 8-point DCT-II basis, entry `row * 8 + col`.
///
/// Entry `(row, col)` is `c_row * cos(PI * (2 * col + 1) * row / 16)`, with `c_0 = 1 / sqrt(8)` and
/// `c_row = 0.5` otherwise, worked out in `f64` and rounded to `f32`.
#[rustfmt::skip]
pub const DCT8_BASIS: [f32; 64] = [
    0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338,
    0.49039263, 0.4157348, 0.27778512, 0.09754516, -0.09754516, -0.27778512, -0.4157348, -0.49039263,
    0.46193975, 0.19134171, -0.19134171, -0.46193975, -0.46193975, -0.19134171, 0.19134171, 0.46193975,
    0.4157348, -0.09754516, -0.49039263, -0.27778512, 0.27778512, 0.49039263, 0.09754516, -0.4157348,
    0.35355338, -0.35355338, -0.35355338, 0.35355338, 0.35355338, -0.35355338, -0.35355338, 0.35355338,
    0.27778512, -0.49039263, 0.09754516, 0.4157348, -0.4157348, -0.09754516, 0.49039263, -0.27778512,
    0.19134171, -0.46193975, 0.46193975, -0.19134171, -0.19134171, 0.46193975, -0.46193975, 0.19134171,
    0.09754516, -0.27778512, 0.4157348, -0.49039263, 0.49039263, -0.4157348, 0.27778512, -0.09754516,
];

/// Runs a forward 8-point DCT over a line one lane holds in registers.
///
/// `line` holds 8 values on entry and 8 coefficients on return. Even basis rows are symmetric and
/// odd rows antisymmetric, so the even coefficients come from the sums of mirrored values and the
/// odd ones from their differences. Each tap is one fused multiply add.
#[inline(always)]
pub fn dct8_reg_fwd(line: &mut [f32; 8]) {
    let mut pair_sums = [0.0_f32; 4];
    let mut pair_diffs = [0.0_f32; 4];

    unroll!(K in 0..4 => {
        let low = line[K as usize];
        let high = line[(7 - K) as usize];
        pair_sums[K as usize] = low + high;
        pair_diffs[K as usize] = low - high;
    });

    unroll!(M in 0..4 => {
        const EVEN_ROW: u32 = 2 * M;
        const ODD_ROW: u32 = 2 * M + 1;

        let mut even_sum = 0.0_f32;
        let mut odd_sum = 0.0_f32;
        unroll!(K in 0..4 => {
            const EVEN_TAP: f32 = DCT8_BASIS[(EVEN_ROW * 8 + K) as usize];
            const ODD_TAP: f32 = DCT8_BASIS[(ODD_ROW * 8 + K) as usize];
            even_sum = ffma(pair_sums[K as usize], EVEN_TAP, even_sum);
            odd_sum = ffma(pair_diffs[K as usize], ODD_TAP, odd_sum);
        });

        line[EVEN_ROW as usize] = even_sum;
        line[ODD_ROW as usize] = odd_sum;
    });
}

/// Runs the inverse of [dct8_reg_fwd] over a line one lane holds in registers.
///
/// Each mirrored pair of outputs shares one sum over the even coefficients and one over the odd
/// ones, and takes their sum and difference.
#[inline(always)]
pub fn dct8_reg_inv(line: &mut [f32; 8]) {
    let snapshot = *line;

    unroll!(K in 0..4 => {
        let mut even_sum = 0.0_f32;
        let mut odd_sum = 0.0_f32;
        unroll!(M in 0..4 => {
            const EVEN_ROW: u32 = 2 * M;
            const ODD_ROW: u32 = 2 * M + 1;
            const EVEN_TAP: f32 = DCT8_BASIS[(EVEN_ROW * 8 + K) as usize];
            const ODD_TAP: f32 = DCT8_BASIS[(ODD_ROW * 8 + K) as usize];
            even_sum = ffma(snapshot[EVEN_ROW as usize], EVEN_TAP, even_sum);
            odd_sum = ffma(snapshot[ODD_ROW as usize], ODD_TAP, odd_sum);
        });

        line[K as usize] = even_sum + odd_sum;
        line[(7 - K) as usize] = even_sum - odd_sum;
    });
}
