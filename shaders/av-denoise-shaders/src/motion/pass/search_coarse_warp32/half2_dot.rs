use super::{
    BLOCK_SIDE,
    SAMPLE_F32_STRIDE,
    SAMPLE_F32_WORDS,
    SAMPLE_H2_STRIDE,
    SAMPLE_H2_WORDS,
    Warp32Scratch,
    compute_weight,
    sum_planes_w32,
};
use crate::helpers::{
    fadd_unfused,
    ffma,
    fmax,
    half2_from_bits,
    half2_to_f32x2,
    plane_sum,
    read_unchecked,
    sync_cube,
    unroll,
    write_unchecked,
};
#[cfg(target_arch = "spirv")]
use crate::helpers::pack_f16x2;
use crate::motion::pass::common::{PenaltyInputs, SubgroupInfo, clamp_position};
use crate::motion::pass::search::SAMPLE_PIXELS;

/// Packs two `f32` samples into one bitcast `f32` word holding two `f16` lanes.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(super) fn pack_f16_word(lo: f32, hi: f32) -> f32 {
    let pair = pack_f16x2(lo as f16, hi as f16);
    let mut result = 0.0_f32;
    unsafe {
        core::arch::asm!(
            "%vec = OpLoad _ {pair}",
            "%word = OpBitcast typeof*{result} %vec",
            "OpStore {result} %word",
            pair = in(reg) &pair,
            result = in(reg) &mut result,
        );
    }

    result
}

/// Packs two `f32` samples into one bitcast `f32` word holding two `f16` lanes.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(super) fn pack_f16_word(lo: f32, hi: f32) -> f32 {
    let lo_bits = (lo as f16).to_bits() as u32;
    let hi_bits = (hi as f16).to_bits() as u32;
    f32::from_bits(lo_bits | (hi_bits << 16))
}

/// Unpacks one bitcast `f32` word holding two `f16` lanes into `(lo, hi)` `f32` values.
#[inline(always)]
pub(super) fn unpack_f16_word(word: f32) -> (f32, f32) {
    let pair = half2_from_bits(word.to_bits());
    half2_to_f32x2(pair)
}

/// Updates a 5-wide sliding window dot product with one column `(t_new, sample)`.
#[inline(always)]
fn step_dot_5(t_new: f32, sample: f32, win: &mut [f32; 4], dot: &mut [f32; 5]) {
    unroll!(J in 0..4 => {
        dot[J as usize] = ffma(win[J as usize], sample, dot[J as usize]);
    });
    dot[4] = ffma(t_new, sample, dot[4]);
    win[0] = win[1];
    win[1] = win[2];
    win[2] = win[3];
    win[3] = t_new;
}

/// Updates a 10-wide sliding window dot product with one column `(t_new, sample)`.
#[inline(always)]
fn step_dot_10(t_new: f32, sample: f32, win: &mut [f32; 9], dot: &mut [f32; 10]) {
    unroll!(J in 0..9 => {
        dot[J as usize] = ffma(win[J as usize], sample, dot[J as usize]);
    });
    dot[9] = ffma(t_new, sample, dot[9]);
    unroll!(J in 0..8 => {
        win[J as usize] = win[(J + 1) as usize];
    });
    win[8] = t_new;
}

/// Computes 5 horizontal centered dot-product SSDs from odd-padded `Half2` shared arrays.
#[inline(always)]
pub(super) fn tile_ssd_dot_half2_5<const TILE_H2_STRIDE: u32, const TILE_H2_WORDS: usize>(
    samples: &[f32; SAMPLE_H2_WORDS],
    tile: &[f32; TILE_H2_WORDS],
    kx: u32,
    ky: u32,
    energy_h2: f32,
    loop_base: u32,
) -> [f32; 5] {
    let end_row = loop_base + BLOCK_SIDE;
    let odd_kx = (kx & 1) != 0;
    let mut dot = [0.0_f32; 5];
    let mut m2_edge = [0.0_f32; 5];
    let mut mid = 0.0_f32;
    let mut row = loop_base;
    let mut sample_row = 0_u32;
    let mut tile_pair = ky * TILE_H2_STRIDE + (kx >> 1);

    loop {
        if !odd_kx {
            let w01 = read_unchecked(tile, tile_pair);
            let w23 = read_unchecked(tile, tile_pair + 1);
            let (t0, t1) = unpack_f16_word(w01);
            let (t2, t3) = unpack_f16_word(w23);
            let mut win = [t0, t1, t2, t3];

            let mut left_sq = 0.0_f32;
            unroll!(REV in 0..4 => {
                let idx = (3 - REV) as usize;
                let val = win[idx];
                left_sq = ffma(val, val, left_sq);
                m2_edge[idx] += left_sq;
            });

            let mut pair = 0_u32;
            loop {
                let s_word = read_unchecked(samples, sample_row + pair);
                let t_word = read_unchecked(tile, tile_pair + 2 + pair);
                let (s0, s1) = unpack_f16_word(s_word);
                let (ta, tb) = unpack_f16_word(t_word);

                step_dot_5(ta, s0, &mut win, &mut dot);
                mid = ffma(ta, ta, mid);
                step_dot_5(tb, s1, &mut win, &mut dot);
                mid = ffma(tb, tb, mid);

                pair += 1;
                if pair >= 14 {
                    break;
                }
            }

            let mut right_sq = 0.0_f32;
            unroll!(RPAIR in 0..2 => {
                let s_word = read_unchecked(samples, sample_row + 14 + RPAIR);
                let t_word = read_unchecked(tile, tile_pair + 16 + RPAIR);
                let (s0, s1) = unpack_f16_word(s_word);
                let (ta, tb) = unpack_f16_word(t_word);

                step_dot_5(ta, s0, &mut win, &mut dot);
                right_sq = ffma(ta, ta, right_sq);
                m2_edge[(RPAIR * 2 + 1) as usize] += right_sq;

                step_dot_5(tb, s1, &mut win, &mut dot);
                right_sq = ffma(tb, tb, right_sq);
                m2_edge[(RPAIR * 2 + 2) as usize] += right_sq;
            });
        } else {
            let w0 = read_unchecked(tile, tile_pair);
            let w1 = read_unchecked(tile, tile_pair + 1);
            let w2 = read_unchecked(tile, tile_pair + 2);
            let (_, t0) = unpack_f16_word(w0);
            let (t1, t2) = unpack_f16_word(w1);
            let (t3, mut carry) = unpack_f16_word(w2);
            let mut win = [t0, t1, t2, t3];

            let mut left_sq = 0.0_f32;
            unroll!(REV in 0..4 => {
                let idx = (3 - REV) as usize;
                let val = win[idx];
                left_sq = ffma(val, val, left_sq);
                m2_edge[idx] += left_sq;
            });

            let mut pair = 0_u32;
            loop {
                let s_word = read_unchecked(samples, sample_row + pair);
                let t_word = read_unchecked(tile, tile_pair + 3 + pair);
                let (s0, s1) = unpack_f16_word(s_word);
                let (next_lo, next_hi) = unpack_f16_word(t_word);

                step_dot_5(carry, s0, &mut win, &mut dot);
                mid = ffma(carry, carry, mid);
                step_dot_5(next_lo, s1, &mut win, &mut dot);
                mid = ffma(next_lo, next_lo, mid);
                carry = next_hi;

                pair += 1;
                if pair >= 14 {
                    break;
                }
            }

            let mut right_sq = 0.0_f32;
            let s_word14 = read_unchecked(samples, sample_row + 14);
            let t_word17 = read_unchecked(tile, tile_pair + 17);
            let (s0_a, s1_a) = unpack_f16_word(s_word14);
            let (next_lo_a, next_hi_a) = unpack_f16_word(t_word17);

            step_dot_5(carry, s0_a, &mut win, &mut dot);
            right_sq = ffma(carry, carry, right_sq);
            m2_edge[1] += right_sq;

            step_dot_5(next_lo_a, s1_a, &mut win, &mut dot);
            right_sq = ffma(next_lo_a, next_lo_a, right_sq);
            m2_edge[2] += right_sq;

            let s_word15 = read_unchecked(samples, sample_row + 15);
            let t_word18 = read_unchecked(tile, tile_pair + 18);
            let (s0_b, s1_b) = unpack_f16_word(s_word15);
            let (last_lo, _) = unpack_f16_word(t_word18);

            step_dot_5(next_hi_a, s0_b, &mut win, &mut dot);
            right_sq = ffma(next_hi_a, next_hi_a, right_sq);
            m2_edge[3] += right_sq;

            step_dot_5(last_lo, s1_b, &mut win, &mut dot);
            right_sq = ffma(last_lo, last_lo, right_sq);
            m2_edge[4] += right_sq;
        }

        sample_row += SAMPLE_H2_STRIDE;
        tile_pair += TILE_H2_STRIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }

    let base_energy = energy_h2 + mid;
    let mut ssds = [0.0_f32; 5];
    unroll!(K in 0..5 => {
        let raw = ffma(-2.0, dot[K as usize], base_energy + m2_edge[K as usize]);
        ssds[K as usize] = fmax(raw, 0.0);
    });

    ssds
}

/// Computes 10 horizontal centered dot-product SSDs from odd-padded `Half2` shared arrays.
#[inline(always)]
pub(super) fn tile_ssd_dot_half2_10<const TILE_H2_STRIDE: u32, const TILE_H2_WORDS: usize>(
    samples: &[f32; SAMPLE_H2_WORDS],
    tile: &[f32; TILE_H2_WORDS],
    kx: u32,
    ky: u32,
    energy_h2: f32,
    loop_base: u32,
) -> [f32; 10] {
    let end_row = loop_base + BLOCK_SIDE;
    let odd_kx = (kx & 1) != 0;
    let mut dot = [0.0_f32; 10];
    let mut m2_edge = [0.0_f32; 10];
    let mut mid = 0.0_f32;
    let mut row = loop_base;
    let mut sample_row = 0_u32;
    let mut tile_pair = ky * TILE_H2_STRIDE + (kx >> 1);

    loop {
        if !odd_kx {
            let w0 = read_unchecked(tile, tile_pair);
            let w1 = read_unchecked(tile, tile_pair + 1);
            let w2 = read_unchecked(tile, tile_pair + 2);
            let w3 = read_unchecked(tile, tile_pair + 3);
            let w4 = read_unchecked(tile, tile_pair + 4);
            let (t0, t1) = unpack_f16_word(w0);
            let (t2, t3) = unpack_f16_word(w1);
            let (t4, t5) = unpack_f16_word(w2);
            let (t6, t7) = unpack_f16_word(w3);
            let (t8, mut carry) = unpack_f16_word(w4);
            let mut win = [t0, t1, t2, t3, t4, t5, t6, t7, t8];

            let mut left_sq = 0.0_f32;
            unroll!(REV in 0..9 => {
                let idx = (8 - REV) as usize;
                let val = win[idx];
                left_sq = ffma(val, val, left_sq);
                m2_edge[idx] += left_sq;
            });

            let mut pair = 0_u32;
            loop {
                let s_word = read_unchecked(samples, sample_row + pair);
                let t_word = read_unchecked(tile, tile_pair + 5 + pair);
                let (s0, s1) = unpack_f16_word(s_word);
                let (next_lo, next_hi) = unpack_f16_word(t_word);

                step_dot_10(carry, s0, &mut win, &mut dot);
                mid = ffma(carry, carry, mid);
                step_dot_10(next_lo, s1, &mut win, &mut dot);
                mid = ffma(next_lo, next_lo, mid);
                carry = next_hi;

                pair += 1;
                if pair >= 11 {
                    break;
                }
            }

            let mut right_sq = 0.0_f32;
            let s_trans = read_unchecked(samples, sample_row + 11);
            let t_trans = read_unchecked(tile, tile_pair + 16);
            let (s0_t, s1_t) = unpack_f16_word(s_trans);
            let (next_lo_t, next_hi_t) = unpack_f16_word(t_trans);

            step_dot_10(carry, s0_t, &mut win, &mut dot);
            mid = ffma(carry, carry, mid);
            step_dot_10(next_lo_t, s1_t, &mut win, &mut dot);
            right_sq = ffma(next_lo_t, next_lo_t, right_sq);
            m2_edge[1] += right_sq;
            carry = next_hi_t;

            unroll!(RPAIR in 0..3 => {
                let s_word = read_unchecked(samples, sample_row + 12 + RPAIR);
                let t_word = read_unchecked(tile, tile_pair + 17 + RPAIR);
                let (s0, s1) = unpack_f16_word(s_word);
                let (next_lo, next_hi) = unpack_f16_word(t_word);

                step_dot_10(carry, s0, &mut win, &mut dot);
                right_sq = ffma(carry, carry, right_sq);
                m2_edge[(RPAIR * 2 + 2) as usize] += right_sq;

                step_dot_10(next_lo, s1, &mut win, &mut dot);
                right_sq = ffma(next_lo, next_lo, right_sq);
                m2_edge[(RPAIR * 2 + 3) as usize] += right_sq;

                carry = next_hi;
            });

            let s_last = read_unchecked(samples, sample_row + 15);
            let t_last = read_unchecked(tile, tile_pair + 20);
            let (s0_last, s1_last) = unpack_f16_word(s_last);
            let (last_lo, _) = unpack_f16_word(t_last);

            step_dot_10(carry, s0_last, &mut win, &mut dot);
            right_sq = ffma(carry, carry, right_sq);
            m2_edge[8] += right_sq;

            step_dot_10(last_lo, s1_last, &mut win, &mut dot);
            right_sq = ffma(last_lo, last_lo, right_sq);
            m2_edge[9] += right_sq;
        } else {
            let w0 = read_unchecked(tile, tile_pair);
            let w1 = read_unchecked(tile, tile_pair + 1);
            let w2 = read_unchecked(tile, tile_pair + 2);
            let w3 = read_unchecked(tile, tile_pair + 3);
            let w4 = read_unchecked(tile, tile_pair + 4);
            let (_, t0) = unpack_f16_word(w0);
            let (t1, t2) = unpack_f16_word(w1);
            let (t3, t4) = unpack_f16_word(w2);
            let (t5, t6) = unpack_f16_word(w3);
            let (t7, t8) = unpack_f16_word(w4);
            let mut win = [t0, t1, t2, t3, t4, t5, t6, t7, t8];

            let mut left_sq = 0.0_f32;
            unroll!(REV in 0..9 => {
                let idx = (8 - REV) as usize;
                let val = win[idx];
                left_sq = ffma(val, val, left_sq);
                m2_edge[idx] += left_sq;
            });

            let mut pair = 0_u32;
            loop {
                let s_word = read_unchecked(samples, sample_row + pair);
                let t_word = read_unchecked(tile, tile_pair + 5 + pair);
                let (s0, s1) = unpack_f16_word(s_word);
                let (ta, tb) = unpack_f16_word(t_word);

                step_dot_10(ta, s0, &mut win, &mut dot);
                mid = ffma(ta, ta, mid);
                step_dot_10(tb, s1, &mut win, &mut dot);
                mid = ffma(tb, tb, mid);

                pair += 1;
                if pair >= 11 {
                    break;
                }
            }

            let mut right_sq = 0.0_f32;
            let s_trans = read_unchecked(samples, sample_row + 11);
            let t_trans = read_unchecked(tile, tile_pair + 16);
            let (s0_t, s1_t) = unpack_f16_word(s_trans);
            let (ta_t, tb_t) = unpack_f16_word(t_trans);

            step_dot_10(ta_t, s0_t, &mut win, &mut dot);
            mid = ffma(ta_t, ta_t, mid);
            step_dot_10(tb_t, s1_t, &mut win, &mut dot);
            right_sq = ffma(tb_t, tb_t, right_sq);
            m2_edge[1] += right_sq;

            unroll!(RPAIR in 0..4 => {
                let s_word = read_unchecked(samples, sample_row + 12 + RPAIR);
                let t_word = read_unchecked(tile, tile_pair + 17 + RPAIR);
                let (s0, s1) = unpack_f16_word(s_word);
                let (ta, tb) = unpack_f16_word(t_word);

                step_dot_10(ta, s0, &mut win, &mut dot);
                right_sq = ffma(ta, ta, right_sq);
                m2_edge[(RPAIR * 2 + 2) as usize] += right_sq;

                step_dot_10(tb, s1, &mut win, &mut dot);
                right_sq = ffma(tb, tb, right_sq);
                m2_edge[(RPAIR * 2 + 3) as usize] += right_sq;
            });
        }

        sample_row += SAMPLE_H2_STRIDE;
        tile_pair += TILE_H2_STRIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }

    let base_energy = energy_h2 + mid;
    let mut ssds = [0.0_f32; 10];
    unroll!(K in 0..10 => {
        let raw = ffma(-2.0, dot[K as usize], base_energy + m2_edge[K as usize]);
        ssds[K as usize] = fmax(raw, 0.0);
    });

    ssds
}

/// Computes `row_count` rows of a single-candidate `Half2` SSD starting at `start_row`.
#[inline(always)]
fn tile_ssd_rows_half2<const TILE_H2_STRIDE: u32, const TILE_H2_WORDS: usize, const ROWS: u32>(
    samples: &[f32; SAMPLE_H2_WORDS],
    tile: &[f32; TILE_H2_WORDS],
    kx: u32,
    ky: u32,
    start_row: u32,
    loop_base: u32,
) -> f32 {
    let end_row = loop_base + ROWS;
    let odd_kx = (kx & 1) != 0;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut sample_row = start_row * SAMPLE_H2_STRIDE;
    let mut tile_pair = (ky + start_row) * TILE_H2_STRIDE + (kx >> 1);

    loop {
        if !odd_kx {
            let mut pair = 0_u32;
            loop {
                let s_word = read_unchecked(samples, sample_row + pair);
                let t_word = read_unchecked(tile, tile_pair + pair);
                let (s0, s1) = unpack_f16_word(s_word);
                let (t0, t1) = unpack_f16_word(t_word);
                let d0 = t0 - s0;
                let d1 = t1 - s1;
                ssd = ffma(d0, d0, ssd);
                ssd = ffma(d1, d1, ssd);

                pair += 1;
                if pair >= 16 {
                    break;
                }
            }
        } else {
            let first_word = read_unchecked(tile, tile_pair);
            let (_, mut carry) = unpack_f16_word(first_word);
            let mut pair = 0_u32;
            loop {
                let s_word = read_unchecked(samples, sample_row + pair);
                let t_word = read_unchecked(tile, tile_pair + 1 + pair);
                let (s0, s1) = unpack_f16_word(s_word);
                let (next_lo, next_hi) = unpack_f16_word(t_word);
                let d0 = carry - s0;
                let d1 = next_lo - s1;
                ssd = ffma(d0, d0, ssd);
                ssd = ffma(d1, d1, ssd);
                carry = next_hi;

                pair += 1;
                if pair >= 16 {
                    break;
                }
            }
        }

        sample_row += SAMPLE_H2_STRIDE;
        tile_pair += TILE_H2_STRIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }

    ssd
}

/// Computes one full 32x32 SSD from odd-padded `Half2` shared arrays.
#[inline(always)]
pub(super) fn tile_ssd_1_half2<const TILE_H2_STRIDE: u32, const TILE_H2_WORDS: usize>(
    samples: &[f32; SAMPLE_H2_WORDS],
    tile: &[f32; TILE_H2_WORDS],
    kx: u32,
    ky: u32,
    loop_base: u32,
) -> f32 {
    tile_ssd_rows_half2::<TILE_H2_STRIDE, TILE_H2_WORDS, BLOCK_SIDE>(samples, tile, kx, ky, 0, loop_base)
}

/// Computes one quarter (8 rows) of a 32x32 `Half2` SSD for 4-lane cooperative tail scoring.
#[inline(always)]
pub(super) fn tile_ssd_1_quarter_half2<const TILE_H2_STRIDE: u32, const TILE_H2_WORDS: usize>(
    samples: &[f32; SAMPLE_H2_WORDS],
    tile: &[f32; TILE_H2_WORDS],
    kx: u32,
    ky: u32,
    quarter: u32,
    loop_base: u32,
) -> f32 {
    let start_row = quarter * 8;
    tile_ssd_rows_half2::<TILE_H2_STRIDE, TILE_H2_WORDS, 8>(samples, tile, kx, ky, start_row, loop_base)
}

/// Computes 5 horizontal centered dot-product SSDs from odd-padded `f32` shared arrays.
#[inline(always)]
pub(super) fn tile_ssd_dot_f32_5<const TILE_STRIDE: u32, const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_F32_WORDS],
    tile: &[f32; TILE_PIXELS],
    kx: u32,
    ky: u32,
    energy: f32,
    loop_base: u32,
) -> [f32; 5] {
    let end_row = loop_base + BLOCK_SIDE;
    let mut dot = [0.0_f32; 5];
    let mut m2_edge = [0.0_f32; 5];
    let mut mid = 0.0_f32;
    let mut row = loop_base;
    let mut sample_row = 0_u32;
    let mut tile_row = ky * TILE_STRIDE + kx;

    loop {
        let mut win = [0.0_f32; 4];
        unroll!(I in 0..4 => {
            win[I as usize] = read_unchecked(tile, tile_row + I);
        });

        let mut left_sq = 0.0_f32;
        unroll!(REV in 0..4 => {
            let idx = (3 - REV) as usize;
            let val = win[idx];
            left_sq = ffma(val, val, left_sq);
            m2_edge[idx] += left_sq;
        });

        let mut col = 0_u32;
        loop {
            let t_new = read_unchecked(tile, tile_row + col + 4);
            let sample = read_unchecked(samples, sample_row + col);
            step_dot_5(t_new, sample, &mut win, &mut dot);
            mid = ffma(t_new, t_new, mid);

            col += 1;
            if col >= 28 {
                break;
            }
        }

        let mut right_sq = 0.0_f32;
        unroll!(R in 0..4 => {
            let t_new = read_unchecked(tile, tile_row + 32 + R);
            let sample = read_unchecked(samples, sample_row + 28 + R);
            step_dot_5(t_new, sample, &mut win, &mut dot);
            right_sq = ffma(t_new, t_new, right_sq);
            m2_edge[(R + 1) as usize] += right_sq;
        });

        sample_row += SAMPLE_F32_STRIDE;
        tile_row += TILE_STRIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }

    let base_energy = energy + mid;
    let mut ssds = [0.0_f32; 5];
    unroll!(K in 0..5 => {
        let raw = ffma(-2.0, dot[K as usize], base_energy + m2_edge[K as usize]);
        ssds[K as usize] = fmax(raw, 0.0);
    });

    ssds
}

/// Computes `ROWS` rows of a single-candidate `f32` SSD from odd-padded shared arrays.
#[inline(always)]
fn tile_ssd_rows_f32<const TILE_STRIDE: u32, const TILE_PIXELS: usize, const ROWS: u32>(
    samples: &[f32; SAMPLE_F32_WORDS],
    tile: &[f32; TILE_PIXELS],
    kx: u32,
    ky: u32,
    start_row: u32,
    loop_base: u32,
) -> f32 {
    let end_row = loop_base + ROWS;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut sample_row = start_row * SAMPLE_F32_STRIDE;
    let mut tile_row = (ky + start_row) * TILE_STRIDE + kx;

    loop {
        let mut col = 0_u32;
        loop {
            unroll!(LANE in 0..4 => {
                let moved = read_unchecked(tile, tile_row + col + LANE);
                let staged = read_unchecked(samples, sample_row + col + LANE);
                let diff = moved - staged;
                ssd = ffma(diff, diff, ssd);
            });

            col += 4;
            if col >= BLOCK_SIDE {
                break;
            }
        }

        sample_row += SAMPLE_F32_STRIDE;
        tile_row += TILE_STRIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }

    ssd
}

/// Computes one full 32x32 SSD from odd-padded `f32` shared arrays.
#[inline(always)]
pub(super) fn tile_ssd_1_f32<const TILE_STRIDE: u32, const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_F32_WORDS],
    tile: &[f32; TILE_PIXELS],
    kx: u32,
    ky: u32,
    loop_base: u32,
) -> f32 {
    tile_ssd_rows_f32::<TILE_STRIDE, TILE_PIXELS, BLOCK_SIDE>(samples, tile, kx, ky, 0, loop_base)
}

/// Computes one quarter (8 rows) of a 32x32 `f32` SSD for 4-lane cooperative tail scoring.
#[inline(always)]
pub(super) fn tile_ssd_1_quarter_f32<const TILE_STRIDE: u32, const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_F32_WORDS],
    tile: &[f32; TILE_PIXELS],
    kx: u32,
    ky: u32,
    quarter: u32,
    loop_base: u32,
) -> f32 {
    let start_row = quarter * 8;
    tile_ssd_rows_f32::<TILE_STRIDE, TILE_PIXELS, 8>(samples, tile, kx, ky, start_row, loop_base)
}

/// Stages and mean-centers the 32x32 centre block into odd-padded `f32` shared memory.
#[expect(
    clippy::too_many_arguments,
    reason = "carries subgroup info, centre plane, sample scratch, origin, penalty and scratch"
)]
#[inline(always)]
pub(super) fn stage_center_and_weight_f32<const UNITS: u32>(
    subgroup: SubgroupInfo,
    centre: &[f32],
    samples: &mut [f32; SAMPLE_F32_WORDS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    inputs: PenaltyInputs,
    scratch: &mut Warp32Scratch<'_>,
) -> (f32, f32, f32) {
    let total_pixels = SAMPLE_PIXELS as u32;
    let mut local_total = 0.0_f32;
    let mut base = subgroup.unit;

    while base < total_pixels {
        let mut loaded = [0.0_f32; 4];
        unroll!(I in 0..4 => {
            let pixel = base + I * UNITS;
            let sample_x = clamp_position(origin_x + (pixel & 31) as i32, width);
            let sample_y = clamp_position(origin_y + (pixel >> 5) as i32, height);
            loaded[I as usize] = read_unchecked(centre, sample_y * width + sample_x);
        });
        unroll!(I in 0..4 => {
            let pixel = base + I * UNITS;
            let px = pixel & 31;
            let py = pixel >> 5;
            let sample = loaded[I as usize];
            write_unchecked(samples, py * SAMPLE_F32_STRIDE + px, sample);
            local_total += sample;
        });
        base += 4 * UNITS;
    }

    let subgroup_total = plane_sum(local_total);
    if subgroup.plane_lane == 0 {
        write_unchecked(scratch.costs, subgroup.plane, subgroup_total);
    }

    sync_cube();

    let total = sum_planes_w32(scratch.costs, subgroup.planes);
    let negative_mean = (-total) * const { 1.0 / SAMPLE_PIXELS as f32 };
    let mut local_energy = 0.0_f32;
    let mut pixel = subgroup.unit;

    while pixel < total_pixels {
        let px = pixel & 31;
        let py = pixel >> 5;
        let dst = py * SAMPLE_F32_STRIDE + px;
        let sample = read_unchecked(samples, dst);
        let deviation = fadd_unfused(sample, negative_mean);
        write_unchecked(samples, dst, deviation);
        local_energy = ffma(deviation, deviation, local_energy);
        pixel += UNITS;
    }

    let subgroup_energy = plane_sum(local_energy);
    if subgroup.plane_lane == 0 {
        write_unchecked(scratch.ssds, subgroup.plane, subgroup_energy);
    }

    sync_cube();

    let energy = sum_planes_w32(scratch.ssds, subgroup.planes);
    let weight = compute_weight(energy, inputs);

    (weight, negative_mean, energy)
}

/// Stages the full mean-centered neighbour tile into odd-padded `Half2` shared memory.
#[expect(
    clippy::too_many_arguments,
    reason = "takes neighbour plane, tile scratch, origin, bounds and mean offset"
)]
#[inline(always)]
pub(super) fn stage_tile_half2<
    const TILE_SIDE: u32,
    const TILE_H2_PAIRS: u32,
    const TILE_H2_STRIDE: u32,
    const TILE_H2_WORDS: usize,
    const UNITS: u32,
>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_H2_WORDS],
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
    negative_mean: f32,
) {
    let total_pairs = TILE_SIDE * TILE_H2_PAIRS;
    let side_i32 = TILE_SIDE as i32;
    let inside = (tile_origin_x >= 0)
        & (tile_origin_y >= 0)
        & (tile_origin_x + side_i32 <= width as i32)
        & (tile_origin_y + side_i32 <= height as i32);
    let mut pair = unit;

    if inside {
        let base_x = tile_origin_x as u32;
        let base_y = tile_origin_y as u32;
        while pair < total_pairs {
            let pair_x = pair % TILE_H2_PAIRS;
            let ly = pair / TILE_H2_PAIRS;
            let row_offset = (base_y + ly) * width + base_x + pair_x * 2;
            let raw0 = read_unchecked(neighbour, row_offset);
            let raw1 = read_unchecked(neighbour, row_offset + 1);
            let c0 = fadd_unfused(raw0, negative_mean);
            let c1 = fadd_unfused(raw1, negative_mean);
            let packed = pack_f16_word(c0, c1);
            write_unchecked(tile, ly * TILE_H2_STRIDE + pair_x, packed);
            pair += UNITS;
        }
    } else {
        while pair < total_pairs {
            let pair_x = pair % TILE_H2_PAIRS;
            let ly = pair / TILE_H2_PAIRS;
            let x0 = clamp_position(tile_origin_x + (pair_x * 2) as i32, width);
            let x1 = clamp_position(tile_origin_x + (pair_x * 2 + 1) as i32, width);
            let y = clamp_position(tile_origin_y + ly as i32, height);
            let row_base = y * width;
            let raw0 = read_unchecked(neighbour, row_base + x0);
            let raw1 = read_unchecked(neighbour, row_base + x1);
            let c0 = fadd_unfused(raw0, negative_mean);
            let c1 = fadd_unfused(raw1, negative_mean);
            let packed = pack_f16_word(c0, c1);
            write_unchecked(tile, ly * TILE_H2_STRIDE + pair_x, packed);
            pair += UNITS;
        }
    }
}

/// Stages the full mean-centered neighbour tile into odd-padded `f32` shared memory.
#[expect(
    clippy::too_many_arguments,
    reason = "takes neighbour plane, tile scratch, origin, bounds and mean offset"
)]
#[inline(always)]
pub(super) fn stage_tile_f32<
    const TILE_SIDE: u32,
    const TILE_STRIDE: u32,
    const TILE_PIXELS: usize,
    const UNITS: u32,
>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_PIXELS],
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
    negative_mean: f32,
) {
    let total_pixels = TILE_SIDE * TILE_SIDE;
    let side_i32 = TILE_SIDE as i32;
    let inside = (tile_origin_x >= 0)
        & (tile_origin_y >= 0)
        & (tile_origin_x + side_i32 <= width as i32)
        & (tile_origin_y + side_i32 <= height as i32);
    let mut base = unit;

    if inside {
        let base_x = tile_origin_x as u32;
        let base_y = tile_origin_y as u32;
        while base < total_pixels {
            let lx = base % TILE_SIDE;
            let ly = base / TILE_SIDE;
            let raw = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
            let centered = fadd_unfused(raw, negative_mean);
            write_unchecked(tile, ly * TILE_STRIDE + lx, centered);
            base += UNITS;
        }
    } else {
        while base < total_pixels {
            let lx = base % TILE_SIDE;
            let ly = base / TILE_SIDE;
            let sample_x = clamp_position(tile_origin_x + lx as i32, width);
            let sample_y = clamp_position(tile_origin_y + ly as i32, height);
            let raw = read_unchecked(neighbour, sample_y * width + sample_x);
            let centered = fadd_unfused(raw, negative_mean);
            write_unchecked(tile, ly * TILE_STRIDE + lx, centered);
            base += UNITS;
        }
    }
}

/// Computes this thread's partial exact 32x32 `f32` SSD for the winning coarse vector.
#[expect(
    clippy::too_many_arguments,
    reason = "takes both planes, both origins and plane dimensions"
)]
#[inline(always)]
pub(super) fn exact_coarse_ssd<const UNITS: u32>(
    unit: u32,
    centre: &[f32],
    neighbour: &[f32],
    origin_x: i32,
    origin_y: i32,
    moved_x: i32,
    moved_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    let block_pixels = SAMPLE_PIXELS as u32;
    let block_i32 = BLOCK_SIDE as i32;
    let width_i32 = width as i32;
    let height_i32 = height as i32;
    let centre_inside = (origin_x >= 0)
        & (origin_y >= 0)
        & (origin_x + block_i32 <= width_i32)
        & (origin_y + block_i32 <= height_i32);
    let moved_inside = (moved_x >= 0)
        & (moved_y >= 0)
        & (moved_x + block_i32 <= width_i32)
        & (moved_y + block_i32 <= height_i32);
    let inside = centre_inside & moved_inside;
    let mut local_ssd = 0.0_f32;
    let mut pixel = unit;

    if inside {
        let base_cx = origin_x as u32;
        let base_cy = origin_y as u32;
        let base_mx = moved_x as u32;
        let base_my = moved_y as u32;
        while pixel < block_pixels {
            let px = pixel & 31;
            let py = pixel >> 5;
            let c = read_unchecked(centre, (base_cy + py) * width + base_cx + px);
            let m = read_unchecked(neighbour, (base_my + py) * width + base_mx + px);
            let diff = m - c;
            local_ssd = ffma(diff, diff, local_ssd);
            pixel += UNITS;
        }
    } else {
        while pixel < block_pixels {
            let px = (pixel & 31) as i32;
            let py = (pixel >> 5) as i32;
            let cx = clamp_position(origin_x + px, width);
            let cy = clamp_position(origin_y + py, height);
            let mx = clamp_position(moved_x + px, width);
            let my = clamp_position(moved_y + py, height);
            let c = read_unchecked(centre, cy * width + cx);
            let m = read_unchecked(neighbour, my * width + mx);
            let diff = m - c;
            local_ssd = ffma(diff, diff, local_ssd);
            pixel += UNITS;
        }
    }

    local_ssd
}
