use core::f32::consts::FRAC_1_SQRT_2;

use super::PATCH_SIZE;
use crate::helpers::{fmax, unroll};

/// Returns `1 / max(denom, floor)`, or 0 when `denom` is NaN or infinite.
///
/// The explicit finiteness check guards against SPIR-V `FMax` leaving a NaN operand undefined.
#[inline(always)]
pub fn safe_reciprocal(denom: f32, floor: f32) -> f32 {
    let finite = denom.is_finite();
    if finite {
        let safe = fmax(denom, floor);
        1.0 / safe
    } else {
        0.0
    }
}

/// One level of the forward stack Haar over a group one lane holds in registers.
///
/// `stack` holds 8 members of 8 values, member `k` at `k * 8 + pos`. `LEN` must be 2, 4 or 8 so
/// every array index is a compile-time constant.
#[inline(always)]
pub fn haar_reg_fwd_level<const LEN: u32>(stack: &mut [f32; 64]) {
    unroll!(POS in 0..8 => {
        let mut snapshot = [0.0_f32; 8];
        unroll!(K in 0..8 => {
            if K < LEN {
                snapshot[K as usize] = stack[(K * PATCH_SIZE + POS) as usize];
            }
        });

        unroll!(P in 0..4 => {
            if P < LEN / 2 {
                let first = snapshot[(2 * P) as usize];
                let second = snapshot[(2 * P + 1) as usize];
                stack[(P * PATCH_SIZE + POS) as usize] = (first + second) * FRAC_1_SQRT_2;
                stack[((LEN / 2 + P) * PATCH_SIZE + POS) as usize] = (first - second) * FRAC_1_SQRT_2;
            }
        });
    });
}

/// One level of the inverse stack Haar, the mirror of [haar_reg_fwd_level].
///
/// Levels run in the opposite order to the forward pass.
#[inline(always)]
pub fn haar_reg_inv_level<const LEN: u32>(stack: &mut [f32; 64]) {
    unroll!(POS in 0..8 => {
        let mut snapshot = [0.0_f32; 8];
        unroll!(K in 0..8 => {
            if K < LEN {
                snapshot[K as usize] = stack[(K * PATCH_SIZE + POS) as usize];
            }
        });

        unroll!(P in 0..4 => {
            if P < LEN / 2 {
                let low = snapshot[P as usize];
                let high = snapshot[(LEN / 2 + P) as usize];
                stack[(2 * P * PATCH_SIZE + POS) as usize] = (low + high) * FRAC_1_SQRT_2;
                stack[((2 * P + 1) * PATCH_SIZE + POS) as usize] = (low - high) * FRAC_1_SQRT_2;
            }
        });
    });
}
