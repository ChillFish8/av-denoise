mod gram;
mod prep;
mod solve;

pub(super) use self::prep::{PrepStats, finalize_prep};
pub(super) use self::solve::run_fit_groups;

/// Block size for 8-wide `f32` SIMD accumulation before flushing into `f64` totals.
const ACCUM_BLOCK: usize = 256;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[inline(always)]
fn hsum8_f64(lanes: [f32; 8]) -> f64 {
    let low_sum = (f64::from(lanes[0]) + f64::from(lanes[1])) + (f64::from(lanes[2]) + f64::from(lanes[3]));
    let high_sum = (f64::from(lanes[4]) + f64::from(lanes[5])) + (f64::from(lanes[6]) + f64::from(lanes[7]));
    low_sum + high_sum
}
