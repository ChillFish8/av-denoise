use super::PATCH_SIZE;
use crate::helpers::{ffma, fmax, fsqrt, plane_shuffle_down_f32, plane_shuffle_up, read_unchecked, unroll};

/// The floor applied to a variance or profile before inverting it, so zero noise stays finite.
const VARIANCE_FLOOR: f32 = 1.0e-20;

/// Hard-thresholds a group on the pooled energy of each coefficient and its frequency neighbours.
///
/// Lane `sub` holds vertical frequency `sub` at every horizontal frequency, so vertical neighbours
/// come from subgroup shuffles. Every lane of the 8-lane group must call this. Returns the noise
/// variance this lane kept.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a per-lane value the threshold loop already holds"
)]
pub fn pooled_threshold<const BANDED: bool>(
    stack: &mut [f32; 64],
    variances: &[f32; 8],
    dct_profile: &[f32],
    band: &[f32; 8],
    prof_sub: f32,
    sub: u32,
    k_use: u32,
    threshold: f32,
    dc_lambda: f32,
) -> f32 {
    let mut dc_bar_lambda = dc_lambda;
    if BANDED {
        dc_bar_lambda *= band[0];
    }

    let dc_lane = sub == 0;
    let has_up = sub > 0;
    let has_down = sub < 7;

    let up_count = if has_up { 1.0_f32 } else { 0.0_f32 };
    let down_count = if has_down { 1.0_f32 } else { 0.0_f32 };
    let vertical_count = 1.0 + up_count + down_count;
    let first_col_extra = if sub == 1 { 0.0_f32 } else { 1.0_f32 };
    let second_col_extra = if dc_lane { 1.0_f32 } else { 2.0_f32 };
    let first_column_count = vertical_count + first_col_extra;
    let second_column_count = vertical_count + second_col_extra;

    let bar = threshold * threshold;
    let first_column_bar = bar * first_column_count;
    let second_column_bar = bar * second_column_count;
    let middle_column_bar = bar * (vertical_count + 2.0);
    let last_column_bar = bar * (vertical_count + 1.0);

    let mut retained = 0.0_f32;
    unroll!(J in 0..8 => {
        let lane_variance = variances[J as usize] * prof_sub;
        let lane_inverse = floored_reciprocal(lane_variance);
        let first_coeff = stack[(J * PATCH_SIZE) as usize];
        let profile0 = read_unchecked(dct_profile, 0);
        let first_profile = energy_profile::<BANDED>(profile0, band, 0);
        let first_energy = coefficient_energy(first_coeff, lane_inverse, first_profile);

        let mut current = if dc_lane { 0.0_f32 } else { first_energy };
        let mut previous = 0.0_f32;
        let mut kept_profile = 0.0_f32;

        unroll!(I in 0..8 => {
            let slot = (J * PATCH_SIZE + I) as usize;
            let profile = read_unchecked(dct_profile, I);
            let coeff = stack[slot];

            let mut next = 0.0_f32;
            if I < 7 {
                let next_coeff = stack[slot + 1];
                let next_column = I + 1;
                let column_profile = read_unchecked(dct_profile, next_column);
                let next_profile = energy_profile::<BANDED>(column_profile, band, next_column);
                next = coefficient_energy(next_coeff, lane_inverse, next_profile);
            }

            let shuffled_up = plane_shuffle_up(current, 1);
            let shuffled_down = plane_shuffle_down_f32(current, 1);
            let up = if has_up { shuffled_up } else { 0.0_f32 };
            let down = if has_down { shuffled_down } else { 0.0_f32 };

            let mut sum = current + down + up;
            if I != 0 {
                sum += previous;
            }

            if I < 7 {
                sum += next;
            }

            let column_bar = if I == 0 {
                first_column_bar
            } else if I == 1 {
                second_column_bar
            } else if I == 7 {
                last_column_bar
            } else {
                middle_column_bar
            };

            let mut keep = sum >= column_bar;

            if I == 0 {
                let dc_variance = lane_variance * profile;
                let dc_std = fsqrt(dc_variance);
                let own_test = coeff.abs() >= dc_bar_lambda * dc_std;
                keep = if dc_lane { own_test } else { keep };

                if J == 0 {
                    keep |= dc_lane;
                }
            }

            let live = J < k_use;
            let dropped = live & !keep;
            let added_profile = if keep { profile } else { 0.0_f32 };
            kept_profile += added_profile;
            stack[slot] = if dropped { 0.0_f32 } else { coeff };

            if I < 7 {
                previous = current;
                current = next;
            }
        });

        let _ = (previous, current);

        if J < k_use {
            retained = ffma(kept_profile, lane_variance, retained);
        }
    });

    retained
}

/// Hard-thresholds a group with uniform member noise variance `base_sig2`.
///
/// Every lane of the 8-lane group must call this. Returns the noise variance this lane kept.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a per-lane value the threshold loop already holds"
)]
pub fn pooled_threshold_uniform<const BANDED: bool>(
    stack: &mut [f32; 64],
    base_sig2: f32,
    dct_profile: &[f32],
    band: &[f32; 8],
    prof_sub: f32,
    sub: u32,
    k_use: u32,
    threshold: f32,
    dc_lambda: f32,
) -> f32 {
    let mut dc_bar_lambda = dc_lambda;
    if BANDED {
        dc_bar_lambda *= band[0];
    }

    let dc_lane = sub == 0;
    let has_up = sub > 0;
    let has_down = sub < 7;

    let up_count = if has_up { 1.0_f32 } else { 0.0_f32 };
    let down_count = if has_down { 1.0_f32 } else { 0.0_f32 };
    let vertical_count = 1.0 + up_count + down_count;
    let first_col_extra = if sub == 1 { 0.0_f32 } else { 1.0_f32 };
    let second_col_extra = if dc_lane { 1.0_f32 } else { 2.0_f32 };
    let first_column_count = vertical_count + first_col_extra;
    let second_column_count = vertical_count + second_col_extra;

    let bar = threshold * threshold;
    let first_column_bar = bar * first_column_count;
    let second_column_bar = bar * second_column_count;
    let middle_column_bar = bar * (vertical_count + 2.0);
    let last_column_bar = bar * (vertical_count + 1.0);

    let lane_variance = base_sig2 * prof_sub;
    let lane_inverse = floored_reciprocal(lane_variance);

    let mut profiles = [0.0_f32; 8];
    let mut profile_inverses = [0.0_f32; 8];
    unroll!(I in 0..8 => {
        let profile = read_unchecked(dct_profile, I);
        profiles[I as usize] = profile;
        let scaled = energy_profile::<BANDED>(profile, band, I);
        profile_inverses[I as usize] = floored_reciprocal(scaled);
    });

    let dc_variance = lane_variance * profiles[0];
    let dc_std = fsqrt(dc_variance);
    let dc_bar = dc_bar_lambda * dc_std;

    let mut retained = 0.0_f32;
    unroll!(J in 0..8 => {
        let first_coeff = stack[(J * PATCH_SIZE) as usize];
        let first_energy = first_coeff * first_coeff * lane_inverse * profile_inverses[0];

        let mut current = if dc_lane { 0.0_f32 } else { first_energy };
        let mut previous = 0.0_f32;
        let mut kept_profile = 0.0_f32;

        unroll!(I in 0..8 => {
            let slot = (J * PATCH_SIZE + I) as usize;
            let profile = profiles[I as usize];
            let coeff = stack[slot];

            let mut next = 0.0_f32;
            if I < 7 {
                let next_coeff = stack[slot + 1];
                let next_inverse = profile_inverses[(I + 1) as usize];
                next = next_coeff * next_coeff * lane_inverse * next_inverse;
            }

            let shuffled_up = plane_shuffle_up(current, 1);
            let shuffled_down = plane_shuffle_down_f32(current, 1);
            let up = if has_up { shuffled_up } else { 0.0_f32 };
            let down = if has_down { shuffled_down } else { 0.0_f32 };

            let mut sum = current + down + up;
            if I != 0 {
                sum += previous;
            }

            if I < 7 {
                sum += next;
            }

            let column_bar = if I == 0 {
                first_column_bar
            } else if I == 1 {
                second_column_bar
            } else if I == 7 {
                last_column_bar
            } else {
                middle_column_bar
            };

            let mut keep = sum >= column_bar;

            if I == 0 {
                let own_test = coeff.abs() >= dc_bar;
                keep = if dc_lane { own_test } else { keep };

                if J == 0 {
                    keep |= dc_lane;
                }
            }

            let live = J < k_use;
            let dropped = live & !keep;
            let added_profile = if keep { profile } else { 0.0_f32 };
            kept_profile += added_profile;
            stack[slot] = if dropped { 0.0_f32 } else { coeff };

            if I < 7 {
                previous = current;
                current = next;
            }
        });

        let _ = (previous, current);

        if J < k_use {
            retained = ffma(kept_profile, lane_variance, retained);
        }
    });

    retained
}

/// The reciprocal of a noise variance, floored so zero noise stays finite.
#[inline(always)]
fn floored_reciprocal(variance: f32) -> f32 {
    let floored = fmax(variance, VARIANCE_FLOOR);
    1.0 / floored
}

/// The column's profile scaled by the squared band factor at `column`.
#[inline(always)]
fn energy_profile<const BANDED: bool>(profile: f32, band: &[f32; 8], column: u32) -> f32 {
    let mut scaled = profile;
    if BANDED {
        let factor = band[column as usize];
        scaled *= factor * factor;
    }

    scaled
}

/// A coefficient's square over its noise variance.
#[inline(always)]
fn coefficient_energy(coeff: f32, lane_inverse: f32, profile: f32) -> f32 {
    let profile_inverse = floored_reciprocal(profile);
    coeff * coeff * lane_inverse * profile_inverse
}
