use crate::helpers::{
    fmax,
    fmin,
    fsqrt,
    plane_max,
    plane_min_f32,
    read_unchecked,
    sync_cube,
    udiv_unchecked,
    unroll,
    write_unchecked,
};
use crate::shared::dct8::dct8_reg_fwd;

/// Number of `8x8` DCT coefficients in the mid-band (`u + v` in `2..=5`).
pub(super) const MID_BAND_COEFFS: f32 = 18.0;

/// Number of `8x8` DCT coefficients in the fine-band (`u + v` in `6..=12`).
pub(super) const FINE_BAND_COEFFS: f32 = 40.0;

/// Median-to-variance + Bessel `(64 / 63)` scale factors for `looks = 2..=5`.
const MAD_SCALE_2: f32 = 2.232_999_7;
const MAD_SCALE_3: f32 = 1.465_595;
const MAD_SCALE_4: f32 = 1.288_103_4;
const MAD_SCALE_5: f32 = 1.210_563_7;

/// Computes the unfiltered spatial-MAD temporal variance across the 64 pixels of a cell.
///
/// Sorts per-pixel temporal standard deviations in `scratch[0..64]` with a workgroup-uniform
/// bitonic network, takes the median, squares it, and scales by the exact `chi2_{looks-1}`
/// median-to-variance and Bessel `(64 / 63)` factor.
#[inline(always)]
pub(super) fn spatial_mad_variance<const N: usize>(
    scratch: &mut [f32; N],
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    pixel_var: f32,
    looks: u32,
) -> f32 {
    let pixel_std = fsqrt(fmax(pixel_var, 0.0));
    write_unchecked(scratch, unit, pixel_std);
    sync_cube();

    let mut stage = 2_u32;
    while stage < 64 {
        let mut stride = stage >> 1;
        while stride >= 1 {
            let partner = unit ^ stride;
            if partner > unit {
                let first = read_unchecked(scratch, unit);
                let second = read_unchecked(scratch, partner);
                let ascending = (unit & stage) == 0;
                let swap = if ascending { first > second } else { first < second };
                if swap {
                    write_unchecked(scratch, unit, second);
                    write_unchecked(scratch, partner, first);
                }
            }
            sync_cube();
            stride >>= 1;
        }
        stage <<= 1;
    }

    // The final 64-element bitonic merge partitions the halves in one
    // compare-exchange. The median only needs the extrema of each half.
    let v = read_unchecked(scratch, unit);
    let other = read_unchecked(scratch, unit ^ 32);
    let low = if unit < 32 {
        fmin(v, other)
    } else {
        f32::NEG_INFINITY
    };
    let high = if unit >= 32 { fmax(v, other) } else { f32::INFINITY };
    let low_max = plane_max(low);
    let high_min = plane_min_f32(high);
    sync_cube();
    let subgroup = udiv_unchecked(unit, plane_dim);
    let planes = udiv_unchecked(64, plane_dim).max(1);
    if plane_lane == 0 {
        write_unchecked(scratch, subgroup * 2, low_max);
        write_unchecked(scratch, subgroup * 2 + 1, high_min);
    }
    sync_cube();
    let mut low_mid = f32::NEG_INFINITY;
    let mut high_mid = f32::INFINITY;
    let mut group = 0;
    while group < planes {
        low_mid = fmax(low_mid, read_unchecked(scratch, group * 2));
        high_mid = fmin(high_mid, read_unchecked(scratch, group * 2 + 1));
        group += 1;
    }
    // Every thread must read the median before caller reuses `scratch`.
    sync_cube();
    let median_std = 0.5 * (low_mid + high_mid);
    let scale = if looks <= 2 {
        MAD_SCALE_2
    } else if looks == 3 {
        MAD_SCALE_3
    } else if looks == 4 {
        MAD_SCALE_4
    } else {
        MAD_SCALE_5
    };

    median_std * median_std * scale
}

/// Computes the orthonormal `8x8` 2D DCT in `scratch[0..64]` and returns this thread's
/// `(mid_band, fine_band)` squared coefficient energies.
///
/// Caller must have written the `8x8` cell samples in 8-bit codes into `scratch[0..64]` and
/// synced the workgroup before calling.
#[inline(always)]
pub(super) fn dct8_band_energies<const N: usize>(scratch: &mut [f32; N], unit: u32) -> (f32, f32) {
    if unit < 8 {
        let row_base = unit * 8;
        let mut line = [0.0_f32; 8];
        unroll!(COL in 0..8 => {
            line[COL as usize] = read_unchecked(scratch, row_base + COL);
        });
        dct8_reg_fwd(&mut line);
        unroll!(COL in 0..8 => {
            write_unchecked(scratch, row_base + COL, line[COL as usize]);
        });
    }
    sync_cube();

    if unit < 8 {
        let mut line = [0.0_f32; 8];
        unroll!(ROW in 0..8 => {
            line[ROW as usize] = read_unchecked(scratch, ROW * 8 + unit);
        });
        dct8_reg_fwd(&mut line);
        unroll!(ROW in 0..8 => {
            write_unchecked(scratch, ROW * 8 + unit, line[ROW as usize]);
        });
    }
    sync_cube();

    let coeff = read_unchecked(scratch, unit);
    let energy = coeff * coeff;
    let freq_u = unit & 7;
    let freq_v = unit >> 3;
    let band = freq_u + freq_v;

    #[expect(
        clippy::manual_range_contains,
        reason = "rust-gpu cannot lower RangeInclusive::contains(&u32) to SPIR-V"
    )]
    let is_mid = (band >= 2) & (band <= 5);
    #[expect(
        clippy::manual_range_contains,
        reason = "rust-gpu cannot lower RangeInclusive::contains(&u32) to SPIR-V"
    )]
    let is_fine = (band >= 6) & (band <= 12);
    let mid = if is_mid { energy } else { 0.0 };
    let fine = if is_fine { energy } else { 0.0 };

    (mid, fine)
}
