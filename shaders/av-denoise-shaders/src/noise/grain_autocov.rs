use spirv_std::spirv;

use super::{DERIVED_SIGMA, DERIVED_SIGMA_SCALE, GRAIN_LAGS, READING_BANDS, READING_WORDS, SPECTRUM_BANDS};
use crate::helpers::{read_unchecked, unroll, write_unchecked};

/// The variance terms of an 8x8 cell, one per band `u + v` from 0 to 14.
const GRAIN_VARIANCES: usize = SPECTRUM_BANDS as usize + 1;

/// The terms of an 8x8 cell, which average into the lag-0 variance.
const CELL_TERMS: f32 = (GRAIN_LAGS * GRAIN_LAGS) as f32;

/// Push constants for [grain_autocov].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainAutocovParams {
    /// The history slot whose band rms the table reads.
    pub history_slot: u32,
}

/// Writes the luma grain autocovariance of the frame in `history_slot` into `table`.
///
/// Each band rms squared is the variance of every DCT coefficient in that band, and the DC term
/// takes band 1. Thread `dy * 8 + dx` writes the covariance of two samples `dx` and `dy` apart,
/// averaged over the cell positions, scaled so lag 0 holds the luma sigma squared. A frame whose
/// bands are all 0 writes 0 into every word.
#[spirv(compute(threads(64)))]
pub fn grain_autocov(
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &GrainAutocovParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] records: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] derived: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] table: &mut [f32],
) {
    let lag_x = thread_id % GRAIN_LAGS;
    let lag_y = thread_id / GRAIN_LAGS;
    let bands_start = params.history_slot * READING_WORDS + READING_BANDS;

    // The derived words load with the bands, so the scalar loads take one round trip.
    let sigma = read_unchecked(derived, DERIVED_SIGMA);
    let sigma_scale = read_unchecked(derived, DERIVED_SIGMA_SCALE);

    let mut variances = [0.0_f32; GRAIN_VARIANCES];
    unroll!(BAND in 0..15 => {
        const READ_BAND: u32 = BAND.saturating_sub(1);
        let rms = read_unchecked(records, bands_start + READ_BAND);
        variances[BAND as usize] = rms * rms;
    });

    let mut weights_x = [0.0_f32; GRAIN_LAGS as usize];
    let mut weights_y = [0.0_f32; GRAIN_LAGS as usize];
    unroll!(U in 0..8 => {
        weights_x[U as usize] = read_unchecked(weights, U * GRAIN_LAGS + lag_x);
        weights_y[U as usize] = read_unchecked(weights, U * GRAIN_LAGS + lag_y);
    });

    let mut raw = 0.0_f32;
    let mut origin_sum = 0.0_f32;
    unroll!(U in 0..8 => {
        let mut column = 0.0_f32;
        unroll!(V in 0..8 => {
            let variance = variances[(U + V) as usize];
            column += variance * weights_y[V as usize];
            origin_sum += variance;
        });

        raw += column * weights_x[U as usize];
    });

    // Every basis weight at lag 0 is 1/8, so the raw lag-0 term is the variance mean.
    let raw_origin = origin_sum / CELL_TERMS;
    let level = sigma / sigma_scale;
    let positive = raw_origin > 0.0;
    let safe_origin = if positive { raw_origin } else { 1.0 };
    let scaled = raw * level * level / safe_origin;
    let value = if positive { scaled } else { 0.0 };

    write_unchecked(table, thread_id, value);
}
