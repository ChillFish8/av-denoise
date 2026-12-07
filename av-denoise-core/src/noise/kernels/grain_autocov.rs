use cubecl::prelude::*;

use crate::noise::reading::{READING_BANDS, READING_WORDS, SPECTRUM_BANDS};
use crate::noise::{DERIVED_SIGMA, DERIVED_SIGMA_SCALE, GRAIN_LAGS};

/// The variance terms of an 8x8 cell, one per band `u + v` from 0 to 14.
const GRAIN_VARIANCES: u32 = SPECTRUM_BANDS + 1;

/// Writes the luma grain autocovariance of the frame in `history_slot` into `table`.
///
/// Each band rms squared is the variance of every DCT coefficient in that band, and the DC term
/// takes band 1. Thread `dy * 8 + dx` writes the covariance of two samples `dx` and `dy` apart,
/// averaged over the cell positions, scaled so lag 0 holds the luma sigma squared. A frame whose
/// bands are all 0 writes 0 into every word. The cube takes 64 threads.
#[cube(launch_unchecked)]
pub fn grain_autocov(
    records: &[f32],
    derived: &[f32],
    weights: &[f32],
    table: &mut [f32],
    history_slot: u32,
) {
    let lag_x = UNIT_POS_X % GRAIN_LAGS;
    let lag_y = UNIT_POS_X / GRAIN_LAGS;
    let bands_start = history_slot * READING_WORDS + READING_BANDS;

    let mut variances = Array::<f32>::new(GRAIN_VARIANCES as usize);

    #[unroll]
    for band in 0..GRAIN_VARIANCES {
        let read_band = comptime!(u32::max(band, 1) - 1);
        let rms = records[(bands_start + read_band) as usize];
        variances[band as usize] = rms * rms;
    }

    let mut weights_x = Array::<f32>::new(GRAIN_LAGS as usize);
    let mut weights_y = Array::<f32>::new(GRAIN_LAGS as usize);

    #[unroll]
    for u in 0..GRAIN_LAGS {
        weights_x[u as usize] = weights[(u * GRAIN_LAGS + lag_x) as usize];
        weights_y[u as usize] = weights[(u * GRAIN_LAGS + lag_y) as usize];
    }

    let mut raw = 0.0f32;
    let mut origin_sum = 0.0f32;

    #[unroll]
    for u in 0..GRAIN_LAGS {
        let mut column = 0.0f32;

        #[unroll]
        for v in 0..GRAIN_LAGS {
            let variance = variances[comptime!(u + v) as usize];
            column += variance * weights_y[v as usize];
            origin_sum += variance;
        }

        raw += column * weights_x[u as usize];
    }

    // Every basis weight at lag 0 is 1/8, so the raw lag-0 term is the variance mean.
    let cell_terms = comptime!((GRAIN_LAGS * GRAIN_LAGS) as f32);
    let raw_origin = origin_sum / cell_terms;
    let level = derived[DERIVED_SIGMA as usize] / derived[DERIVED_SIGMA_SCALE as usize];
    let positive = raw_origin > 0.0f32;
    let safe_origin = select(positive, raw_origin, 1.0f32);
    let scaled = raw * level * level / safe_origin;

    table[UNIT_POS_X as usize] = select(positive, scaled, 0.0f32);
}
