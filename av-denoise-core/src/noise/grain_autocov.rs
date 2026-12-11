use cubecl::prelude::*;
use cubecl::server::Handle;

use super::DERIVED_WORDS;
use super::history::ReadingHistory;
use super::kernels::grain_autocov::grain_autocov;
use super::reading::READING_WORDS;
use crate::collab::constants::dct8_basis;
use crate::tune::gpu::bind;

/// The lags the grain autocovariance holds on each axis, from 0 to 7.
pub(crate) const GRAIN_LAGS: u32 = 8;
/// The words of one grain autocovariance table, one per pair of axis lags.
pub(crate) const GRAIN_AUTOCOV_WORDS: u32 = GRAIN_LAGS * GRAIN_LAGS;

/// How strongly each DCT basis function of an 8x8 cell matches itself shifted by each lag.
///
/// Word `u * 8 + lag` is the mean of `B_u(x) * B_u(x + lag)` over every `x` where both samples lie
/// inside the cell, with `B_u` the orthonormal DCT-II basis.
pub(crate) fn grain_lag_weights() -> [f32; GRAIN_AUTOCOV_WORDS as usize] {
    let mut weights = [0.0f32; GRAIN_AUTOCOV_WORDS as usize];

    for u in 0..GRAIN_LAGS {
        for lag in 0..GRAIN_LAGS {
            let positions = GRAIN_LAGS - lag;
            let mut sum = 0.0f64;

            for x in 0..positions {
                let here = dct8_basis(u, x);
                let shifted = dct8_basis(u, x + lag);
                sum += here * shifted;
            }

            let mean = sum / f64::from(positions);
            weights[(u * GRAIN_LAGS + lag) as usize] = mean as f32;
        }
    }

    weights
}

/// Queues the grain autocovariance of stream frame `frame` into `table`.
///
/// It reads the frame's band rms from its slot of `history` and the luma sigma from `derived`.
/// `weights` holds [grain_lag_weights](crate::noise::grain_autocov::grain_lag_weights).
#[cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]
pub(crate) fn launch_grain_autocov(
    client: &Client,
    history: &ReadingHistory,
    derived: &Handle,
    weights: &Handle,
    table: &Handle,
    frame: u32,
) {
    let capacity = history.capacity();
    let history_slot = frame % capacity;
    let records_len = (capacity * READING_WORDS) as usize;
    let weights_len = GRAIN_AUTOCOV_WORDS as usize;
    let table_len = GRAIN_AUTOCOV_WORDS as usize;

    unsafe {
        grain_autocov::launch_unchecked(
            client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(GRAIN_AUTOCOV_WORDS),
            bind(history.records(), records_len),
            bind(derived, DERIVED_WORDS as usize),
            bind(weights, weights_len),
            bind(table, table_len),
            history_slot,
        );
    }
}
