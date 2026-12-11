#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::WORD_BYTES;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::derived::DERIVED_WORDS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::history::ReadingHistory;
use crate::collab::constants::dct8_basis;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::GRAIN_AUTOCOV;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};

/// The lags the grain autocovariance holds on each axis, from 0 to 7.
pub(crate) const GRAIN_LAGS: u32 = 8;
/// The words of one grain autocovariance table, one per pair of axis lags.
pub(crate) const GRAIN_AUTOCOV_WORDS: u32 = GRAIN_LAGS * GRAIN_LAGS;

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    GRAIN_AUTOCOV.workgroup[0] == GRAIN_AUTOCOV_WORDS,
    "grain_autocov needs a thread per table word"
);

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
/// `weights` holds [grain_lag_weights].
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn launch_grain_autocov(
    client: &GpuClient,
    history: &ReadingHistory,
    derived: &GpuBuffer,
    weights: &GpuBuffer,
    table: &GpuBuffer,
    frame: u32,
) -> Result<(), GpuError> {
    let history_slot = history.slot_of(frame);
    let derived_bytes = u64::from(DERIVED_WORDS) * WORD_BYTES;
    let table_bytes = u64::from(GRAIN_AUTOCOV_WORDS) * WORD_BYTES;

    let push = [history_slot];
    let bindings = [
        history.records().whole(),
        derived.range(0, derived_bytes),
        weights.range(0, table_bytes),
        table.range(0, table_bytes),
    ];
    let launch = Launch {
        kernel: &GRAIN_AUTOCOV,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [1, 1, 1],
    };
    client.dispatch(&launch)
}
