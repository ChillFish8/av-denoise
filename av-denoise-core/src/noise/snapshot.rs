use anyhow::anyhow;
use cubecl::prelude::*;

use super::NOISE_CHANNELS;
use super::derived::DerivedValues;
use super::fold::{
    STATE_LOW,
    STATE_LOW_UNBOOSTED,
    STATE_MEDIAN,
    STATE_RHO,
    STATE_RHO_VALID,
    STATE_TEMPORAL_ONLY,
};
use super::state::NoiseState;

/// A readback of one noise state's chains and derived values.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NoiseSnapshot {
    pub median: Option<[f32; NOISE_CHANNELS as usize]>,
    pub low: Option<[f32; NOISE_CHANNELS as usize]>,
    pub low_unboosted: Option<[f32; NOISE_CHANNELS as usize]>,
    pub temporal_only: Option<[f32; NOISE_CHANNELS as usize]>,
    pub rho: Option<f32>,
    pub derived: DerivedValues,
}

impl NoiseState {
    /// Reads the stream state and the derived values back, waiting for every queued fold.
    ///
    /// A state that holds fixed values has no chains.
    pub(crate) fn snapshot(&self) -> Result<NoiseSnapshot, anyhow::Error> {
        let derived_handle = self.derived().clone();
        let derived_bytes = self
            .client
            .read_one(derived_handle)
            .map_err(|error| anyhow!("the derived values read back failed: {error:?}"))?;
        let derived_words = f32::from_bytes(&derived_bytes);
        let derived = DerivedValues::from_words(derived_words);

        let Some(measurement) = self.measurement.as_ref() else {
            let snapshot = NoiseSnapshot {
                median: None,
                low: None,
                low_unboosted: None,
                temporal_only: None,
                rho: None,
                derived,
            };
            return Ok(snapshot);
        };

        let state_handle = measurement.fold_state.clone();
        let state_bytes = self
            .client
            .read_one(state_handle)
            .map_err(|error| anyhow!("the noise state read back failed: {error:?}"))?;
        let state = f32::from_bytes(&state_bytes);
        let snapshot = NoiseSnapshot::from_state(state, derived);

        Ok(snapshot)
    }
}

impl NoiseSnapshot {
    /// The snapshot of the stream state words `state` and the derived values `derived`.
    pub(crate) fn from_state(state: &[f32], derived: DerivedValues) -> Self {
        let rho_valid = state[STATE_RHO_VALID as usize] != 0.0;
        let rho = rho_valid.then_some(state[STATE_RHO as usize]);

        NoiseSnapshot {
            median: chain(state, STATE_MEDIAN),
            low: chain(state, STATE_LOW),
            low_unboosted: chain(state, STATE_LOW_UNBOOSTED),
            temporal_only: chain(state, STATE_TEMPORAL_ONLY),
            rho,
            derived,
        }
    }
}

/// The per-channel values of the chain starting at `start`, `None` while its flag is clear.
fn chain(state: &[f32], start: u32) -> Option<[f32; NOISE_CHANNELS as usize]> {
    let start = start as usize;
    let valid = state[start] != 0.0;
    let values_start = start + 1;
    let values_end = values_start + NOISE_CHANNELS as usize;

    valid.then(|| {
        let mut values = [0.0f32; NOISE_CHANNELS as usize];
        values.copy_from_slice(&state[values_start..values_end]);

        values
    })
}
