use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::noise::{
    DerivedValues,
    GRAIN_AUTOCOV_WORDS,
    ReadingHistory,
    grain_lag_weights,
    launch_grain_autocov,
};
use crate::tune::gpu::zeroed_words;

/// The temporal radius of nl4d's default window, which sizes the bench's history.
const BENCH_RING_RADIUS: u32 = 2;

/// The buffers one grain autocovariance launch reads and writes.
pub struct GrainAutocov {
    client: Client,
    history: ReadingHistory,
    derived: Handle,
    weights: Handle,
    table: Handle,
}

impl GrainAutocov {
    /// A zeroed reading history and the default derived values.
    pub fn new(client: &Client) -> Self {
        let history = ReadingHistory::new(client, BENCH_RING_RADIUS);
        let derived_words = DerivedValues::default().to_words();
        let derived_bytes = f32::as_bytes(&derived_words);
        let derived = client.create_from_slice(derived_bytes);
        let lag_weights = grain_lag_weights();
        let weights_bytes = f32::as_bytes(&lag_weights);
        let weights = client.create_from_slice(weights_bytes);
        let table = zeroed_words(client, GRAIN_AUTOCOV_WORDS as usize);

        Self {
            client: client.clone(),
            history,
            derived,
            weights,
            table,
        }
    }

    /// Queues the table of stream frame `frame`.
    pub fn queue(&self, frame: u32) {
        launch_grain_autocov(
            &self.client,
            &self.history,
            &self.derived,
            &self.weights,
            &self.table,
            frame,
        );
    }
}
