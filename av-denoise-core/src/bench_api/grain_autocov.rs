use cubecl::prelude::*;
use cubecl::server::Handle;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::gpu::grain_autocov::launch_grain_autocov as launch_gpu_grain_autocov;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::gpu::history::GpuReadingHistory;
use crate::noise::{
    DerivedValues,
    GRAIN_AUTOCOV_WORDS,
    GRAIN_LAGS,
    ReadingHistory,
    grain_lag_weights,
    launch_grain_autocov,
};
use crate::tune::gpu::zeroed_words;

/// The temporal radius of nl4d's default window, which sizes the bench's history.
const BENCH_RING_RADIUS: u32 = 2;

/// A grain autocovariance of `level` squared at lag 0 that halves with each step along either axis.
pub fn decaying_grain_table(level: f32) -> Vec<f32> {
    let lag_zero = level * level;
    let mut table = Vec::with_capacity(GRAIN_AUTOCOV_WORDS as usize);

    for dy in 0..GRAIN_LAGS {
        for dx in 0..GRAIN_LAGS {
            let decay = 0.5f32.powi((dx + dy) as i32);
            table.push(lag_zero * decay);
        }
    }

    table
}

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

/// The rust-gpu buffers one grain autocovariance launch reads and writes.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub struct GpuGrainAutocov {
    /// The reading history the launch reads its residual from.
    history: GpuReadingHistory,
    /// The derived noise values.
    derived: GpuBuffer,
    /// The weight of each autocovariance lag.
    weights: GpuBuffer,
    /// The autocovariance table the launch writes.
    table: GpuBuffer,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl GpuGrainAutocov {
    /// A zeroed reading history and the default derived values, as [GrainAutocov::new] holds.
    pub fn new(client: &GpuClient) -> Result<Self, GpuError> {
        let history = GpuReadingHistory::new(client, BENCH_RING_RADIUS)?;
        let derived_words = DerivedValues::default().to_words();
        let derived = client.upload(&derived_words)?;
        let lag_weights = grain_lag_weights();
        let weights = client.upload(&lag_weights)?;
        let table_words = [0.0_f32; GRAIN_AUTOCOV_WORDS as usize];
        let table = client.upload(&table_words)?;

        Ok(Self {
            history,
            derived,
            weights,
            table,
        })
    }

    /// Queues the table of stream frame `frame`.
    pub fn queue(&self, client: &GpuClient, frame: u32) -> Result<(), GpuError> {
        launch_gpu_grain_autocov(
            client,
            &self.history,
            &self.derived,
            &self.weights,
            &self.table,
            frame,
        )
    }
}
