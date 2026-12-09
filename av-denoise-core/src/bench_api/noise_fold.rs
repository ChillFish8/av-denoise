use anyhow::Context;
use cubecl::prelude::*;

use super::noise_reading::{NoiseReading, READING_RING_RADIUS, full_window};
use crate::gpu::{GpuClient, GpuError};
use crate::noise::gpu::fold::{GpuNoiseFold, fold_history};
use crate::noise::gpu::history::GpuReadingHistory;
use crate::noise::{DerivedValues, IMMERKAER_LANES, READING_WORDS};
use crate::tune::gpu::read_f32;

/// The words of a reading history, slot after slot.
pub struct HistoryWords {
    /// [READING_WORDS](crate::noise::READING_WORDS) values per slot.
    pub(crate) records: Vec<f32>,
    /// One Immerkær abs sum per channel slot, per history slot.
    pub(crate) results: Vec<f32>,
}

impl HistoryWords {
    /// Reads every slot of `reading`'s history back from `client`.
    pub fn read(client: &Client, reading: &NoiseReading) -> Result<Self, anyhow::Error> {
        let history = reading
            .state
            .reading_history()
            .context("a measuring state keeps a history")?;
        let slots = history.capacity() as usize;
        let records_len = slots * READING_WORDS as usize;
        let results_len = slots * IMMERKAER_LANES as usize;
        let records = read_f32(client, history.records(), records_len)?;
        let results = read_f32(client, history.results(), results_len)?;

        Ok(Self { records, results })
    }
}

/// The rust-gpu history and fold buffers of a [NoiseReading].
pub struct GpuWindowFold {
    /// The history the fold reads.
    history: GpuReadingHistory,
    /// The buffers the fold writes.
    fold: GpuNoiseFold,
}

impl GpuWindowFold {
    /// The fold `reading` runs on its `width` by `height` plane of `channels` channels, over a
    /// history holding `history`.
    pub fn new(
        client: &GpuClient,
        reading: &NoiseReading,
        history: &HistoryWords,
        width: u32,
        height: u32,
        channels: u32,
    ) -> Result<Self, GpuError> {
        let gpu_history =
            GpuReadingHistory::from_words(client, READING_RING_RADIUS, &history.records, &history.results)?;
        let settings = reading.state.settings();
        let fold = GpuNoiseFold::new(
            client,
            width,
            height,
            channels,
            settings.fold,
            DerivedValues::default(),
        )?;

        Ok(Self {
            history: gpu_history,
            fold,
        })
    }

    /// Queues a window fold over a full window of the history, as
    /// [NoiseReading::queue_window_fold] does.
    pub fn queue(&self, client: &GpuClient) -> Result<(), GpuError> {
        let bounds = full_window();
        fold_history(client, &self.fold, &self.history, bounds, None)
    }
}
