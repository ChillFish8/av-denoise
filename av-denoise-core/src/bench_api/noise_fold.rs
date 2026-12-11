use crate::gpu::{GpuClient, GpuError};
use crate::noise::gpu::fold::{GpuNoiseFold, fold_history};
use crate::noise::gpu::history::GpuReadingHistory;
use crate::noise::{
    DerivedValues,
    FoldSettings,
    IMMERKAER_LANES,
    NOISE_WINDOW_LEN,
    NOISE_WINDOW_RADIUS,
    READING_WORDS,
    WindowBounds,
    history_capacity,
};

const READING_RING_RADIUS: u32 = 1;

/// The words of a reading history, slot after slot.
pub struct HistoryWords {
    /// [READING_WORDS](crate::noise::READING_WORDS) values per slot.
    pub(crate) records: Vec<f32>,
    /// One Immerkær abs sum per channel slot, per history slot.
    pub(crate) results: Vec<f32>,
}

impl HistoryWords {
    /// A synthetic reading history filled with representative noise readings.
    pub fn synthetic() -> Self {
        let slots = history_capacity(READING_RING_RADIUS) as usize;
        let records = vec![0.01_f32; slots * READING_WORDS as usize];
        let results = vec![100.0_f32; slots * IMMERKAER_LANES as usize];

        Self { records, results }
    }
}

/// The rust-gpu history and fold buffers for benchmarking window folds.
pub struct GpuWindowFold {
    history: GpuReadingHistory,
    fold: GpuNoiseFold,
}

impl GpuWindowFold {
    pub fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        channels: u32,
        offset_tables: Option<u32>,
        history: &HistoryWords,
    ) -> Result<Self, GpuError> {
        let gpu_history =
            GpuReadingHistory::from_words(client, READING_RING_RADIUS, &history.records, &history.results)?;
        let fold_settings = FoldSettings {
            offset_tables,
            ..FoldSettings::default()
        };
        let fold = GpuNoiseFold::new(
            client,
            width,
            height,
            channels,
            fold_settings,
            DerivedValues::default(),
        )?;

        Ok(Self {
            history: gpu_history,
            fold,
        })
    }

    /// Queues a window fold over a full window of the history.
    pub fn queue(&self, client: &GpuClient) -> Result<(), GpuError> {
        let newest = NOISE_WINDOW_LEN - 1;
        let bounds = WindowBounds::around(NOISE_WINDOW_RADIUS, newest);
        fold_history(client, &self.fold, &self.history, bounds, None)
    }
}
