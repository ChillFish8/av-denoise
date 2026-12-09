use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::engine::align::StorageAlign;
use crate::noise::{
    DerivedValues,
    FoldSettings,
    NOISE_WINDOW_LEN,
    NOISE_WINDOW_RADIUS,
    NoiseSettings,
    NoiseShape,
    NoiseState,
    ReadingSettings,
    WindowBounds,
};

/// The temporal radius a reading's history is sized for.
pub(super) const READING_RING_RADIUS: u32 = 1;

/// One launch of a slot's reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadingStage {
    BlockDerive,
    BlockAccept,
    SampleFinish,
}

/// What a reading builds and what its folds write.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReadingOptions {
    /// The search radius of the NLM offset tables every fold writes.
    pub offset_tables: Option<u32>,
    /// Whether a luma reading measures each frame's band rms.
    pub frame_spectrum: bool,
}

/// A two-slot noise state whose slot 1 holds the stats of `ring`'s second frame against its first.
pub struct NoiseReading {
    /// The state that measures, records and folds.
    pub(super) state: NoiseState,
}

impl NoiseReading {
    /// Measures the stats of a two-frame `ring` of `width` by `height` frames, building what
    /// `options` asks for.
    pub fn new(
        client: &Client,
        width: u32,
        height: u32,
        channels: u32,
        ring: &Handle,
        options: ReadingOptions,
    ) -> Result<Self, anyhow::Error> {
        let shape = NoiseShape {
            width,
            height,
            channels,
            frames: 2,
            ring_radius: READING_RING_RADIUS,
            temporal: true,
            align: StorageAlign::from_client(client),
        };
        let settings = ReadingSettings {
            frame_spectrum: options.frame_spectrum,
        };
        let fold = FoldSettings {
            offset_tables: options.offset_tables,
            ..FoldSettings::default()
        };
        let noise_settings = NoiseSettings {
            reading: settings,
            fold,
        };
        let state = NoiseState::new(client, shape, noise_settings, DerivedValues::default());
        state.queue_still_stats(ring, 1, 0)?;

        Ok(Self { state })
    }

    /// Queues every launch of the reading that runs before `stage`.
    pub fn queue_before(&self, stage: ReadingStage) {
        if stage == ReadingStage::BlockDerive {
            return;
        }

        self.state.queue_block_derive(1);
        self.state.queue_immerkaer_batch();

        if stage == ReadingStage::BlockAccept {
            return;
        }

        self.state.queue_block_accept(1);
        self.state.queue_sample_batch();
    }

    /// Queues the launch of `stage`.
    pub fn queue_stage(&self, stage: ReadingStage) {
        match stage {
            ReadingStage::BlockDerive => self.state.queue_block_derive(1),
            ReadingStage::BlockAccept => self.state.queue_block_accept(1),
            ReadingStage::SampleFinish => self.state.queue_sample_finish(1),
        };
    }

    /// Queues the band rms of `ring`'s second frame into slot 1's reading, returning how many
    /// launches that took.
    pub fn queue_spectrum(&self, ring: &Handle) -> u32 {
        self.state.queue_spectrum(ring, 1)
    }

    /// Queues every launch of the reading.
    pub fn queue_reading(&self) {
        self.queue_before(ReadingStage::SampleFinish);
        self.queue_stage(ReadingStage::SampleFinish);
    }

    /// Queues the copy of slot 1's reading into the history as stream frame 0.
    pub fn queue_record(&self) {
        self.state.record_reading(1, 0);
    }

    /// Queues the copies of slot 1's reading into the history as every frame of a full window.
    pub fn record_window(&self) {
        for frame in 0..NOISE_WINDOW_LEN {
            self.state.record_reading(1, frame);
        }
    }

    /// Queues a window fold over a full window of the recorded history.
    ///
    /// # Errors
    ///
    /// Returns an error before [Self::record_window] has run.
    pub fn queue_window_fold(&self) -> Result<(), anyhow::Error> {
        let bounds = full_window();
        self.state.queue_window_fold(bounds)
    }
}

/// A full window around the middle of the first [NOISE_WINDOW_LEN] stream frames.
pub(super) fn full_window() -> WindowBounds {
    let newest = NOISE_WINDOW_LEN - 1;
    WindowBounds::around(NOISE_WINDOW_RADIUS, newest)
}
