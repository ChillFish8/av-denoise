#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::sync::atomic::Ordering;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use anyhow::ensure;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::WORD_BYTES;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::reading::READING_WORDS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::spatial::RESULTS_PER_SLOT;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::state::NoiseState;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::NOISE_RECORD;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};

/// The frames a noise window reaches on each side of its centre.
pub(crate) const NOISE_WINDOW_RADIUS: u32 = 8;
/// The most frames one noise window holds.
pub(crate) const NOISE_WINDOW_LEN: u32 = 2 * NOISE_WINDOW_RADIUS + 1;

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    READING_WORDS <= NOISE_RECORD.workgroup[0],
    "noise_record needs a thread per reading word"
);

/// The history slots a stream with `temporal_radius` keeps.
///
/// Covers the inclusive tail-flush span
/// `centre - NOISE_WINDOW_RADIUS..=centre + temporal_radius + lookahead_frames(temporal_radius) - 1`
/// even after `release_held_frame` records every remaining look-ahead frame.
pub(crate) fn history_capacity(temporal_radius: u32) -> u32 {
    NOISE_WINDOW_RADIUS + temporal_radius + crate::front::lookahead_frames(temporal_radius)
}

/// The stream frames one window fold reads, inclusive at both ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindowBounds {
    centre: u32,
    first: u32,
    last: u32,
}

impl WindowBounds {
    /// The window centred on frame `centre` of a stream whose newest recorded frame is `newest`.
    ///
    /// The window shortens where it would reach before frame 0 or past `newest`.
    pub(crate) fn around(centre: u32, newest: u32) -> Self {
        assert!(
            centre <= newest,
            "the centre {centre} is past the newest frame {newest}"
        );

        let first = centre.saturating_sub(NOISE_WINDOW_RADIUS);
        let reach = centre + NOISE_WINDOW_RADIUS;
        let last = reach.min(newest);

        Self { centre, first, last }
    }

    pub(crate) fn centre(&self) -> u32 {
        self.centre
    }

    pub(crate) fn first(&self) -> u32 {
        self.first
    }

    pub(crate) fn last(&self) -> u32 {
        self.last
    }

    pub(crate) fn len(&self) -> u32 {
        self.last - self.first + 1
    }
}

/// The readings of the latest stream frames, one slot per frame.
///
/// Stream frame `frame` lives in slot `frame % capacity`. Each slot holds the frame's reading
/// record and its Immerkær abs sums.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub struct ReadingHistory {
    /// The slots in each buffer.
    capacity: u32,
    /// [READING_WORDS](crate::noise::reading::READING_WORDS) values per slot.
    records: GpuBuffer,
    /// [RESULTS_PER_SLOT](crate::noise::spatial::RESULTS_PER_SLOT) values per slot.
    results: GpuBuffer,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl ReadingHistory {
    /// A zeroed history for a stream with `temporal_radius`.
    pub fn new(client: &GpuClient, temporal_radius: u32) -> Result<ReadingHistory, GpuError> {
        let capacity = history_capacity(temporal_radius);
        let slots = capacity as usize;
        let records_words = vec![0.0_f32; slots * READING_WORDS as usize];
        let results_words = vec![0.0_f32; slots * RESULTS_PER_SLOT];

        Self::upload(client, capacity, &records_words, &results_words)
    }

    /// A history whose slots hold `records` and `results`, laid out slot after slot.
    ///
    /// # Panics
    ///
    /// Panics when a buffer does not hold exactly one entry per slot.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn from_words(
        client: &GpuClient,
        temporal_radius: u32,
        records: &[f32],
        results: &[f32],
    ) -> Result<ReadingHistory, GpuError> {
        let capacity = history_capacity(temporal_radius);
        let slots = capacity as usize;
        assert_eq!(
            records.len(),
            slots * READING_WORDS as usize,
            "one record per slot"
        );
        assert_eq!(
            results.len(),
            slots * RESULTS_PER_SLOT,
            "one results row per slot"
        );

        Self::upload(client, capacity, records, results)
    }

    fn upload(
        client: &GpuClient,
        capacity: u32,
        records: &[f32],
        results: &[f32],
    ) -> Result<ReadingHistory, GpuError> {
        let records = client.upload(records)?;
        let results = client.upload(results)?;

        Ok(ReadingHistory {
            capacity,
            records,
            results,
        })
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn records(&self) -> &GpuBuffer {
        &self.records
    }

    pub fn results(&self) -> &GpuBuffer {
        &self.results
    }

    /// The history slot stream frame `frame` lives in.
    pub fn slot_of(&self, frame: u32) -> u32 {
        frame % self.capacity
    }
}

/// Queues the copy of ring slot `slot`'s reading and Immerkær abs sums into the history slot of
/// stream frame `frame`, in one launch.
///
/// `readings` holds [READING_WORDS](crate::noise::reading::READING_WORDS) values per ring slot and
/// `results` holds [RESULTS_PER_SLOT](crate::noise::spatial::RESULTS_PER_SLOT) per ring slot. Both
/// must reach slot `slot`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn record_reading(
    client: &GpuClient,
    readings: &GpuBuffer,
    results: &GpuBuffer,
    history: &ReadingHistory,
    slot: u32,
    frame: u32,
) -> Result<(), GpuError> {
    let history_slot = history.slot_of(frame);
    let slots = u64::from(slot + 1);
    let readings_bytes = slots * u64::from(READING_WORDS) * WORD_BYTES;
    let results_bytes = slots * RESULTS_PER_SLOT as u64 * WORD_BYTES;

    let push = [slot, history_slot];
    let bindings = [
        readings.range(0, readings_bytes),
        results.range(0, results_bytes),
        history.records.whole(),
        history.results.whole(),
    ];
    let launch = Launch {
        kernel: &NOISE_RECORD,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [1, 1, 1],
    };
    client.dispatch(&launch)
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl NoiseState {
    /// Queues the copy of ring slot `slot`'s reading and Immerkær abs sums into the history slot
    /// of stream frame `frame`, in one launch.
    ///
    /// The stream then counts every frame up to `frame` as recorded. A state that holds fixed
    /// values queues nothing.
    pub(crate) fn record_reading(&self, slot: u32, frame: u32) -> Result<(), GpuError> {
        let Some(measurement) = self.measurement.as_ref() else {
            return Ok(());
        };

        record_reading(
            &self.client,
            &measurement.readings,
            &measurement.results,
            &measurement.history,
            slot,
            frame,
        )?;

        let count = frame + 1;
        measurement.recorded.fetch_max(count, Ordering::Relaxed);

        Ok(())
    }

    /// The readings of the latest stream frames, `None` for a state that holds fixed values.
    pub(crate) fn reading_history(&self) -> Option<&ReadingHistory> {
        self.measurement.as_ref().map(|measurement| &measurement.history)
    }

    /// The stream frames recorded since the last reset, 0 for a state that holds fixed values.
    pub(crate) fn stream_frame_count(&self) -> u32 {
        let Some(measurement) = self.measurement.as_ref() else {
            return 0;
        };

        measurement.recorded.load(Ordering::Relaxed)
    }

    /// Checks that `bounds` lies within the frames recorded since the last reset.
    pub(super) fn check_recorded(&self, bounds: WindowBounds) -> Result<(), anyhow::Error> {
        let recorded = self.stream_frame_count();
        let last = bounds.last();
        ensure!(
            last < recorded,
            "the window reaches frame {last} of the {recorded} recorded since the reset"
        );

        Ok(())
    }
}
