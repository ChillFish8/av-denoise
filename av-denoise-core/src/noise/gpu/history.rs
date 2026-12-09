use crate::gpu::shader_index::NOISE_RECORD;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};
use crate::noise::history::history_capacity;
use crate::noise::reading::READING_WORDS;
use crate::noise::spatial::RESULTS_PER_SLOT;

const _: () = assert!(
    READING_WORDS <= NOISE_RECORD.workgroup[0],
    "noise_record needs a thread per reading word"
);

/// The bytes of one `f32` word.
const WORD_BYTES: u64 = size_of::<f32>() as u64;

/// The readings of the latest stream frames, one slot per frame.
///
/// Stream frame `frame` lives in slot `frame % capacity`. Each slot holds the frame's reading
/// record and its Immerkær abs sums.
pub struct GpuReadingHistory {
    capacity: u32,
    /// [READING_WORDS](crate::noise::reading::READING_WORDS) values per slot.
    records: GpuBuffer,
    /// [RESULTS_PER_SLOT](crate::noise::spatial::RESULTS_PER_SLOT) values per slot.
    results: GpuBuffer,
}

impl GpuReadingHistory {
    /// A zeroed history for a stream with `temporal_radius`.
    pub fn new(client: &GpuClient, temporal_radius: u32) -> Result<GpuReadingHistory, GpuError> {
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
    #[cfg(test)]
    pub(crate) fn from_words(
        client: &GpuClient,
        temporal_radius: u32,
        records: &[f32],
        results: &[f32],
    ) -> Result<GpuReadingHistory, GpuError> {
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
    ) -> Result<GpuReadingHistory, GpuError> {
        let records = client.upload(records)?;
        let results = client.upload(results)?;

        Ok(GpuReadingHistory {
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
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the CubeCL noise path records the readings, so only the tests run it"
    )
)]
pub fn record_reading(
    client: &GpuClient,
    readings: &GpuBuffer,
    results: &GpuBuffer,
    history: &GpuReadingHistory,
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
