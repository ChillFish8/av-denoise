use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{READING_WORDS, RESULTS_PER_SLOT};
use crate::helpers::{read_unchecked, write_unchecked};

/// Threads in the one [noise_record] workgroup.
const RECORD_THREADS: u32 = 256;

const _: () = assert!(
    READING_WORDS <= RECORD_THREADS,
    "noise_record needs a thread per reading word"
);

/// Push constants for [noise_record].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NoiseRecordParams {
    /// The ring slot to copy from.
    pub slot: u32,
    /// The history slot to copy into.
    pub history_slot: u32,
}

/// Copies ring slot `slot`'s reading and Immerkær abs sums into history slot `history_slot`.
///
/// One workgroup covers every word, one word per thread. Each thread reads from a clamped word
/// before its bounds checks, so the descriptors load ahead of any branch.
#[spirv(compute(threads(256)))]
pub fn noise_record(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &NoiseRecordParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] readings: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] results: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] records: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] history_results: &mut [f32],
) {
    let index = global_id.x;
    let reading_word = index.min(READING_WORDS - 1);
    let reading_source = params.slot * READING_WORDS + reading_word;
    let reading = read_unchecked(readings, reading_source);
    let result_word = index.min(RESULTS_PER_SLOT - 1);
    let result_source = params.slot * RESULTS_PER_SLOT + result_word;
    let result = read_unchecked(results, result_source);

    if index < READING_WORDS {
        let target = params.history_slot * READING_WORDS + index;
        write_unchecked(records, target, reading);
    }

    if index < RESULTS_PER_SLOT {
        let target = params.history_slot * RESULTS_PER_SLOT + index;
        write_unchecked(history_results, target, result);
    }
}
