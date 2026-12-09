use cubecl::prelude::*;

use crate::noise::temporal::zero_temporal_stats_on_cut;
use crate::tune::gpu::{read_f32, sync};
use crate::tune::tests::runtime::test_client;

/// The word of the pair stats that holds the cut flag.
pub(super) const CUT_WORD: u32 = 4;
/// More records than one cube covers, so the kernel's stride loop runs.
const RECORDS: usize = 70_001;

/// The records the cut gate leaves, zero when word `cut_word` of `pair_stats` is set.
pub(super) fn gate_on_cut_host(records: &[f32], pair_stats: &[u32], cut_word: u32) -> Vec<f32> {
    let cut = pair_stats[cut_word as usize];
    if cut != 0 {
        return vec![0.0; records.len()];
    }

    records.to_vec()
}

pub(super) fn sample_records() -> Vec<f32> {
    (0..RECORDS).map(|index| 1.0 + index as f32 * 0.5).collect()
}

/// Runs the cut gate on [sample_records] with `pair_stats` and returns the records it leaves.
fn gate_on_cut_gpu(pair_stats: &[u32]) -> Vec<f32> {
    let client = test_client();
    let records = sample_records();
    let record_bytes = f32::as_bytes(&records);
    let stats_bytes = u32::as_bytes(pair_stats);
    let records_handle = client.create_from_slice(record_bytes);
    let stats_handle = client.create_from_slice(stats_bytes);

    let records_len = RECORDS as u32;
    let gated_handle = records_handle.clone();
    zero_temporal_stats_on_cut(&client, gated_handle, records_len, &stats_handle, CUT_WORD);

    let gated = read_f32(&client, &records_handle, RECORDS).expect("the records read back");
    sync(&client).expect("the uploads finish");

    gated
}

#[test]
fn a_cut_pair_zeroes_every_record() {
    let pair_stats = [7, 7, 7, 7, 1];
    let gated = gate_on_cut_gpu(&pair_stats);
    let records = sample_records();
    let expected = gate_on_cut_host(&records, &pair_stats, CUT_WORD);

    assert!(gated.iter().all(|&value| value == 0.0));
    assert_eq!(gated, expected);
}

#[test]
fn a_pair_without_a_cut_keeps_every_record() {
    let pair_stats = [7, 7, 7, 7, 0];
    let gated = gate_on_cut_gpu(&pair_stats);
    let records = sample_records();
    let expected = gate_on_cut_host(&records, &pair_stats, CUT_WORD);

    assert_eq!(gated, records);
    assert_eq!(gated, expected);
}
