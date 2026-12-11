use crate::noise::gpu::temporal_ring::zero_temporal_stats_on_cut;
use crate::testing::test_gpu_client;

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
    let client = test_gpu_client();
    let records = sample_records();
    let records_buffer = client.upload(&records).expect("upload records");
    let stats_buffer = client.upload(pair_stats).expect("upload pair stats");

    zero_temporal_stats_on_cut(&client, records_buffer.whole(), &stats_buffer, CUT_WORD)
        .expect("cut gate queues");

    client.read(&records_buffer).expect("the records read back")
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
