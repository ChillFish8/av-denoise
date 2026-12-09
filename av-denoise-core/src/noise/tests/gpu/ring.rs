use cubecl::prelude::*;

use super::{NoiseParityCase, assert_same_bits, cubecl_client, read_cubecl};
use crate::engine::MAX_GRID_1D;
use crate::engine::align::StorageAlign;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError};
use crate::motion::pass::kernels::STATS_CUT;
use crate::noise::NOISE_BLOCK_1D;
use crate::noise::gpu::FrameGeometry;
use crate::noise::gpu::temporal_ring::{zero_temporal_stats_on_cut, zero_temporal_stats_slot};
use crate::noise::temporal::{
    temporal_stats_buf_bytes,
    temporal_stats_slot_len,
    temporal_stats_slot_stride_bytes,
    temporal_stats_slot_view,
    zero_temporal_stats_on_cut as cubecl_zero_temporal_stats_on_cut,
    zero_temporal_stats_slot as cubecl_zero_temporal_stats_slot,
};
use crate::noise::tests::cut_gate::{CUT_WORD, gate_on_cut_host, sample_records};
use crate::testing::test_gpu_client;

/// Frames in each test ring.
const RING_FRAMES: u32 = 4;

/// The ring slots each parity case runs in, the first and the last.
const PARITY_SLOTS: [u32; 2] = [0, RING_FRAMES - 1];

/// The cut word of a pair without a cut and of a pair across one.
const CUT_FLAGS: [u32; 2] = [0, 1];

/// The words a grid capped at [MAX_GRID_1D] covers in one pass.
const ONE_PASS_WORDS: u32 = MAX_GRID_1D * NOISE_BLOCK_1D;

/// A ring of `case` with every word a distinct non-zero value, in the layout `align` pads to.
fn stats_ring(case: NoiseParityCase, align: StorageAlign) -> Vec<f32> {
    let bytes = temporal_stats_buf_bytes(case.width, case.height, case.channels, RING_FRAMES, align);
    let words = bytes / size_of::<f32>();

    (0..words).map(|index| 1.0 + index as f32).collect()
}

/// Pair stats whose cut word holds `flag` and whose other words are set.
fn pair_stats(flag: u32) -> [u32; STATS_CUT as usize + 1] {
    let mut stats = [7; STATS_CUT as usize + 1];
    stats[STATS_CUT as usize] = flag;

    stats
}

/// The view of `slot` in a ring of `case` on the rust-gpu client.
fn slot_range<'a>(
    stats: &'a GpuBuffer,
    case: NoiseParityCase,
    slot: u32,
    align: StorageAlign,
) -> BufferRange<'a> {
    let stride = temporal_stats_slot_stride_bytes(case.width, case.height, case.channels, align);
    let slot_len = temporal_stats_slot_len(case.width, case.height, case.channels);
    let slot_bytes = (slot_len * size_of::<f32>()) as u64;
    let slot_offset = u64::from(slot) * stride;

    stats.range(slot_offset, slot_bytes)
}

/// The device's own storage alignment, which pads ring slots as little as possible.
fn device_align(client: &GpuClient) -> StorageAlign {
    let alignment = client.properties().storage_offset_alignment;
    StorageAlign::new(alignment)
}

fn cubecl_zero_slot(
    client: &Client,
    case: NoiseParityCase,
    ring: &[f32],
    slot: u32,
    align: StorageAlign,
) -> Vec<f32> {
    let ring_bytes = f32::as_bytes(ring);
    let stats = client.create_from_slice(ring_bytes);
    cubecl_zero_temporal_stats_slot(
        client,
        &stats,
        case.width,
        case.height,
        case.channels,
        slot,
        align,
    );

    read_cubecl(client, stats)
}

fn rust_gpu_zero_slot(
    client: &GpuClient,
    case: NoiseParityCase,
    ring: &[f32],
    slot: u32,
    align: StorageAlign,
) -> Vec<f32> {
    let stats = client.upload(ring).expect("upload the ring");
    let geometry = case.geometry();
    let queued = zero_temporal_stats_slot(client, &stats, geometry, case.channels, slot, align);
    queued.expect("the zero queues");

    client.read(&stats).expect("read the ring")
}

fn cubecl_cut_gate(
    client: &Client,
    case: NoiseParityCase,
    ring: &[f32],
    slot: u32,
    align: StorageAlign,
    flag: u32,
) -> Vec<f32> {
    let ring_bytes = f32::as_bytes(ring);
    let stats = client.create_from_slice(ring_bytes);
    let flags = pair_stats(flag);
    let flags_bytes = u32::as_bytes(&flags);
    let flags_handle = client.create_from_slice(flags_bytes);
    let records = temporal_stats_slot_view(
        &stats,
        case.width,
        case.height,
        case.channels,
        RING_FRAMES,
        slot,
        align,
    );
    let records_len = temporal_stats_slot_len(case.width, case.height, case.channels) as u32;
    cubecl_zero_temporal_stats_on_cut(client, records, records_len, &flags_handle, STATS_CUT);

    read_cubecl(client, stats)
}

fn rust_gpu_cut_gate(
    client: &GpuClient,
    case: NoiseParityCase,
    ring: &[f32],
    slot: u32,
    align: StorageAlign,
    flag: u32,
) -> Vec<f32> {
    let stats = client.upload(ring).expect("upload the ring");
    let flags = pair_stats(flag);
    let flags_buffer = client.upload(&flags).expect("upload the pair stats");
    let records = slot_range(&stats, case, slot, align);
    let queued = zero_temporal_stats_on_cut(client, records, &flags_buffer, STATS_CUT);
    queued.expect("the cut gate queues");

    client.read(&stats).expect("read the ring")
}

/// Runs the cut gate over [sample_records] with `pair_stats` and returns the records it leaves.
fn gate_on_cut_rust_gpu(pair_stats: &[u32]) -> Vec<f32> {
    let gpu = test_gpu_client();
    let records = sample_records();
    let records_buffer = gpu.upload(&records).expect("upload the records");
    let stats_buffer = gpu.upload(pair_stats).expect("upload the pair stats");

    let queued = zero_temporal_stats_on_cut(&gpu, records_buffer.whole(), &stats_buffer, CUT_WORD);
    queued.expect("the cut gate queues");

    gpu.read(&records_buffer).expect("read the records")
}

#[test]
fn zero_temporal_stats_slot_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = StorageAlign::from_client(&cubecl);

    for case in NoiseParityCase::all() {
        let ring = stats_ring(case, align);

        for slot in PARITY_SLOTS {
            let expected = cubecl_zero_slot(&cubecl, case, &ring, slot, align);
            let got = rust_gpu_zero_slot(&gpu, case, &ring, slot, align);

            let label = format!("{case:?} slot {slot}");
            assert_same_bits(&label, &expected, &got);
        }
    }
}

#[test]
fn zero_temporal_stats_on_cut_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = StorageAlign::from_client(&cubecl);

    for case in NoiseParityCase::all() {
        let ring = stats_ring(case, align);

        for slot in PARITY_SLOTS {
            for flag in CUT_FLAGS {
                let expected = cubecl_cut_gate(&cubecl, case, &ring, slot, align, flag);
                let got = rust_gpu_cut_gate(&gpu, case, &ring, slot, align, flag);

                let label = format!("{case:?} slot {slot} cut {flag}");
                assert_same_bits(&label, &expected, &got);
            }
        }
    }
}

#[test]
fn the_last_slot_of_an_unpadded_ring_ends_at_the_buffer_end_on_rust_gpu() {
    let gpu = test_gpu_client();
    let align = device_align(&gpu);
    let case = NoiseParityCase {
        width: 641,
        height: 359,
        channels: 1,
    };
    let slot = RING_FRAMES - 1;
    let ring = stats_ring(case, align);
    let stride = temporal_stats_slot_stride_bytes(case.width, case.height, case.channels, align);
    let slot_len = temporal_stats_slot_len(case.width, case.height, case.channels);
    let slot_start = slot as usize * stride as usize / size_of::<f32>();
    assert_eq!(
        slot_start + slot_len,
        ring.len(),
        "the last slot ends at the buffer end"
    );

    let zeroed = rust_gpu_zero_slot(&gpu, case, &ring, slot, align);
    let gated = rust_gpu_cut_gate(&gpu, case, &ring, slot, align, 1);

    for result in [zeroed, gated] {
        assert!(result[slot_start..].iter().all(|&value| value == 0.0));
        assert_eq!(
            result[..slot_start],
            ring[..slot_start],
            "a word before the last slot changed"
        );
    }
}

#[test]
fn zero_temporal_stats_slot_runs_every_pass_of_a_capped_grid() {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: 16_384,
        height: 32_784,
        channels: 2,
    };
    let slot_len = temporal_stats_slot_len(case.width, case.height, case.channels);
    assert!(slot_len > ONE_PASS_WORDS as usize, "the slot fits in one pass");

    let align = device_align(&gpu);
    let ring = vec![1.0_f32; slot_len];
    let stats = gpu.upload(&ring).expect("upload the ring");
    let geometry = case.geometry();
    let queued = zero_temporal_stats_slot(&gpu, &stats, geometry, case.channels, 0, align);
    queued.expect("the zero queues");

    let zeroed: Vec<f32> = gpu.read(&stats).expect("read the ring");
    assert!(
        zeroed.iter().all(|&value| value == 0.0),
        "a word past the first pass kept its value"
    );
}

#[test]
fn zero_temporal_stats_on_cut_runs_every_pass_of_a_capped_grid() {
    let gpu = test_gpu_client();
    let records_len = ONE_PASS_WORDS as usize + 1_000;
    let records = vec![1.0_f32; records_len];
    let records_buffer = gpu.upload(&records).expect("upload the records");
    let flags = pair_stats(1);
    let flags_buffer = gpu.upload(&flags).expect("upload the pair stats");

    let queued = zero_temporal_stats_on_cut(&gpu, records_buffer.whole(), &flags_buffer, STATS_CUT);
    queued.expect("the cut gate queues");

    let gated: Vec<f32> = gpu.read(&records_buffer).expect("read the records");
    assert!(
        gated.iter().all(|&value| value == 0.0),
        "a word past the first pass kept its value"
    );
}

#[test]
fn a_cut_pair_zeroes_every_record_on_rust_gpu() {
    let pair_stats = [7, 7, 7, 7, 1];
    let gated = gate_on_cut_rust_gpu(&pair_stats);
    let records = sample_records();
    let expected = gate_on_cut_host(&records, &pair_stats, CUT_WORD);

    assert!(gated.iter().all(|&value| value == 0.0));
    assert_eq!(gated, expected);
}

#[test]
fn a_pair_without_a_cut_keeps_every_record_on_rust_gpu() {
    let pair_stats = [7, 7, 7, 7, 0];
    let gated = gate_on_cut_rust_gpu(&pair_stats);
    let records = sample_records();
    let expected = gate_on_cut_host(&records, &pair_stats, CUT_WORD);

    assert_eq!(gated, records);
    assert_eq!(gated, expected);
}

#[test]
fn an_empty_frame_zeroes_nothing() {
    let gpu = test_gpu_client();
    let ring = [1.0_f32; 16];
    let stats = gpu.upload(&ring).expect("upload the ring");
    let align = device_align(&gpu);
    let geometry = FrameGeometry { width: 0, height: 8 };

    let queued = zero_temporal_stats_slot(&gpu, &stats, geometry, 1, 0, align);
    queued.expect("an empty frame queues");

    let kept: Vec<f32> = gpu.read(&stats).expect("read the ring");
    assert_eq!(kept, ring);
}

#[test]
fn a_slot_past_the_ring_is_refused() {
    let gpu = test_gpu_client();
    let case = NoiseParityCase {
        width: 64,
        height: 64,
        channels: 1,
    };
    let align = device_align(&gpu);
    let ring = stats_ring(case, align);
    let stats = gpu.upload(&ring).expect("upload the ring");
    let geometry = case.geometry();

    let refused = zero_temporal_stats_slot(&gpu, &stats, geometry, case.channels, RING_FRAMES, align);
    assert!(
        matches!(refused, Err(GpuError::BindingRange { .. })),
        "a slot past the ring gave {refused:?}"
    );
}

#[test]
fn pair_stats_short_of_the_cut_word_are_refused() {
    let gpu = test_gpu_client();
    let words = [1.0_f32; 64];
    let records = gpu.upload(&words).expect("upload the records");
    let short_stats = [0_u32; STATS_CUT as usize];
    let flags = gpu.upload(&short_stats).expect("upload the pair stats");

    let refused = zero_temporal_stats_on_cut(&gpu, records.whole(), &flags, STATS_CUT);
    assert!(
        matches!(refused, Err(GpuError::BindingRange { .. })),
        "pair stats without the cut word gave {refused:?}"
    );
}
