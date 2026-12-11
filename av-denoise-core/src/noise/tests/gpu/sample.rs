use std::collections::BTreeSet;

use super::device_align;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::noise::gpu::FrameGeometry;
use crate::noise::gpu::select::GpuSelectBatch;
use crate::noise::gpu::slot::{FINISH_VARIANTS, GpuReadingScratch, ReadingViews, queue_reading};
use crate::noise::reading::{READING_BANDS, READING_WORDS, ReadingRecord};
use crate::noise::select::order_key_host;
use crate::noise::spatial::{noise_partials_slot_stride_bytes, partials_len};
use crate::noise::state::BLOCK_FIELDS;
use crate::noise::temporal::{temporal_stats_slot_len, temporal_stats_slot_stride_bytes};
use crate::noise::tests::records::hashed_partials;
use crate::noise::tests::sample::channels::{
    check_a_channel_1_moving_texture_block_is_excluded_from_channel_1_only,
    check_a_channel_1_only_moved_texture_block_is_excluded_from_channel_1,
    check_a_starved_channel_1_leaves_channel_0_valid,
    check_an_untrusted_channel_0_leaves_channel_1_valid,
    check_an_untrusted_channel_1_reference_matches_the_host,
    check_each_channel_rejects_its_own_outliers,
};
use crate::noise::tests::sample::gating::{
    check_a_radius_zero_state_reads_immerkaer_only,
    check_a_static_frame_reading_matches_the_host_within_two_ulp,
    check_a_textured_remainder_with_no_spread_has_no_sample,
    check_a_zeroed_slot_has_no_sample,
    check_an_outlier_above_five_times_the_quartile_is_rejected,
    check_letterboxed_frames_take_the_same_none_path_as_the_host,
    check_power_of_two_shapes_give_the_host_fraction_and_counts_exactly,
    check_ragged_frames_match_the_host_reading,
    check_the_immerkaer_quartile_matches_the_host_within_two_ulp,
    check_the_reading_is_identical_across_runs,
    check_the_static_fraction_gate_matches_the_host_at_its_boundary,
};
use crate::noise::tests::sample::moved::{
    check_a_reading_with_every_sigma_left_out_has_no_sample,
    check_gpu_sample_matches_host_reference_with_moved_blocks,
};
use crate::noise::tests::sample::{
    MAX_ULPS,
    Plane,
    ReadingOutput,
    accepted_indices,
    assert_immerkaer_matches,
    assert_reading_matches,
    assert_sample_matches,
    host_reading,
    moving_block,
    recorded,
    static_blocks,
};
use crate::testing::test_gpu_client;

/// The workgroup sizes the finish runs on.
const FINISH_THREADS: [u32; 2] = [256, 1024];

/// The workgroup size of the finish the twins run on.
const TWIN_THREADS: u32 = 1024;

/// The ring slot each parity case reads, whose views end at the end of their buffers.
const PARITY_SLOT: u32 = 1;

/// The launches one reading queues with temporal stats.
const TEMPORAL_LAUNCHES: u32 = 9;

/// The launches one reading queues without temporal stats.
const SPATIAL_LAUNCHES: u32 = 5;

/// The starting value of every reading word, so a word the finish writes in error shows.
const READING_FILL: f32 = -3.0;

/// One slot's stats, as the stats kernels leave them.
#[derive(Clone, Copy)]
struct SlotInput<'a> {
    /// The slot's Immerkær partials.
    partials: &'a [f32],
    /// The slot's temporal stats records, empty without temporal stats.
    records: &'a [f32],
}

/// The stats rings and readings one rust-gpu reading reads and writes.
struct RustGpuRing {
    /// One padded region of partials per slot.
    partials: GpuBuffer,
    /// The bytes between two partials regions.
    partials_stride: u64,
    /// One padded region of records per slot, with temporal stats.
    records: Option<GpuBuffer>,
    /// The bytes between two records regions.
    records_stride: u64,
    /// One reading per slot.
    readings: GpuBuffer,
}

impl RustGpuRing {
    /// A ring holding `slots` in order, with readings starting at `fill`.
    ///
    /// The last slot of each ring ends at the end of its buffer.
    fn new(client: &GpuClient, plane: Plane, temporal: bool, slots: &[SlotInput<'_>], fill: f32) -> Self {
        let align = device_align(client);
        let word = size_of::<f32>();
        let partials_stride = noise_partials_slot_stride_bytes(plane.width, plane.height, align);
        let partials_words = partials_len(plane.width, plane.height);
        let partials_ring = pack_slots(slots, partials_stride as usize / word, partials_words, |slot| {
            slot.partials
        });

        let records_stride =
            temporal_stats_slot_stride_bytes(plane.width, plane.height, plane.channels, align);
        let records_words = temporal_stats_slot_len(plane.width, plane.height, plane.channels);
        let records = temporal.then(|| {
            let ring = pack_slots(slots, records_stride as usize / word, records_words, |slot| {
                slot.records
            });
            client.upload(&ring).expect("upload the records")
        });

        let readings_fill = vec![fill; slots.len() * READING_WORDS as usize];

        Self {
            partials: client.upload(&partials_ring).expect("upload the partials"),
            partials_stride,
            records,
            records_stride,
            readings: client.upload(&readings_fill).expect("upload the readings"),
        }
    }

    /// The views of slot `slot`.
    fn views(&self, plane: Plane, slot: u32) -> ReadingViews<'_> {
        let word = size_of::<f32>() as u64;
        let partials_bytes = partials_len(plane.width, plane.height) as u64 * word;
        let partials_offset = u64::from(slot) * self.partials_stride;
        let records_words = temporal_stats_slot_len(plane.width, plane.height, plane.channels);
        let records_bytes = records_words as u64 * word;
        let records_offset = u64::from(slot) * self.records_stride;

        ReadingViews {
            partials: self.partials.range(partials_offset, partials_bytes),
            records: self
                .records
                .as_ref()
                .map(|records| records.range(records_offset, records_bytes)),
            readings: self.readings.whole(),
        }
    }
}

/// The words of each slot's `field`, each region `stride_words` apart and the last unpadded.
fn pack_slots<'a>(
    slots: &[SlotInput<'a>],
    stride_words: usize,
    slot_words: usize,
    field: impl Fn(&SlotInput<'a>) -> &'a [f32],
) -> Vec<f32> {
    let ring_words = (slots.len() - 1) * stride_words + slot_words;
    let mut ring = vec![0.0_f32; ring_words];

    for (index, slot) in slots.iter().enumerate() {
        let values = field(slot);
        let start = index * stride_words;
        let end = start + slot_words;
        ring[start..end].copy_from_slice(values);
    }

    ring
}

fn reading_scratch(client: &GpuClient, plane: Plane, temporal: bool) -> Result<GpuReadingScratch, GpuError> {
    let geometry = FrameGeometry {
        width: plane.width,
        height: plane.height,
    };

    GpuReadingScratch::new(client, geometry, plane.channels, temporal)
}

/// The outputs one reading chain writes that tests inspect.
struct ChainOutput {
    /// The sample batch tags, with temporal stats.
    sample_tags: Vec<u32>,
    /// Each block's flag word, with temporal stats.
    block_flags: Vec<u32>,
    /// Every slot's reading.
    readings: Vec<f32>,
}

/// Reads `slot` of a rust-gpu ring holding `slots`, with the finish on `threads` threads.
fn rust_gpu_chain(
    client: &GpuClient,
    plane: Plane,
    temporal: bool,
    slots: &[SlotInput<'_>],
    slot: u32,
    threads: u32,
) -> ChainOutput {
    let scratch = reading_scratch(client, plane, temporal).expect("build the scratch");
    let ring = RustGpuRing::new(client, plane, temporal, slots, 0.0);
    let views = ring.views(plane, slot);

    let queued = queue_reading(client, &scratch, views, slot, threads);
    let launches = queued.expect("the reading queues");
    let expected = if temporal {
        TEMPORAL_LAUNCHES
    } else {
        SPATIAL_LAUNCHES
    };
    assert_eq!(launches, expected);

    let (sample_tags, block_flags) = match scratch.sample() {
        Some(sample) => {
            let tags = client.read(sample.batch().tags());
            let flags = client.read(sample.block_flags());
            (tags.expect("read the tags"), flags.expect("read the flags"))
        },
        None => (Vec::new(), Vec::new()),
    };
    let readings = client.read(&ring.readings);

    ChainOutput {
        sample_tags,
        block_flags,
        readings: readings.expect("read the readings"),
    }
}

#[test]
fn sample_finish_variant_table_is_fully_covered() {
    let mut production = BTreeSet::new();
    for channels in [1, 2] {
        for temporal in [false, true] {
            for threads in FINISH_THREADS {
                production.insert((channels, temporal, threads));
            }
        }
    }

    let variants: BTreeSet<(u32, bool, u32)> = FINISH_VARIANTS
        .iter()
        .map(|variant| (variant.channels, variant.temporal, variant.kernel.workgroup[0]))
        .collect();

    assert_eq!(variants.len(), FINISH_VARIANTS.len(), "a reading has two entries");
    assert_eq!(variants, production);

    for variant in &FINISH_VARIANTS {
        let temporal = u32::from(variant.temporal);
        let threads = variant.kernel.workgroup[0];
        let expected_name = format!("noise_sample_finish_c{}_t{temporal}_{threads}", variant.channels);
        assert_eq!(variant.kernel.name, expected_name);
    }
}

/// The rust-gpu [ReadingRunner](crate::noise::tests::sample::ReadingRunner) over one slot.
fn run_reading_on_rust_gpu(plane: Plane, temporal: bool, partials: &[f32], records: &[f32]) -> ReadingOutput {
    let client = test_gpu_client();
    let slots = [SlotInput { partials, records }];
    let output = rust_gpu_chain(&client, plane, temporal, &slots, 0, TWIN_THREADS);
    let reading_words = &output.readings[..READING_WORDS as usize];

    ReadingOutput {
        reading: ReadingRecord::from_words(reading_words),
        block_flags: output.block_flags,
        sample_tags: output.sample_tags,
    }
}

#[test]
fn the_band_words_and_other_slots_stay_untouched() {
    let client = test_gpu_client();
    let plane = Plane::chroma(64, 48);
    let partials = hashed_partials(plane.width, plane.height, 11);
    let blocks = static_blocks(plane, 11);
    let records = plane.records(&blocks);
    let slot = SlotInput {
        partials: &partials,
        records: &records,
    };
    let slots = [slot, slot];

    for temporal in [false, true] {
        let scratch = reading_scratch(&client, plane, temporal).unwrap();
        let ring = RustGpuRing::new(&client, plane, temporal, &slots, READING_FILL);
        let views = ring.views(plane, PARITY_SLOT);

        queue_reading(&client, &scratch, views, PARITY_SLOT, TWIN_THREADS).unwrap();
        let readings = client.read::<f32>(&ring.readings).unwrap();

        let reading_words = READING_WORDS as usize;
        let other = &readings[..reading_words];
        let bands_start = reading_words + READING_BANDS as usize;
        let bands = &readings[bands_start..];
        let untouched = other.iter().chain(bands).all(|&word| word == READING_FILL);
        assert!(untouched, "temporal {temporal}: {readings:?}");
    }
}

#[test]
fn stale_tags_never_join_a_set_on_rust_gpu() {
    let client = test_gpu_client();
    let luma = Plane::luma(256, 192);
    let partials = hashed_partials(luma.width, luma.height, 53);
    let blocks = static_blocks(luma, 53);
    let records = luma.records(&blocks);
    let slots = [SlotInput {
        partials: &partials,
        records: &records,
    }];

    let scratch = reading_scratch(&client, luma, true).unwrap();
    let sample = scratch.sample().expect("a temporal scratch has a sample");
    poison_batch(&client, scratch.immerkaer());
    poison_batch(&client, sample.batch());

    let block_total = luma.blocks();
    let values = vec![7.5_f32; block_total * BLOCK_FIELDS as usize];
    let flags = vec![u32::MAX; block_total];
    let values_buffer = client.upload(&values).unwrap();
    let flags_buffer = client.upload(&flags).unwrap();
    client.copy(&values_buffer, sample.block_values()).unwrap();
    client.copy(&flags_buffer, sample.block_flags()).unwrap();

    let ring = RustGpuRing::new(&client, luma, true, &slots, 0.0);
    let views = ring.views(luma, 0);
    queue_reading(&client, &scratch, views, 0, TWIN_THREADS).unwrap();

    let readings = client.read::<f32>(&ring.readings).unwrap();
    let gpu = ReadingRecord::from_words(&readings);
    let gpu_flags = client.read::<u32>(sample.block_flags()).unwrap();
    let gpu_accepted = accepted_indices(&gpu_flags);
    let host = host_reading(luma, &partials, &records);
    assert_reading_matches(&gpu, &gpu_accepted, &host);

    let gpu_sample = gpu.sample.expect("the luma state has a sample");
    assert_eq!(gpu.immerkaer_low[1], 0.0);
    assert_eq!(gpu_sample.sigma[1], 0.0);
    assert_eq!(gpu_sample.sigma_low[1], 0.0);
}

/// Fills `batch` with keys of 1.0 and tags alternating between 1 and 2.
fn poison_batch(client: &GpuClient, batch: &GpuSelectBatch) {
    let len = batch.len() as usize;
    let key = order_key_host(1.0);
    let keys = vec![key; len];
    let tags: Vec<u32> = (0..len).map(|index| 1 + (index % 2) as u32).collect();

    let keys_buffer = client.upload(&keys).unwrap();
    let tags_buffer = client.upload(&tags).unwrap();
    client.copy(&keys_buffer, batch.keys()).unwrap();
    client.copy(&tags_buffer, batch.tags()).unwrap();
}

#[test]
fn a_second_slot_reads_only_its_own_stats_on_rust_gpu() {
    let client = test_gpu_client();
    let plane = Plane::chroma(256, 192);
    let first_partials = hashed_partials(plane.width, plane.height, 71);
    let first_blocks = static_blocks(plane, 71);
    let first_records = plane.records(&first_blocks);

    let second_partials = hashed_partials(plane.width, plane.height, 73);
    let mut second_blocks = static_blocks(plane, 73);
    for index in (0..second_blocks.len()).step_by(3) {
        second_blocks[index] = moving_block(5.0 / 255.0);
    }

    let second_records = plane.records(&second_blocks);
    let slots = [
        SlotInput {
            partials: &first_partials,
            records: &first_records,
        },
        SlotInput {
            partials: &second_partials,
            records: &second_records,
        },
    ];

    let scratch = reading_scratch(&client, plane, true).unwrap();
    let ring = RustGpuRing::new(&client, plane, true, &slots, 0.0);
    let first_views = ring.views(plane, 0);
    let second_views = ring.views(plane, 1);
    queue_reading(&client, &scratch, first_views, 0, TWIN_THREADS).unwrap();
    queue_reading(&client, &scratch, second_views, 1, TWIN_THREADS).unwrap();

    let readings = client.read::<f32>(&ring.readings).unwrap();
    let reading_words = READING_WORDS as usize;
    let first = ReadingRecord::from_words(&readings[..reading_words]);
    let second = ReadingRecord::from_words(&readings[reading_words..]);
    let sample = scratch.sample().expect("a temporal scratch has a sample");
    let flags = client.read::<u32>(sample.block_flags()).unwrap();
    let second_accepted = accepted_indices(&flags);

    let first_host = host_reading(plane, &first_partials, &first_records);
    let second_host = host_reading(plane, &second_partials, &second_records);
    let first_count = first_host.accepted.len() as u32;

    assert_immerkaer_matches(&first, &first_host);
    assert_sample_matches(first.sample, first_host.sample, MAX_ULPS);
    assert_eq!(first.accepted, first_count);
    assert_reading_matches(&second, &second_accepted, &second_host);
}

/// The stats of a small chroma plane with temporal stats.
struct SmallReading {
    /// The plane the stats measure.
    plane: Plane,
    /// The plane's Immerkær partials.
    partials: Vec<f32>,
    /// The plane's temporal stats records.
    records: Vec<f32>,
}

impl SmallReading {
    fn new() -> Self {
        let plane = Plane::chroma(64, 48);
        let partials = hashed_partials(plane.width, plane.height, 13);
        let blocks = static_blocks(plane, 13);
        let records = plane.records(&blocks);

        Self {
            plane,
            partials,
            records,
        }
    }

    fn slot(&self) -> SlotInput<'_> {
        SlotInput {
            partials: &self.partials,
            records: &self.records,
        }
    }
}

/// Panics unless `queued` is a launch mismatch on `expected`.
fn assert_mismatch(queued: Result<u32, GpuError>, expected: &str) {
    let Err(GpuError::LaunchMismatch { what, .. }) = queued else {
        panic!("expected a {expected} mismatch, got {queued:?}");
    };
    assert_eq!(what, expected);
}

#[test]
fn three_channels_are_refused() {
    let client = test_gpu_client();
    let plane = Plane {
        width: 64,
        height: 48,
        channels: 3,
    };

    let built = reading_scratch(&client, plane, true);

    assert!(
        matches!(built, Err(GpuError::ChannelCount { .. })),
        "built a scratch"
    );
}

#[test]
fn a_finish_size_without_an_entry_is_refused() {
    let client = test_gpu_client();
    let small = SmallReading::new();
    let scratch = reading_scratch(&client, small.plane, true).unwrap();
    let slots = [small.slot()];
    let ring = RustGpuRing::new(&client, small.plane, true, &slots, 0.0);
    let views = ring.views(small.plane, 0);

    let queued = queue_reading(&client, &scratch, views, 0, 512);

    assert!(
        matches!(queued, Err(GpuError::MissingVariant { .. })),
        "{queued:?}"
    );
}

#[test]
fn records_must_match_the_temporal_stats() {
    let client = test_gpu_client();
    let small = SmallReading::new();
    let slots = [small.slot()];
    let ring = RustGpuRing::new(&client, small.plane, true, &slots, 0.0);
    let views = ring.views(small.plane, 0);

    for temporal in [false, true] {
        let scratch = reading_scratch(&client, small.plane, temporal).unwrap();
        let mut mismatched = views;
        if temporal {
            mismatched.records = None;
        }

        let queued = queue_reading(&client, &scratch, mismatched, 0, TWIN_THREADS);

        assert_mismatch(queued, "records views");
    }
}

#[test]
fn short_views_are_refused() {
    let client = test_gpu_client();
    let small = SmallReading::new();
    let scratch = reading_scratch(&client, small.plane, true).unwrap();
    let slots = [small.slot()];
    let ring = RustGpuRing::new(&client, small.plane, true, &slots, 0.0);
    let views = ring.views(small.plane, 0);
    let word = size_of::<f32>() as u64;

    let mut short_partials = views;
    short_partials.partials.bytes -= word;
    let queued = queue_reading(&client, &scratch, short_partials, 0, TWIN_THREADS);
    assert_mismatch(queued, "partials bytes");

    let mut short_records = views;
    let records = short_records.records.as_mut().unwrap();
    records.bytes -= word;
    let queued = queue_reading(&client, &scratch, short_records, 0, TWIN_THREADS);
    assert_mismatch(queued, "records bytes");

    let queued = queue_reading(&client, &scratch, views, 1, TWIN_THREADS);
    assert_mismatch(queued, "readings bytes");
}

#[test]
fn the_immerkaer_quartile_matches_the_host_within_two_ulp_on_rust_gpu() {
    check_the_immerkaer_quartile_matches_the_host_within_two_ulp(run_reading_on_rust_gpu);
}

#[test]
fn a_static_frame_reading_matches_the_host_within_two_ulp_on_rust_gpu() {
    check_a_static_frame_reading_matches_the_host_within_two_ulp(run_reading_on_rust_gpu);
}

#[test]
fn power_of_two_shapes_give_the_host_fraction_and_counts_exactly_on_rust_gpu() {
    check_power_of_two_shapes_give_the_host_fraction_and_counts_exactly(run_reading_on_rust_gpu);
}

#[test]
fn a_zeroed_slot_has_no_sample_on_rust_gpu() {
    check_a_zeroed_slot_has_no_sample(run_reading_on_rust_gpu);
}

#[test]
fn letterboxed_frames_take_the_same_none_path_as_the_host_on_rust_gpu() {
    check_letterboxed_frames_take_the_same_none_path_as_the_host(run_reading_on_rust_gpu);
}

#[test]
fn a_textured_remainder_with_no_spread_has_no_sample_on_rust_gpu() {
    check_a_textured_remainder_with_no_spread_has_no_sample(run_reading_on_rust_gpu);
}

#[test]
fn the_static_fraction_gate_matches_the_host_at_its_boundary_on_rust_gpu() {
    check_the_static_fraction_gate_matches_the_host_at_its_boundary(run_reading_on_rust_gpu);
}

#[test]
fn an_outlier_above_five_times_the_quartile_is_rejected_on_rust_gpu() {
    check_an_outlier_above_five_times_the_quartile_is_rejected(run_reading_on_rust_gpu);
}

#[test]
fn ragged_frames_match_the_host_reading_on_rust_gpu() {
    check_ragged_frames_match_the_host_reading(run_reading_on_rust_gpu);
}

#[test]
fn a_radius_zero_state_reads_immerkaer_only_on_rust_gpu() {
    check_a_radius_zero_state_reads_immerkaer_only(run_reading_on_rust_gpu);
}

#[test]
fn the_reading_is_identical_across_runs_on_rust_gpu() {
    check_the_reading_is_identical_across_runs(run_reading_on_rust_gpu);
}

#[test]
fn a_channel_1_moving_texture_block_is_excluded_from_channel_1_only_on_rust_gpu() {
    check_a_channel_1_moving_texture_block_is_excluded_from_channel_1_only(run_reading_on_rust_gpu);
}

#[test]
fn a_channel_1_only_moved_texture_block_is_excluded_from_channel_1_on_rust_gpu() {
    check_a_channel_1_only_moved_texture_block_is_excluded_from_channel_1(run_reading_on_rust_gpu);
}

#[test]
fn each_channel_rejects_its_own_outliers_on_rust_gpu() {
    check_each_channel_rejects_its_own_outliers(run_reading_on_rust_gpu);
}

#[test]
fn a_starved_channel_1_leaves_channel_0_valid_on_rust_gpu() {
    check_a_starved_channel_1_leaves_channel_0_valid(run_reading_on_rust_gpu);
}

#[test]
fn an_untrusted_channel_1_reference_matches_the_host_on_rust_gpu() {
    check_an_untrusted_channel_1_reference_matches_the_host(run_reading_on_rust_gpu);
}

#[test]
fn an_untrusted_channel_0_leaves_channel_1_valid_on_rust_gpu() {
    check_an_untrusted_channel_0_leaves_channel_1_valid(run_reading_on_rust_gpu);
}

#[test]
fn gpu_sample_matches_host_reference_with_moved_blocks_on_rust_gpu() {
    check_gpu_sample_matches_host_reference_with_moved_blocks(run_reading_on_rust_gpu);
}

#[test]
fn a_reading_with_every_sigma_left_out_has_no_sample_on_rust_gpu() {
    check_a_reading_with_every_sigma_left_out_has_no_sample(run_reading_on_rust_gpu);
}

#[test]
fn a_single_channel_reading_matches_the_channel_0_rules_word_for_word_on_rust_gpu() {
    recorded::check_a_single_channel_reading_matches_the_channel_0_rules_word_for_word(
        run_reading_on_rust_gpu,
    );
}
