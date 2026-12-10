use std::collections::BTreeSet;

use cubecl::prelude::*;

use super::{
    NOISE_PARITY_SIZES,
    assert_field_parity,
    cubecl_client,
    device_align,
    read_cubecl,
    read_cubecl_u32,
};
use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_bits_eq, is_bit_exact};
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::noise::fold::NoiseSettings;
use crate::noise::gpu::FrameGeometry;
use crate::noise::gpu::select::GpuSelectBatch;
use crate::noise::gpu::slot::{FINISH_VARIANTS, GpuReadingScratch, ReadingViews, queue_reading};
use crate::noise::kernels::noise_sample_finish;
use crate::noise::reading::{READING_BANDS, READING_WORDS, ReadingRecord};
use crate::noise::select::{SelectBatch, batch_args, order_key_host};
use crate::noise::spatial::{RESULTS_PER_SLOT, noise_partials_slot_stride_bytes, partials_len};
use crate::noise::state::{BLOCK_FIELDS, NoiseShape, NoiseState, ReadingSettings, SlotStats, block_count};
use crate::noise::temporal::{temporal_stats_slot_len, temporal_stats_slot_stride_bytes};
use crate::noise::tests::frames::{self, ReadingHarness, ReadingStream};
use crate::noise::tests::records::{BlockSpec, hashed_partials};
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
    moved_blocks,
    moving_block,
    recorded,
    static_blocks,
};
use crate::testing::test_gpu_client;
use crate::tune::gpu::bind;

/// The workgroup sizes the finish runs on.
const FINISH_THREADS: [u32; 2] = [256, 1024];

/// The workgroup size of the finish the twins run on.
const TWIN_THREADS: u32 = 1024;

/// The ring slot each parity case reads, whose views end at the end of their buffers.
const PARITY_SLOT: u32 = 1;

/// A frame of one cube and one block whose pixel, pair and cube divisors are not powers of two.
const LONE_BLOCK_SIZE: (u32, u32) = (7, 6);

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

/// Every buffer of one select batch a reading writes.
struct BatchOutput {
    /// The order keys.
    keys: Vec<u32>,
    /// The tags.
    tags: Vec<u32>,
    /// The histogram counts as raw words.
    histogram: Vec<u32>,
    /// The slots the passes published.
    state: Vec<u32>,
}

/// Every buffer one reading chain writes.
struct ChainOutput {
    /// The immerkaer batch.
    immerkaer: BatchOutput,
    /// The sample batch, with temporal stats.
    sample: Option<BatchOutput>,
    /// Each block's derived values, with temporal stats.
    block_values: Vec<f32>,
    /// Each block's flag word, with temporal stats.
    block_flags: Vec<u32>,
    /// Every slot's reading.
    readings: Vec<f32>,
}

fn read_batch(client: &GpuClient, batch: &GpuSelectBatch) -> BatchOutput {
    let keys = client.read(batch.keys());
    let tags = client.read(batch.tags());
    let histogram = client.read(batch.histogram());
    let state = client.read(batch.state());

    BatchOutput {
        keys: keys.expect("read the keys"),
        tags: tags.expect("read the tags"),
        histogram: histogram.expect("read the histogram"),
        state: state.expect("read the state"),
    }
}

fn read_cubecl_batch(client: &Client, batch: &SelectBatch) -> BatchOutput {
    BatchOutput {
        keys: read_cubecl_u32(client, batch.keys()),
        tags: read_cubecl_u32(client, batch.tags()),
        histogram: read_cubecl_u32(client, batch.histogram()),
        state: read_cubecl_u32(client, batch.state()),
    }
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

    let immerkaer = read_batch(client, scratch.immerkaer());
    let sample = scratch.sample().map(|sample| read_batch(client, sample.batch()));
    let (block_values, block_flags) = match scratch.sample() {
        Some(sample) => {
            let values = client.read(sample.block_values());
            let flags = client.read(sample.block_flags());
            (values.expect("read the values"), flags.expect("read the flags"))
        },
        None => (Vec::new(), Vec::new()),
    };
    let readings = client.read(&ring.readings);

    ChainOutput {
        immerkaer,
        sample,
        block_values,
        block_flags,
        readings: readings.expect("read the readings"),
    }
}

/// The CubeCL chain of `NoiseState::queue_reading` over `slots`, with the finish on `threads`
/// threads.
fn cubecl_chain(
    client: &Client,
    plane: Plane,
    temporal: bool,
    slots: &[SlotInput<'_>],
    slot: u32,
    threads: u32,
) -> ChainOutput {
    let slot_stats: Vec<SlotStats<'_>> = slots
        .iter()
        .map(|input| SlotStats {
            partials: input.partials,
            results_row: [0.0; RESULTS_PER_SLOT],
            records: input.records,
        })
        .collect();
    let shape = NoiseShape {
        width: plane.width,
        height: plane.height,
        channels: plane.channels,
        frames: slots.len() as u32,
        ring_radius: 1,
        temporal,
        align: StorageAlign::from_client(client),
    };
    let settings = ReadingSettings::default();
    let state = NoiseState::from_slots_for_test(client, shape, settings, &slot_stats);

    state.queue_block_derive(slot);
    state.queue_immerkaer_batch();
    state.queue_block_accept(slot);
    state.queue_sample_batch();
    cubecl_finish(&state, slot, threads);

    let measurement = state.measurement();
    let immerkaer = read_cubecl_batch(client, &measurement.immerkaer_batch);
    let sample = measurement
        .sample
        .as_ref()
        .map(|sample| read_cubecl_batch(client, &sample.batch));
    let (block_values, block_flags) = match measurement.sample.as_ref() {
        Some(sample) => {
            let values = read_cubecl(client, sample.block_values.clone());
            let flags = read_cubecl_u32(client, &sample.block_flags);
            (values, flags)
        },
        None => (Vec::new(), Vec::new()),
    };

    ChainOutput {
        immerkaer,
        sample,
        block_values,
        block_flags,
        readings: read_cubecl(client, measurement.readings.clone()),
    }
}

/// `NoiseState::queue_sample_finish` with the finish on `threads` threads.
fn cubecl_finish(state: &NoiseState, slot: u32, threads: u32) {
    let shape = state.shape();
    let measurement = state.measurement();
    let immerkaer = &measurement.immerkaer_batch;
    let sample = measurement
        .sample
        .as_ref()
        .map_or(immerkaer, |sample| &sample.batch);
    let immerkaer_args = batch_args(immerkaer);
    let sample_args = batch_args(sample);
    let blocks = block_count(shape) as f32;
    let readings_len = (shape.frames * READING_WORDS) as usize;

    unsafe {
        noise_sample_finish::launch_unchecked(
            &state.client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(threads),
            immerkaer_args.histogram,
            immerkaer_args.state,
            immerkaer_args.queries,
            immerkaer_args.tag_ranges,
            sample_args.histogram,
            sample_args.state,
            sample_args.queries,
            sample_args.tag_ranges,
            bind(&measurement.readings, readings_len),
            slot,
            blocks,
            measurement.min_accepted,
            immerkaer.tag_count(),
            immerkaer.query_count(),
            shape.channels,
            shape.temporal,
            threads,
        );
    }
}

fn assert_batches_match(label: &str, expected: &BatchOutput, got: &BatchOutput) {
    let keys_label = format!("{label} keys");
    let tags_label = format!("{label} tags");
    let histogram_label = format!("{label} histogram");
    let state_label = format!("{label} state");
    assert_bits_eq(&keys_label, &expected.keys, &got.keys);
    assert_bits_eq(&tags_label, &expected.tags, &got.tags);
    assert_bits_eq(&histogram_label, &expected.histogram, &got.histogram);
    assert_bits_eq(&state_label, &expected.state, &got.state);
}

/// Compares the readings and block values with [assert_field_parity], and every integer buffer bit
/// for bit on a bit-exact API.
fn assert_chains_match(client: &GpuClient, label: &str, expected: &ChainOutput, got: &ChainOutput) {
    let api = client.api();
    let readings_label = format!("{label} readings");
    let values_label = format!("{label} block values");
    assert_field_parity(
        api,
        &values_label,
        &expected.block_values,
        &got.block_values,
        BLOCK_FIELDS,
    );
    assert_field_parity(
        api,
        &readings_label,
        &expected.readings,
        &got.readings,
        READING_WORDS,
    );

    if !is_bit_exact(api) {
        return;
    }

    let flags_label = format!("{label} block flags");
    let immerkaer_label = format!("{label} immerkaer");
    assert_bits_eq(&flags_label, &expected.block_flags, &got.block_flags);
    assert_batches_match(&immerkaer_label, &expected.immerkaer, &got.immerkaer);

    let sample_label = format!("{label} sample");
    match (&expected.sample, &got.sample) {
        (Some(expected), Some(got)) => assert_batches_match(&sample_label, expected, got),
        (None, None) => {},
        _ => panic!("{label}: one side has a sample batch"),
    }
}

/// Static, moved, moving and quiet blocks, so every gate and set of the reading is reached.
fn parity_blocks(plane: Plane, seed: u32) -> Vec<BlockSpec> {
    let mut blocks = moved_blocks(plane, seed);

    for (index, block) in blocks.iter_mut().enumerate() {
        if index % 7 == 3 {
            *block = moving_block(3.0 / 255.0);
        }

        if index % 11 == 5 {
            *block = BlockSpec::default();
        }
    }

    blocks
}

#[test]
fn reading_chain_matches_cubecl() {
    let cubecl = cubecl_client();
    let client = test_gpu_client();
    let mut covered = BTreeSet::new();
    let sizes = NOISE_PARITY_SIZES.into_iter().chain([LONE_BLOCK_SIZE]);

    for (width, height) in sizes {
        for variant in &FINISH_VARIANTS {
            let plane = Plane {
                width,
                height,
                channels: variant.channels,
            };
            let temporal = variant.temporal;
            let threads = variant.kernel.workgroup[0];

            let first_partials = hashed_partials(width, height, 3);
            let second_partials = hashed_partials(width, height, 5);
            let first_blocks = parity_blocks(plane, 7);
            let second_blocks = parity_blocks(plane, 9);
            let first_records = if temporal {
                plane.records(&first_blocks)
            } else {
                Vec::new()
            };
            let second_records = if temporal {
                plane.records(&second_blocks)
            } else {
                Vec::new()
            };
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

            let label = format!("{}, {width}x{height}", variant.kernel.name);
            let expected = cubecl_chain(&cubecl, plane, temporal, &slots, PARITY_SLOT, threads);
            let got = rust_gpu_chain(&client, plane, temporal, &slots, PARITY_SLOT, threads);

            assert_chains_match(&client, &label, &expected, &got);
            covered.insert(variant.kernel.name);
        }
    }

    assert_eq!(covered.len(), FINISH_VARIANTS.len(), "every finish entry runs");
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

#[test]
fn synthetic_stream_readings_match_cubecl() {
    let client = test_gpu_client();
    let luma = frames::Plane::luma(256, 256);
    let chroma = frames::Plane::chroma(128, 128);

    for (frame_plane, seed) in [(luma, 3), (chroma, 5)] {
        let plane = Plane {
            width: frame_plane.width,
            height: frame_plane.height,
            channels: frame_plane.channels,
        };
        let stream = frames::synthetic_stream(frame_plane, seed);
        let settings = NoiseSettings::default();
        let mut harness = ReadingHarness::with_settings(frame_plane, settings);
        let ring_frames = harness.state.shape().frames;

        for (index, frame) in stream.iter().enumerate() {
            let (expected, _) = harness.push(frame);
            let slot = (harness.pushed - 1) % ring_frames;
            let (partials, _, records) = harness.state.read_slot_stats(slot);
            let slots = [SlotInput {
                partials: &partials,
                records: &records,
            }];

            let got = rust_gpu_chain(&client, plane, true, &slots, 0, TWIN_THREADS);
            let reading_words = &got.readings[..READING_WORDS as usize];
            let reading = ReadingRecord::from_words(reading_words);

            let label = format!("{}x{} frame {index}", plane.width, plane.height);
            let expected_words = expected.reading.to_words();
            let got_words = reading.to_words();
            assert_field_parity(client.api(), &label, &expected_words, &got_words, READING_WORDS);
            assert_eq!(expected.block_flags, got.block_flags, "{label} block flags");
        }
    }
}

/// The rust-gpu [ReadingRunner](crate::noise::tests::sample::ReadingRunner) over one slot.
fn run_reading_on_rust_gpu(plane: Plane, temporal: bool, partials: &[f32], records: &[f32]) -> ReadingOutput {
    let client = test_gpu_client();
    let slots = [SlotInput { partials, records }];
    let output = rust_gpu_chain(&client, plane, temporal, &slots, 0, TWIN_THREADS);
    let reading_words = &output.readings[..READING_WORDS as usize];
    let sample_tags = output.sample.map(|sample| sample.tags).unwrap_or_default();

    ReadingOutput {
        reading: ReadingRecord::from_words(reading_words),
        block_flags: output.block_flags,
        sample_tags,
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
