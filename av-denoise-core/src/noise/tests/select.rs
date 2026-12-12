use std::collections::BTreeSet;

use crate::gpu::{GpuClient, GpuError};
use crate::noise::reading::{
    IMMERKAER_SPATIAL_TAGS,
    SPECTRUM_QUERY,
    SPECTRUM_TAGS,
    immerkaer_queries,
    immerkaer_tags,
    sample_queries,
    sample_tags,
};
use crate::noise::select::{
    HISTOGRAM_VARIANTS,
    RankRule,
    SELECT_BINS,
    SELECT_CUBE_THREADS,
    SELECT_SHIFTS,
    SELECT_SLOT_WORDS,
    SELECT_SLOTS,
    SLOT_EMPTY,
    SLOT_STOPPED,
    SLOT_WRITTEN,
    SelectBatch,
    SelectQuery,
    UNTAGGED,
    order_key_host,
    pass_row_span,
};
use crate::testing::test_gpu_client;

/// A value between 0 and 1 from a hash of `seed` and `index`.
pub(crate) fn hashed_unit(seed: u32, index: u32) -> f32 {
    let mut hash = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;
    hash = hash.wrapping_mul(0x297A_2D39);
    hash ^= hash >> 15;

    (hash >> 8) as f32 / (1u32 << 24) as f32
}

pub(crate) fn host_slot(keys: &[u32], rank: u32, digit: usize) -> [u32; 4] {
    let mut sorted = keys.to_vec();
    sorted.sort_unstable();

    let target = sorted[rank as usize];
    let shift = SELECT_SHIFTS[digit];
    let target_prefix = target >> shift;
    let below = sorted
        .iter()
        .filter(|&&key| (key >> shift) < target_prefix)
        .count() as u32;

    [
        target_prefix << shift,
        rank - below,
        keys.len() as u32,
        SLOT_WRITTEN,
    ]
}

/// The radix passes of one batch.
const PASSES: u32 = 3;

/// The minimum count of every tag in the stopped-tag set.
const STOPPING_MIN_COUNT: u32 = 32;

/// One batch shape production builds, with its real queries.
struct ProductionBatch {
    /// What builds the batch, for failure messages.
    name: &'static str,
    /// The tags the batch's elements may carry.
    tag_count: u32,
    /// The queries production asks of the batch, grouped by tag.
    queries: Vec<SelectQuery>,
}

impl ProductionBatch {
    fn shape(&self) -> (u32, u32) {
        let query_count = self.queries.len() as u32;
        (self.tag_count, query_count)
    }
}

/// One element set a batch selects from.
struct ElementSet {
    /// What the set exercises, for failure messages.
    name: &'static str,
    /// The value of each element.
    values: Vec<f32>,
    /// The tag of each element, or [UNTAGGED].
    tags: Vec<u32>,
    /// The minimum count of each tag.
    min_counts: Vec<u32>,
}

impl ElementSet {
    fn keys(&self) -> Vec<u32> {
        self.values.iter().copied().map(order_key_host).collect()
    }
}

/// The histogram and state a batch holds after its three passes.
struct BatchOutput {
    /// Every histogram row of the batch.
    histogram: Vec<i32>,
    /// The slots the passes published for each query.
    state: Vec<u32>,
}

/// Every select batch shape production builds, one batch per shape.
fn production_batches() -> Vec<ProductionBatch> {
    let mut batches = Vec::new();

    for channels in [1, 2] {
        batches.push(ProductionBatch {
            name: "spatial immerkaer",
            tag_count: IMMERKAER_SPATIAL_TAGS,
            queries: immerkaer_queries(false, channels),
        });
        batches.push(ProductionBatch {
            name: "temporal immerkaer",
            tag_count: immerkaer_tags(channels),
            queries: immerkaer_queries(true, channels),
        });
        batches.push(ProductionBatch {
            name: "sample",
            tag_count: sample_tags(channels),
            queries: sample_queries(channels),
        });
    }

    batches.push(ProductionBatch {
        name: "spectrum",
        tag_count: SPECTRUM_TAGS,
        queries: vec![SPECTRUM_QUERY],
    });

    let mut shapes = BTreeSet::new();
    batches.retain(|batch| shapes.insert(batch.shape()));

    batches
}

/// Hashed values either side of 0 over several workgroups, with the top tag untagged and tag 1
/// left empty.
fn hashed_set(tag_count: u32) -> ElementSet {
    let len = 10_000;
    let values = (0..len).map(|index| hashed_unit(3, index) - 0.5).collect();
    let tags = (0..len)
        .map(|index| {
            let residue = index % (tag_count + 1);
            let empty = (residue == 1) & (tag_count > 1);

            if (residue == tag_count) | empty {
                UNTAGGED
            } else {
                residue
            }
        })
        .collect();

    ElementSet {
        name: "hashed",
        values,
        tags,
        min_counts: vec![0; tag_count as usize],
    }
}

/// Tag 0 one element short of its minimum count, every other tag above it, and untagged padding.
fn stopping_set(tag_count: u32) -> ElementSet {
    let mut values = Vec::new();
    let mut tags = Vec::new();

    for tag in 0..tag_count {
        let count = if tag == 0 {
            STOPPING_MIN_COUNT - 1
        } else {
            STOPPING_MIN_COUNT + 3 * tag
        };

        for index in 0..count {
            let value = hashed_unit(23 + tag, index);
            values.push(value);
            tags.push(tag);
        }
    }

    for index in 0..300 {
        let value = hashed_unit(31, index);
        values.push(value);
        tags.push(UNTAGGED);
    }

    ElementSet {
        name: "stopping",
        values,
        tags,
        min_counts: vec![STOPPING_MIN_COUNT; tag_count as usize],
    }
}

fn run_rust_gpu(client: &GpuClient, set: &ElementSet, queries: &[SelectQuery]) -> BatchOutput {
    let keys = set.keys();
    let built = SelectBatch::from_elements(client, &keys, &set.tags, &set.min_counts, queries);
    let batch = built.expect("build the batch");
    let queued = batch.queue(client);
    let launches = queued.expect("the passes queue");
    assert_eq!(launches, PASSES);

    let histogram = client.read(batch.histogram());
    let state = client.read(batch.state());

    BatchOutput {
        histogram: histogram.expect("read the histogram"),
        state: state.expect("read the state"),
    }
}

#[test]
fn select_variant_table_is_fully_covered() {
    let variant_shapes: BTreeSet<(u32, u32)> = HISTOGRAM_VARIANTS
        .iter()
        .map(|variant| (variant.tags, variant.queries))
        .collect();
    let production_shapes: BTreeSet<(u32, u32)> =
        production_batches().iter().map(ProductionBatch::shape).collect();

    assert_eq!(
        variant_shapes.len(),
        HISTOGRAM_VARIANTS.len(),
        "a shape has two entries"
    );
    assert_eq!(production_shapes, variant_shapes);

    for variant in &HISTOGRAM_VARIANTS {
        let expected_name = format!("noise_select_histogram_t{}_q{}", variant.tags, variant.queries);
        assert_eq!(variant.kernel.name, expected_name);
    }
}

#[test]
fn rows_out_atomics_count_all_elements_under_contention() {
    let gpu = test_gpu_client();
    let len = 300 * SELECT_CUBE_THREADS;

    for batch in production_batches() {
        let (tag_count, _) = batch.shape();
        let set = ElementSet {
            name: "one bin",
            values: vec![0.25; len as usize],
            tags: vec![0; len as usize],
            min_counts: vec![0; tag_count as usize],
        };

        let label = format!("{} batch, {} set", batch.name, set.name);
        let got = run_rust_gpu(&gpu, &set, &batch.queries);

        let key = order_key_host(0.25);
        let bin = (key >> SELECT_SHIFTS[0]) as usize;
        let count = got.histogram[bin];
        assert_eq!(count, len as i32, "{label}: the one pass-0 bin");
    }
}

/// The pass 1 and pass 2 rows and the two slots a full walk gives `query` over `set`.
fn host_query(set: &ElementSet, query: SelectQuery) -> ([Vec<i32>; 2], [[u32; 4]; 2]) {
    let keys: Vec<u32> = set
        .keys()
        .into_iter()
        .zip(&set.tags)
        .filter(|(_, tag)| **tag == query.tag)
        .map(|(key, _)| key)
        .collect();
    let count = keys.len() as u32;
    let min_count = set.min_counts[query.tag as usize];
    let mut rows = [vec![0; SELECT_BINS as usize], vec![0; SELECT_BINS as usize]];

    if count == 0 {
        let empty = [0, 0, 0, SLOT_EMPTY];
        return (rows, [empty, empty]);
    }

    if count < min_count {
        let stopped = [0, 0, count, SLOT_STOPPED];
        return (rows, [stopped, stopped]);
    }

    let mut sorted = keys.clone();
    sorted.sort_unstable();

    let rank = query.rule.rank(count);
    let target = sorted[rank as usize];

    for (digit, row) in rows.iter_mut().enumerate() {
        let prefix_shift = SELECT_SHIFTS[digit];
        let shift = SELECT_SHIFTS[digit + 1];
        let mask = (1_u32 << (prefix_shift - shift)) - 1;
        let target_prefix = target >> prefix_shift;
        let matching = keys.iter().filter(|key| *key >> prefix_shift == target_prefix);

        for key in matching {
            let bin = (key >> shift) & mask;
            row[bin as usize] += 1;
        }
    }

    let slots = [host_slot(&keys, rank, 0), host_slot(&keys, rank, 1)];
    (rows, slots)
}

#[test]
fn histograms_match_a_host_count() {
    let gpu = test_gpu_client();
    let bins = SELECT_BINS as usize;
    let slot_words = SELECT_SLOT_WORDS as usize;

    for batch in production_batches() {
        let (tag_count, query_count) = batch.shape();

        for set in [hashed_set(tag_count), stopping_set(tag_count)] {
            let label = format!("{} batch, {} set", batch.name, set.name);
            let got = run_rust_gpu(&gpu, &set, &batch.queries);
            let keys = set.keys();

            let mut tag_rows = vec![0_i32; tag_count as usize * bins];
            for (key, &tag) in keys.iter().zip(&set.tags) {
                if tag >= tag_count {
                    continue;
                }

                let bin = (key >> SELECT_SHIFTS[0]) as usize;
                tag_rows[tag as usize * bins + bin] += 1;
            }

            let tag_words = tag_rows.len();
            assert_eq!(&got.histogram[..tag_words], &tag_rows, "{label}: pass 0 rows");

            for (index, query) in batch.queries.iter().enumerate() {
                let (rows, slots) = host_query(&set, *query);

                for (digit, row) in rows.iter().enumerate() {
                    let pass = digit as u32 + 1;
                    let (first_row, _) = pass_row_span(tag_count, query_count, pass);
                    let start = (first_row as usize + index) * bins;
                    let got_row = &got.histogram[start..start + bins];
                    assert_eq!(got_row, row.as_slice(), "{label}: pass {pass} row of {query:?}");
                }

                for (slot, expected) in slots.iter().enumerate() {
                    let start = (index * SELECT_SLOTS as usize + slot) * slot_words;
                    let got_slot = &got.state[start..start + slot_words];
                    assert_eq!(got_slot, expected, "{label}: slot {slot} of {query:?}");
                }
            }
        }
    }
}

#[test]
fn a_new_batch_starts_untagged_and_counts_nothing() {
    let gpu = test_gpu_client();
    let queries = immerkaer_queries(false, 1);
    let min_counts = [0; IMMERKAER_SPATIAL_TAGS as usize];
    let built = SelectBatch::new(&gpu, 777, &min_counts, &queries);
    let batch = built.expect("build the batch");
    assert_eq!(batch.len(), 777);

    let keys: Vec<u32> = gpu.read(batch.keys()).expect("read the keys");
    let tags: Vec<u32> = gpu.read(batch.tags()).expect("read the tags");
    let all_untagged = tags.iter().all(|&tag| tag == UNTAGGED);
    assert_eq!(keys.len(), 777);
    assert!(all_untagged, "a new batch holds a tagged element");

    let queued = batch.queue(&gpu);
    queued.expect("the passes queue");

    let histogram: Vec<i32> = gpu.read(batch.histogram()).expect("read the histogram");
    let state: Vec<u32> = gpu.read(batch.state()).expect("read the state");
    let histogram_zeroed = histogram.iter().all(|&bin| bin == 0);
    let state_empty = state.iter().all(|&word| word == SLOT_EMPTY);
    assert!(histogram_zeroed, "an untagged batch counted elements");
    assert!(state_empty, "an untagged batch published a slot");
}

#[test]
fn a_batch_shape_without_an_entry_is_refused() {
    let gpu = test_gpu_client();
    let queries: Vec<SelectQuery> = (0..3)
        .map(|tag| SelectQuery {
            tag,
            rule: RankRule::MedianLow,
        })
        .collect();

    let built = SelectBatch::new(&gpu, 300, &[0; 3], &queries);
    let error = built.err().expect("3 tags and 3 queries have no entry");
    assert!(
        matches!(error, GpuError::MissingVariant { .. }),
        "unexpected error {error}"
    );
}

#[test]
fn a_fourth_pass_is_refused() {
    let gpu = test_gpu_client();
    let built = SelectBatch::new(&gpu, 300, &[0], &[SPECTRUM_QUERY]);
    let batch = built.expect("build the batch");

    let queued = batch.queue_pass(&gpu, PASSES);
    let error = queued.expect_err("pass 3 does not exist");
    assert!(
        matches!(error, GpuError::LaunchMismatch { .. }),
        "unexpected error {error}"
    );
}

#[test]
#[should_panic(expected = "a select batch needs at least one element")]
fn an_empty_batch_panics() {
    let gpu = test_gpu_client();
    let _ = SelectBatch::new(&gpu, 0, &[0], &[SPECTRUM_QUERY]);
}
