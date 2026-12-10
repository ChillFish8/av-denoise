use cubecl::prelude::*;

use super::levels::{read_f32, read_i32};
use crate::motion::pass::kernels::{GATHER_WORDS, block_confidence_host, pass_gather_lags};
use crate::testing::test_client;

/// The blocks of each lag in the source ring.
pub(super) const BLOCKS: u32 = 37;
/// The words between two vector fields, wider than the blocks so a wrong stride shows.
pub(super) const VECTOR_STRIDE: u32 = 2 * BLOCKS + 6;
/// The words between two confidence fields, wider than the blocks so a wrong stride shows.
pub(super) const CONFIDENCE_STRIDE: u32 = BLOCKS + 3;
/// The recalculation's margin in grain spreads.
pub(super) const RECALC_K: f32 = 3.0;
/// The two lags in the source ring, the second one cut.
const SOURCE_LAGS: u32 = 2;
/// The words between two lags' stats.
const STATS_STRIDE: u32 = 8;
/// The gather rows, one per neighbour of [gather_table].
const NEIGHBOURS: u32 = 3;
/// The value every vector word starts at, so a word the gather skips shows.
pub(super) const UNWRITTEN_VECTOR: i32 = -99;
/// The value every confidence word starts at, so a word the gather skips shows.
pub(super) const UNWRITTEN_CONFIDENCE: f32 = -9.0;

/// The vector and confidence fields of one gather.
pub(super) struct Gathered {
    /// [NEIGHBOURS] vector fields, [VECTOR_STRIDE] words apart.
    pub vectors: Vec<i32>,
    /// [NEIGHBOURS] confidence fields, [CONFIDENCE_STRIDE] words apart.
    pub confidence: Vec<f32>,
}

/// Gathers the table of [gather_table] from the ring `vectors`, `costs` and `stats` on the GPU.
pub(super) type GatherRunner = fn(&[i32], &[f32], &[u32]) -> Gathered;

/// Neighbour 0 reads lag 1, neighbour 1 nothing and neighbour 2 lag 0.
pub(super) fn gather_table() -> Vec<u32> {
    let lag_entry = |lag: u32| [lag * 2 * BLOCKS, lag * BLOCKS, lag * STATS_STRIDE, 1];

    [lag_entry(1), [0; GATHER_WORDS as usize], lag_entry(0)].concat()
}

fn gather(vectors: &[i32], costs: &[f32], stats: &[u32]) -> Gathered {
    let client = test_client();
    let table = gather_table();

    let vector_handle = client.create_from_slice(i32::as_bytes(vectors));
    let cost_handle = client.create_from_slice(f32::as_bytes(costs));
    let stats_handle = client.create_from_slice(u32::as_bytes(stats));
    let table_handle = client.create_from_slice(u32::as_bytes(&table));
    let out_vector_len = (NEIGHBOURS * VECTOR_STRIDE) as usize;
    let out_confidence_len = (NEIGHBOURS * CONFIDENCE_STRIDE) as usize;
    let unwritten_vectors = vec![UNWRITTEN_VECTOR; out_vector_len];
    let unwritten_confidence = vec![UNWRITTEN_CONFIDENCE; out_confidence_len];
    let out_vectors = client.create_from_slice(i32::as_bytes(&unwritten_vectors));
    let out_confidence = client.create_from_slice(f32::as_bytes(&unwritten_confidence));

    unsafe {
        pass_gather_lags::launch_unchecked(
            &client,
            CubeCount::new_2d(1, NEIGHBOURS),
            CubeDim::new_1d(64),
            BufferArg::from_raw_parts(vector_handle, vectors.len()),
            BufferArg::from_raw_parts(cost_handle, costs.len()),
            BufferArg::from_raw_parts(stats_handle, stats.len()),
            BufferArg::from_raw_parts(table_handle, table.len()),
            BufferArg::from_raw_parts(out_vectors.clone(), out_vector_len),
            BufferArg::from_raw_parts(out_confidence.clone(), out_confidence_len),
            RECALC_K,
            BLOCKS,
            VECTOR_STRIDE,
            CONFIDENCE_STRIDE,
        );
    }

    Gathered {
        vectors: read_i32(&client, &out_vectors),
        confidence: read_f32(&client, &out_confidence),
    }
}

fn lag_stats(v: f32, area: f32, cut: u32) -> Vec<u32> {
    let mut words = vec![0u32; STATS_STRIDE as usize];
    words[2] = v.to_bits();
    words[3] = area.to_bits();
    words[4] = cut;

    words
}

pub(super) fn check_gathered_lags_carry_their_vectors_and_confidence(run: GatherRunner) {
    let vectors: Vec<i32> = (0..SOURCE_LAGS * BLOCKS * 2)
        .map(|index| index as i32 - 40)
        .collect();
    let costs: Vec<f32> = (0..SOURCE_LAGS * BLOCKS)
        .map(|index| (index % BLOCKS) as f32 * 0.004)
        .collect();
    let live = lag_stats(1.0e-3, 2.0, 0);
    let cut = lag_stats(1.0e-3, 2.0, 1);
    let stats = [live.clone(), cut].concat();

    let gathered = run(&vectors, &costs, &stats);

    for block in 0..BLOCKS as usize {
        let from_cut = 2 * BLOCKS as usize + 2 * block;
        let into_first = 2 * block;
        assert_eq!(
            gathered.vectors[into_first..into_first + 2],
            vectors[from_cut..from_cut + 2]
        );
        assert_eq!(gathered.confidence[block], 0.0, "block {block} of the cut lag");

        let into_empty = VECTOR_STRIDE as usize + 2 * block;
        assert_eq!(gathered.vectors[into_empty..into_empty + 2], [0, 0]);
        assert_eq!(gathered.confidence[CONFIDENCE_STRIDE as usize + block], 0.0);

        let into_last = 2 * VECTOR_STRIDE as usize + 2 * block;
        assert_eq!(
            gathered.vectors[into_last..into_last + 2],
            vectors[2 * block..2 * block + 2]
        );
        let expected = block_confidence_host(costs[block], 1.0e-3, 2.0, 0, RECALC_K);
        let actual = gathered.confidence[2 * CONFIDENCE_STRIDE as usize + block];
        assert!(
            (actual - expected).abs() < 1.0e-5,
            "block {block}: {actual} against {expected}"
        );
    }

    let row_padding = &gathered.vectors[2 * BLOCKS as usize..VECTOR_STRIDE as usize];
    let untouched = row_padding.iter().all(|word| *word == UNWRITTEN_VECTOR);
    assert!(untouched, "the gather wrote past a vector field");
}

#[test]
fn gathered_lags_carry_their_vectors_and_confidence() {
    check_gathered_lags_carry_their_vectors_and_confidence(gather);
}

#[test]
fn block_confidence_falls_from_one_to_minus_one() {
    let v = 1.0e-3;
    let area = 2.0;
    let grain_cost = 2.0 * v * 64.0;
    let margin = RECALC_K * v * (8.0f32 * 64.0 * area).sqrt();

    let at_grain = block_confidence_host(grain_cost, v, area, 0, RECALC_K);
    let at_margin = block_confidence_host(grain_cost + margin, v, area, 0, RECALC_K);
    let far_past = block_confidence_host(grain_cost + 100.0 * margin, v, area, 0, RECALC_K);

    assert_eq!(at_grain, 1.0);
    assert!(at_margin.abs() < 1.0e-5, "{at_margin}");
    assert!(far_past < -0.99, "{far_past}");
}
