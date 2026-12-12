use crate::gpu::GpuClient;
use crate::motion::pass::constants::GATHER_WORDS;
use crate::motion::pass::gather::{Gather, GatherShape, launch_gather};
use crate::motion::pass::params::{FINE, V_FLOOR};
use crate::testing::test_gpu_client;

/// The pixels of one fine block.
const FINE_PIXELS: f32 = (FINE.block * FINE.block) as f32;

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
/// The value every vector word starts at, so a word the gather skips shows.
pub(super) const UNWRITTEN_VECTOR: i32 = -99;
/// The value every confidence word starts at, so a word the gather skips shows.
pub(super) const UNWRITTEN_CONFIDENCE: f32 = -9.0;

/// The vector and confidence fields of one gather.
pub(super) struct Gathered {
    /// Vector fields, [VECTOR_STRIDE] words apart.
    pub vectors: Vec<i32>,
    /// Confidence fields, [CONFIDENCE_STRIDE] words apart.
    pub confidence: Vec<f32>,
}

/// Gathers the table of [gather_table] from the ring `vectors`, `costs` and `stats` on the GPU.
pub(super) type GatherRunner = fn(&[i32], &[f32], &[u32]) -> Gathered;

/// Host reference of one fine block's match confidence, between -1 and 1.
fn block_confidence_host(cost: f32, v: f32, area: f32, cut: u32, recalc_k: f32) -> f32 {
    if cut != 0 {
        return 0.0;
    }

    let v = v.max(V_FLOOR);
    let excess = (cost - 2.0 * v * FINE_PIXELS).max(0.0);
    let spread = (8.0 * FINE_PIXELS * area).sqrt();
    let margin = recalc_k * v * spread;
    let margin_square = margin * margin;
    let excess_square = excess * excess;
    let total = margin_square + excess_square;
    if total <= 0.0 {
        return 1.0;
    }

    (margin_square - excess_square) / total
}

/// Neighbour 0 reads lag 1, neighbour 1 nothing and neighbour 2 lag 0.
pub(super) fn gather_table() -> Vec<u32> {
    let lag_entry = |lag: u32| [lag * 2 * BLOCKS, lag * BLOCKS, lag * STATS_STRIDE, 1];

    [lag_entry(1), [0; GATHER_WORDS as usize], lag_entry(0)].concat()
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

/// The ring one gather reads.
struct GatherSource {
    /// The ring's whole-pixel vectors.
    vectors: Vec<i32>,
    /// The ring's match costs.
    costs: Vec<f32>,
    /// The ring's pair stats, as words.
    stats: Vec<u32>,
    /// The lag table, one entry per row.
    table: Vec<u32>,
}

/// Runs a gather of `source` into fields of `shape` on rust-gpu, every output word starting
/// unwritten.
fn rust_gpu_gather(client: &GpuClient, source: &GatherSource, shape: GatherShape, recalc_k: f32) -> Gathered {
    let rows = (source.table.len() / GATHER_WORDS as usize) as u32;
    let vectors = client
        .upload_read_only(&source.vectors)
        .expect("upload the vectors");
    let costs = client.upload_read_only(&source.costs).expect("upload the costs");
    let stats = client.upload_read_only(&source.stats).expect("upload the stats");
    let table = client.upload_read_only(&source.table).expect("upload the table");
    let unwritten_vectors = vec![UNWRITTEN_VECTOR; (rows * shape.vector_stride) as usize];
    let unwritten_confidence = vec![UNWRITTEN_CONFIDENCE; (rows * shape.confidence_stride) as usize];
    let out_vectors = client
        .upload(&unwritten_vectors)
        .expect("upload the vector fields");
    let out_confidence = client
        .upload(&unwritten_confidence)
        .expect("upload the confidence");

    let gather = Gather {
        vectors: &vectors,
        costs: &costs,
        stats: &stats,
        table: &table,
        rows,
        out_vectors: &out_vectors,
        out_confidence: &out_confidence,
    };
    let queued = launch_gather(client, &gather, shape, recalc_k);
    queued.expect("the gather queues");

    Gathered {
        vectors: client.read(&out_vectors).expect("read the vector fields"),
        confidence: client.read(&out_confidence).expect("read the confidence"),
    }
}

fn gather_on_rust_gpu(vectors: &[i32], costs: &[f32], stats: &[u32]) -> Gathered {
    let client = test_gpu_client();
    let source = GatherSource {
        vectors: vectors.to_vec(),
        costs: costs.to_vec(),
        stats: stats.to_vec(),
        table: gather_table(),
    };
    let shape = GatherShape {
        blocks: BLOCKS,
        vector_stride: VECTOR_STRIDE,
        confidence_stride: CONFIDENCE_STRIDE,
    };

    rust_gpu_gather(&client, &source, shape, RECALC_K)
}

#[test]
fn gathered_lags_carry_their_vectors_and_confidence_on_rust_gpu() {
    check_gathered_lags_carry_their_vectors_and_confidence(gather_on_rust_gpu);
}
