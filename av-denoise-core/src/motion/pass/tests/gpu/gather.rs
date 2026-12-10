use cubecl::prelude::*;

use crate::gpu::parity::{assert_same_bits, assert_sum_parity, cubecl_client, read_cubecl};
use crate::gpu::{GpuApi, GpuClient};
use crate::motion::gpu::pass::gather::{GatherShape, GpuGather, launch_gather};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::pass::kernels::{GATHER_WORDS, pass_gather_lags};
use crate::motion::pass::tests::gather::{
    BLOCKS,
    CONFIDENCE_STRIDE,
    Gathered,
    RECALC_K,
    UNWRITTEN_CONFIDENCE,
    UNWRITTEN_VECTOR,
    VECTOR_STRIDE,
    check_gathered_lags_carry_their_vectors_and_confidence,
    gather_table,
};
use crate::motion::pass::tests::levels::read_i32;
use crate::motion::tests::gpu::{MOTION_PARITY_SIZES, hashed_values, shared_align};
use crate::testing::test_gpu_client;

/// The threads of one gather workgroup, as the front launches it.
const GATHER_THREADS: u32 = 64;

/// The search radius of the fine grid, which the gather never reads.
const FINE_RADIUS: u32 = 2;

/// The lags of the parity ring.
const PARITY_LAGS: u32 = 3;

/// The words of one lag's stats in the parity ring.
const PARITY_STATS_STRIDE: u32 = 8;

/// The rows of the parity gather.
const PARITY_ROWS: u32 = 4;

/// The parity gather's dead row and cut row, which both write a zero confidence.
const ZERO_ROWS: [usize; 2] = [1, 2];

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

    let gather = GpuGather {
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

/// Runs a gather of `source` into fields of `shape` on CubeCL, every output word starting
/// unwritten.
fn cubecl_gather(client: &Client, source: &GatherSource, shape: GatherShape) -> Gathered {
    let rows = (source.table.len() / GATHER_WORDS as usize) as u32;
    let out_vector_len = (rows * shape.vector_stride) as usize;
    let out_confidence_len = (rows * shape.confidence_stride) as usize;
    let unwritten_vectors = vec![UNWRITTEN_VECTOR; out_vector_len];
    let unwritten_confidence = vec![UNWRITTEN_CONFIDENCE; out_confidence_len];
    let vectors = client.create_from_slice(i32::as_bytes(&source.vectors));
    let costs = client.create_from_slice(f32::as_bytes(&source.costs));
    let stats = client.create_from_slice(u32::as_bytes(&source.stats));
    let table = client.create_from_slice(u32::as_bytes(&source.table));
    let out_vectors = client.create_from_slice(i32::as_bytes(&unwritten_vectors));
    let out_confidence = client.create_from_slice(f32::as_bytes(&unwritten_confidence));
    let groups = shape.blocks.div_ceil(GATHER_THREADS);
    let cubes = CubeCount::new_2d(groups, rows);
    let dim = CubeDim::new_1d(GATHER_THREADS);

    unsafe {
        let vectors_arg = BufferArg::from_raw_parts(vectors, source.vectors.len());
        let costs_arg = BufferArg::from_raw_parts(costs, source.costs.len());
        let stats_arg = BufferArg::from_raw_parts(stats, source.stats.len());
        let table_arg = BufferArg::from_raw_parts(table, source.table.len());
        let out_vectors_arg = BufferArg::from_raw_parts(out_vectors.clone(), out_vector_len);
        let out_confidence_arg = BufferArg::from_raw_parts(out_confidence.clone(), out_confidence_len);

        pass_gather_lags::launch_unchecked(
            client,
            cubes,
            dim,
            vectors_arg,
            costs_arg,
            stats_arg,
            table_arg,
            out_vectors_arg,
            out_confidence_arg,
            RECALC_K,
            shape.blocks,
            shape.vector_stride,
            shape.confidence_stride,
        );
    }

    Gathered {
        vectors: read_i32(client, &out_vectors),
        confidence: read_cubecl(client, out_confidence),
    }
}

/// Stats words of one lag of the parity ring.
fn parity_stats(v: f32, area: f32, cut: u32) -> Vec<u32> {
    let mut words = vec![0_u32; PARITY_STATS_STRIDE as usize];
    words[2] = v.to_bits();
    words[3] = area.to_bits();
    words[4] = cut;

    words
}

/// A ring of [PARITY_LAGS] lags over `blocks` blocks, read by a live row, a dead row, a cut row
/// and a live row whose `v` sits under the floor.
fn parity_source(blocks: u32) -> GatherSource {
    let vector_words = (PARITY_LAGS * 2 * blocks) as usize;
    let cost_words = (PARITY_LAGS * blocks) as usize;
    let vector_hashes = hashed_values(vector_words, 0x5a7);
    let vectors = vector_hashes
        .iter()
        .map(|hash| (hash * 33.0) as i32 - 16)
        .collect();
    let cost_hashes = hashed_values(cost_words, 0xc05);
    let costs = cost_hashes.iter().map(|hash| hash * 0.03).collect();
    let stats = [
        parity_stats(2.0e-5, 60.0, 0),
        parity_stats(2.0e-5, 60.0, 1),
        parity_stats(4.0e-6, 3.0, 0),
    ]
    .concat();

    let lag_entry = |lag: u32| [lag * 2 * blocks, lag * blocks, lag * PARITY_STATS_STRIDE, 1];
    let table = [
        lag_entry(0),
        [0; GATHER_WORDS as usize],
        lag_entry(1),
        lag_entry(2),
    ]
    .concat();
    assert_eq!(table.len(), (PARITY_ROWS * GATHER_WORDS) as usize);

    GatherSource {
        vectors,
        costs,
        stats,
        table,
    }
}

#[test]
fn gather_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = shared_align(&cubecl, &gpu);

    for (width, height) in MOTION_PARITY_SIZES {
        let grid = fine_motion_ctx(width, height, FINE_RADIUS, align);
        let shape = GatherShape::of_grid(&grid);
        let source = parity_source(shape.blocks);

        let expected = cubecl_gather(&cubecl, &source, shape);
        let got = rust_gpu_gather(&gpu, &source, shape, RECALC_K);

        let label = format!("{width}x{height}");
        assert_eq!(expected.vectors, got.vectors, "{label} vectors");
        assert_confidence_parity(gpu.api(), &label, shape, &expected.confidence, &got.confidence);
    }
}

/// Compares the live rows' confidence as sums of one scale and every other word exactly.
///
/// The dead and cut rows write a constant zero and the row padding stays unwritten, so neither
/// carries any rounding.
fn assert_confidence_parity(api: GpuApi, label: &str, shape: GatherShape, expected: &[f32], got: &[f32]) {
    assert_eq!(expected.len(), got.len(), "{label}: the lengths differ");

    let stride = shape.confidence_stride as usize;
    let blocks = shape.blocks as usize;
    let mut expected_exact = Vec::new();
    let mut got_exact = Vec::new();
    let mut expected_live = Vec::new();
    let mut got_live = Vec::new();
    let pairs = expected.iter().zip(got).enumerate();
    for (index, (expected_word, got_word)) in pairs {
        let row = index / stride;
        let in_row = index % stride < blocks;
        let live = in_row && !ZERO_ROWS.contains(&row);

        if live {
            expected_live.push(*expected_word);
            got_live.push(*got_word);
        } else {
            expected_exact.push(*expected_word);
            got_exact.push(*got_word);
        }
    }

    let exact_label = format!("{label} zero and unwritten confidence");
    let live_label = format!("{label} live confidence");
    assert_same_bits(&exact_label, &expected_exact, &got_exact);
    assert_sum_parity(api, &live_label, &expected_live, &got_live);
}

#[test]
fn gathered_lags_carry_their_vectors_and_confidence_on_rust_gpu() {
    check_gathered_lags_carry_their_vectors_and_confidence(gather_on_rust_gpu);
}
