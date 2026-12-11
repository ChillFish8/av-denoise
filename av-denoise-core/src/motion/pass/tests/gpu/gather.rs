use crate::gpu::GpuClient;
use crate::motion::gpu::pass::gather::{GatherShape, GpuGather, launch_gather};
use crate::motion::pass::constants::GATHER_WORDS;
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
use crate::testing::test_gpu_client;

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

#[test]
fn gathered_lags_carry_their_vectors_and_confidence_on_rust_gpu() {
    check_gathered_lags_carry_their_vectors_and_confidence(gather_on_rust_gpu);
}
