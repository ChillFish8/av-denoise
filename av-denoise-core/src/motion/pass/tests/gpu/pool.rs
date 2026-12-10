use cubecl::prelude::*;

use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_same_bits, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, WORD_BYTES};
use crate::motion::gpu::pass::pool::apply_pooled;
use crate::motion::pass::kernels::{POOLED_WORDS, pass_pool_quick};
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::motion::pass::tests::run_kernels::{
    check_pooled_lags_take_the_pooled_quick_stats,
    check_unpooled_lags_keep_their_own_quick_stats,
};
use crate::motion::tests::gpu::shared_align;
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

/// The stats slices of the parity buffer, the pool writing the last.
const SLICES: u64 = 2;

/// One lag's stats words with `pooled` written over them on rust-gpu.
fn pool_quick_on_rust_gpu(client: &GpuClient, own: &[f32], pooled: &[f32]) -> Vec<f32> {
    let stats = client.upload(own).expect("upload the stats");
    let pooled = client.upload_read_only(pooled).expect("upload the pooled stats");

    let queued = apply_pooled(client, &pooled, stats.whole());
    queued.expect("the pool queues");

    client.read(&stats).expect("read the stats")
}

/// The stats slice stride of `align`, each slice holding one lag's pair stats.
fn slice_bytes(align: StorageAlign) -> u64 {
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;

    align.pad_bytes(stats_bytes)
}

/// Stats slices of distinct words, the pool's target the last.
fn sliced_stats(align: StorageAlign) -> Vec<f32> {
    let words = (SLICES * slice_bytes(align) / WORD_BYTES) as usize;

    (0..words).map(|word| word as f32 + 0.5).collect()
}

fn cubecl_pool_last_slice(client: &Client, stats: &[f32], pooled: &[f32], align: StorageAlign) -> Vec<f32> {
    let stats_handle = upload(client, stats);
    let pooled_handle = upload(client, pooled);
    let offset = (SLICES - 1) * slice_bytes(align);
    let slice = stats_handle.clone().offset_start(offset);

    unsafe {
        let pooled_arg = BufferArg::from_raw_parts(pooled_handle, POOLED_WORDS as usize);
        let stats_arg = BufferArg::from_raw_parts(slice, PAIR_STATS_WORDS as usize);
        let cubes = CubeCount::new_1d(1);
        let dim = CubeDim::new_1d(1);

        pass_pool_quick::launch_unchecked(client, cubes, dim, pooled_arg, stats_arg);
    }

    read_cubecl(client, stats_handle)
}

fn rust_gpu_pool_last_slice(
    client: &GpuClient,
    stats: &[f32],
    pooled: &[f32],
    align: StorageAlign,
) -> Vec<f32> {
    let stats_buffer = client.upload(stats).expect("upload the stats");
    let pooled = client.upload_read_only(pooled).expect("upload the pooled stats");
    let offset = (SLICES - 1) * slice_bytes(align);
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
    let slice = stats_buffer.range(offset, stats_bytes);

    let queued = apply_pooled(client, &pooled, slice);
    queued.expect("the pool queues");

    client.read(&stats_buffer).expect("read the stats")
}

#[test]
fn pooled_quick_stats_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = shared_align(&cubecl, &gpu);
    let stats = sliced_stats(align);

    for pooled_flag in [0.0_f32, 1.0] {
        let pooled = [7.25_f32, 9.5, pooled_flag];

        let expected = cubecl_pool_last_slice(&cubecl, &stats, &pooled, align);
        let got = rust_gpu_pool_last_slice(&gpu, &stats, &pooled, align);

        let label = format!("pooled flag {pooled_flag}");
        assert_same_bits(&label, &expected, &got);
    }
}

fn pool_quick_with_test_client(own: &[f32], pooled: &[f32]) -> Vec<f32> {
    let gpu = test_gpu_client();

    pool_quick_on_rust_gpu(&gpu, own, pooled)
}

#[test]
fn unpooled_lags_keep_their_own_quick_stats_on_rust_gpu() {
    check_unpooled_lags_keep_their_own_quick_stats(pool_quick_with_test_client);
}

#[test]
fn pooled_lags_take_the_pooled_quick_stats_on_rust_gpu() {
    check_pooled_lags_take_the_pooled_quick_stats(pool_quick_with_test_client);
}
