use crate::gpu::GpuClient;
use crate::motion::gpu::pass::pool::apply_pooled;
use crate::motion::pass::tests::run_kernels::{
    check_pooled_lags_take_the_pooled_quick_stats,
    check_unpooled_lags_keep_their_own_quick_stats,
};
use crate::testing::test_gpu_client;

/// One lag's stats words with `pooled` written over them on rust-gpu.
fn pool_quick_on_rust_gpu(client: &GpuClient, own: &[f32], pooled: &[f32]) -> Vec<f32> {
    let stats = client.upload(own).expect("upload the stats");
    let pooled = client.upload_read_only(pooled).expect("upload the pooled stats");

    let queued = apply_pooled(client, &pooled, stats.whole());
    queued.expect("the pool queues");

    client.read(&stats).expect("read the stats")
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
