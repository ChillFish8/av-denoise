use std::time::Duration;

use super::kernels::{BLOCK_1D, dispatch_copy_words, hashed_words};
use crate::gpu::{GpuApi, GpuClient, OpenOptions};
use crate::testing::test_gpu_client_with;

fn metal_client() -> GpuClient {
    let options = OpenOptions {
        api: Some(GpuApi::Metal),
        ..OpenOptions::default()
    };
    test_gpu_client_with(options)
}

#[test]
fn async_span_inside_profile_and_concurrent_resolve_pass_validation() {
    let client = metal_client();
    if !client.has_timestamps() {
        eprintln!("skipped, the Metal device has no timestamps");
        return;
    }

    let words = hashed_words(1 << 18);
    let source = client.upload(&words).unwrap();
    let target_a = client.alloc(source.bytes()).unwrap();
    let target_b = client.alloc(source.bytes()).unwrap();
    let target_c = client.alloc(source.bytes()).unwrap();
    let groups = ((source.bytes() / 4) as u32).div_ceil(BLOCK_1D);

    let ((elapsed_1, elapsed_2, elapsed_3), profile_elapsed) = client
        .profile(|client| {
            let span_1 = client
                .begin_async_span()?
                .expect("slot for span_1 inside profile");
            dispatch_copy_words(client, &source, &target_a, groups)?;

            let span_2 = client
                .begin_async_span()?
                .expect("slot for span_2 inside profile");
            let pending_1 = span_1.end()?;

            dispatch_copy_words(client, &source, &target_b, groups)?;
            let pending_2 = span_2.end()?;

            // Queue a third async span and work in flight while resolving `pending_1` on CPU.
            let span_3 = client
                .begin_async_span()?
                .expect("slot for span_3 concurrent with resolve");
            dispatch_copy_words(client, &source, &target_c, groups)?;
            let pending_3 = span_3.end()?;

            let elapsed_1 = pending_1.finish()?;
            let elapsed_2 = pending_2.finish()?;
            let elapsed_3 = pending_3.finish()?;
            Ok((elapsed_1, elapsed_2, elapsed_3))
        })
        .expect("profile with nested async spans succeeded");

    assert!(
        profile_elapsed > Duration::ZERO,
        "profile_elapsed={profile_elapsed:?}"
    );
    assert!(elapsed_1 > Duration::ZERO, "elapsed_1={elapsed_1:?}");
    assert!(elapsed_2 > Duration::ZERO, "elapsed_2={elapsed_2:?}");
    assert!(elapsed_3 > Duration::ZERO, "elapsed_3={elapsed_3:?}");
}
