use std::time::Duration;

use super::kernels::{BLOCK_1D, dispatch_copy_words};
#[cfg(feature = "vulkan")]
use crate::gpu::vulkan::elapsed_between;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::testing::test_gpu_client;

/// Queues `copy_words` from `source` into `target` with a thread per word, up to the group limit.
fn copy_every_word(client: &GpuClient, source: &GpuBuffer, target: &GpuBuffer) -> Result<(), GpuError> {
    let words = (source.bytes() / 4) as u32;
    let max_groups = client.properties().max_workgroups[0];
    let needed = words.div_ceil(BLOCK_1D);
    let groups = needed.min(max_groups);

    dispatch_copy_words(client, source, target, groups)
}

/// Times one `copy_words` over `words` words, or `None` when the device has no timestamps.
fn profile_copy(client: &GpuClient, words: usize) -> Option<Duration> {
    let source_words = vec![7_u32; words];
    let source = client.upload(&source_words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    let profiled = client.profile(|client| copy_every_word(client, &source, &target));
    match profiled {
        Ok(((), elapsed)) => Some(elapsed),
        Err(GpuError::TimestampsUnsupported) => None,
        Err(other) => panic!("{other}"),
    }
}

#[test]
fn profile_measures_more_for_more_work() {
    let client = test_gpu_client();

    let Some(small) = profile_copy(&client, 1 << 16) else {
        eprintln!("skipped, the device has no timestamps");
        return;
    };

    let large = profile_copy(&client, 1 << 24).unwrap();

    assert!(small > Duration::ZERO, "{small:?}");
    assert!(large > small, "{large:?} <= {small:?}");
}

#[test]
fn profile_returns_the_work_result() {
    let client = test_gpu_client();
    let words: Vec<u32> = (0..4096).collect();
    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    let profiled = client.profile(|client| {
        copy_every_word(client, &source, &target)?;
        client.read::<u32>(&target)
    });
    let read = match profiled {
        Ok((read, _)) => read,
        Err(GpuError::TimestampsUnsupported) => {
            eprintln!("skipped, the device has no timestamps");
            return;
        },
        Err(other) => panic!("{other}"),
    };

    assert_eq!(read, words);
}

#[test]
fn profile_passes_on_the_work_error() {
    let client = test_gpu_client();

    let profiled = client.profile(|_| -> Result<(), GpuError> { Err(GpuError::OutOfMemory { bytes: 7 }) });

    assert!(matches!(
        profiled,
        Err(GpuError::OutOfMemory { bytes: 7 } | GpuError::TimestampsUnsupported)
    ));
}

#[test]
fn profile_of_no_work_writes_both_stamps() {
    let client = test_gpu_client();

    let profiled = client.profile(|_| Ok(()));
    let elapsed = match profiled {
        Ok(((), elapsed)) => elapsed,
        Err(GpuError::TimestampsUnsupported) => {
            eprintln!("skipped, the device has no timestamps");
            return;
        },
        Err(other) => panic!("{other}"),
    };

    assert!(elapsed < Duration::from_millis(1), "{elapsed:?}");
}

#[test]
fn failed_profile_drops_its_start_stamp() {
    let client = test_gpu_client();

    let failed = client.profile(|_| -> Result<(), GpuError> { Err(GpuError::OutOfMemory { bytes: 7 }) });
    if matches!(failed, Err(GpuError::TimestampsUnsupported)) {
        eprintln!("skipped, the device has no timestamps");
        return;
    }

    assert!(!client.has_pending_start_stamp());

    let elapsed = profile_copy(&client, 1 << 20).unwrap();
    assert!(elapsed > Duration::ZERO, "{elapsed:?}");
}

#[test]
fn profile_inside_a_profile_fails() {
    let client = test_gpu_client();

    let profiled = client.profile(|client| {
        let inner = client.profile(|_| Ok(()));
        Ok(inner)
    });
    let inner = match profiled {
        Ok((inner, _)) => inner,
        Err(GpuError::TimestampsUnsupported) => {
            eprintln!("skipped, the device has no timestamps");
            return;
        },
        Err(other) => panic!("{other}"),
    };

    assert!(matches!(inner, Err(GpuError::NestedProfile)));
}

#[test]
fn profile_works_again_after_a_nested_failure() {
    let client = test_gpu_client();

    let outer = client.profile(|client| Ok(client.profile(|_| Ok(()))));
    if matches!(outer, Err(GpuError::TimestampsUnsupported)) {
        eprintln!("skipped, the device has no timestamps");
        return;
    }

    let again = client.profile(|_| Ok(5));

    assert!(matches!(again, Ok((5, _))));
}

#[test]
fn profiles_on_two_threads_take_turns() {
    let client = test_gpu_client();

    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let client = &client;
                scope.spawn(move || profile_copy(client, 1 << 20))
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().unwrap()).collect()
    });

    for elapsed in results.into_iter().flatten() {
        assert!(elapsed > Duration::ZERO, "{elapsed:?}");
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn elapsed_masks_to_the_valid_bits() {
    let valid_bits = 36;
    let start = (1_u64 << 36) - 10;
    let end = 5 | (0xff << 40);

    let elapsed = elapsed_between(start, end, valid_bits, 2.0);

    assert_eq!(elapsed, Duration::from_nanos(30));
}

#[cfg(feature = "vulkan")]
#[test]
fn elapsed_uses_every_bit_at_64() {
    let elapsed = elapsed_between(u64::MAX - 1, 3, 64, 1.0);

    assert_eq!(elapsed, Duration::from_nanos(5));
}
