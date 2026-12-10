use super::kernels::BLOCK_1D;
use crate::gpu::shader_index::{COPY_WORDS, GAP_PROBE};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch};
use crate::testing::test_gpu_client;

const SOURCE_WORDS: u32 = 256;

/// Words `gap_probe` adds, one per thread of its single workgroup.
const GAP_WORDS: u32 = 64;

/// Queues one workgroup of `gap_probe` over `bindings`.
fn run_gap_probe(client: &GpuClient, bindings: &[BufferRange<'_>]) -> Result<(), GpuError> {
    let push = [GAP_WORDS];
    let launch = Launch {
        kernel: &GAP_PROBE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings,
        groups: [1, 1, 1],
    };
    client.dispatch(&launch)
}

fn upload_counting_words(client: &GpuClient) -> GpuBuffer {
    let words: Vec<u32> = (0..SOURCE_WORDS).collect();
    client.upload(&words).unwrap()
}

/// Queues `copy_words` from the `source` window into the whole of `target`.
fn copy_window(client: &GpuClient, source: BufferRange<'_>, target: &GpuBuffer) -> Result<(), GpuError> {
    let words = (source.bytes / 4) as u32;
    let push = [words, BLOCK_1D];
    let launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[source, target.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch)
}

#[test]
fn ranged_binding_reads_only_its_window() {
    let client = test_gpu_client();
    let source = upload_counting_words(&client);
    let zeros = vec![0_u32; 64];
    let target = client.upload(&zeros).unwrap();

    let window = source.range(64 * 4, 64 * 4);
    copy_window(&client, window, &target).unwrap();
    let copied = client.read::<u32>(&target).unwrap();

    let expected: Vec<u32> = (64..128).collect();
    assert_eq!(copied, expected);
}

#[test]
fn ranged_binding_at_the_buffer_end_reads_the_last_slot() {
    let client = test_gpu_client();
    let source = upload_counting_words(&client);
    let alignment = client.properties().storage_offset_alignment;
    let window_words = (alignment / 4) as usize;
    let zeros = vec![0_u32; window_words];
    let target = client.upload(&zeros).unwrap();

    let offset = source.bytes() - alignment;
    let window = source.range(offset, alignment);
    copy_window(&client, window, &target).unwrap();
    let copied = client.read::<u32>(&target).unwrap();

    assert_eq!(copied.last(), Some(&(SOURCE_WORDS - 1)));
}

#[test]
fn misaligned_offset_is_rejected() {
    let client = test_gpu_client();
    let source = upload_counting_words(&client);
    let target = client.alloc(64 * 4).unwrap();
    let alignment = client.properties().storage_offset_alignment;

    let window = source.range(2, 64 * 4);
    let result = copy_window(&client, window, &target);

    let rejected = matches!(
        result,
        Err(GpuError::BindingAlignment { offset: 2, alignment: reported }) if reported == alignment,
    );
    assert!(rejected, "{result:?}");
}

#[test]
fn range_past_the_end_is_rejected() {
    let client = test_gpu_client();
    let source = upload_counting_words(&client);
    let target = client.alloc(64 * 4).unwrap();

    let window = source.range(512, 1024);
    let result = copy_window(&client, window, &target);

    let rejected = matches!(
        result,
        Err(GpuError::BindingRange {
            offset: 512,
            bytes: 1024,
            size: 1024,
        }),
    );
    assert!(rejected, "{result:?}");
}

#[test]
fn range_of_partial_words_is_rejected() {
    let client = test_gpu_client();
    let source = upload_counting_words(&client);
    let target = client.alloc(64 * 4).unwrap();

    for bytes in [0, 6] {
        let window = source.range(0, bytes);
        let result = copy_window(&client, window, &target);

        let rejected = matches!(result, Err(GpuError::BindingRange { .. }));
        assert!(rejected, "{bytes} bytes gave {result:?}");
    }
}

#[test]
fn stripped_middle_binding_is_skipped() {
    let client = test_gpu_client();
    let inputs: Vec<u32> = (0..GAP_WORDS).collect();
    let input_buffer = client.upload(&inputs).unwrap();
    let skipped: Vec<u32> = vec![u32::MAX; GAP_WORDS as usize];
    let skipped_buffer = client.upload(&skipped).unwrap();
    let outputs: Vec<u32> = (0..GAP_WORDS).map(|word| word * 1000).collect();
    let output_buffer = client.upload(&outputs).unwrap();

    let bindings = [
        input_buffer.whole(),
        skipped_buffer.whole(),
        output_buffer.whole(),
    ];
    run_gap_probe(&client, &bindings).unwrap();
    let summed = client.read::<u32>(&output_buffer).unwrap();
    let untouched = client.read::<u32>(&skipped_buffer).unwrap();

    let expected: Vec<u32> = (0..GAP_WORDS).map(|word| word * 1001).collect();
    assert_eq!(summed, expected);
    assert_eq!(untouched, skipped);
}

#[test]
fn short_binding_list_is_a_launch_mismatch() {
    let client = test_gpu_client();
    let input_buffer = client.alloc(u64::from(GAP_WORDS) * 4).unwrap();
    let output_buffer = client.alloc(u64::from(GAP_WORDS) * 4).unwrap();

    let bindings = [input_buffer.whole(), output_buffer.whole()];
    let result = run_gap_probe(&client, &bindings);

    let rejected = matches!(
        result,
        Err(GpuError::LaunchMismatch {
            what: "bindings",
            expected: 3,
            got: 2,
            ..
        }),
    );
    assert!(rejected, "{result:?}");
    assert_eq!(client.pipeline_builds(), 0);
}

#[test]
fn long_binding_list_is_a_launch_mismatch() {
    let client = test_gpu_client();
    let buffer = client.alloc(u64::from(GAP_WORDS) * 4).unwrap();

    let bindings = [buffer.whole(); 4];
    let result = run_gap_probe(&client, &bindings);

    let rejected = matches!(
        result,
        Err(GpuError::LaunchMismatch {
            what: "bindings",
            expected: 3,
            got: 4,
            ..
        }),
    );
    assert!(rejected, "{result:?}");
}
