use super::kernels::BLOCK_1D;
use crate::gpu::shader_index::COPY_WORDS;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch};
use crate::testing::test_gpu_client;

const SOURCE_WORDS: u32 = 256;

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
