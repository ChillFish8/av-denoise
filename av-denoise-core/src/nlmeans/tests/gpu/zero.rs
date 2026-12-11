use crate::engine::{BLOCK_1D, MAX_GRID_1D};
use crate::gpu::{GpuError, WORD_BYTES};
use crate::nlmeans::gpu::zero::{zero_accumulators, zero_words};
use crate::nlmeans::gpu::{AccumBuffers, NlmGeometry};
use crate::testing::test_gpu_client;

/// Words past one pass of the largest grid, so every thread of it loops at least once.
const STRIDED_WORDS: usize = (MAX_GRID_1D * BLOCK_1D) as usize + 1003;

/// Words after the zeroed window that must keep their values.
const GUARD_WORDS: usize = 64;

/// A non-zero word the zero kernels must overwrite.
const FILLED: f32 = 1.5;

/// The 8K chroma frame, whose accumulators pass one stride of the largest grid.
const LARGE_FRAME: NlmGeometry = NlmGeometry {
    width: 7680,
    height: 4320,
    channels: 2,
};

fn assert_all_zero(label: &str, values: &[f32]) {
    let first_set = values.iter().position(|value| value.to_bits() != 0);

    assert_eq!(first_set, None, "{label}: a word stayed set");
}

#[test]
fn zero_accumulators_clears_every_word() {
    let gpu = test_gpu_client();
    let small = NlmGeometry {
        width: 7,
        height: 5,
        channels: 2,
    };

    for geometry in [small, LARGE_FRAME] {
        let frame_words = geometry.frame_words() as usize;
        let pixels = geometry.pixels() as usize;
        let accum_values = vec![FILLED; frame_words];
        let pixel_values = vec![FILLED; pixels];
        let accum = AccumBuffers {
            accum: gpu.upload(&accum_values).expect("upload accum"),
            weight_sum: gpu.upload(&pixel_values).expect("upload weight_sum"),
            max_weight: gpu.upload(&pixel_values).expect("upload max_weight"),
        };

        zero_accumulators(&gpu, &accum).expect("zero the accumulators");

        let label = format!("{}x{}", geometry.width, geometry.height);
        let buffers = [
            ("accum", &accum.accum),
            ("weight_sum", &accum.weight_sum),
            ("max_weight", &accum.max_weight),
        ];
        for (name, buffer) in buffers {
            let words = gpu.read::<f32>(buffer).expect("read the accumulator");
            let buffer_label = format!("{label} {name}");
            assert_all_zero(&buffer_label, &words);
        }
    }
}

#[test]
fn zero_accumulators_refuses_mismatched_buffers() {
    let gpu = test_gpu_client();
    let full = vec![FILLED; 8];
    let short = vec![FILLED; 4];

    let short_accum = AccumBuffers {
        accum: gpu.upload(&short).expect("upload accum"),
        weight_sum: gpu.upload(&full).expect("upload weight_sum"),
        max_weight: gpu.upload(&full).expect("upload max_weight"),
    };
    let short_max = AccumBuffers {
        accum: gpu.upload(&full).expect("upload accum"),
        weight_sum: gpu.upload(&full).expect("upload weight_sum"),
        max_weight: gpu.upload(&short).expect("upload max_weight"),
    };

    for (name, accum) in [("accum", short_accum), ("max_weight", short_max)] {
        let refused = zero_accumulators(&gpu, &accum);
        assert!(
            matches!(refused, Err(GpuError::LaunchMismatch { .. })),
            "a short {name} must be refused, got {refused:?}"
        );
    }
}

#[test]
fn zero_words_clears_past_the_strided_grid() {
    let gpu = test_gpu_client();
    let values = vec![FILLED; STRIDED_WORDS + GUARD_WORDS];
    let buffer = gpu.upload(&values).expect("upload the words");
    let window_bytes = STRIDED_WORDS as u64 * WORD_BYTES;
    let window = buffer.range(0, window_bytes);

    zero_words(&gpu, window).expect("zero the words");

    let words = gpu.read::<f32>(&buffer).expect("read the words");
    let (zeroed, guard) = words.split_at(STRIDED_WORDS);
    assert_all_zero("zeroed window", zeroed);
    assert!(
        guard.iter().all(|&value| value == FILLED),
        "a word past the window changed"
    );
}
