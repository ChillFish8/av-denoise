use super::helpers::{read_sums, upload_sums};
use crate::gpu::parity::{
    FieldBound,
    assert_field_parity,
    assert_fma_field_parity,
    assert_same_bits,
    assert_sum_parity,
};
use crate::gpu::shader_index::{
    NLM_ACCUMULATE_C1_32X8,
    NLM_ACCUMULATE_C1_32X16,
    NLM_ACCUMULATE_C2_32X8,
    NLM_ACCUMULATE_C2_32X16,
};
use crate::gpu::{GpuApi, GpuClient, GpuError, WORD_BYTES};
use crate::nlmeans::NlmGeometry;
use crate::nlmeans::pixel::{AccumulateShape, run_accumulate, run_finish};
use crate::nlmeans::tests::reference::pixel::{host_accumulate, host_finish};
use crate::nlmeans::tests::reference::{HostAccum, NLM_PARITY_SIZES, noisy_ring};
use crate::testing::test_gpu_client;
use crate::tune::SiteCandidate;
use crate::tune::sites::AccumulateCandidate;

/// Frame slots in each test ring.
pub(super) const RING_SLOTS: u32 = 3;

/// The slot of the frame being denoised.
pub(super) const SLOT_T: u32 = 1;

/// The slot of the forward neighbour frame.
pub(super) const SLOT_FWD: u32 = 2;

/// The slot of the backward neighbour frame.
pub(super) const SLOT_BWD: u32 = 0;

/// The search offsets each parity case runs, the zero offset and two reaching past the edges.
pub(super) const PIXEL_OFFSETS: [(i32, i32); 3] = [(0, 0), (-2, 1), (3, -4)];

/// The seed of the input ring.
const RING_SEED: u64 = 0x5eed;

/// The seed of the weight map.
const WEIGHT_SEED: u64 = 0x3e1;

/// The seed of the running sums each accumulate starts from.
const SUMS_SEED: u64 = 0x5a3;

/// Slots in the ring `nlm_finish` writes.
const OUTPUT_SLOTS: u32 = 2;

/// The slot `nlm_finish` writes.
const OUTPUT_SLOT: u32 = 1;

/// The original pixel's weight as a share of the largest neighbour weight.
const WREF: f32 = 0.75;

/// Every this many pixels the finish sums hold no weight, so the original pixel is kept.
const EMPTY_PIXEL_STRIDE: usize = 5;

/// The value the output ring holds wherever `nlm_finish` does not write.
const UNWRITTEN: f32 = -7.0;

/// How far `nlm_finish` may stray from the host, relative to the expected value, one bound per
/// lane.
///
/// RADV lowers the reciprocal to `rcp`, which can be 1 ULP off a correctly rounded division. The
/// largest measured gaps are 1.91e-7 on the first lane and 2.05e-7 on the second, so 2^-20 leaves
/// over 4x on each.
const FINISH_HOST_BOUNDS: [FieldBound; 2] = [
    FieldBound::relative(1.0 / (1 << 20) as f32),
    FieldBound::relative(1.0 / (1 << 20) as f32),
];

/// One per-pixel launch, a frame geometry and a search offset.
#[derive(Debug, Clone, Copy)]
pub(super) struct PixelCase {
    /// The frame size and channel count.
    pub(super) geometry: NlmGeometry,
    /// The search offset.
    pub(super) offset: (i32, i32),
}

impl PixelCase {
    fn cases(sizes: &[(u32, u32)]) -> Vec<PixelCase> {
        let mut cases = Vec::new();

        for &(width, height) in sizes {
            for channels in [1, 2] {
                for offset in PIXEL_OFFSETS {
                    let geometry = NlmGeometry {
                        width,
                        height,
                        channels,
                    };
                    cases.push(PixelCase { geometry, offset });
                }
            }
        }

        cases
    }

    /// The cases that the host references run.
    pub(super) fn host_cases() -> Vec<PixelCase> {
        Self::cases(&NLM_PARITY_SIZES[1..])
    }

    /// A ring of [RING_SLOTS] frames of noisy input.
    pub(super) fn ring(&self) -> Vec<f32> {
        let geometry = self.geometry;

        noisy_ring(
            geometry.width,
            geometry.height,
            geometry.channels,
            RING_SLOTS,
            RING_SEED,
        )
    }

    /// One weight between 0 and 1 per pixel.
    fn weights(&self) -> Vec<f32> {
        let geometry = self.geometry;

        noisy_ring(geometry.width, geometry.height, 1, 1, WEIGHT_SEED)
    }

    /// Non-zero running sums for an accumulate to add into.
    fn sums(&self) -> HostAccum {
        let geometry = self.geometry;
        let width = geometry.width;
        let height = geometry.height;
        let accum = noisy_ring(width, height, geometry.channels, 1, SUMS_SEED);
        let weight_sum = noisy_ring(width, height, 1, 1, SUMS_SEED + 1);
        let max_weight = noisy_ring(width, height, 1, 1, SUMS_SEED + 2);

        HostAccum {
            accum,
            weight_sum,
            max_weight,
        }
    }

    /// Running sums for a finish, with no weight at every [EMPTY_PIXEL_STRIDE]th pixel.
    fn finish_sums(&self) -> HostAccum {
        let mut sums = self.sums();
        let empty = sums.weight_sum.iter_mut().zip(sums.max_weight.iter_mut());
        for (weight_sum, max_weight) in empty.step_by(EMPTY_PIXEL_STRIDE) {
            *weight_sum = 0.0;
            *max_weight = 0.0;
        }

        sums
    }

    pub(super) fn label(&self, ring: &str) -> String {
        let geometry = self.geometry;
        let width = geometry.width;
        let height = geometry.height;
        let channels = geometry.channels;

        format!("{width}x{height} c{channels} {ring} offset {:?}", self.offset)
    }
}

fn rust_gpu_accumulate(
    client: &GpuClient,
    shape: AccumulateShape,
    case: &PixelCase,
) -> Result<HostAccum, GpuError> {
    let frames = case.ring();
    let weight_values = case.weights();
    let sums = case.sums();
    let input = client.upload_read_only(&frames)?;
    let weights = client.upload_read_only(&weight_values)?;
    let accum = upload_sums(client, &sums)?;

    run_accumulate(
        client,
        shape,
        case.geometry,
        &input,
        &weights,
        &accum,
        SLOT_T,
        case.offset,
    )?;

    read_sums(client, &accum)
}

fn assert_sums_same_bits(label: &str, expected: &HostAccum, got: &HostAccum) {
    let accum_label = format!("{label} accum");
    assert_same_bits(&accum_label, &expected.accum, &got.accum);
    let sum_label = format!("{label} weight_sum");
    assert_same_bits(&sum_label, &expected.weight_sum, &got.weight_sum);
    let max_label = format!("{label} max_weight");
    assert_same_bits(&max_label, &expected.max_weight, &got.max_weight);
}

/// Compares running sums exactly on Vulkan, with each accum lane and each sum held to its own
/// scale on Metal.
fn assert_sums_parity(api: GpuApi, label: &str, expected: &HostAccum, got: &HostAccum, channels: u32) {
    let accum_label = format!("{label} accum");
    assert_field_parity(api, &accum_label, &expected.accum, &got.accum, channels);
    let sum_label = format!("{label} weight_sum");
    assert_sum_parity(api, &sum_label, &expected.weight_sum, &got.weight_sum);
    let max_label = format!("{label} max_weight");
    assert_sum_parity(api, &max_label, &expected.max_weight, &got.max_weight);
}

/// A finish output ring split by how each word was produced.
struct FinishParts {
    /// The slot `nlm_finish` never writes.
    unwritten: Vec<f32>,
    /// The words of pixels with no weight, which keep the original pixel.
    kept: Vec<f32>,
    /// The words of pixels the running sums are divided into.
    divided: Vec<f32>,
}

impl FinishParts {
    /// Splits a two-slot finish `output` of `geometry` into its parts.
    fn split(geometry: NlmGeometry, output: &[f32]) -> FinishParts {
        let frame_words = geometry.frame_words() as usize;
        let channels = geometry.channels as usize;
        let (unwritten, written) = output.split_at(frame_words);
        let mut kept = Vec::new();
        let mut divided = Vec::new();

        for (pixel, words) in written.chunks_exact(channels).enumerate() {
            if pixel % EMPTY_PIXEL_STRIDE == 0 {
                kept.extend_from_slice(words);
            } else {
                divided.extend_from_slice(words);
            }
        }

        FinishParts {
            unwritten: unwritten.to_vec(),
            kept,
            divided,
        }
    }

    /// Checks the unwritten slot and the kept pixels match `expected` bit for bit.
    fn assert_exact_parts(&self, label: &str, expected: &FinishParts) {
        let unwritten_label = format!("{label} unwritten slot");
        assert_same_bits(&unwritten_label, &expected.unwritten, &self.unwritten);
        let kept_label = format!("{label} kept pixels");
        assert_same_bits(&kept_label, &expected.kept, &self.kept);
    }
}

fn rust_gpu_finish(client: &GpuClient, case: &PixelCase) -> Result<Vec<f32>, GpuError> {
    let geometry = case.geometry;
    let frames = case.ring();
    let sums = case.finish_sums();
    let output_len = (geometry.frame_words() * u64::from(OUTPUT_SLOTS)) as usize;
    let unwritten = vec![UNWRITTEN; output_len];
    let input = client.upload_read_only(&frames)?;
    let output = client.upload(&unwritten)?;
    let accum = upload_sums(client, &sums)?;

    run_finish(
        client,
        geometry,
        &input,
        &output,
        &accum,
        SLOT_T,
        OUTPUT_SLOT,
        WREF,
    )?;

    client.read(&output)
}

#[test]
fn accumulate_takes_one_weights_binding() {
    let entries = [
        &NLM_ACCUMULATE_C1_32X16,
        &NLM_ACCUMULATE_C1_32X8,
        &NLM_ACCUMULATE_C2_32X16,
        &NLM_ACCUMULATE_C2_32X8,
    ];

    for entry in entries {
        assert_eq!(entry.bindings.len(), 5, "{}", entry.name);
    }
}

#[test]
fn accumulate_shapes_map_onto_the_candidates() {
    for &candidate in AccumulateCandidate::ALL {
        let shape = AccumulateShape::from(candidate);
        let (block_x, block_y) = candidate.block();
        let expected = match (block_x, block_y) {
            (32, 16) => AccumulateShape::Thin32x16,
            _ => AccumulateShape::Block32x8,
        };
        assert_eq!(shape, expected, "{}", candidate.name());
    }
}

#[test]
fn accumulate_shapes_are_bit_identical() {
    let gpu = test_gpu_client();

    for case in PixelCase::host_cases() {
        let thin = rust_gpu_accumulate(&gpu, AccumulateShape::Thin32x16, &case);
        let baseline = thin.expect("the 32x16 accumulate runs");
        let block = rust_gpu_accumulate(&gpu, AccumulateShape::Block32x8, &case);
        let got = block.expect("the 32x8 accumulate runs");

        let label = case.label("ring");
        assert_sums_same_bits(&label, &baseline, &got);
    }
}

#[test]
fn accumulate_matches_host_reference() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for case in PixelCase::host_cases() {
        let frames = case.ring();
        let weights = case.weights();
        let mut expected = case.sums();
        host_accumulate(
            &frames,
            case.geometry,
            &weights,
            &mut expected,
            SLOT_T,
            case.offset,
        );

        let accumulated = rust_gpu_accumulate(&gpu, AccumulateShape::Thin32x16, &case);
        let got = accumulated.expect("the rust-gpu accumulate runs");

        let label = case.label("ring");
        let channels = case.geometry.channels;
        assert_sums_parity(api, &label, &expected, &got, channels);
    }
}

#[test]
fn finish_matches_host_reference() {
    let gpu = test_gpu_client();

    for case in PixelCase::host_cases() {
        let geometry = case.geometry;
        let frames = case.ring();
        let sums = case.finish_sums();
        let finished = host_finish(&frames, geometry, &sums, SLOT_T, WREF);
        let frame_words = geometry.frame_words() as usize;
        let mut host_output = vec![UNWRITTEN; frame_words];
        host_output.extend_from_slice(&finished);
        let expected = FinishParts::split(geometry, &host_output);

        let output = rust_gpu_finish(&gpu, &case);
        let rust_gpu_output = output.expect("the rust-gpu finish runs");
        let got = FinishParts::split(geometry, &rust_gpu_output);

        let label = case.label("ring");
        got.assert_exact_parts(&label, &expected);
        let divided_label = format!("{label} divided pixels");
        let lane_bounds = &FINISH_HOST_BOUNDS[..geometry.channels as usize];
        assert_fma_field_parity(
            gpu.api(),
            &divided_label,
            &expected.divided,
            &got.divided,
            lane_bounds,
        );
    }
}

#[test]
fn finish_output_slot_past_the_ring_is_refused() {
    let gpu = test_gpu_client();
    let geometry = NlmGeometry {
        width: 96,
        height: 64,
        channels: 1,
    };
    let case = PixelCase {
        geometry,
        offset: PIXEL_OFFSETS[0],
    };
    let frames = case.ring();
    let sums = case.finish_sums();
    let input = gpu.upload_read_only(&frames).expect("upload the ring");
    let frame_bytes = geometry.frame_words() * WORD_BYTES;
    let output = gpu.alloc(frame_bytes).expect("allocate the output");
    let accum = upload_sums(&gpu, &sums).expect("upload the sums");

    let refused = run_finish(&gpu, geometry, &input, &output, &accum, SLOT_T, 1, WREF);
    assert!(
        matches!(refused, Err(GpuError::LaunchMismatch { .. })),
        "a slot past the output ring gave {refused:?}"
    );
}

#[test]
fn pixel_wrappers_refuse_bad_channels_and_slots() {
    let gpu = test_gpu_client();
    let geometry = NlmGeometry {
        width: 96,
        height: 64,
        channels: 1,
    };
    let three_channels = NlmGeometry {
        channels: 3,
        ..geometry
    };
    let case = PixelCase {
        geometry,
        offset: PIXEL_OFFSETS[1],
    };
    let frames = case.ring();
    let weight_values = case.weights();
    let sums = case.sums();
    let input = gpu.upload_read_only(&frames).expect("upload the ring");
    let weights = gpu.upload_read_only(&weight_values).expect("upload the weights");
    let output = gpu.upload(&frames).expect("upload the output ring");
    let accum = upload_sums(&gpu, &sums).expect("upload the sums");

    for shape in [AccumulateShape::Thin32x16, AccumulateShape::Block32x8] {
        let refused = run_accumulate(
            &gpu,
            shape,
            three_channels,
            &input,
            &weights,
            &accum,
            SLOT_T,
            case.offset,
        );
        assert!(
            matches!(refused, Err(GpuError::ChannelCount { .. })),
            "a {shape:?} accumulate of 3 channels gave {refused:?}"
        );

        let refused = run_accumulate(
            &gpu,
            shape,
            geometry,
            &input,
            &weights,
            &accum,
            RING_SLOTS,
            case.offset,
        );
        assert!(
            matches!(refused, Err(GpuError::LaunchMismatch { .. })),
            "a {shape:?} accumulate past the ring gave {refused:?}"
        );
    }

    let refused = run_finish(
        &gpu,
        three_channels,
        &input,
        &output,
        &accum,
        SLOT_T,
        OUTPUT_SLOT,
        WREF,
    );
    assert!(
        matches!(refused, Err(GpuError::ChannelCount { .. })),
        "a finish of 3 channels gave {refused:?}"
    );

    let refused = run_finish(
        &gpu,
        geometry,
        &input,
        &output,
        &accum,
        RING_SLOTS,
        OUTPUT_SLOT,
        WREF,
    );
    assert!(
        matches!(refused, Err(GpuError::LaunchMismatch { .. })),
        "a finish centre past the ring gave {refused:?}"
    );
}
