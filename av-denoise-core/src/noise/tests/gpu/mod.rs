mod colour;
mod colour_fit;
mod fold;
mod grain_autocov;
mod history;
mod ring;
mod sample;
mod select;
mod spatial;
mod spectrum;
mod temporal;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_bits_eq, assert_within, is_bit_exact};
use crate::gpu::{GpuApi, GpuClient};
use crate::noise::gpu::FrameGeometry;

/// Width and height of each noise parity case.
pub(crate) const NOISE_PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (8, 8)];

/// How far a sum on Metal may stray from the exact one, relative to the largest expected sum.
const METAL_SUM_TOLERANCE: f32 = 1.0e-5;

const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// One frame shape a noise parity test runs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NoiseParityCase {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The number of interleaved channels, 1 for luma or 2 for chroma.
    pub channels: u32,
}

impl NoiseParityCase {
    /// Every size of [NOISE_PARITY_SIZES] at one and at two channels.
    pub(crate) fn all() -> Vec<NoiseParityCase> {
        let mut cases = Vec::with_capacity(NOISE_PARITY_SIZES.len() * 2);

        for (width, height) in NOISE_PARITY_SIZES {
            for channels in [1, 2] {
                cases.push(NoiseParityCase {
                    width,
                    height,
                    channels,
                });
            }
        }

        cases
    }

    pub(crate) fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }

    pub(crate) fn geometry(&self) -> FrameGeometry {
        FrameGeometry {
            width: self.width,
            height: self.height,
        }
    }

    /// `frames` interleaved frames of hashed samples between 0 and 1.
    pub(crate) fn noisy_ring(&self, frames: u32, seed: u32) -> Vec<f32> {
        let samples = self.pixels() * frames as usize * self.channels as usize;

        (0..samples as u32)
            .map(|index| {
                let hash = (index ^ seed).wrapping_mul(GOLDEN_RATIO_HASH);
                let top_bits = hash >> 8;
                top_bits as f32 / (1 << 24) as f32
            })
            .collect()
    }
}

/// The device's own storage alignment, which pads ring slots as little as possible.
pub(crate) fn device_align(client: &GpuClient) -> StorageAlign {
    let alignment = client.properties().storage_offset_alignment;
    StorageAlign::new(alignment)
}

pub(crate) fn cubecl_client() -> Client {
    crate::tests::compilation_cache::install_test_compilation_cache();
    crate::testing::test_client()
}

pub(crate) fn read_cubecl(client: &Client, handle: Handle) -> Vec<f32> {
    let bytes = client.read_one(handle).expect("read the cubecl buffer");
    f32::from_bytes(&bytes).to_vec()
}

pub(crate) fn read_cubecl_u32(client: &Client, handle: &Handle) -> Vec<u32> {
    let handle = handle.clone();
    let bytes = client.read_one(handle).expect("read the cubecl buffer");
    u32::from_bytes(&bytes).to_vec()
}

/// Panics unless `expected` and `got` hold the same bits, on every API.
pub(crate) fn assert_same_bits(label: &str, expected: &[f32], got: &[f32]) {
    let expected_bits: Vec<u32> = expected.iter().map(|value| value.to_bits()).collect();
    let got_bits: Vec<u32> = got.iter().map(|value| value.to_bits()).collect();
    assert_bits_eq(label, &expected_bits, &got_bits);
}

/// Compares sums bit for bit on Vulkan and within [METAL_SUM_TOLERANCE] of the largest on Metal.
///
/// Every value must share one scale. Buffers of mixed records belong in [assert_field_parity].
pub(crate) fn assert_sum_parity(api: GpuApi, label: &str, expected: &[f32], got: &[f32]) {
    if is_bit_exact(api) {
        assert_same_bits(label, expected, got);
        return;
    }

    assert_scaled(label, expected, got);
}

/// Compares records of `fields` words one field at a time, bit for bit on Vulkan.
///
/// On Metal each field takes its tolerance from its own largest value. A record of several words
/// that is all zeros marks one nothing wrote, so it must come back exactly.
pub(crate) fn assert_field_parity(api: GpuApi, label: &str, expected: &[f32], got: &[f32], fields: u32) {
    let fields = fields as usize;
    assert_eq!(expected.len(), got.len(), "{label}: the lengths differ");
    assert_eq!(
        expected.len() % fields,
        0,
        "{label}: not whole records of {fields} words"
    );

    if is_bit_exact(api) {
        assert_same_bits(label, expected, got);
        return;
    }

    let records = expected.chunks(fields).zip(got.chunks(fields));
    let (empty, written): (Vec<_>, Vec<_>) = records.partition(|(expected, _)| is_empty_record(expected));

    for (index, (expected_record, got_record)) in empty.iter().enumerate() {
        let empty_label = format!("{label} empty record {index}");
        assert_same_bits(&empty_label, expected_record, got_record);
    }

    for field in 0..fields {
        let expected_field: Vec<f32> = written.iter().map(|(expected, _)| expected[field]).collect();
        let got_field: Vec<f32> = written.iter().map(|(_, got)| got[field]).collect();
        let field_label = format!("{label} field {field}");
        assert_scaled(&field_label, &expected_field, &got_field);
    }
}

fn is_empty_record(record: &[f32]) -> bool {
    let several_words = record.len() > 1;
    let all_zero = record.iter().all(|&value| value == 0.0);
    several_words & all_zero
}

/// Whether `value` marks a state rather than a measure, as `f32::MAX` and non-finite values do.
fn is_sentinel(value: f32) -> bool {
    let at_ceiling = value == f32::MAX;
    at_ceiling | !value.is_finite()
}

/// Compares sentinels exactly and every other value within [METAL_SUM_TOLERANCE] of the largest.
fn assert_scaled(label: &str, expected: &[f32], got: &[f32]) {
    assert_eq!(expected.len(), got.len(), "{label}: the lengths differ");

    let pairs = expected.iter().zip(got);
    let (marks, measures): (Vec<_>, Vec<_>) = pairs.partition(|(expected, _)| is_sentinel(**expected));

    let expected_marks: Vec<f32> = marks.iter().map(|(expected, _)| **expected).collect();
    let got_marks: Vec<f32> = marks.iter().map(|(_, got)| **got).collect();
    let marks_label = format!("{label} sentinels");
    assert_within(&marks_label, &expected_marks, &got_marks, 0.0);

    let expected_measures: Vec<f32> = measures.iter().map(|(expected, _)| **expected).collect();
    let got_measures: Vec<f32> = measures.iter().map(|(_, got)| **got).collect();
    let largest = expected_measures
        .iter()
        .fold(0.0_f32, |largest, value| largest.max(value.abs()));
    let tolerance = largest * METAL_SUM_TOLERANCE;
    assert_within(label, &expected_measures, &got_measures, tolerance);
}
