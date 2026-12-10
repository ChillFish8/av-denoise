use cubecl::prelude::{Client, CubeElement};
use cubecl::server::Handle;

use crate::gpu::GpuApi;

/// How far an f32 result on Metal may stray from the exact one, as Metal runs with fast math.
pub(crate) const METAL_F32_TOLERANCE: f32 = 1.0e-6;

/// How many codes a quantised sample on Metal may stray from the exact one.
pub(crate) const METAL_CODE_TOLERANCE: f32 = 1.0;

/// How far a sum on Metal may stray from the exact one, relative to the largest expected sum.
const METAL_SUM_TOLERANCE: f32 = 1.0e-5;

/// Opens the CubeCL client on the test device, with the shared test compilation cache.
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

/// Whether kernels on `api` give bit-exact results, which holds on Vulkan only.
pub(crate) fn is_bit_exact(api: GpuApi) -> bool {
    match api {
        #[cfg(feature = "vulkan")]
        GpuApi::Vulkan => true,
        #[cfg(feature = "metal")]
        GpuApi::Metal => false,
    }
}

/// Compares f32 words bit for bit on Vulkan and within [METAL_F32_TOLERANCE] on Metal.
pub(crate) fn assert_f32_parity(api: GpuApi, label: &str, expected: &[u32], got: &[u32]) {
    if is_bit_exact(api) {
        assert_bits_eq(label, expected, got);
        return;
    }

    let expected: Vec<f32> = expected.iter().copied().map(f32::from_bits).collect();
    let got: Vec<f32> = got.iter().copied().map(f32::from_bits).collect();
    assert_within(label, &expected, &got, METAL_F32_TOLERANCE);
}

/// Compares words of packed `bits`-bit codes bit for bit on Vulkan and within
/// [METAL_CODE_TOLERANCE] per code on Metal.
pub(crate) fn assert_code_parity(api: GpuApi, label: &str, expected: &[u32], got: &[u32], bits: u32) {
    if is_bit_exact(api) {
        assert_bits_eq(label, expected, got);
        return;
    }

    let expected = unpack_codes(expected, bits);
    let got = unpack_codes(got, bits);
    assert_within(label, &expected, &got, METAL_CODE_TOLERANCE);
}

/// Every `bits`-bit code of `words`, lowest bits first, as f32.
fn unpack_codes(words: &[u32], bits: u32) -> Vec<f32> {
    let mask = ((1_u64 << bits) - 1) as u32;
    let mut codes = Vec::with_capacity(words.len() * (32 / bits) as usize);

    for &word in words {
        for shift in (0..32).step_by(bits as usize) {
            let code = (word >> shift) & mask;
            codes.push(code as f32);
        }
    }

    codes
}

/// Panics unless `expected` and `got` hold the same words.
///
/// The message names the first mismatch, both values there and how many words differ.
pub(crate) fn assert_bits_eq(label: &str, expected: &[u32], got: &[u32]) {
    assert_eq!(
        expected.len(),
        got.len(),
        "{label}: expected {} words, got {}",
        expected.len(),
        got.len(),
    );

    let mut mismatches = expected
        .iter()
        .zip(got)
        .enumerate()
        .filter(|(_, (expected, got))| expected != got);
    let Some((first, (first_expected, first_got))) = mismatches.next() else {
        return;
    };

    let count = 1 + mismatches.count();
    let values = format!("expected {first_expected:#010x}, got {first_got:#010x}");
    panic!("{label}: {count} words differ, first at {first}, {values}");
}

/// Panics unless every value of `got` is within `tolerance` of the same value of `expected`.
///
/// The message names the first mismatch, both values there and how many values differ.
pub(crate) fn assert_within(label: &str, expected: &[f32], got: &[f32], tolerance: f32) {
    assert_eq!(
        expected.len(),
        got.len(),
        "{label}: expected {} values, got {}",
        expected.len(),
        got.len(),
    );

    let mut mismatches = expected
        .iter()
        .zip(got)
        .enumerate()
        .filter(|(_, (expected, got))| differs(**expected, **got, tolerance));
    let Some((first, (first_expected, first_got))) = mismatches.next() else {
        return;
    };

    let count = 1 + mismatches.count();
    let values = format!("expected {first_expected}, got {first_got}");
    panic!("{label}: {count} values differ by more than {tolerance}, first at {first}, {values}");
}

/// Whether `got` is further than `tolerance` from `expected`, or only one of them is NaN.
fn differs(expected: f32, got: f32, tolerance: f32) -> bool {
    if expected.is_nan() || got.is_nan() {
        return expected.is_nan() != got.is_nan();
    }

    (expected - got).abs() > tolerance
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
