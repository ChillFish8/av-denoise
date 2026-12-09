use crate::gpu::GpuApi;

/// How far an f32 result on Metal may stray from the exact one, as Metal runs with fast math.
pub(crate) const METAL_F32_TOLERANCE: f32 = 1.0e-6;

/// How many codes a quantised sample on Metal may stray from the exact one.
pub(crate) const METAL_CODE_TOLERANCE: f32 = 1.0;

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
