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
#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) fn cubecl_client() -> Client {
    crate::tests::compilation_cache::install_test_compilation_cache();
    crate::testing::test_client()
}

#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) fn read_cubecl(client: &Client, handle: Handle) -> Vec<f32> {
    let bytes = client.read_one(handle).expect("read the cubecl buffer");
    f32::from_bytes(&bytes).to_vec()
}

#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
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
#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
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
#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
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
#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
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

/// The largest gap one field of a record may show between CubeCL and rust-gpu on Vulkan.
///
/// A value passes when its gap is at most `absolute` plus `relative` times the expected value's
/// magnitude.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FieldBound {
    /// The gap allowed per unit of the expected value's magnitude.
    pub(crate) relative: f32,
    /// The gap always allowed, in the field's own units.
    pub(crate) absolute: f32,
}

impl FieldBound {
    /// A bound that only lets the same bits through.
    pub(crate) const EXACT: Self = Self {
        relative: 0.0,
        absolute: 0.0,
    };

    /// A bound relative to each expected value alone.
    pub(crate) const fn relative(relative: f32) -> Self {
        Self {
            relative,
            absolute: 0.0,
        }
    }

    /// A bound relative to each expected value, with a floor for values near zero.
    pub(crate) const fn with_floor(relative: f32, absolute: f32) -> Self {
        Self { relative, absolute }
    }

    /// Whether `got` lies within the bound of `expected`.
    pub(crate) fn allows(&self, expected: f32, got: f32) -> bool {
        let exact = (self.relative == 0.0) & (self.absolute == 0.0);
        if exact {
            return expected.to_bits() == got.to_bits();
        }

        let gap = (expected - got).abs();
        let scaled = self.relative * expected.abs();
        gap <= self.absolute + scaled
    }
}

/// Compares records of one word per bound, each field within its own bound.
///
/// rust-gpu rounds every explicit Fma once, while CubeCL's driver splits some of them and fuses
/// either product. So on Vulkan each field only has to stay within its [FieldBound]. Sentinels,
/// NaNs and empty records must match exactly. Metal compares as [assert_field_parity] does.
pub(crate) fn assert_fma_field_parity(
    api: GpuApi,
    label: &str,
    expected: &[f32],
    got: &[f32],
    bounds: &[FieldBound],
) {
    let fields = bounds.len();
    if !is_bit_exact(api) {
        assert_field_parity(api, label, expected, got, fields as u32);
        return;
    }

    assert_eq!(expected.len(), got.len(), "{label}: the lengths differ");
    assert_eq!(
        expected.len() % fields,
        0,
        "{label}: not whole records of {fields} words"
    );

    let records = expected.chunks(fields).zip(got.chunks(fields));
    for (index, (expected_record, got_record)) in records.enumerate() {
        if is_empty_record(expected_record) {
            let empty_label = format!("{label} empty record {index}");
            assert_same_bits(&empty_label, expected_record, got_record);
        }
    }

    for (field, bound) in bounds.iter().enumerate() {
        let expected_field: Vec<f32> = expected.iter().skip(field).step_by(fields).copied().collect();
        let got_field: Vec<f32> = got.iter().skip(field).step_by(fields).copied().collect();
        let field_label = format!("{label} field {field}");
        assert_bounded(&field_label, &expected_field, &got_field, bound);
    }
}

/// Panics unless every value of `got` lies within `bound` of the same value of `expected`.
///
/// Sentinels and NaNs must match exactly.
fn assert_bounded(label: &str, expected: &[f32], got: &[f32], bound: &FieldBound) {
    let mut mismatches = expected
        .iter()
        .zip(got)
        .enumerate()
        .filter(|(_, (expected, got))| {
            let exact = is_sentinel(**expected) | expected.is_nan();
            if exact {
                return expected.to_bits() != got.to_bits();
            }

            !bound.allows(**expected, **got)
        });
    let Some((first, (first_expected, first_got))) = mismatches.next() else {
        return;
    };

    let count = 1 + mismatches.count();
    let values = format!("expected {first_expected}, got {first_got}");
    panic!("{label}: {count} values fall outside {bound:?}, first at {first}, {values}");
}

/// How far a chain's final pixels may stray between CubeCL and rust-gpu.
///
/// Planes are normalised to 0..=1 and PSNR uses a peak of 1.0.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PixelBound {
    /// The lowest PSNR in dB the two planes may show.
    pub(crate) min_psnr_db: f64,
    /// The largest share of pixels that may differ, between 0 and 1.
    pub(crate) max_differing_fraction: f64,
    /// The gap past which a pixel differs.
    pub(crate) code_step: f32,
}

/// One 16-bit output code on a plane normalised to 0..=1.
const SIXTEEN_BIT_CODE: f32 = 1.0 / 65535.0;

/// The bound for a chain whose stages read identical inputs on both sides.
///
/// A near-tie member swap or keep-flag flip moves at most one patch by about 2/255. About one group
/// in a thousand flips on noisy content, which touches about 0.4% of the pixels, so a 1% cap leaves
/// 2.5x headroom. At that cap the PSNR stays near 62 dB. A defect that touches every group leaves
/// about 39 dB.
pub(crate) const CHAIN_PIXEL_BOUND: PixelBound = PixelBound {
    min_psnr_db: 60.0,
    max_differing_fraction: 0.01,
    code_step: SIXTEEN_BIT_CODE,
};

/// The bound for the full denoiser, whose noise and motion fields already differ within their own
/// bounds.
///
/// Sigma and members then shift a little every frame. Five times the chain's pixels at up to 3/255
/// gives about 51.6 dB, still 11 dB clear of the 39 dB a defect leaves.
pub(crate) const STREAM_PIXEL_BOUND: PixelBound = PixelBound {
    min_psnr_db: 50.0,
    max_differing_fraction: 0.05,
    code_step: SIXTEEN_BIT_CODE,
};

/// What [assert_pixel_parity] measured between two planes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PixelReport {
    /// The PSNR in dB with a peak of 1.0, infinite for identical planes.
    pub(crate) psnr_db: f64,
    /// The pixels whose gap is past the bound's code step.
    pub(crate) differing: usize,
    /// The largest gap of any pixel.
    pub(crate) max_gap: f32,
}

/// Compares two planes normalised to 0..=1 by PSNR and by the share of pixels that differ.
///
/// It prints the report, then panics when the PSNR is below the bound or too many pixels differ.
/// A NaN on one side only counts as an infinite gap. On Metal a pixel differs only past the code
/// step plus [METAL_F32_TOLERANCE].
pub(crate) fn assert_pixel_parity(
    api: GpuApi,
    label: &str,
    expected: &[f32],
    got: &[f32],
    bound: PixelBound,
) -> PixelReport {
    assert_eq!(expected.len(), got.len(), "{label}: the lengths differ");
    assert!(!expected.is_empty(), "{label}: the planes are empty");

    let threshold = if is_bit_exact(api) {
        bound.code_step
    } else {
        bound.code_step + METAL_F32_TOLERANCE
    };

    let mut squared_sum = 0.0_f64;
    let mut differing = 0;
    let mut max_gap = 0.0_f32;
    for (expected, got) in expected.iter().zip(got) {
        let gap = pixel_gap(*expected, *got);
        let wide = f64::from(gap);
        squared_sum += wide * wide;
        max_gap = max_gap.max(gap);

        if gap > threshold {
            differing += 1;
        }
    }

    let pixels = expected.len();
    let mse = squared_sum / pixels as f64;
    let psnr_db = -10.0 * mse.log10();
    let report = PixelReport {
        psnr_db,
        differing,
        max_gap,
    };
    println!("{label}: {report:?} over {pixels} pixels");

    let fraction = differing as f64 / pixels as f64;
    assert!(
        fraction <= bound.max_differing_fraction,
        "{label}: {differing} of {pixels} pixels differ, past {bound:?}"
    );
    assert!(
        psnr_db >= bound.min_psnr_db,
        "{label}: PSNR {psnr_db} dB is below {bound:?}"
    );

    report
}

/// The gap between two pixels, infinite when only one of them is NaN.
fn pixel_gap(expected: f32, got: f32) -> f32 {
    let expected_nan = expected.is_nan();
    let got_nan = got.is_nan();
    if expected_nan | got_nan {
        let same = expected_nan & got_nan;
        return if same { 0.0 } else { f32::INFINITY };
    }

    (expected - got).abs()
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
