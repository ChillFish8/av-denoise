use crate::gpu::GpuApi;
use crate::gpu::parity::{
    CHAIN_PIXEL_BOUND,
    FieldBound,
    PixelBound,
    STREAM_PIXEL_BOUND,
    assert_fma_field_parity,
    assert_pixel_parity,
};

/// The active GPU API for parity unit tests.
#[cfg(feature = "vulkan")]
const TEST_API: GpuApi = GpuApi::Vulkan;
/// The active GPU API for parity unit tests.
#[cfg(all(not(feature = "vulkan"), feature = "metal"))]
const TEST_API: GpuApi = GpuApi::Metal;

/// The pixels of each crafted plane.
const PLANE_PIXELS: usize = 10_000;

/// One 8-bit output code on a plane normalised to 0..=1.
const ONE_8_BIT_CODE: f32 = 1.0 / 255.0;

/// A record of an exact word then a word within one part in a million.
const BOUNDS: [FieldBound; 2] = [FieldBound::EXACT, FieldBound::relative(1.0e-6)];

/// One word within one part in a million, or a millionth near zero.
const FLOOR_BOUNDS: [FieldBound; 1] = [FieldBound::with_floor(1.0e-6, 1.0e-6)];

#[test]
fn gaps_inside_each_field_bound_pass() {
    let expected = [3.0, 100.0, 4.0, 200.0];
    let got = [3.0, 100.00005, 4.0, 199.9999];

    assert_fma_field_parity(TEST_API, "inside", &expected, &got, &BOUNDS);
}

#[cfg(feature = "vulkan")]
#[test]
#[should_panic(expected = "inside field 1: 1 values fall outside")]
fn a_gap_past_the_relative_bound_panics() {
    let expected = [3.0, 100.0];
    let got = [3.0, 100.001];

    assert_fma_field_parity(TEST_API, "inside", &expected, &got, &BOUNDS);
}

#[cfg(feature = "vulkan")]
#[test]
#[should_panic(expected = "exact field 0: 1 values fall outside")]
fn an_exact_field_rejects_one_ulp() {
    let three_bits = 3.0_f32.to_bits();
    let nudged = f32::from_bits(three_bits + 1);
    let expected = [3.0, 100.0];
    let got = [nudged, 100.0];

    assert_fma_field_parity(TEST_API, "exact", &expected, &got, &BOUNDS);
}

#[cfg(feature = "vulkan")]
#[test]
fn the_floor_lets_values_near_zero_through() {
    let expected = [1.0e-9, -2.0e-8];
    let got = [-5.0e-7, 4.0e-7];

    assert_fma_field_parity(TEST_API, "floor", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
#[should_panic(expected = "sign field 0")]
fn a_flipped_sign_fails_the_floor() {
    let expected = [3.0e-6, 1.0e-9];
    let got = [-3.0e-6, 1.0e-9];

    assert_fma_field_parity(TEST_API, "sign", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
fn matching_nans_pass() {
    let expected = [f32::NAN];
    let got = [f32::NAN];

    assert_fma_field_parity(TEST_API, "nan", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
#[should_panic(expected = "nan field 0")]
fn a_nan_against_a_value_panics() {
    let expected = [f32::NAN];
    let got = [1.0];

    assert_fma_field_parity(TEST_API, "nan", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
#[should_panic(expected = "sentinel field 0")]
fn a_sentinel_must_match_exactly() {
    let ceiling_bits = f32::MAX.to_bits();
    let near_ceiling = f32::from_bits(ceiling_bits - 1);
    let expected = [f32::MAX];
    let got = [near_ceiling];

    assert_fma_field_parity(TEST_API, "sentinel", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
#[should_panic(expected = "empty record 0")]
fn an_empty_record_must_match_exactly() {
    let expected = [0.0, 0.0];
    let got = [0.0, 1.0e-12];

    assert_fma_field_parity(TEST_API, "empty", &expected, &got, &BOUNDS);
}

/// A plane of mid-grey ramps between 0.25 and 0.75.
fn crafted_plane() -> Vec<f32> {
    (0..PLANE_PIXELS)
        .map(|pixel| 0.25 + (pixel % 128) as f32 / 255.0)
        .collect()
}

/// `plane` with every `stride`th pixel raised by one 8-bit code.
fn nudged_plane(plane: &[f32], stride: usize) -> Vec<f32> {
    plane
        .iter()
        .enumerate()
        .map(|(pixel, value)| {
            let nudged = pixel % stride == 0;
            if nudged { value + ONE_8_BIT_CODE } else { *value }
        })
        .collect()
}

/// The PSNR of `differing` pixels off by `gap` in a plane of [PLANE_PIXELS].
fn expected_psnr(differing: usize, gap: f64) -> f64 {
    let mse = differing as f64 * gap * gap / PLANE_PIXELS as f64;
    -10.0 * mse.log10()
}

#[test]
fn pixel_parity_reports_psnr_and_differing_pixels() {
    let plane = crafted_plane();
    let one_off = nudged_plane(&plane, PLANE_PIXELS);
    let two_percent_off = nudged_plane(&plane, 50);

    let identical = assert_pixel_parity(TEST_API, "identical", &plane, &plane, CHAIN_PIXEL_BOUND);
    let single = assert_pixel_parity(TEST_API, "one pixel", &plane, &one_off, CHAIN_PIXEL_BOUND);
    let spread = assert_pixel_parity(
        TEST_API,
        "two percent",
        &plane,
        &two_percent_off,
        STREAM_PIXEL_BOUND,
    );

    assert_eq!(identical.psnr_db, f64::INFINITY);
    assert_eq!(identical.differing, 0);
    assert_eq!(identical.max_gap, 0.0);

    let single_gap = f64::from(single.max_gap);
    let single_psnr = expected_psnr(1, single_gap);
    assert_eq!(single.differing, 1);
    assert!((single.max_gap - ONE_8_BIT_CODE).abs() < 1.0e-7);
    assert!((single.psnr_db - single_psnr).abs() < 1.0e-6);

    let spread_gap = f64::from(spread.max_gap);
    let spread_psnr = expected_psnr(PLANE_PIXELS / 50, spread_gap);
    assert_eq!(spread.differing, PLANE_PIXELS / 50);
    assert!((spread.psnr_db - spread_psnr).abs() < 0.01);
}

#[test]
#[should_panic(expected = "two percent: 200 of 10000 pixels differ")]
fn two_percent_of_pixels_off_fails_the_chain_bound() {
    let plane = crafted_plane();
    let two_percent_off = nudged_plane(&plane, 50);

    assert_pixel_parity(
        TEST_API,
        "two percent",
        &plane,
        &two_percent_off,
        CHAIN_PIXEL_BOUND,
    );
}

#[test]
#[should_panic(expected = "noise: PSNR")]
fn noise_on_every_pixel_fails_the_psnr_floor() {
    let plane = crafted_plane();
    let noisy: Vec<f32> = plane
        .iter()
        .enumerate()
        .map(|(pixel, value)| {
            let sign = if pixel % 2 == 0 { 1.0 } else { -1.0 };
            value + sign * 3.0 * ONE_8_BIT_CODE
        })
        .collect();

    let loose = PixelBound {
        max_differing_fraction: 1.0,
        ..STREAM_PIXEL_BOUND
    };
    assert_pixel_parity(TEST_API, "noise", &plane, &noisy, loose);
}
