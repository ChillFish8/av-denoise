use crate::gpu::GpuApi;
use crate::gpu::parity::{FieldBound, assert_fma_field_parity};

/// A record of an exact word then a word within one part in a million.
const BOUNDS: [FieldBound; 2] = [FieldBound::EXACT, FieldBound::relative(1.0e-6)];

/// One word within one part in a million, or a millionth near zero.
const FLOOR_BOUNDS: [FieldBound; 1] = [FieldBound::with_floor(1.0e-6, 1.0e-6)];

#[test]
fn gaps_inside_each_field_bound_pass() {
    let expected = [3.0, 100.0, 4.0, 200.0];
    let got = [3.0, 100.00005, 4.0, 199.9999];

    assert_fma_field_parity(GpuApi::Vulkan, "inside", &expected, &got, &BOUNDS);
}

#[test]
#[should_panic(expected = "inside field 1: 1 values fall outside")]
fn a_gap_past_the_relative_bound_panics() {
    let expected = [3.0, 100.0];
    let got = [3.0, 100.001];

    assert_fma_field_parity(GpuApi::Vulkan, "inside", &expected, &got, &BOUNDS);
}

#[test]
#[should_panic(expected = "exact field 0: 1 values fall outside")]
fn an_exact_field_rejects_one_ulp() {
    let three_bits = 3.0_f32.to_bits();
    let nudged = f32::from_bits(three_bits + 1);
    let expected = [3.0, 100.0];
    let got = [nudged, 100.0];

    assert_fma_field_parity(GpuApi::Vulkan, "exact", &expected, &got, &BOUNDS);
}

#[test]
fn the_floor_lets_values_near_zero_through() {
    let expected = [1.0e-9, -2.0e-8];
    let got = [-5.0e-7, 4.0e-7];

    assert_fma_field_parity(GpuApi::Vulkan, "floor", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
#[should_panic(expected = "sign field 0: 1 values fall outside")]
fn a_flipped_sign_fails_the_floor() {
    let expected = [3.0e-6, 1.0e-9];
    let got = [-3.0e-6, 1.0e-9];

    assert_fma_field_parity(GpuApi::Vulkan, "sign", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
fn matching_nans_pass() {
    let expected = [f32::NAN];
    let got = [f32::NAN];

    assert_fma_field_parity(GpuApi::Vulkan, "nan", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
#[should_panic(expected = "nan field 0: 1 values fall outside")]
fn a_nan_against_a_value_panics() {
    let expected = [f32::NAN];
    let got = [1.0];

    assert_fma_field_parity(GpuApi::Vulkan, "nan", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
#[should_panic(expected = "sentinel field 0: 1 values fall outside")]
fn a_sentinel_must_match_exactly() {
    let ceiling_bits = f32::MAX.to_bits();
    let near_ceiling = f32::from_bits(ceiling_bits - 1);
    let expected = [f32::MAX];
    let got = [near_ceiling];

    assert_fma_field_parity(GpuApi::Vulkan, "sentinel", &expected, &got, &FLOOR_BOUNDS);
}

#[test]
#[should_panic(expected = "empty record 0")]
fn an_empty_record_must_match_exactly() {
    let expected = [0.0, 0.0];
    let got = [0.0, 1.0e-12];

    assert_fma_field_parity(GpuApi::Vulkan, "empty", &expected, &got, &BOUNDS);
}
