use super::behaviour::{FusedSetup, run_fused_setup, unique_unit_frame};
use super::helpers::noisy_flat_field;
use crate::collab::constants::CollabVariant;
use crate::collab::geometry::cell_map_len;
use crate::noise::SPECTRUM_FACTORS;
use crate::options::ChannelMode;
use crate::testing::test_gpu_client;

const FACTORS: usize = SPECTRUM_FACTORS as usize;

#[test]
fn unit_band_factors_change_nothing_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (40u32, 32u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.03);

    let base = FusedSetup::centre_only(frame.clone(), width, height);
    let mut unit = FusedSetup::centre_only(frame, width, height);
    unit.spectrum = Some([1.0; FACTORS]);
    unit.flat_cut = Some(1.0e6);

    let plain = run_fused_setup(&gpu, &base, CollabVariant::BASELINE);
    let with_unit = run_fused_setup(&gpu, &unit, CollabVariant::BASELINE);
    assert_eq!(plain.accum, with_unit.accum);
    assert_eq!(plain.wsum, with_unit.wsum);
}

#[test]
fn doubled_band_factors_match_doubled_lambda_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (40u32, 32u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.03);

    for pooled in [None, Some(1.2)] {
        let mut doubled_lambda = FusedSetup::centre_only(frame.clone(), width, height);
        doubled_lambda.lambda_ht = 5.4;
        doubled_lambda.pooled = pooled;

        let mut doubled_band = FusedSetup::centre_only(frame.clone(), width, height);
        doubled_band.lambda_ht = 2.7;
        doubled_band.spectrum = Some([2.0; FACTORS]);
        doubled_band.flat_cut = Some(1.0e6);
        doubled_band.pooled = pooled;

        let want = run_fused_setup(&gpu, &doubled_lambda, CollabVariant::BASELINE);
        let got = run_fused_setup(&gpu, &doubled_band, CollabVariant::BASELINE);
        assert_eq!(want.accum, got.accum, "pooled={pooled:?}");
    }
}

#[test]
fn zero_flat_cut_ignores_band_factors_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (40u32, 32u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.03);

    let base = FusedSetup::centre_only(frame.clone(), width, height);
    let mut zero_cut = FusedSetup::centre_only(frame, width, height);
    zero_cut.spectrum = Some([4.0; FACTORS]);
    zero_cut.flat_cut = Some(0.0);

    let want = run_fused_setup(&gpu, &base, CollabVariant::BASELINE);
    let got = run_fused_setup(&gpu, &zero_cut, CollabVariant::BASELINE);
    assert_eq!(want.accum, got.accum);
}

#[test]
fn chroma_noise_map_and_per_channel_sigma_work_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (48u32, 32u32);
    let ch0 = noisy_flat_field(width, height, 0.5, 0.03);
    let ch1 = unique_unit_frame(width, height);
    let mut ring = Vec::with_capacity((width * height * 2) as usize);
    for (&a, &b) in ch0.iter().zip(&ch1) {
        ring.push(a);
        ring.push(b);
    }

    let mut plain = FusedSetup::centre_only(vec![0.0; (width * height) as usize], width, height);
    plain.ring = ring.clone();
    plain.channel_mode = ChannelMode::Chroma;
    plain.channel_sigmas = vec![0.02, 0.06];
    plain.lambda_ht = 2.7;

    let plain_out = run_fused_setup(&gpu, &plain, CollabVariant::BASELINE);

    let mut swapped = FusedSetup::centre_only(vec![0.0; (width * height) as usize], width, height);
    swapped.ring = ring.clone();
    swapped.channel_mode = ChannelMode::Chroma;
    swapped.channel_sigmas = vec![0.06, 0.02];
    swapped.lambda_ht = 2.7;
    let swapped_out = run_fused_setup(&gpu, &swapped, CollabVariant::BASELINE);
    assert_ne!(
        plain_out.accum, swapped_out.accum,
        "per-channel sigma must affect chroma channels independently"
    );

    let mut mapped = FusedSetup::centre_only(vec![0.0; (width * height) as usize], width, height);
    mapped.ring = ring;
    mapped.channel_mode = ChannelMode::Chroma;
    mapped.channel_sigmas = vec![0.02, 0.06];
    mapped.sigma_scale = 1.0;
    mapped.lambda_ht = 2.7;
    let plane_cells = cell_map_len(width, height);
    let mut cell_map = vec![2.0 * 0.02 * 255.0; plane_cells];
    cell_map.extend(vec![2.0 * 0.06 * 255.0; plane_cells]);
    mapped.cell_map = Some(cell_map);

    let mapped_out = run_fused_setup(&gpu, &mapped, CollabVariant::BASELINE);
    assert_ne!(
        plain_out.accum, mapped_out.accum,
        "chroma noise map must shift chroma thresholding"
    );
}
