use super::behaviour::{FusedSetup, run_fused_setup, unique_unit_frame};
use super::helpers::noisy_flat_field;
use crate::collab::constants::{
    ACCUM_SCALE,
    CollabVariant,
    MEMBER_WORDS,
    dct_noise_profile,
    kaiser_window,
    pack_pos_t_host,
    weight_scale,
};
use crate::collab::filter::CollabFilterLaunch;
use crate::collab::geometry::{cell_map_len, ref_count, refs_along};
use crate::collab::{CollabClientExt, MAX_K, PATCH_SIZE, STEP, grid_frames};
use crate::gpu::WORD_BYTES;
use crate::noise::{DerivedValues, SPECTRUM_FACTORS};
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

fn run_luma_filter_with_derived(
    gpu: &crate::gpu::GpuClient,
    ring_data: &[f32],
    width: u32,
    height: u32,
    derived: DerivedValues,
    pooled: bool,
) -> (Vec<i32>, Vec<i32>) {
    let refs_x = refs_along(width);
    let refs_y = refs_along(height);
    let refs = ref_count(width, height);
    let mut members_data = Vec::with_capacity(refs * MEMBER_WORDS as usize);
    for ry in 0..refs_y {
        for rx in 0..refs_x {
            let base_x = (rx * STEP).min(width - PATCH_SIZE);
            let base_y = (ry * STEP).min(height - PATCH_SIZE);
            for _ in 0..MAX_K {
                members_data.push(pack_pos_t_host(base_x, base_y, 0));
            }
            members_data.push(1);
        }
    }

    let ring = gpu.upload_read_only(ring_data).expect("ring");
    let members = gpu.upload_read_only(&members_data).expect("members");
    let neighbour_slots = gpu.upload_read_only(&[0_u32; 4]).expect("neighbour_slots");
    let noise = gpu.upload_read_only(&derived.to_words()).expect("noise");
    let dct_profile = gpu
        .upload_read_only(&dct_noise_profile(0.0))
        .expect("dct_profile");
    let kaiser = gpu.upload_read_only(&kaiser_window(2.0)).expect("kaiser");

    let pixels = (width * height) as usize;
    let accum = gpu.upload(&vec![0_i32; pixels]).expect("accum");
    let wsum = gpu.upload(&vec![0_i32; pixels]).expect("wsum");
    let group_weight = gpu.alloc(WORD_BYTES).expect("group_weight");

    let launch = CollabFilterLaunch {
        ring: &ring,
        members: &members,
        neighbour_slots: &neighbour_slots,
        noise: &noise,
        noise_map: None,
        dct_profile: &dct_profile,
        kaiser: &kaiser,
        accum: &accum,
        wsum: &wsum,
        group_weight: &group_weight,
        centre_slot: 0,
        lambda_ht: 2.7,
        accum_scale: ACCUM_SCALE,
        pool_ratio: if pooled { 1.2 } else { 0.0 },
        grid_frames: grid_frames(2),
        width,
        height,
        channels: 1,
        pooled,
        write_group_weight: false,
    };
    gpu.run_collab_filter(&launch, 8).expect("run_collab_filter");

    let got_accum: Vec<i32> = gpu.read(&accum).expect("read accum");
    let got_wsum: Vec<i32> = gpu.read(&wsum).expect("read wsum");
    (got_accum, got_wsum)
}

#[test]
fn default_derived_values_produce_unit_band_factor_when_frame_spectrum_off() {
    let gpu = test_gpu_client();
    let (width, height) = (40_u32, 32_u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.03);
    let profile = dct_noise_profile(0.0);

    let default = DerivedValues::default();
    assert_eq!(default.spectrum, [1.0; FACTORS]);
    assert_eq!(default.log2_spectrum, [0.0; FACTORS]);

    let mut base = DerivedValues {
        weight_scale: weight_scale(0.03, &profile),
        flat_cut: 0.0,
        ..DerivedValues::default()
    };
    base.sigma[0] = 0.03;

    // Non-zero flat_cut forces raise_weight into (0, 1), exercising exp2(raise_weight * log2_spectrum).
    let mut with_cut = base;
    with_cut.flat_cut = 0.025;

    for pooled in [false, true] {
        let want = run_luma_filter_with_derived(&gpu, &frame, width, height, base, pooled);
        let got = run_luma_filter_with_derived(&gpu, &frame, width, height, with_cut, pooled);
        assert_eq!(got.0, want.0, "pooled={pooled}: accum must match unit factor");
        assert_eq!(got.1, want.1, "pooled={pooled}: wsum must match unit factor");
    }
}

#[test]
fn log2_spectrum_exp2_matches_pow_within_one_ulp() {
    let gpu = test_gpu_client();
    let (width, height) = (32_u32, 32_u32);

    // Checkerboard with exact known per-8x8-patch AC energy so every patch has raise_weight == 0.5.
    let amplitude = 0.05_f32;
    let mut frame = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let sign = if ((x + y) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
            frame.push(0.5 + amplitude * sign);
        }
    }
    let patch_ac = 64.0_f32 * amplitude * amplitude;
    // ratio = patch_ac / flat_cut = 2.0 -> raise_weight = (3.0 - 2.0) / (3.0 - 1.0) = 0.5.
    let half_weight_cut = patch_ac * 0.5;

    let mut spectrum = [1.0_f32; FACTORS];
    for (band, slot) in spectrum.iter_mut().enumerate().skip(1) {
        *slot = 0.5 + (band as f32) * (2.0 / 14.0);
    }
    let log2_spectrum = spectrum.map(f32::log2);
    let sqrt_spectrum = spectrum.map(f32::sqrt);
    let sqrt_log2_spectrum = sqrt_spectrum.map(f32::log2);

    // Verify scalar exp2(w * log2(f)) vs pow(f, w) within 1 ULP across realistic bands.
    for &factor in &spectrum[1..] {
        let log2_f = factor.log2();
        for step in 1..10 {
            let w = step as f32 * 0.1;
            let via_pow = factor.powf(w);
            let via_exp2 = (w * log2_f).exp2();
            let ulp_diff = (via_pow.to_bits() as i64 - via_exp2.to_bits() as i64).unsigned_abs();
            assert!(
                ulp_diff <= 1,
                "factor={factor} w={w}: pow={via_pow} exp2={via_exp2} ulp_diff={ulp_diff}"
            );
        }
    }

    let profile = dct_noise_profile(0.0);
    let mut half_weight = DerivedValues {
        weight_scale: weight_scale(0.03, &profile),
        spectrum,
        log2_spectrum,
        flat_cut: half_weight_cut,
        ..DerivedValues::default()
    };
    half_weight.sigma[0] = 0.03;

    // Reference at raise_weight == 1.0 with pre-square-rooted spectrum (exact pow(factor, 0.5)).
    let mut full_weight_sqrt = DerivedValues {
        weight_scale: weight_scale(0.03, &profile),
        spectrum: sqrt_spectrum,
        log2_spectrum: sqrt_log2_spectrum,
        flat_cut: 1.0e6,
        ..DerivedValues::default()
    };
    full_weight_sqrt.sigma[0] = 0.03;

    for pooled in [false, true] {
        let got = run_luma_filter_with_derived(&gpu, &frame, width, height, half_weight, pooled);
        let want = run_luma_filter_with_derived(&gpu, &frame, width, height, full_weight_sqrt, pooled);
        assert_eq!(
            got.0, want.0,
            "pooled={pooled}: accum mismatch for exp2(0.5 * log2)"
        );
        assert_eq!(
            got.1, want.1,
            "pooled={pooled}: wsum mismatch for exp2(0.5 * log2)"
        );
    }
}
