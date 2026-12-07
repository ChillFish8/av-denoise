use cubecl::prelude::*;

use super::recorded::across_frames_digest;
use super::walks::assert_listed_variants_agree;
use super::{
    Aggregated,
    Digest,
    Setup,
    assert_identical,
    assert_matches_recorded,
    chroma_cross_frame_setup,
    cross_frame_setup,
    flat_noise_setup,
    run_fused,
};
use crate::collab::geometry::{ref_pos, refs_along};
use crate::collab::kernels::fused::{CollabVariant, LOCAL_RAISE_HI, LOCAL_RAISE_LO};
use crate::collab::kernels::transforms::dct8_basis;
use crate::collab::{PATCH_SIZE, supports_f16_search};
use crate::nl4d::nl4d_pool_ratio;
use crate::nlmeans::ChannelMode;
use crate::noise::{DERIVED_FLAT_CUT, DERIVED_SPECTRUM, DERIVED_WORDS, SPECTRUM_FACTORS};
use crate::tune::gpu::read_f32;
use crate::tune::sites::CollabSite;
use crate::tune::tests::collab_split::assert_split_matches_fused;
use crate::tune::tests::fixtures::{CollabSpec, collab_site, collab_site_f16, upload, variant_chunk_tests};
use crate::tune::tests::runtime::test_client;

const FACTORS: usize = SPECTRUM_FACTORS as usize;

/// The lowest band `u + v` the raised-band test scales.
const RAISED_FROM: usize = 10;

/// The bands `u + v` below this count as low in the raised-band test.
///
/// Patches overlap off the measurement grid, so a raised band also lowers the bands just below it
/// there. Bands under 5 sit far enough down to see none of that.
const LOW_BELOW: usize = 5;

/// The largest share of the unit-factor high-band residual the raised bands may leave.
///
/// Both paths leave under a tenth, so a quarter still demands most of the band go.
const HIGH_BAND_MAX_RATIO: f64 = 0.25;

/// How far the low-band residual may move, relative.
const LOW_BAND_TOLERANCE: f64 = 0.01;

/// The side of the square fine-grain frame.
const GRAIN_SIDE: u32 = 64;

/// The fine-grain field's flat base level.
const GRAIN_BASE: f32 = 0.5;

/// The fine-grain field's noise level.
const GRAIN_SIGMA: f32 = 0.02;

/// The period in pixels of the smooth content under the grain.
///
/// Every group keeps that content, which holds the group weights steady while the raised bands
/// drop grain.
const CONTENT_PERIOD: f32 = 32.0;

/// The amplitude of each of the content's two sine waves.
const CONTENT_AMPLITUDE: f32 = 0.1;

/// A flat cut far above any patch's AC energy, so every patch takes the full raise.
const FAR_ABOVE_CUT: f32 = 1.0e6;

/// The grid the exact grain field's values sit on.
const EXACT_STEP: f32 = 1.0 / 64.0;

/// The most grid steps an exact grain value sits from the base level.
const EXACT_REACH: u32 = 4;

/// The noise level of the exact grain field, its uniform steps' standard deviation.
const EXACT_SIGMA: f32 = 0.04;

/// The flatness ratio every patch of the mid-ramp runs is set around.
const MID_RAMP_RATIO: f64 = 2.0;

const UNIT_SPECTRUM: [f32; FACTORS] = [1.0; FACTORS];

/// Factor `factor` on every band from [RAISED_FROM] up, and 1 below it.
fn raised_high_bands(factor: f32) -> [f32; FACTORS] {
    let mut spectrum = UNIT_SPECTRUM;
    spectrum[RAISED_FROM..].fill(factor);

    spectrum
}

fn with_spectrum(mut setup: Setup, spectrum: [f32; FACTORS]) -> Setup {
    setup.spectrum = Some(spectrum);
    setup
}

fn with_flat_cut(mut setup: Setup, flat_cut: f32) -> Setup {
    setup.flat_cut = Some(flat_cut);
    setup
}

fn pooled(mut setup: Setup) -> Setup {
    let ratio = nl4d_pool_ratio(setup.channel_mode);
    setup.pooled = Some(ratio);
    setup
}

/// The clean frame under the grain, the base level plus a smooth sine wave along each axis.
fn grain_content() -> Vec<f32> {
    let side = GRAIN_SIDE as usize;
    let mut content = vec![0.0f32; side * side];

    for y in 0..side {
        for x in 0..side {
            let x_phase = std::f32::consts::TAU * x as f32 / CONTENT_PERIOD;
            let y_phase = std::f32::consts::TAU * y as f32 / CONTENT_PERIOD;
            let waves = x_phase.sin() + y_phase.sin();
            content[y * side + x] = GRAIN_BASE + CONTENT_AMPLITUDE * waves;
        }
    }

    content
}

/// Fine grain over [grain_content], at the settings a real caller would filter it with.
fn grain_setup(content: &[f32]) -> Setup {
    let mut setup = flat_noise_setup(GRAIN_SIDE, GRAIN_SIDE, GRAIN_SIGMA);
    for (value, clean) in setup.ring.iter_mut().zip(content) {
        *value += clean - GRAIN_BASE;
    }

    setup
}

/// The residual energy of the output against `content`, below [LOW_BELOW] and from [RAISED_FROM]
/// up.
///
/// Each aligned 8x8 block of the residual is DCT-transformed on the host, and each coefficient's
/// square counts towards its band.
fn residual_band_energy(got: &Aggregated, content: &[f32]) -> (f64, f64) {
    let side = GRAIN_SIDE as usize;
    let patch = PATCH_SIZE as usize;
    let mut low_energy = 0.0f64;
    let mut high_energy = 0.0f64;

    for block_y in (0..side).step_by(patch) {
        for block_x in (0..side).step_by(patch) {
            for v in 0..patch {
                for u in 0..patch {
                    let mut coefficient = 0.0f64;
                    for row in 0..patch {
                        let row_basis = dct8_basis(v as u32, row as u32);
                        for col in 0..patch {
                            let col_basis = dct8_basis(u as u32, col as u32);
                            let index = (block_y + row) * side + block_x + col;
                            let residual = got.pixel(index) - content[index] as f64;
                            coefficient += row_basis * col_basis * residual;
                        }
                    }

                    let energy = coefficient * coefficient;
                    let band = u + v;
                    if band < LOW_BELOW {
                        low_energy += energy;
                    } else if band >= RAISED_FROM {
                        high_energy += energy;
                    }
                }
            }
        }
    }

    (low_energy, high_energy)
}

/// The pooled filter's output over the five-frame cross-frame ring with every band factor at 1.
fn pooled_across_frames_digest() -> Digest {
    Digest {
        covered: 7036,
        pixel_mean: 0.165433747672,
        pixel_rms: 0.323557616649,
        weight_mean: 598.201063368,
        probes: [
            0.000000000000,
            0.574130103702,
            0.000000000000,
            0.000000000000,
            0.773808070592,
            0.000000000000,
            0.250530242920,
            0.000000000000,
        ],
    }
}

/// Every band at 2 must filter exactly as `lambda_ht` at twice its value.
fn assert_doubled_bands_match_doubled_lambda(setup: Setup) {
    let doubled_spectrum = [2.0; FACTORS];
    let mut doubled_lambda = with_spectrum(setup, UNIT_SPECTRUM);
    doubled_lambda.lambda_ht *= 2.0;
    let want = run_fused(&doubled_lambda);

    doubled_lambda.lambda_ht /= 2.0;
    let doubled_bands = with_spectrum(doubled_lambda, doubled_spectrum);
    let full_raise = with_flat_cut(doubled_bands, FAR_ABOVE_CUT);
    let got = run_fused(&full_raise);

    assert_identical("doubled bands", &got, &want);
}

#[test]
fn unit_band_factors_change_nothing() {
    let plain_ring = cross_frame_setup(64, 64, 2);
    let plain_setup = with_spectrum(plain_ring, UNIT_SPECTRUM);
    let plain = run_fused(&plain_setup);
    let plain_want = across_frames_digest();
    assert_matches_recorded("plain", &plain, &plain_want);

    let pooled_ring = cross_frame_setup(64, 64, 2);
    let pooled_setup = pooled(pooled_ring);
    let pooled_unit = with_spectrum(pooled_setup, UNIT_SPECTRUM);
    let pooled_run = run_fused(&pooled_unit);
    let pooled_want = pooled_across_frames_digest();
    assert_matches_recorded("pooled", &pooled_run, &pooled_want);
}

#[test]
fn doubled_band_factors_match_a_doubled_lambda() {
    let plain_setup = cross_frame_setup(64, 64, 2);
    assert_doubled_bands_match_doubled_lambda(plain_setup);
}

#[test]
fn doubled_band_factors_match_a_doubled_lambda_when_pooled() {
    let ring = cross_frame_setup(64, 64, 2);
    let pooled_setup = pooled(ring);
    assert_doubled_bands_match_doubled_lambda(pooled_setup);
}

#[test]
fn a_raised_band_removes_more_of_that_band_only() {
    let content = grain_content();

    for use_pooling in [false, true] {
        let mut grain = grain_setup(&content);
        if use_pooling {
            grain = pooled(grain);
        }

        let unit_setup = with_spectrum(grain, UNIT_SPECTRUM);
        let unit = run_fused(&unit_setup);
        let (unit_low, unit_high) = residual_band_energy(&unit, &content);

        let raised_spectrum = raised_high_bands(2.0);
        let raised_bands = with_spectrum(unit_setup, raised_spectrum);
        let raised_setup = with_flat_cut(raised_bands, FAR_ABOVE_CUT);
        let raised = run_fused(&raised_setup);
        let (raised_low, raised_high) = residual_band_energy(&raised, &content);

        let label = if use_pooling { "pooled" } else { "plain" };
        let high_ratio = raised_high / unit_high;
        assert!(
            high_ratio <= HIGH_BAND_MAX_RATIO,
            "{label}: high-band residual {raised_high} against {unit_high} at unit factors, ratio \
             {high_ratio}"
        );

        let low_change = (raised_low - unit_low).abs() / unit_low;
        assert!(
            low_change <= LOW_BAND_TOLERANCE,
            "{label}: low-band residual {raised_low} against {unit_low}, relative change {low_change}"
        );
    }
}

#[test]
fn chroma_ignores_the_band_factors() {
    for use_pooling in [false, true] {
        let mut chroma = chroma_cross_frame_setup(64, 64, 2);
        if use_pooling {
            chroma = pooled(chroma);
        }

        let unit_setup = with_spectrum(chroma, UNIT_SPECTRUM);
        let unit = run_fused(&unit_setup);

        let doubled_setup = with_spectrum(unit_setup, [2.0; FACTORS]);
        let doubled = run_fused(&doubled_setup);

        assert_identical("chroma", &doubled, &unit);
    }
}

/// Flat grain whose values sit on a 1/64 grid, at most [EXACT_REACH] steps from the base level.
///
/// Every value, patch mean and squared deviation is exact in f32, so the kernel's patch AC energy
/// matches the host's bit for bit.
fn exact_grain_setup() -> Setup {
    let mut setup = flat_noise_setup(GRAIN_SIDE, GRAIN_SIDE, EXACT_SIGMA);
    let levels = 2 * EXACT_REACH + 1;

    for (index, value) in setup.ring.iter_mut().enumerate() {
        let mut hash = (index as u32).wrapping_mul(0x9E37_79B9);
        hash ^= hash >> 15;
        hash = hash.wrapping_mul(0x85EB_CA6B);
        hash ^= hash >> 13;

        let steps = (hash % levels) as f32 - EXACT_REACH as f32;
        *value = GRAIN_BASE + steps * EXACT_STEP;
    }

    setup
}

/// The AC energy of every reference patch on the centre frame of a luma ring.
fn centre_patch_acs(ring: &[f32], centre_slot: u32, width: u32, height: u32) -> Vec<f64> {
    let frame_len = (width * height) as usize;
    let frame_start = centre_slot as usize * frame_len;
    let frame = &ring[frame_start..frame_start + frame_len];
    let patch = PATCH_SIZE as usize;
    let mut acs = Vec::new();

    for ref_y in 0..refs_along(height) {
        for ref_x in 0..refs_along(width) {
            let left = ref_pos(ref_x, width) as usize;
            let top = ref_pos(ref_y, height) as usize;
            let mut values = Vec::with_capacity(patch * patch);
            for row in 0..patch {
                let row_start = (top + row) * width as usize + left;
                let row_values = &frame[row_start..row_start + patch];
                let widened = row_values.iter().map(|&value| value as f64);
                values.extend(widened);
            }

            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let ac: f64 = values.iter().map(|value| (value - mean).powi(2)).sum();
            acs.push(ac);
        }
    }

    acs
}

fn setup_patch_acs(setup: &Setup) -> Vec<f64> {
    centre_patch_acs(&setup.ring, setup.centre_slot, setup.width, setup.height)
}

/// The flat cut that puts the median patch at [MID_RAMP_RATIO].
fn mid_ramp_cut(acs: &[f64]) -> f32 {
    let mut sorted = acs.to_vec();
    sorted.sort_by(f64::total_cmp);

    let median = sorted[sorted.len() / 2];
    let cut = median / MID_RAMP_RATIO;
    cut as f32
}

fn pooling_label(use_pooling: bool) -> &'static str {
    if use_pooling { "pooled" } else { "plain" }
}

/// Runs `setup` at unit factors and with the full raise of the high bands.
///
/// The full raise must change the output, or a run matching either one proves nothing.
fn unit_and_full_raise(setup: Setup, label: &str) -> (Setup, Aggregated, Aggregated) {
    let unit_setup = with_spectrum(setup, UNIT_SPECTRUM);
    let unit = run_fused(&unit_setup);

    let raised_spectrum = raised_high_bands(2.0);
    let raised_bands = with_spectrum(unit_setup, raised_spectrum);
    let full_setup = with_flat_cut(raised_bands, FAR_ABOVE_CUT);
    let full = run_fused(&full_setup);

    assert_ne!(full.accum, unit.accum, "{label}: the full raise changed nothing");

    (full_setup, unit, full)
}

/// The raised high bands at `flat_cut` must filter exactly as unit factors.
fn assert_cut_ignores_the_band_factors(flat_cut: impl Fn(&[f64]) -> f32) {
    for use_pooling in [false, true] {
        let mut grain = exact_grain_setup();
        if use_pooling {
            grain = pooled(grain);
        }

        let label = pooling_label(use_pooling);
        let acs = setup_patch_acs(&grain);
        let cut = flat_cut(&acs);
        let (full_setup, unit, _) = unit_and_full_raise(grain, label);

        let cut_setup = with_flat_cut(full_setup, cut);
        let got = run_fused(&cut_setup);

        assert_identical(label, &got, &unit);
    }
}

#[test]
fn a_zero_flat_cut_ignores_the_band_factors() {
    assert_cut_ignores_the_band_factors(|_| 0.0);
}

#[test]
fn a_textured_patch_ignores_the_band_factors() {
    // The flattest patch sits at ratio 5, so every patch is past the top of the ramp.
    assert_cut_ignores_the_band_factors(|acs| {
        let flattest = acs.iter().copied().fold(f64::INFINITY, f64::min);
        let cut = flattest / 5.0;
        cut as f32
    });
}

#[test]
fn a_patch_at_the_flat_cut_takes_the_full_raise() {
    for use_pooling in [false, true] {
        let mut grain = exact_grain_setup();
        if use_pooling {
            grain = pooled(grain);
        }

        // The roughest patch sits at ratio exactly 1, and every other patch below it.
        let acs = setup_patch_acs(&grain);
        let roughest = acs.iter().copied().fold(0.0f64, f64::max);
        let label = pooling_label(use_pooling);
        let (full_setup, _, full) = unit_and_full_raise(grain, label);

        let cut_setup = with_flat_cut(full_setup, roughest as f32);
        let got = run_fused(&cut_setup);

        assert_identical(label, &got, &full);
    }
}

#[test]
fn a_mid_ramp_patch_takes_a_partial_raise() {
    let side = GRAIN_SIDE as usize;
    let content = vec![GRAIN_BASE; side * side];

    for use_pooling in [false, true] {
        let mut grain = exact_grain_setup();
        if use_pooling {
            grain = pooled(grain);
        }

        let label = pooling_label(use_pooling);
        let acs = setup_patch_acs(&grain);
        let cut = mid_ramp_cut(&acs);
        for ac in &acs {
            let ratio = ac / cut as f64;
            assert!(
                ratio > LOCAL_RAISE_LO as f64 && ratio < LOCAL_RAISE_HI as f64,
                "{label}: a patch at ratio {ratio} sits off the ramp"
            );
        }

        let (full_setup, unit, full) = unit_and_full_raise(grain, label);
        let mid_setup = with_flat_cut(full_setup, cut);
        let mid = run_fused(&mid_setup);

        let (_, unit_high) = residual_band_energy(&unit, &content);
        let (_, mid_high) = residual_band_energy(&mid, &content);
        let (_, full_high) = residual_band_energy(&full, &content);
        assert!(
            unit_high > mid_high && mid_high > full_high,
            "{label}: high-band residual {mid_high} lies outside unit {unit_high} and full \
             {full_high}"
        );
    }
}

/// Binds the raised high bands to `site`, with the flat cut at [mid_ramp_cut] of its centre frame.
fn raise_site_locally<S: Float>(site: &mut CollabSite<S>) {
    let client = &site.client;
    let ring = read_f32(client, &site.inputs.ring, site.inputs.ring_len).expect("ring reads back");
    let acs = centre_patch_acs(
        &ring,
        site.values.centre_slot,
        site.shape.width,
        site.shape.height,
    );
    let cut = mid_ramp_cut(&acs);

    let mut words =
        read_f32(client, &site.inputs.noise, DERIVED_WORDS as usize).expect("derived words read back");
    let spectrum = raised_high_bands(2.0);
    let spectrum_start = DERIVED_SPECTRUM as usize;
    words[spectrum_start..spectrum_start + FACTORS].copy_from_slice(&spectrum);
    words[DERIVED_FLAT_CUT as usize] = cut;

    site.inputs.noise = upload(client, &words);
}

/// [cross_frame_setup] with the raised high bands and the flat cut at its [mid_ramp_cut].
fn local_raise_setup(f16_search: bool) -> Setup {
    let mut ring = cross_frame_setup(64, 64, 2);
    ring.f16_search = f16_search;

    let acs = setup_patch_acs(&ring);
    let cut = mid_ramp_cut(&acs);
    let raised_spectrum = raised_high_bands(2.0);
    let raised = with_spectrum(ring, raised_spectrum);
    with_flat_cut(raised, cut)
}

fn assert_local_raise_agrees(f16_search: bool, variants: &[CollabVariant]) {
    let setup = local_raise_setup(f16_search);
    let label = if f16_search {
        "f16 local raise"
    } else {
        "local raise"
    };

    assert_listed_variants_agree(label, &setup, variants);
}

variant_chunk_tests! {
    assert_local_raise_agrees(false), 2 chunks,
    [
        local_raise_agrees_across_variants_in_the_first_half => 0,
        local_raise_agrees_across_variants_in_the_second_half => 1,
    ]
}

variant_chunk_tests! {
    assert_local_raise_agrees(true), 2 chunks,
    [
        local_raise_agrees_across_variants_with_the_f16_search_in_the_first_half => 0,
        local_raise_agrees_across_variants_with_the_f16_search_in_the_second_half => 1,
    ]
}

#[test]
fn local_raise_agrees_across_the_split_kernels() {
    let client = test_client();
    for pooled in [false, true] {
        let mut spec = CollabSpec::new(72, 40, ChannelMode::Luma, 2);
        spec.pooled = pooled;
        let mut fused = collab_site(&client, &spec);
        raise_site_locally(&mut fused);
        let label = format!("split local raise pooled={pooled}");

        assert_split_matches_fused(&client, &fused, &label);
    }

    if !supports_f16_search(&client) {
        return;
    }

    let mut spec = CollabSpec::new(72, 40, ChannelMode::Luma, 2);
    spec.f16_search = true;
    let mut fused = collab_site_f16(&client, &spec);
    raise_site_locally(&mut fused);

    assert_split_matches_fused(&client, &fused, "f16 split local raise");
}
