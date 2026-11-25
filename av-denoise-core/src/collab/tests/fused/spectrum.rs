use super::noise_curve::assert_identical;
use super::recorded::across_frames_digest;
use super::{
    Aggregated,
    Digest,
    Setup,
    assert_matches_recorded,
    chroma_cross_frame_setup,
    cross_frame_setup,
    flat_noise_setup,
    run_fused,
};
use crate::collab::PATCH_SIZE;
use crate::collab::kernels::transforms::dct8_basis;
use crate::nl4d::nl4d_pool_ratio;
use crate::noise::SPECTRUM_FACTORS;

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
        covered: 16453,
        pixel_mean: 0.441595574261,
        pixel_rms: 0.546709792938,
        weight_mean: 554.744272054,
        probes: [
            0.838008335658,
            0.575121018843,
            0.300249096586,
            0.000000000000,
            0.775222778320,
            0.000000000000,
            0.237457275391,
            0.979019165039,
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
    let got = run_fused(&doubled_bands);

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
        let raised_setup = with_spectrum(unit_setup, raised_spectrum);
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
