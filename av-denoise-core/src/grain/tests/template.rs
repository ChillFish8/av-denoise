use crate::grain::consts::{AR_COEFFS, AR_OFFSETS, LAGS};
use crate::grain::gaussian::GAUSSIAN_SEQUENCE;
use crate::grain::seeds::SeedSigmas;
use crate::grain::template::{
    Av1Random,
    ChromaPlane,
    TemplatePlane,
    chroma_template,
    luma_template,
    seed_sigma,
};

const SCENE_EIGHT: [i32; AR_COEFFS] = [
    0, 0, -4, 6, 1, -1, 0, -1, -1, 4, -19, -7, 0, -2, -3, 3, -21, 61, 15, 1, -2, 5, -22, 71,
];

const TEMPLATE_SEEDS: u32 = 24;

fn template_seed(index: u32) -> u16 {
    ((1000 + 7919 * index) & 0xFFFF) as u16
}

/// The sum and sum of squares of the samples.
fn sums(samples: &[i32]) -> (i64, i64) {
    let sum = samples.iter().map(|&sample| sample as i64).sum();
    let sum_sq = samples
        .iter()
        .map(|&sample| (sample as i64) * (sample as i64))
        .sum();

    (sum, sum_sq)
}

#[test]
fn gaussian_sequence_matches_the_specification() {
    let samples: Vec<i32> = GAUSSIAN_SEQUENCE.iter().map(|&sample| sample as i32).collect();
    let (sum, sum_sq) = sums(&samples);

    assert_eq!(GAUSSIAN_SEQUENCE.len(), 2048);
    assert_eq!(sum, 1120);
    assert_eq!(sum_sq, 535_876_128);
    assert_eq!(GAUSSIAN_SEQUENCE[..4], [56, 568, -180, 172]);
    assert_eq!(GAUSSIAN_SEQUENCE[2044..], [288, 944, 428, -484]);
}

#[test]
fn lag_and_offset_tables_have_the_expected_order() {
    assert_eq!(LAGS[0], (0, 0));
    assert_eq!(LAGS[6], (0, 6));
    assert_eq!(LAGS[7], (1, -6));
    assert_eq!(LAGS[45], (3, 6));
    assert_eq!(AR_OFFSETS[0], (-3, -3));
    assert_eq!(AR_OFFSETS[17], (-1, 0));
    assert_eq!(AR_OFFSETS[23], (0, -1));
}

#[test]
fn lfsr_matches_the_specification() {
    let mut random = Av1Random::new(1000);
    let draws: Vec<u32> = (0..8).map(|_| random.next(11)).collect();

    assert_eq!(draws, [1039, 519, 259, 129, 1088, 1568, 1808, 904]);
}

#[test]
fn template_matches_the_reference_port() {
    let template = luma_template(&SCENE_EIGHT, 7, 0, 1000);
    let (sum, sum_sq) = sums(&template);
    let row = |y: usize, x: usize| template[y * 82 + x..y * 82 + x + 8].to_vec();
    let top_row = row(3, 0);
    let middle_row = row(40, 30);
    let bottom_row = row(72, 70);

    assert_eq!(template.len(), 73 * 82);
    assert_eq!(sum, -2598);
    assert_eq!(sum_sq, 11_079_620);
    assert_eq!(top_row, [-29, 27, -56, -20, 7, 58, 21, 47]);
    assert_eq!(middle_row, [-15, -67, -39, -9, 16, 45, 48, -1]);
    assert_eq!(bottom_row, [10, 4, 44, 60, -48, -10, 7, 37]);
}

#[test]
fn zero_weights_give_the_raw_gaussian_template() {
    let template = luma_template(&[0; AR_COEFFS], 6, 0, 1000);
    let (sum, sum_sq) = sums(&template);

    assert_eq!(sum, 398);
    assert_eq!(sum_sq, 6_119_742);
    assert_eq!(template[..8], [-22, 17, 50, -18, -18, -44, 27, 6]);
}

/// The columns of a luma template.
const LUMA_COLS: usize = 82;
/// The first row and column of a luma template's interior.
const LUMA_INTERIOR_START: usize = 9;
/// The side length of a luma template's interior.
const LUMA_INTERIOR_SIZE: usize = 64;

/// The population std of every sample in the square interiors of `templates`.
fn pooled_interior_std(templates: &[Vec<i32>], cols: usize, start: usize, size: usize) -> f64 {
    let mut samples = Vec::new();
    for template in templates {
        for row in start..start + size {
            let row_start = row * cols + start;
            let values = template[row_start..row_start + size].iter();
            samples.extend(values.map(|&value| value as f64));
        }
    }

    let count = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / count;
    let squares: f64 = samples.iter().map(|value| (value - mean) * (value - mean)).sum();

    (squares / count).sqrt()
}

/// The pooled luma interior std of the calibration seeds' templates.
fn calibration_luma_std(coeffs: &[i32; AR_COEFFS], ar_shift: u32) -> f64 {
    let templates: Vec<Vec<i32>> = (0..TEMPLATE_SEEDS)
        .map(|index| {
            let seed = template_seed(index);
            luma_template(coeffs, ar_shift, 0, seed)
        })
        .collect();

    pooled_interior_std(&templates, LUMA_COLS, LUMA_INTERIOR_START, LUMA_INTERIOR_SIZE)
}

#[test]
fn calibration_templates_match_the_reference_port() {
    let sigma = calibration_luma_std(&SCENE_EIGHT, 7);
    let flat_sigma = calibration_luma_std(&[0; AR_COEFFS], 6);

    assert!((sigma - 44.770_018).abs() < 1e-4, "sigma {sigma}");
    assert!((flat_sigma - 31.909_499).abs() < 1e-4, "flat sigma {flat_sigma}");
}

#[test]
fn seed_sigma_keeps_its_recorded_value() {
    let sigma = seed_sigma(&SCENE_EIGHT, 7, 0, TemplatePlane::Luma, 1000);
    let flat_sigma = seed_sigma(&[0; AR_COEFFS], 6, 0, TemplatePlane::Luma, 1000);

    assert!((sigma - 44.128_652).abs() < 1e-4, "sigma {sigma}");
    assert!((flat_sigma - 31.928_815).abs() < 1e-4, "flat sigma {flat_sigma}");
}

fn raw_chroma_draws(seed: u16, count: usize) -> Vec<i32> {
    let mut random = Av1Random::new(seed);
    let mut draws = Vec::with_capacity(count);
    for _ in 0..count {
        let index = random.next(11) as usize;
        let gaussian = GAUSSIAN_SEQUENCE[index] as i32;
        draws.push((gaussian + 8) >> 4);
    }

    draws
}

#[test]
fn zero_weight_chroma_templates_are_the_raw_gaussian_draws() {
    for (plane, mask) in [(ChromaPlane::Cb, 0xb524), (ChromaPlane::Cr, 0x49d8)] {
        let template = chroma_template(&[0; AR_COEFFS], 6, 0, 1000, plane);
        let expected = raw_chroma_draws(1000 ^ mask, 38 * 44);

        assert_eq!(plane.seed_mask(), mask);
        assert_eq!(template, expected);
    }
}

#[test]
fn chroma_templates_have_the_420_size() {
    let cb_template = chroma_template(&SCENE_EIGHT, 7, 0, 1000, ChromaPlane::Cb);
    let cr_template = chroma_template(&SCENE_EIGHT, 7, 0, 1000, ChromaPlane::Cr);

    assert_eq!(cb_template.len(), 38 * 44);
    assert_eq!(cr_template.len(), 38 * 44);
}

#[test]
fn one_chroma_weight_filters_from_the_left() {
    let mut coeffs = [0; AR_COEFFS];
    coeffs[23] = 64;
    let template = chroma_template(&coeffs, 6, 0, 1000, ChromaPlane::Cb);
    let raw = raw_chroma_draws(1000 ^ 0xb524, 38 * 44);
    let at = |values: &[i32], y: usize, x: usize| values[y * 44 + x];

    let first_total = 64 * at(&raw, 3, 2);
    let first_rounded = (first_total + 32) >> 6;
    let first_sum = at(&raw, 3, 3) + first_rounded;
    let first = first_sum.clamp(-128, 127);
    let second_total = 64 * first;
    let second_rounded = (second_total + 32) >> 6;
    let second_sum = at(&raw, 3, 4) + second_rounded;
    let second = second_sum.clamp(-128, 127);

    assert_eq!(at(&template, 3, 2), at(&raw, 3, 2));
    assert_eq!(at(&template, 3, 3), first);
    assert_eq!(at(&template, 3, 4), second);
    assert_eq!(at(&template, 3, 41), at(&raw, 3, 41));
}

#[test]
fn cb_and_cr_templates_differ() {
    let cb_template = chroma_template(&SCENE_EIGHT, 7, 0, 1000, ChromaPlane::Cb);
    let cr_template = chroma_template(&SCENE_EIGHT, 7, 0, 1000, ChromaPlane::Cr);

    assert_ne!(cb_template, cr_template);
}

/// The mean [seed_sigma] of the first four calibration seeds.
fn mean_seed_sigma(coeffs: &[i32; AR_COEFFS], ar_shift: u32, plane: TemplatePlane) -> f64 {
    let total: f64 = (0..4)
        .map(|index| {
            let seed = template_seed(index);
            seed_sigma(coeffs, ar_shift, 0, plane, seed)
        })
        .sum();

    total / 4.0
}

#[test]
fn chroma_seed_sigma_grows_with_correlation() {
    let cb = TemplatePlane::Chroma(ChromaPlane::Cb);
    let sigma = mean_seed_sigma(&SCENE_EIGHT, 7, cb);
    let flat_sigma = mean_seed_sigma(&[0; AR_COEFFS], 6, cb);

    assert!(sigma.is_finite() && sigma > 0.0, "sigma {sigma}");
    assert!(
        flat_sigma.is_finite() && flat_sigma > 0.0,
        "flat sigma {flat_sigma}"
    );
    assert!(sigma > flat_sigma, "sigma {sigma} flat sigma {flat_sigma}");
}

#[test]
fn grain_scale_shift_matches_av1_gaussian_shift() {
    let zero_coeffs = [0; AR_COEFFS];
    let mut prev_sigma = f64::INFINITY;
    for shift in 0..=3u32 {
        let template = luma_template(&zero_coeffs, 6, shift, 1000);
        let mut random = Av1Random::new(1000);
        let expected: Vec<i32> = (0..73 * 82)
            .map(|_| {
                let index = random.next(11) as usize;
                let gaussian = GAUSSIAN_SEQUENCE[index] as i32;
                let total_shift = 4 + shift;
                (gaussian + (1 << (total_shift - 1))) >> total_shift
            })
            .collect();
        assert_eq!(template, expected, "mismatch at grain_scale_shift {shift}");

        let sigma = seed_sigma(&zero_coeffs, 6, shift, TemplatePlane::Luma, 1000);
        if shift > 0 {
            let ratio = prev_sigma / sigma;
            assert!(
                (1.8..=2.2).contains(&ratio),
                "expected sigma to roughly halve at shift {shift}, got ratio {ratio}"
            );
        }
        prev_sigma = sigma;
    }

    // High-gain AR filter clips heavily at shift 0, but avoids clipping at shift 2.
    let mut high_gain = [0; AR_COEFFS];
    high_gain[23] = 96; // 0.75 at shift 7
    high_gain[17] = 64; // 0.50 at shift 7
    high_gain[16] = -48; // -0.375 at shift 7
    let t0 = luma_template(&high_gain, 7, 0, 1000);
    let t2 = luma_template(&high_gain, 7, 2, 1000);
    let clips = |t: &[i32]| t.iter().filter(|&&x| x.abs() >= 127).count();
    assert!(
        clips(&t0) > clips(&t2),
        "expected shift 2 to reduce clipping: s0={} vs s2={}",
        clips(&t0),
        clips(&t2)
    );
    assert_eq!(clips(&t2), 0, "expected zero clipping at shift 2");
}

#[test]
fn seed_sigmas_cache_distinguishes_grain_scale_shift() {
    let mut sigmas = SeedSigmas::new();
    let s0 = sigmas.sigma(&SCENE_EIGHT, 7, 0, TemplatePlane::Luma, 1000);
    let s1 = sigmas.sigma(&SCENE_EIGHT, 7, 1, TemplatePlane::Luma, 1000);
    assert_eq!(
        sigmas.len(),
        2,
        "cache must store distinct entries per grain_scale_shift"
    );
    assert!(
        s0 > 1.8 * s1,
        "expected shift 0 sigma ({s0}) > 1.8 * shift 1 sigma ({s1})"
    );
}
