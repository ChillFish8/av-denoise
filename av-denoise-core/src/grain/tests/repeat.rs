use crate::grain::consts::AR_COEFFS;
use crate::grain::guard::check_template_guard;
use crate::grain::repeat::{
    ChromaTemplateCache,
    CpuSeedScorer,
    HALF_COLS,
    HALF_ROWS,
    MAX_AXIS_STREAK,
    MAX_BLOCK_GRID,
    MAX_CHROMA_MARGINAL_BANDING,
    MAX_MARGINAL_BANDING,
    SeedScore,
    SeedScorer,
    SeedScores,
    block_offsets,
    fft,
    kept_lags,
    repeat_score,
    score_half_plane_autocov,
};
use crate::grain::seeds::FGSE_SEEDS;
use crate::grain::template::{ChromaPlane, TemplatePlane, chroma_template};

const NINETY_ONE_DAYS: [i32; AR_COEFFS] = [
    2, -7, 2, 15, 11, -4, 2, -10, 14, -5, -4, -12, 14, -6, 3, -2, 2, 81, 35, 5, 8, 6, -13, 88,
];

const SENTENCE_UNIT_12_CY: [i32; AR_COEFFS] = [
    1, -1, -2, 6, 2, 0, 0, 1, 0, 5, -20, -8, -2, 0, -2, 1, -23, 62, 18, 0, 1, 7, -22, 77,
];

#[test]
fn block_offsets_match_the_decoder() {
    let first_row = block_offsets(7391, 0, 4);
    let second_row = block_offsets(7391, 1, 4);

    assert_eq!(first_row, [(35, 23), (21, 31), (15, 19), (11, 29)]);
    assert_eq!(second_row, [(21, 19), (15, 13), (11, 27), (25, 33)]);
}

#[test]
fn fft_of_an_impulse_is_flat() {
    let mut real = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut imaginary = [0.0; 8];

    fft(&mut real, &mut imaginary, false);

    for (real_value, imaginary_value) in real.iter().zip(imaginary) {
        assert!((real_value - 1.0).abs() < 1e-9);
        assert!(imaginary_value.abs() < 1e-9);
    }
}

#[test]
fn fft_of_a_shifted_impulse_uses_the_negative_exponent() {
    let mut real = [0.0, 1.0, 0.0, 0.0];
    let mut imaginary = [0.0; 4];

    fft(&mut real, &mut imaginary, false);

    let expected_real = [1.0, 0.0, -1.0, 0.0];
    let expected_imaginary = [0.0, -1.0, 0.0, 1.0];
    for index in 0..4 {
        assert!((real[index] - expected_real[index]).abs() < 1e-9);
        assert!((imaginary[index] - expected_imaginary[index]).abs() < 1e-9);
    }
}

#[test]
fn fft_then_inverse_returns_the_input() {
    let input: Vec<f64> = (0..16).map(|index| ((index * 7 + 3) % 11) as f64 - 4.5).collect();
    let mut real = input.clone();
    let mut imaginary = vec![0.0; 16];

    fft(&mut real, &mut imaginary, false);
    fft(&mut real, &mut imaginary, true);

    for (restored, original) in real.iter().zip(&input) {
        assert!((restored - original).abs() < 1e-9);
    }

    for value in &imaginary {
        assert!(value.abs() < 1e-9);
    }
}

#[test]
fn a_repeating_seed_scores_above_a_calm_one() {
    let kept = kept_lags();
    let calm = repeat_score(&NINETY_ONE_DAYS, 8, 0, 24239, &kept);
    let repeating = repeat_score(&NINETY_ONE_DAYS, 8, 0, 14889, &kept);

    assert!((calm - 0.0741).abs() < 0.005, "got {calm}");
    assert!((repeating - 0.229).abs() < 0.01, "got {repeating}");
}

#[test]
fn the_calmest_seed_is_a_listed_seed_with_a_low_score() {
    let mut scores = SeedScores::new();
    let mut scorer = CpuSeedScorer;

    let seed = scores
        .calmest(&NINETY_ONE_DAYS, 8, 0, &[], None, &mut scorer)
        .expect("scoring succeeds")
        .expect("the list is not exhausted");

    assert!(FGSE_SEEDS.contains(&seed), "got {seed}");
}

#[test]
fn taken_seeds_are_skipped() {
    let mut scores = SeedScores::new();
    let mut scorer = CpuSeedScorer;

    let first = scores
        .calmest(&NINETY_ONE_DAYS, 8, 0, &[], None, &mut scorer)
        .expect("scoring succeeds")
        .expect("a seed");
    let second = scores
        .calmest(&NINETY_ONE_DAYS, 8, 0, &[first], None, &mut scorer)
        .expect("scoring succeeds")
        .expect("a seed");
    let again = scores
        .calmest(&NINETY_ONE_DAYS, 8, 0, &[], None, &mut scorer)
        .expect("scoring succeeds")
        .expect("a seed");

    assert_ne!(first, second);
    assert_eq!(first, again);
    assert!(FGSE_SEEDS.contains(&second));
}

#[test]
fn an_exhausted_list_gives_no_seed() {
    let mut scores = SeedScores::new();
    let mut scorer = CpuSeedScorer;

    assert_eq!(
        scores
            .calmest(&NINETY_ONE_DAYS, 8, 0, &FGSE_SEEDS, None, &mut scorer)
            .expect("scoring succeeds"),
        None
    );
}

#[test]
fn synthetic_directional_streak_and_32x32_grid_fields_are_penalized() {
    let zero_lag = 1.0;

    // (a) Horizontal streak: r[0, dx] = 0.15 for 12 < dx < 200.
    let mut horiz = vec![0.0f64; HALF_ROWS * HALF_COLS];
    horiz[0] = zero_lag;
    horiz[13..200].fill(0.15);
    let horiz_score = score_half_plane_autocov(4, &horiz, zero_lag, true, 0.0, 0.0);
    assert!(
        horiz_score.axis_streak_score > MAX_AXIS_STREAK,
        "expected horiz streak > {MAX_AXIS_STREAK}, got {}",
        horiz_score.axis_streak_score
    );
    assert!(!horiz_score.passed, "horizontal streak must disqualify seed");

    // (b) Diagonal streak: r[d, d] = 0.15 for 8 < d < 141.
    let mut diag = vec![0.0f64; HALF_ROWS * HALF_COLS];
    diag[0] = zero_lag;
    for d in 9..141 {
        diag[d * HALF_COLS + d] = 0.15;
    }
    let diag_score = score_half_plane_autocov(4, &diag, zero_lag, true, 0.0, 0.0);
    assert!(
        diag_score.axis_streak_score > MAX_AXIS_STREAK,
        "expected diag streak > {MAX_AXIS_STREAK}, got {}",
        diag_score.axis_streak_score
    );
    assert!(!diag_score.passed, "diagonal streak must disqualify seed");

    // (c) 32x32 block grid periodicity: r[32, 64] = 0.20.
    let mut grid = vec![0.0f64; HALF_ROWS * HALF_COLS];
    grid[0] = zero_lag;
    grid[32 * HALF_COLS + 64] = 0.20;
    let grid_score = score_half_plane_autocov(4, &grid, zero_lag, true, 0.0, 0.0);
    assert!(
        grid_score.block_grid_score > MAX_BLOCK_GRID,
        "expected block grid > {MAX_BLOCK_GRID}, got {}",
        grid_score.block_grid_score
    );
    assert!(!grid_score.passed, "32x32 grid periodicity must disqualify seed");
}

struct CountingMockScorer {
    calls: usize,
    all_fail: bool,
}

impl SeedScorer for CountingMockScorer {
    fn score_seeds(
        &mut self,
        _coeffs: &[i32; AR_COEFFS],
        _ar_shift: u32,
        _grain_scale_shift: u32,
        seeds: &[u16],
    ) -> Result<Vec<SeedScore>, anyhow::Error> {
        self.calls += 1;
        Ok(seeds
            .iter()
            .enumerate()
            .map(|(i, &seed)| SeedScore {
                seed,
                tiling_score: 0.05 + (i as f64) * 0.001,
                axis_streak_score: 0.01,
                block_grid_score: 0.01,
                marginal_banding_score: 0.01,
                clump_excess: 0.0,
                score: 0.08 + (i as f64) * 0.001,
                passed: !self.all_fail && i < 80,
            })
            .collect())
    }
}

#[test]
fn vetted_fresh_pool_returns_at_most_64_sorted_passing_seeds_and_falls_back_to_16() {
    let mut scores = SeedScores::new();
    let mut passing_scorer = CountingMockScorer {
        calls: 0,
        all_fail: false,
    };
    let pool = scores
        .vetted_fresh_pool(&[0; AR_COEFFS], 6, 0, None, &mut passing_scorer)
        .expect("pool succeeds");
    assert_eq!(pool.len(), 64, "pool should cap at 64 passing seeds");
    assert_eq!(pool, FGSE_SEEDS[..64], "pool must be sorted ascending by score");

    let mut scores_fail = SeedScores::new();
    let mut failing_scorer = CountingMockScorer {
        calls: 0,
        all_fail: true,
    };
    let fallback = scores_fail
        .vetted_fresh_pool(&[0; AR_COEFFS], 6, 0, None, &mut failing_scorer)
        .expect("fallback succeeds");
    assert_eq!(
        fallback.len(),
        16,
        "fallback pool must keep top 16 least-bad seeds"
    );
    assert_eq!(fallback, FGSE_SEEDS[..16]);
}

#[test]
fn chroma_template_cache_filters_independently_of_luma_seed_scores_key() {
    let mut scores = SeedScores::new();
    let mut scorer = CountingMockScorer {
        calls: 0,
        all_fail: false,
    };
    let mut chroma_cache = ChromaTemplateCache::new();
    let luma_coeffs = [0i32; AR_COEFFS];

    let mask_a = *chroma_cache.pass_mask(&[0; AR_COEFFS], 6, 0, ChromaPlane::Cb);
    let mut coeffs_b = [0i32; AR_COEFFS];
    coeffs_b[23] = 96; // heavier chroma AR
    let mask_b = *chroma_cache.pass_mask(&coeffs_b, 7, 0, ChromaPlane::Cb);

    let _pool_a = scores
        .vetted_fresh_pool(&luma_coeffs, 6, 0, Some(&mask_a), &mut scorer)
        .expect("pool a");
    let _pool_b = scores
        .vetted_fresh_pool(&luma_coeffs, 6, 0, Some(&mask_b), &mut scorer)
        .expect("pool b");

    assert_eq!(
        scorer.calls, 1,
        "changing only chroma AR weights must reuse cached luma SeedScores"
    );
    assert_ne!(
        mask_a, mask_b,
        "different chroma AR weights should produce distinct masks"
    );
}

#[test]
fn marginal_banding_disqualifies_seed_and_adds_composite_weight() {
    let mut impulse = vec![0.0f64; HALF_ROWS * HALF_COLS];
    impulse[0] = 1.0;

    let base = score_half_plane_autocov(4, &impulse, 1.0, true, 0.0, 0.0);
    assert!(base.passed, "clean impulse with zero marginal banding must pass");
    assert_eq!(base.marginal_banding_score, 0.0);

    let mid = score_half_plane_autocov(4, &impulse, 1.0, true, 0.0, 0.05);
    assert!(mid.passed, "marginal banding 0.05 must pass");
    assert!(
        (mid.score - base.score - 1.5 * 0.05).abs() < 1e-12,
        "expected composite score delta 1.5 * 0.05, got {}",
        mid.score - base.score
    );

    let excess = MAX_MARGINAL_BANDING + 0.01;
    let high = score_half_plane_autocov(4, &impulse, 1.0, true, 0.0, excess);
    assert!(!high.passed, "marginal banding above limit must disqualify seed");
    assert!(
        (high.score - base.score - 1.5 * excess).abs() < 1e-12,
        "expected composite score delta 1.5 * {excess}, got {}",
        high.score - base.score
    );

    let infinite = score_half_plane_autocov(4, &impulse, 1.0, true, 0.0, f64::INFINITY);
    assert!(!infinite.passed, "infinite marginal banding must disqualify seed");
    assert_eq!(infinite.score, f64::INFINITY);

    let zero_lag_fail = score_half_plane_autocov(4, &impulse, 0.0, true, 0.0, 0.05);
    assert!(!zero_lag_fail.passed, "zero_lag == 0.0 must disqualify seed");
    assert_eq!(zero_lag_fail.score, f64::INFINITY);
    assert_eq!(
        zero_lag_fail.marginal_banding_score, 0.05,
        "zero_lag early return must preserve marginal_banding_score"
    );
}

#[test]
fn sentence_unit_12_vetted_pool_is_full_and_unbanded() {
    let mut scorer = CpuSeedScorer;
    let all_scores = scorer
        .score_seeds(&SENTENCE_UNIT_12_CY, 7, 0, &FGSE_SEEDS)
        .expect("CPU scoring succeeds");

    let mut scores = SeedScores::new();
    let pool = scores
        .vetted_fresh_pool(&SENTENCE_UNIT_12_CY, 7, 0, None, &mut scorer)
        .expect("vetted pool succeeds");

    assert_eq!(pool.len(), 64, "sentence Unit 12 vetted pool must have 64 seeds");
    assert!(!pool.contains(&28), "seed 28 must not appear in vetted pool");

    for &seed in &pool {
        assert!(
            FGSE_SEEDS.contains(&seed),
            "seed {seed} must come from FGSE_SEEDS"
        );

        let entry = all_scores
            .iter()
            .find(|score| score.seed == seed)
            .expect("seed score must exist");
        assert!(entry.passed, "vetted seed {seed} must pass all guards");
        assert!(
            entry.marginal_banding_score <= MAX_MARGINAL_BANDING,
            "vetted seed {seed} marginal_banding_score={} exceeds {MAX_MARGINAL_BANDING}",
            entry.marginal_banding_score
        );
    }
}

#[test]
fn chroma_template_cache_rejects_seeds_exceeding_chroma_marginal_banding_limit() {
    let mut chroma_cache = ChromaTemplateCache::new();
    let mask = *chroma_cache.pass_mask(&NINETY_ONE_DAYS, 8, 0, ChromaPlane::Cb);
    let scale = (1u32 << 8) as f64;
    let coeffs_f64 = NINETY_ONE_DAYS.map(|coeff| coeff as f64 / scale);

    let mut filtered_only_by_banding = 0usize;
    for (index, &seed) in FGSE_SEEDS.iter().enumerate() {
        let template = chroma_template(&NINETY_ONE_DAYS, 8, 0, seed, ChromaPlane::Cb);
        let report = check_template_guard(&template, TemplatePlane::Chroma(ChromaPlane::Cb), &coeffs_f64, 0);
        let expected = report.passed && report.marginal_banding <= MAX_CHROMA_MARGINAL_BANDING;

        assert_eq!(
            mask[index], expected,
            "chroma pass_mask mismatch for seed {seed}: passed={}, marginal_banding={}",
            report.passed, report.marginal_banding
        );

        if report.passed && !expected {
            filtered_only_by_banding += 1;
        }
    }

    assert!(
        filtered_only_by_banding > 0,
        "expected NINETY_ONE_DAYS Cb mask to filter at least one seed solely by marginal_banding"
    );
}

#[test]
fn chroma_pass_mask_parallel_matches_serial_guard_exactly() {
    use crate::grain::guard::check_template_guard;
    use crate::grain::repeat::{ChromaTemplateCache, MAX_CHROMA_MARGINAL_BANDING};
    use crate::grain::seeds::FGSE_SEEDS;
    use crate::grain::template::{ChromaPlane, TemplatePlane, chroma_template};

    const COEFFS: [i32; AR_COEFFS] = [
        2, -7, 2, 15, 11, -4, 2, -10, 14, -5, -4, -12, 14, -6, 3, -2, 2, 81, 35, 5, 8, 6, -13, 88,
    ];
    let scale = (1u32 << 8) as f64;
    let coeffs_f64 = COEFFS.map(|coeff| coeff as f64 / scale);
    let mut cache = ChromaTemplateCache::new();

    for plane in [ChromaPlane::Cb, ChromaPlane::Cr] {
        let parallel_mask = *cache.pass_mask(&COEFFS, 8, 0, plane);
        for (idx, &seed) in FGSE_SEEDS.iter().enumerate() {
            let template = chroma_template(&COEFFS, 8, 0, seed, plane);
            let report = check_template_guard(&template, TemplatePlane::Chroma(plane), &coeffs_f64, 0);
            let expected = report.passed && report.marginal_banding <= MAX_CHROMA_MARGINAL_BANDING;
            assert_eq!(
                parallel_mask[idx], expected,
                "parallel chroma pass_mask mismatch for {plane:?} seed {seed}"
            );
        }
    }
}
