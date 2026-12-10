use super::{
    Setup,
    cross_frame_setup,
    flat_noise_setup,
    output_variance,
    patch_pool_variance,
    reference_cover_counts,
    run_fused,
    three_frame_ring_with_a_planted_match,
    unique_frame,
};
use crate::collab::geometry::refs_along;
use crate::collab::kernels::transforms::dct_noise_profile;
use crate::collab::tests::helpers::deterministic_texture;
use crate::collab::{PATCH_AREA, PATCH_SIZE};
use crate::nlmeans::ChannelMode;

/// At `sigma = 0` nothing is discarded, so every contribution a pixel receives is its own input
/// value and the weighted mean must reproduce it.
///
/// An 8x8 frame holds one position, so its group is the reference alone, the stack transform is a
/// no-op and only the 2D DCT round trip runs. A 32x32 frame fills every group to 8 over content
/// where every position differs, so all three Haar levels carry non-trivial detail.
#[test]
fn zero_sigma_hands_every_member_back_unchanged() {
    for side in [8u32, 32] {
        let frame = unique_frame(side, side);
        let mut setup = Setup::centre_only(frame.clone(), side, side);
        setup.sigma = 0.0;
        setup.spatial_radius = 4;
        let got = run_fused(&setup);

        for (idx, &want) in frame.iter().enumerate() {
            assert!(
                got.wsum[idx] > 0,
                "side={side} idx={idx}: no member covered this pixel"
            );
            let have = got.pixel(idx);
            assert!(
                (want as f64 - have).abs() < 1e-3,
                "side={side} idx={idx}: want {want} got {have}"
            );
        }
    }
}

/// Every neighbour holds content unrelated to the centre. A group that reached the accumulators as
/// nothing would leave a covered pixel with an empty weight sum, which normalisation renders black.
#[test]
fn a_badly_matched_group_still_reaches_the_accumulators() {
    let (width, height) = (32u32, 32u32);
    let counts = reference_cover_counts(width, height);

    let mut setup = cross_frame_setup(width, height, 2);
    setup.spatial_radius = 9;
    setup.c_min = 0.0;

    let got = run_fused(&setup);
    let base = setup.centre_slot as usize * setup.pixels();

    for (idx, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }

        assert!(
            got.wsum[base + idx] > 0,
            "{count} references cover pixel {idx} and its weight sum is still {}",
            got.wsum[base + idx],
        );
    }
}

/// A patch corner is weighted by the square of the window's end tap, `0.193` at `beta = 2`, so the
/// smallest weight the fixed point has to resolve drops about fivefold against the uniform case.
#[test]
fn a_windowed_badly_matched_group_still_reaches_the_accumulators() {
    let (width, height) = (32u32, 32u32);
    let counts = reference_cover_counts(width, height);

    let mut setup = cross_frame_setup(width, height, 2);
    setup.spatial_radius = 9;
    setup.c_min = 0.0;
    setup.kaiser_beta = 2.0;

    let got = run_fused(&setup);
    let base = setup.centre_slot as usize * setup.pixels();

    for (idx, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }

        assert!(
            got.wsum[base + idx] > 0,
            "{count} references cover pixel {idx} and its weight sum is still {} with the \
             window on",
            got.wsum[base + idx],
        );
    }
}

/// The group size is the search space size rounded down to a power of two, capped at `MAX_K`.
///
/// At `lambda_ht = 0` every coefficient survives, so each group weight is
/// `1 / (k_use * PATCH_AREA * sigma^2)` and gives its member count back. At `spatial_radius = 1`
/// the clipped rectangle holds 4 positions at a corner reference, 6 at an edge one and 9 in the
/// interior, which round to 4, 4 and 8. Clamping each offset instead of clipping the rectangle
/// would count nine positions at a corner, several of them the same patch.
#[test]
fn group_size_rounds_down_to_a_power_of_two() {
    let (width, height) = (64u32, 64u32);
    let frame = unique_frame(width, height);

    let mut setup = Setup::centre_only(frame, width, height);
    setup.spatial_radius = 1;
    setup.lambda_ht = 0.0;
    let got = run_fused(&setup);

    let sigma2 = setup.sigma as f64 * setup.sigma as f64;
    let refs_x = refs_along(width);
    let refs_y = refs_along(height);
    for ref_y in 0..refs_y {
        for ref_x in 0..refs_x {
            let idx = (ref_y * refs_x + ref_x) as usize;
            let weight = got.group_weight[idx] as f64;
            let members = 1.0 / (weight * PATCH_AREA as f64 * sigma2);

            // A clipped axis contributes 2 positions instead of 3, so a reference is capped below 8
            // unless both of its axes are interior.
            let clipped = ref_x == 0 || ref_y == 0 || ref_x == refs_x - 1 || ref_y == refs_y - 1;
            let want = if clipped { 4.0 } else { 8.0 };
            assert!(
                (members - want).abs() < 1.0e-3,
                "reference ({ref_x}, {ref_y}) holds {members} members, expected {want}"
            );
        }
    }
}

/// An 8-row strip 10 pixels wide gives the first reference 3 positions, so its group is the
/// self-match plus the best of the other two.
///
/// Every column repeats the texture column two to its left, so the patch 2 pixels right is an exact
/// twin. With the twin the Haar difference across the pair is zero and the threshold keeps nothing
/// from it. Without it the difference carries content too, so more coefficients survive and the
/// weight drops.
/// `lambda_ht = 1.0` keeps nearly every coefficient offered, so the retained count tracks how many
/// levels carry content. The control breaks the pattern in the last two columns, leaving nothing to
/// match.
#[test]
fn a_planted_twin_is_found() {
    let (width, height) = (10u32, 8u32);
    let texture = deterministic_texture(7);

    let mut twinned = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let column = x % 2;
            let texture_index = (y * PATCH_SIZE + column) as usize;
            twinned[(y * width + x) as usize] = texture[texture_index];
        }
    }

    let mut alone = twinned.clone();
    for y in 0..height {
        for x in PATCH_SIZE..width {
            alone[(y * width + x) as usize] = 0.2;
        }
    }

    let run = |frame: Vec<f32>| {
        let mut setup = Setup::centre_only(frame, width, height);
        setup.spatial_radius = 2;
        setup.lambda_ht = 1.0;
        run_fused(&setup)
    };

    let twinned_run = run(twinned);
    let alone_run = run(alone);
    let with_twin = twinned_run.group_weight[0];
    let without_twin = alone_run.group_weight[0];

    assert!(
        with_twin > without_twin * 1.5,
        "expected the first group to keep far more of its variance when its twin 2 px right \
         exists, got weight {with_twin} with the twin and {without_twin} without"
    );
}

/// Confidence is uniform per neighbour, so the skip is the same decision for every group. Both
/// neighbours hold an exact copy and neighbour 0 wins ties, so gating it moves every match onto
/// neighbour 1, and a slot that received even one member would show a non-zero weight sum.
#[test]
fn a_gated_neighbour_receives_no_scatter() {
    let (width, height) = (64u32, 64u32);
    let mut setup = three_frame_ring_with_a_planted_match(width, height);
    // Neighbour 0 is ring slot 0 and neighbour 1 is ring slot 2, so this gates the first of the two.
    let blocks = setup.conf_stride as usize;
    setup.confidence[..blocks].fill(0.0);
    setup.confidence[blocks..].fill(1.0);
    setup.c_min = 0.5;

    let got = run_fused(&setup);
    let gated_sum = got.frame_weight_sum(0);
    let centre_sum = got.frame_weight_sum(1);
    let ungated_sum = got.frame_weight_sum(2);

    assert_eq!(
        gated_sum, 0,
        "the gated neighbour's slot must receive no scatter at all"
    );
    assert!(centre_sum > 0, "the centre slot received nothing");
    assert!(ungated_sum > 0, "the ungated neighbour's slot received nothing");
}

#[test]
fn noise_is_suppressed_on_a_flat_field() {
    let (width, height) = (48u32, 48u32);
    let sigma = 0.04f32;
    let setup = flat_noise_setup(width, height, sigma);
    let input_var = patch_pool_variance(&setup.ring, width, height);
    let got = run_fused(&setup);

    // A run that wrote nothing would read a variance of zero and clear the bound below without
    // filtering, so the output must first be shown to keep the field's brightness.
    let output_sum: f64 = (0..got.accum.len()).map(|i| got.pixel(i)).sum();
    let output_mean = output_sum / got.accum.len() as f64;
    assert!(
        (output_mean - 0.5).abs() < 0.01,
        "expected the filtered field to keep its 0.5 mean, got {output_mean}"
    );

    let output_var = output_variance(&got);

    assert!(
        output_var <= input_var * 0.25,
        "expected filtered variance ({output_var}) to be at most a quarter of the input \
         variance ({input_var})"
    );
}

#[test]
fn group_weight_matches_uniform_theory() {
    let (width, height) = (48u32, 48u32);
    let sigma = 0.04f32;
    let setup = flat_noise_setup(width, height, sigma);
    let weights = run_fused(&setup).group_weight;

    // With every member's variance at `sigma^2` the ladder is a fixed point, so every coefficient
    // the threshold could keep carries variance `sigma^2`. `group_weight` is then exactly
    // `1 / (sigma^2 * n_ret)`, which backs out the mean retained count.
    //
    // That count must include the forced group DC. A hard threshold at 2.7 standard deviations lets
    // about 0.7% of pure-noise coefficients through, so out of the `MAX_K * PATCH_AREA - 1`
    // non-DC coefficients a full group offers, false positives stay far below that ceiling.
    let sigma2 = sigma * sigma;
    let weight_total: f64 = weights.iter().map(|&weight| weight as f64).sum();
    let mean_weight = weight_total / weights.len() as f64;
    let mean_n_ret = 1.0 / (mean_weight * sigma2 as f64);

    let false_positive_rate = 0.007; // ~P(|Z| >= 2.7) for a standard normal, two-tailed
    let ceiling = (8 * 64 - 1) as f64;
    let expected_n_ret = 1.0 + ceiling * false_positive_rate;

    // The kernel measures a mean retained count around 6 here, near `expected_n_ret` (about 4.5).
    // The lower bound rejects a forced-DC-only threshold (exactly 1), and the upper bound rejects
    // one that keeps everything (close to `ceiling + 1`).
    assert!(
        mean_n_ret > 2.0,
        "expected the mean retained count ({mean_n_ret}) to clearly exceed the forced-DC-\
         only value of 1, proving the threshold is admitting some noise-driven coefficients \
         through by chance, not just forcing the group DC"
    );
    assert!(
        mean_n_ret <= expected_n_ret * 2.0,
        "expected the mean retained count ({mean_n_ret}) to stay within 2x of the false-\
         positive-rate estimate ({expected_n_ret}), well short of the {ceiling} coefficient \
         ceiling"
    );
}

/// The production `dct_noise_profile(0.0)` path is compared against a hand-built `[1.0; 8]`
/// buffer, the exact identity multiplier, which stands in for no profile logic at all.
#[test]
fn dct_profile_rho_zero_matches_a_hand_built_all_ones_profile() {
    let (width, height) = (48u32, 48u32);
    let sigma = 0.04f32;

    let white_profile = dct_noise_profile(0.0);
    assert_eq!(
        white_profile, [1.0f32; 8],
        "dct_noise_profile(0.0) must be exactly [1.0; 8], the property this comparison relies on"
    );

    let produced = flat_noise_setup(width, height, sigma);
    let mut hand_built = flat_noise_setup(width, height, sigma);
    hand_built.profile_override = Some([1.0f32; 8]);

    let produced = run_fused(&produced);
    let hand_built = run_fused(&hand_built);

    let wrote_accum = produced.accum.iter().any(|&value| value != 0);
    let wrote_weight = produced.group_weight.iter().any(|&weight| weight != 0.0);
    assert!(
        wrote_accum || wrote_weight,
        "the kernel must actually have written output for this comparison to mean anything"
    );
    assert_eq!(
        produced.accum, hand_built.accum,
        "the accumulator at rho=0 must be identical to a hand-built all-ones profile, proving \
         correlation shaping off is exactly a no-op"
    );
    assert_eq!(
        produced.group_weight, hand_built.group_weight,
        "group_weight at rho=0 must be identical to a hand-built all-ones profile"
    );
}

/// A positive `rho` moves variance from the high frequencies into the low ones, so a fixed
/// `lambda_ht` reaches a smaller threshold on most non-DC coefficients and more pure noise survives.
///
/// This is the deliberate trade of correlation shaping. Where the true correlation is lower than
/// assumed it under-shrinks, leaving a little noise to preserve detail. A flat, noise-only field
/// isolates that trade.
#[test]
fn higher_rho_retains_more_noise_on_a_flat_field() {
    let (width, height) = (48u32, 48u32);
    let sigma = 0.04f32;

    let white = flat_noise_setup(width, height, sigma);
    let mut shaped = flat_noise_setup(width, height, sigma);
    shaped.rho = 0.86;

    let white_run = run_fused(&white);
    let shaped_run = run_fused(&shaped);
    let var_white = output_variance(&white_run);
    let var_shaped = output_variance(&shaped_run);

    assert!(
        var_shaped > var_white * 1.05,
        "expected rho=0.86 to leave meaningfully more residual variance than rho=0 at the same \
         lambda_ht, got rho=0 variance={var_white} rho=0.86 variance={var_shaped}"
    );
}

/// Both neighbours hold an exact copy of the centre, so every volume's two candidates tie at zero
/// and neighbour 0 takes every match. A radius-1 group falling back to a single frame would leave
/// slot 0 empty as well.
#[test]
fn radius_one_keeps_one_neighbour_per_volume() {
    let setup = three_frame_ring_with_a_planted_match(64, 64);
    let got = run_fused(&setup);
    let first_sum = got.frame_weight_sum(0);
    let centre_sum = got.frame_weight_sum(1);
    let second_sum = got.frame_weight_sum(2);

    assert!(first_sum > 0, "neighbour 0 must hold every volume's frame");
    assert!(centre_sum > 0, "the centre slot received nothing");
    assert_eq!(
        second_sum, 0,
        "a 2x4 volume keeps one neighbour, so the tied second neighbour must receive nothing"
    );
}

/// A hashed multiple of 1/8 between 0 and 1 for each `index`.
fn hashed_eighth(index: u64) -> f32 {
    let mut hash = index.wrapping_add(0x9E37_79B9_7F4A_7C15);
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^= hash >> 31;

    (hash % 9) as f32 / 8.0
}

/// Refills the ring with a hashed eighth per pixel and channel.
///
/// Every difference, square and sum the f16 search makes on such content is exact, so it scores
/// each candidate exactly as the f32 search does.
fn fill_with_hashed_eighths(setup: &mut Setup) {
    for (index, value) in setup.ring.iter_mut().enumerate() {
        *value = hashed_eighth(index as u64);
    }
}

/// [cross_frame_setup] in `channel_mode`, its ring filled by [fill_with_hashed_eighths].
fn exact_cross_frame_setup(channel_mode: ChannelMode) -> Setup {
    let mut setup = cross_frame_setup(64, 64, 2);
    let channels = channel_mode.count() as usize;
    let frames = setup.frames() as usize;
    setup.ring = vec![0.0f32; setup.pixels() * frames * channels];
    setup.channel_mode = channel_mode;
    fill_with_hashed_eighths(&mut setup);

    setup
}

/// Asserts the f16 search aggregates exactly what the f32 search does on `setup`.
fn assert_f16_search_agrees(label: &str, mut setup: Setup) {
    let f32_search = run_fused(&setup);

    setup.f16_search = true;
    let f16_search = run_fused(&setup);

    assert_eq!(
        f16_search.group_weight, f32_search.group_weight,
        "{label}: the two searches retired different groups"
    );
    assert_eq!(
        f16_search.wsum, f32_search.wsum,
        "{label}: the two searches scattered different weights"
    );
    assert_eq!(
        f16_search.accum, f32_search.accum,
        "{label}: the two searches scattered different values"
    );
    assert!(
        f32_search.group_weight.iter().any(|weight| *weight > 0.0),
        "{label}: nothing aggregated, so agreeing proves nothing"
    );
}

#[test]
fn the_f16_search_matches_the_f32_search_on_f16_exact_content() {
    for channel_mode in [ChannelMode::Luma, ChannelMode::Chroma] {
        let setup = exact_cross_frame_setup(channel_mode);
        assert_f16_search_agrees(&format!("{channel_mode:?} cross frame"), setup);
    }
}

#[test]
fn the_f16_search_still_picks_a_planted_exact_twin() {
    let mut setup = three_frame_ring_with_a_planted_match(64, 64);
    let frame_len = setup.pixels() as u64;
    let frame: Vec<f32> = (0..frame_len).map(hashed_eighth).collect();
    setup.ring = frame.repeat(3);

    assert_f16_search_agrees("planted twin", setup);
}

fn accum_mean(accum: &[i32]) -> f64 {
    let total: f64 = accum.iter().map(|&value| f64::from(value)).sum();
    total / accum.len() as f64
}

#[test]
fn the_f16_search_stays_close_to_the_f32_search_on_unrounded_content() {
    let mut setup = cross_frame_setup(64, 64, 2);
    let f32_search = run_fused(&setup);

    setup.f16_search = true;
    let f16_search = run_fused(&setup);

    let f32_weight: i64 = f32_search.wsum.iter().map(|&weight| i64::from(weight)).sum();
    let f16_weight: i64 = f16_search.wsum.iter().map(|&weight| i64::from(weight)).sum();
    let weight_gap = (f16_weight - f32_weight).abs() as f64 / f32_weight as f64;

    let f32_mean = accum_mean(&f32_search.accum);
    let f16_mean = accum_mean(&f16_search.accum);
    let accum_gap = (f16_mean - f32_mean).abs() / f32_mean.abs();

    eprintln!("f16 vs f32: wsum total gap {weight_gap:.3e}, accum mean gap {accum_gap:.3e}");
    assert!(weight_gap < 0.01, "the wsum totals differ by {weight_gap}");
    assert!(accum_gap < 1.0e-3, "the accum means differ by {accum_gap}");
}
