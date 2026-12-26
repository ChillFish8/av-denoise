use av_denoise::GrainMode;

use super::harness::{
    CH,
    CW,
    HEIGHT,
    Rng,
    WIDTH,
    ar1_2d_field,
    flat_plate,
    held_sequence,
    median,
    quantize_planes,
    rel_err,
    run_scene,
    temporal_ar1_sequence,
};

fn build_clip_from_seq(seq: &[Vec<f64>], sigma: f64) -> Vec<av_denoise::Planes> {
    let base_y = flat_plate(WIDTH, HEIGHT, 128.0);
    let base_c = flat_plate(CW, CH, 128.0);
    seq.iter()
        .map(|g| {
            let y: Vec<f64> = base_y.iter().zip(g).map(|(&b, &n)| b + sigma * n).collect();
            quantize_planes(&y, &base_c, &base_c, false)
        })
        .collect()
}

#[test]
fn fresh_and_temporally_correlated_grain_report_persistence_and_tables() {
    let sigma = 12.0;

    // Fresh (rho_t = 0.0)
    let mut rng_fresh = Rng::new(501);
    let fresh_seq = temporal_ar1_sequence(32, WIDTH, HEIGHT, 0.0, 0.0, &mut rng_fresh);
    let fresh = run_scene(&build_clip_from_seq(&fresh_seq, sigma), false);
    let p1_fresh = fresh.settled_persistence(4, 0);
    assert!(p1_fresh < 0.05, "fresh p1={p1_fresh:.3} >= 0.05");
    assert_eq!(fresh.dominant_mode(), GrainMode::Fresh);
    assert!(!fresh.entries.is_empty());

    // Temporally correlated rho_t = 0.50 -> p1 in 0.35..=0.65, Fresh
    let mut rng_mid = Rng::new(502);
    let mid_seq = temporal_ar1_sequence(32, WIDTH, HEIGHT, 0.0, 0.50, &mut rng_mid);
    let mid = run_scene(&build_clip_from_seq(&mid_seq, sigma), false);
    let p1_mid = mid.settled_persistence(4, 0);
    assert!(
        (0.35..=0.65).contains(&p1_mid),
        "rho_t=0.50 p1={p1_mid:.3} outside 0.35..=0.65"
    );
    assert_eq!(mid.dominant_mode(), GrainMode::Fresh);
    assert!(!mid.entries.is_empty(), "rho_t=0.50 must emit table");

    // Temporally correlated rho_t = 0.95 -> p1 >= 0.80, Frozen
    let mut rng_hi = Rng::new(503);
    let hi_seq = temporal_ar1_sequence(36, WIDTH, HEIGHT, 0.0, 0.95, &mut rng_hi);
    let hi = run_scene(&build_clip_from_seq(&hi_seq, sigma), false);
    let p1_hi = hi.settled_persistence(4, 0);
    assert!(
        p1_hi >= 0.80,
        "rho_t=0.95 p1={p1_hi:.3} < 0.80, rows={:?}",
        &hi.rows[8..12]
    );
    assert_eq!(hi.dominant_mode(), GrainMode::Frozen);
    assert!(!hi.entries.is_empty(), "rho_t=0.95 must emit table");
}

#[test]
fn held_on_twos_and_threes_recover_sigma_and_persistence() {
    let sigma = 12.0;

    // Held on 2s: p1 in 0.40..=0.60, |err| <= 6%, Fresh
    let mut rng2 = Rng::new(511);
    let seq2 = held_sequence(36, WIDTH, HEIGHT, 0.0, 2, &mut rng2);
    let res2 = run_scene(&build_clip_from_seq(&seq2, sigma), false);
    let est2 = res2.settled_luma_sigma(6);
    let p1_2 = res2.settled_persistence(4, 0);
    assert!(
        rel_err(est2, sigma).abs() <= 0.06,
        "held-2s est={est2:.3} truth={sigma}"
    );
    assert!(
        (0.40..=0.60).contains(&p1_2),
        "held-2s p1={p1_2:.3} outside 0.40..=0.60"
    );
    assert_eq!(res2.dominant_mode(), GrainMode::Fresh);

    // Held on 3s: p1 in 0.55..=0.78, p3 < 0.08, |err| <= 6%, Fresh
    let mut rng3 = Rng::new(512);
    let seq3 = held_sequence(36, WIDTH, HEIGHT, 0.0, 3, &mut rng3);
    let res3 = run_scene(&build_clip_from_seq(&seq3, sigma), false);
    let est3 = res3.settled_luma_sigma(6);
    let p1_3 = res3.settled_persistence(4, 0);
    let p3_3 = res3.settled_persistence(4, 2);
    assert!(
        rel_err(est3, sigma).abs() <= 0.06,
        "held-3s est={est3:.3} truth={sigma}"
    );
    assert!(
        (0.55..=0.78).contains(&p1_3),
        "held-3s p1={p1_3:.3} outside 0.55..=0.78"
    );
    assert!(p3_3 < 0.08, "held-3s p3={p3_3:.3} >= 0.08");
    assert_eq!(res3.dominant_mode(), GrainMode::Fresh);
}

#[test]
fn static_frozen_recovers_full_sigma_frozen_mode_and_spatial_table() {
    let sigma = 12.0;
    let mut rng = Rng::new(521);
    let seq = temporal_ar1_sequence(36, WIDTH, HEIGHT, 0.0, 1.0, &mut rng);
    let res = run_scene(&build_clip_from_seq(&seq, sigma), false);
    let est = res.settled_luma_sigma(6);
    let p1 = res.settled_persistence(4, 0);
    let p8 = res.settled_persistence(8, 7);

    assert!(
        rel_err(est, sigma).abs() <= 0.05,
        "StaticFrozen est={est:.3} truth={sigma}"
    );
    assert!(p1 >= 0.90, "StaticFrozen p1={p1:.3} < 0.90");
    assert!(p8 >= 0.90, "StaticFrozen p8={p8:.3} < 0.90");
    assert_eq!(res.dominant_mode(), GrainMode::Frozen);
    assert!(!res.entries.is_empty(), "StaticFrozen must emit spatial AR table");
    assert!(res.entries[0].sy_active);
}

#[test]
fn hard_scene_cut_tracks_pre_and_post_cut_sigma() {
    let pre_frames = 20;
    let post_frames = 20;
    let pre_sigma = 4.0;
    let post_sigma = 22.0;
    let mut rng = Rng::new(531);
    let base_pre = super::harness::cel_plate(0.0, 0.0);
    let base_post = super::harness::richtex_plate(0.0, 0.0);
    let base_c = flat_plate(CW, CH, 128.0);

    let mut clip = Vec::with_capacity(pre_frames + post_frames);
    for idx in 0..(pre_frames + post_frames) {
        let (base, sigma) = if idx < pre_frames {
            (&base_pre, pre_sigma)
        } else {
            (&base_post, post_sigma)
        };
        let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
        let y: Vec<f64> = base.iter().zip(&g).map(|(&b, &n)| b + sigma * n).collect();
        clip.push(quantize_planes(&y, &base_c, &base_c, false));
    }

    let res = run_scene(&clip, false);
    let pre_cut = res.rows[pre_frames - 1].strength.unwrap_or(0.0);
    let post_cut_0 = res.rows[pre_frames].strength.unwrap_or(0.0);
    let post_settled = median(
        &res.rows[pre_frames + 4..]
            .iter()
            .map(|r| r.strength.unwrap_or(0.0))
            .collect::<Vec<_>>(),
    );

    assert!(
        rel_err(pre_cut, pre_sigma).abs() <= 0.05,
        "pre-cut t-1={pre_cut:.3} truth={pre_sigma}, window={:?}",
        res.rows[pre_frames - 3..pre_frames + 3]
            .iter()
            .map(|r| r.strength.unwrap_or(0.0))
            .collect::<Vec<_>>()
    );
    assert!(
        rel_err(post_cut_0, post_sigma).abs() <= 0.06,
        "post-cut t+0={post_cut_0:.3} truth={post_sigma}"
    );
    assert!(
        rel_err(post_settled, post_sigma).abs() <= 0.06,
        "post-cut settled={post_settled:.3} truth={post_sigma}"
    );
}
