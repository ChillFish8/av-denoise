use av_denoise::{
    DenoisingMode,
    PrefilterMode,
    Preset,
    nlmeans_search_radius_for,
    nlmeans_temporal_radius_for,
};
use av_denoise_vs::params::{AlgorithmKind, RawParams, plane_options_from};

#[test]
fn strength_is_rejected_for_nl4d() {
    let raw = RawParams {
        strength: Some(0.5),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();

    assert!(err.to_lowercase().contains("strength"), "got {err}");
    assert!(
        err.to_lowercase().contains("nl4d"),
        "error should name the algorithm, got {err}"
    );
}

#[test]
fn luma_strength_is_rejected_for_chroma_mode() {
    let raw = RawParams {
        channel_mode: Some("chroma".to_string()),
        luma_strength: Some(0.5),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert!(err.contains("luma_strength"), "got {err}");
    assert!(err.contains("chroma"), "error should name the mode, got {err}");
}

#[test]
fn chroma_strength_is_rejected_for_luma_mode() {
    let raw = RawParams {
        channel_mode: Some("luma".to_string()),
        chroma_strength: Some(0.5),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert!(err.contains("chroma_strength"), "got {err}");
}

#[test]
fn per_plane_strength_for_a_denoised_plane_is_accepted() {
    let chroma = RawParams {
        channel_mode: Some("chroma".to_string()),
        chroma_strength: Some(0.5),
        ..RawParams::default()
    };
    let luma = RawParams {
        channel_mode: Some("luma".to_string()),
        luma_strength: Some(0.5),
        ..RawParams::default()
    };

    assert!(plane_options_from(&chroma, AlgorithmKind::Nlmeans).is_ok());
    assert!(plane_options_from(&luma, AlgorithmKind::Nlmeans).is_ok());
}

#[test]
fn luma_lambda_ht_is_rejected_for_nlmeans() {
    let raw = RawParams {
        luma_lambda_ht: Some(1.2),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert!(err.to_lowercase().contains("lambda_ht"), "got {err}");
    assert!(
        err.to_lowercase().contains("nlmeans"),
        "error should name the algorithm, got {err}"
    );
}

#[test]
fn patch_radius_is_rejected_for_nl4d() {
    let raw = RawParams {
        patch_radius: Some(3),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();

    assert!(err.to_lowercase().contains("patch_radius"), "got {err}");
    assert!(
        err.to_lowercase().contains("nl4d"),
        "error should name the algorithm, got {err}"
    );
}

#[test]
fn search_radius_is_rejected_for_nl4d() {
    let raw = RawParams {
        search_radius: Some(3),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();

    assert!(err.to_lowercase().contains("search_radius"), "got {err}");
    assert!(
        err.to_lowercase().contains("nl4d"),
        "error should name the algorithm, got {err}"
    );
}

#[test]
fn per_plane_overrides_reach_plane_options() {
    let raw = RawParams {
        luma_strength: Some(0.6),
        chroma_strength: Some(0.3),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();

    assert_eq!(opts.luma_strength, Some(0.6));
    assert_eq!(opts.chroma_strength, Some(0.3));
}

#[test]
fn sigma_reaches_nl4d_options() {
    let raw = RawParams {
        sigma: Some(6.0),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap();

    match opts.algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => {
            assert_eq!(nl4d.sigma, Some((6.0_f64 / 255.0) as f32));
        },
        other => panic!("expected Nl4d algorithm, got {other:?}"),
    }
}

#[test]
fn sigma_reaches_hq_sigma_override_on_nlmeans_hq() {
    let raw = RawParams {
        sigma: Some(6.0),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::NlmeansHq).unwrap();

    match opts.algorithm {
        av_denoise::Algorithm::NlmeansHq(hq) => {
            assert_eq!(hq.hq.sigma_override, Some((6.0_f64 / 255.0) as f32));
        },
        other => panic!("expected NlmeansHq algorithm, got {other:?}"),
    }
}

#[test]
fn sigma_out_of_range_or_non_finite_is_rejected_for_nlmeans_hq_and_nl4d() {
    let invalid = [
        0.0,
        -0.0,
        -1.0,
        1e-50,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        255.0 + 1e-12,
        255.1,
        300.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    for kind in [AlgorithmKind::NlmeansHq, AlgorithmKind::Nl4d] {
        for bad in invalid {
            let raw = RawParams {
                sigma: Some(bad),
                ..RawParams::default()
            };
            let err = plane_options_from(&raw, kind)
                .expect_err("out-of-range or non-finite sigma should be rejected")
                .to_string();

            assert!(
                err.contains("sigma") && err.contains("8-bit units"),
                "kind={kind:?} sigma={bad}: expected clear error mentioning sigma and 8-bit units, got {err}"
            );
        }
    }
}

#[test]
fn sigma_boundary_255_is_accepted_and_normalizes_to_one() {
    for kind in [AlgorithmKind::NlmeansHq, AlgorithmKind::Nl4d] {
        let raw = RawParams {
            sigma: Some(255.0),
            ..RawParams::default()
        };
        let opts = plane_options_from(&raw, kind).expect("sigma=255.0 should be accepted");

        match (kind, opts.algorithm) {
            (AlgorithmKind::NlmeansHq, av_denoise::Algorithm::NlmeansHq(hq)) => {
                assert_eq!(hq.hq.sigma_override, Some(1.0_f32));
            },
            (AlgorithmKind::Nl4d, av_denoise::Algorithm::Nl4d(nl4d)) => {
                assert_eq!(nl4d.sigma, Some(1.0_f32));
            },
            (_, other) => panic!("unexpected algorithm for {kind:?}: {other:?}"),
        }
    }
}

#[test]
fn nlmeans_hq_produces_the_hq_algorithm() {
    let raw = RawParams {
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::NlmeansHq).unwrap();

    assert!(
        matches!(opts.algorithm, av_denoise::Algorithm::NlmeansHq(_)),
        "got {:?}",
        opts.algorithm
    );
}

#[test]
fn nlmeans_produces_the_plain_algorithm() {
    let raw = RawParams::default();
    let opts = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();

    assert!(
        matches!(opts.algorithm, av_denoise::Algorithm::Nlmeans(_)),
        "got {:?}",
        opts.algorithm
    );
}

#[test]
fn nlmeans_default_temporal_radius_is_two() {
    let raw = RawParams::default();
    let opts = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();

    assert_eq!(opts.mode, DenoisingMode::Temporal { radius: 2 });
}

#[test]
fn nlmeans_explicit_zero_temporal_radius_stays_spacial() {
    let raw = RawParams {
        temporal_radius: Some(0),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();

    assert_eq!(opts.mode, DenoisingMode::Spacial);
}

// --- sigma_scale ---

#[test]
fn sigma_scale_reaches_hq_params_on_nlmeans_hq() {
    let raw = RawParams {
        sigma_scale: Some(1.5),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::NlmeansHq).unwrap();

    match opts.algorithm {
        av_denoise::Algorithm::NlmeansHq(hq) => {
            assert!((hq.hq.sigma_scale - 1.5).abs() < f32::EPSILON);
        },
        other => panic!("expected NlmeansHq algorithm, got {other:?}"),
    }
}

#[test]
fn sigma_scale_reaches_nl4d_options() {
    let raw = RawParams {
        sigma_scale: Some(1.5),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap();

    match opts.algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => {
            assert!((nl4d.sigma_scale - 1.5).abs() < f32::EPSILON);
        },
        other => panic!("expected Nl4d algorithm, got {other:?}"),
    }
}

// --- per-plane scales ---

#[test]
fn per_plane_scales_reach_nl4d_plane_options() {
    let raw = RawParams {
        sigma_scale: Some(1.1),
        luma_sigma_scale: Some(1.3),
        chroma_sigma_scale: Some(0.9),
        luma_lambda_ht_scale: Some(1.2),
        chroma_lambda_ht_scale: Some(0.8),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap();

    assert_eq!(opts.luma_sigma_scale, Some(1.3));
    assert_eq!(opts.chroma_sigma_scale, Some(0.9));
    assert_eq!(opts.luma_lambda_ht_scale, Some(1.2));
    assert_eq!(opts.chroma_lambda_ht_scale, Some(0.8));
    match opts.algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert_eq!(nl4d.sigma_scale, 1.1),
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn per_plane_sigma_scales_reach_hq_plane_options() {
    let raw = RawParams {
        luma_sigma_scale: Some(1.3),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::NlmeansHq).unwrap();

    assert_eq!(opts.luma_sigma_scale, Some(1.3));
    assert_eq!(opts.chroma_sigma_scale, None);
}

#[test]
fn per_plane_lambda_ht_scales_are_rejected_for_nlmeans() {
    let raw = RawParams {
        luma_lambda_ht_scale: Some(1.2),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::NlmeansHq)
        .unwrap_err()
        .to_string();

    assert!(err.contains("luma_lambda_ht_scale"), "got {err}");
    assert!(
        err.contains("NLMeansHQ"),
        "error should name the algorithm, got {err}"
    );
}

#[test]
fn per_plane_scales_for_a_plane_that_is_not_denoised_are_rejected() {
    let luma_only = RawParams {
        channel_mode: Some("luma".to_string()),
        chroma_lambda_ht_scale: Some(1.2),
        ..RawParams::default()
    };
    let chroma_only = RawParams {
        channel_mode: Some("chroma".to_string()),
        luma_sigma_scale: Some(1.2),
        ..RawParams::default()
    };

    let luma_err = plane_options_from(&luma_only, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();
    let chroma_err = plane_options_from(&chroma_only, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();

    assert!(luma_err.contains("chroma_lambda_ht_scale"), "got {luma_err}");
    assert!(chroma_err.contains("luma_sigma_scale"), "got {chroma_err}");
}

// --- prefilter ---

#[test]
fn prefilter_none_and_empty_parse() {
    for raw_prefilter in ["none", ""] {
        let raw = RawParams {
            prefilter: Some(raw_prefilter.to_string()),
            ..RawParams::default()
        };
        let opts = plane_options_from(&raw, AlgorithmKind::NlmeansHq).unwrap();

        match opts.algorithm {
            av_denoise::Algorithm::NlmeansHq(hq) => {
                assert!(matches!(hq.nlm.prefilter, PrefilterMode::None));
            },
            other => panic!("expected NlmeansHq algorithm, got {other:?}"),
        }
    }
}

#[test]
fn prefilter_bilateral_parses() {
    let raw = RawParams {
        prefilter: Some("bilateral:3.0,0.02".to_string()),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::NlmeansHq).unwrap();

    match opts.algorithm {
        av_denoise::Algorithm::NlmeansHq(hq) => match hq.nlm.prefilter {
            PrefilterMode::Bilateral { sigma_s, sigma_r } => {
                assert!((sigma_s - 3.0).abs() < f32::EPSILON);
                assert!((sigma_r - 0.02).abs() < f32::EPSILON);
            },
            other => panic!("expected Bilateral, got {other:?}"),
        },
        other => panic!("expected NlmeansHq algorithm, got {other:?}"),
    }
}

#[test]
fn prefilter_nlm_variants_parse() {
    let raw = RawParams {
        prefilter: Some("nlm:0.8".to_string()),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::NlmeansHq).unwrap();

    match opts.algorithm {
        av_denoise::Algorithm::NlmeansHq(hq) => match hq.nlm.prefilter {
            PrefilterMode::NlmSpatial { strength_scale } => {
                assert!((strength_scale - 0.8).abs() < f32::EPSILON);
            },
            other => panic!("expected NlmSpatial, got {other:?}"),
        },
        other => panic!("expected NlmeansHq algorithm, got {other:?}"),
    }
}

#[test]
fn prefilter_unknown_string_errors_clearly() {
    let raw = RawParams {
        prefilter: Some("garbage".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert!(err.to_lowercase().contains("prefilter"), "got {err}");
}

#[test]
fn prefilter_external_cannot_be_produced() {
    let raw = RawParams {
        prefilter: Some("external".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert!(
        err.to_lowercase().contains("prefilter"),
        "'external' has no string form, so it should fail as an unknown prefilter, got {err}"
    );
}

#[test]
fn prefilter_is_rejected_for_nl4d() {
    let raw = RawParams {
        prefilter: Some("none".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();

    assert!(err.to_lowercase().contains("prefilter"), "got {err}");
    assert!(err.to_lowercase().contains("nl4d"), "got {err}");
}

// --- preset ---

#[test]
fn preset_resolves_the_same_dials_as_core_for_both_nlmeans_filters() {
    for kind in [AlgorithmKind::Nlmeans, AlgorithmKind::NlmeansHq] {
        for name in ["veryfast", "fast", "base", "slow", "veryslow"] {
            let preset: Preset = name.parse().unwrap();
            let raw = RawParams {
                preset: Some(name.to_string()),
                ..RawParams::default()
            };
            let opts = plane_options_from(&raw, kind).unwrap();

            let want_temporal_radius = nlmeans_temporal_radius_for(preset);
            let want_search_radius = nlmeans_search_radius_for(preset);

            let want_mode = if want_temporal_radius == 0 {
                DenoisingMode::Spacial
            } else {
                DenoisingMode::Temporal {
                    radius: want_temporal_radius,
                }
            };

            assert_eq!(
                opts.mode, want_mode,
                "preset {name} resolved the wrong temporal radius"
            );

            let search_radius = match (kind, opts.algorithm) {
                (AlgorithmKind::Nlmeans, av_denoise::Algorithm::Nlmeans(nlm)) => nlm.tuning.search_radius,
                (AlgorithmKind::NlmeansHq, av_denoise::Algorithm::NlmeansHq(hq)) => {
                    hq.nlm.tuning.search_radius
                },
                (_, other) => panic!("preset {name} built the wrong algorithm, got {other:?}"),
            };

            assert_eq!(
                search_radius,
                Some(want_search_radius),
                "preset {name} resolved the wrong search radius"
            );
        }
    }
}
