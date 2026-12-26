use av_denoise::{DenoisingMode, Nl4dOptions, Preset, StabilizeStrength, nlmeans_temporal_radius_for};
use av_denoise_vs::params::{AlgorithmKind, RawParams, plane_options_from};

#[test]
fn nl4d_resolves_the_library_defaults() {
    let raw = RawParams {
        preset: Some("base".to_string()),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap();
    let defaults = Nl4dOptions::default();

    assert_eq!(
        opts.mode,
        DenoisingMode::Temporal {
            radius: defaults.temporal_radius
        }
    );

    match opts.algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert_eq!(nl4d.spatial_radius, defaults.spatial_radius),
        other => panic!("expected Nl4d algorithm, got {other:?}"),
    }
}

#[test]
fn nl4d_rejects_presets_other_than_base() {
    for name in ["veryfast", "fast", "slow", "veryslow"] {
        let raw = RawParams {
            preset: Some(name.to_string()),
            ..RawParams::default()
        };
        let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
            .unwrap_err()
            .to_string();

        assert!(err.contains("only runs the base preset"), "{name}: got {err}");
    }
}

#[test]
fn unset_preset_defaults_to_base() {
    let raw = RawParams::default();
    let opts = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();
    let base_temporal_radius = nlmeans_temporal_radius_for(Preset::Base);

    assert_eq!(
        opts.mode,
        DenoisingMode::Temporal {
            radius: base_temporal_radius
        }
    );
}

#[test]
fn unrecognised_preset_errors_clearly() {
    let raw = RawParams {
        preset: Some("turbo".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert!(err.contains("turbo"), "got {err}");
}

#[test]
fn explicit_temporal_radius_overrides_the_preset() {
    let raw = RawParams {
        preset: Some("veryslow".to_string()),
        temporal_radius: Some(3),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();

    assert_eq!(opts.mode, DenoisingMode::Temporal { radius: 3 });
}

#[test]
fn lambda_ht_scale_reaches_nl4d_options() {
    let raw = RawParams {
        lambda_ht_scale: Some(1.15),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap();

    match opts.algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => {
            assert!((nl4d.lambda_ht_scale - 1.15).abs() < 1e-6)
        },
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn shared_lambda_ht_reaches_nl4d_options() {
    let raw = RawParams {
        lambda_ht: Some(4.6),
        ..RawParams::default()
    };
    let opts = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap();

    match opts.algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert_eq!(nl4d.lambda_ht, Some(4.6)),
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn spatial_radius_overrides_the_default() {
    let from_preset = {
        let raw = RawParams {
            preset: Some("base".into()),
            ..RawParams::default()
        };
        let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

        match algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => nl4d.spatial_radius,
            other => panic!("expected Nl4d, got {other:?}"),
        }
    };

    let raw = RawParams {
        preset: Some("base".into()),
        spatial_radius: Some((from_preset + 1) as i64),
        ..RawParams::default()
    };
    let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

    match algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert_eq!(nl4d.spatial_radius, from_preset + 1),
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn frame_spectrum_defaults_to_on() {
    let raw = RawParams::default();
    let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

    match algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert!(nl4d.frame_spectrum),
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn frame_spectrum_false_turns_it_off() {
    let raw = RawParams {
        frame_spectrum: Some(false),
        ..RawParams::default()
    };
    let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

    match algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert!(!nl4d.frame_spectrum),
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn frame_spectrum_is_rejected_for_nlmeans() {
    let raw = RawParams {
        frame_spectrum: Some(true),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert!(err.contains("frame_spectrum"), "got {err}");
}

#[test]
fn pooled_threshold_defaults_to_on() {
    let raw = RawParams::default();
    let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

    match algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert!(nl4d.pooled_threshold),
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn pooled_threshold_false_turns_it_off() {
    let raw = RawParams {
        pooled_threshold: Some(false),
        ..RawParams::default()
    };
    let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

    match algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert!(!nl4d.pooled_threshold),
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn pooled_threshold_is_rejected_for_nlmeans() {
    let raw = RawParams {
        pooled_threshold: Some(true),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert!(err.contains("pooled_threshold"), "got {err}");
}

#[test]
fn the_four_nl4d_dials_are_rejected_for_nlmeans() {
    let cases = [
        (
            "lambda_ht_scale",
            RawParams {
                lambda_ht_scale: Some(1.1),
                ..RawParams::default()
            },
        ),
        (
            "lambda_ht",
            RawParams {
                lambda_ht: Some(4.6),
                ..RawParams::default()
            },
        ),
        (
            "spatial_radius",
            RawParams {
                spatial_radius: Some(3),
                ..RawParams::default()
            },
        ),
    ];
    for (name, raw) in cases {
        let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
            .unwrap_err()
            .to_string();

        assert!(err.contains(name), "error should name {name}, got {err}");
    }
}

#[test]
fn a_negative_spatial_radius_is_rejected() {
    let raw = RawParams {
        spatial_radius: Some(-1),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();

    assert!(err.contains("spatial_radius"), "got {err}");
}

#[test]
fn tuning_defaults_to_auto_and_not_deterministic() {
    let raw = RawParams::default();

    let options = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap();

    assert_eq!(options.tuning, av_denoise::TuningMode::Auto);
    assert!(!options.deterministic);
}

#[test]
fn tune_and_deterministic_are_read() {
    let raw = RawParams {
        tune: Some("cached".to_string()),
        deterministic: Some(true),
        ..RawParams::default()
    };

    let options = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();

    assert_eq!(options.tuning, av_denoise::TuningMode::Cached);
    assert!(options.deterministic);
}

#[test]
fn an_unknown_tune_mode_is_rejected() {
    let raw = RawParams {
        tune: Some("sometimes".to_string()),
        ..RawParams::default()
    };

    let error = plane_options_from(&raw, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();

    assert!(error.contains("sometimes"), "got {error}");
}

// --- stabilize ---

#[test]
fn stabilize_defaults_to_none() {
    let cases = [
        RawParams::default(),
        RawParams {
            stabilize_strength: Some("off".to_string()),
            ..RawParams::default()
        },
        RawParams {
            stabilize_strength: Some("OFF".to_string()),
            ..RawParams::default()
        },
    ];

    for raw in cases {
        let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

        match algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => assert_eq!(nl4d.stabilize, None),
            other => panic!("expected Nl4d, got {other:?}"),
        }
    }
}

#[test]
fn stabilize_strength_parses_numeric_levels() {
    for level in 1..=10_u8 {
        let raw = RawParams {
            stabilize_strength: Some(level.to_string()),
            ..RawParams::default()
        };
        let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

        match algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => {
                assert_eq!(
                    nl4d.stabilize,
                    Some(StabilizeStrength::new(level).expect("valid level")),
                    "level={level}"
                );
            },
            other => panic!("expected Nl4d, got {other:?}"),
        }
    }
}

#[test]
fn stabilize_strength_parses_all_presets_case_insensitively() {
    let cases = [
        ("verylow", StabilizeStrength::VERY_LOW, 2_u8),
        ("VeryLow", StabilizeStrength::VERY_LOW, 2),
        ("low", StabilizeStrength::LOW, 4),
        ("LOW", StabilizeStrength::LOW, 4),
        ("medium", StabilizeStrength::MEDIUM, 6),
        ("Medium", StabilizeStrength::MEDIUM, 6),
        ("high", StabilizeStrength::HIGH, 8),
        ("HIGH", StabilizeStrength::HIGH, 8),
        ("veryhigh", StabilizeStrength::VERY_HIGH, 10),
        ("VeRyHiGh", StabilizeStrength::VERY_HIGH, 10),
    ];

    for (name, expected, level) in cases {
        let raw = RawParams {
            stabilize_strength: Some(name.to_string()),
            ..RawParams::default()
        };
        let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

        match algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => {
                assert_eq!(nl4d.stabilize, Some(expected), "strength={name}");
                assert_eq!(
                    nl4d.stabilize,
                    Some(StabilizeStrength::new(level).expect("valid level")),
                    "strength={name} numeric equivalence"
                );
            },
            other => panic!("expected Nl4d, got {other:?}"),
        }
    }
}

#[test]
fn stabilize_strength_rejects_invalid_values() {
    let invalid = [
        "0", "11", "-1", "+5", "05", "1.5", "", "   ", " 6 ", "extreme", "very_low", "very-low",
    ];

    for bad in invalid {
        let raw = RawParams {
            stabilize_strength: Some(bad.to_string()),
            ..RawParams::default()
        };
        let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
            .unwrap_err()
            .to_string();

        assert!(err.contains("stabilize_strength"), "bad={bad:?} got {err}");
        assert!(err.contains(bad), "bad={bad:?} got {err}");
        assert!(err.contains("off"), "bad={bad:?} got {err}");
        assert!(err.contains("1..=10"), "bad={bad:?} got {err}");
        for alias in ["verylow", "low", "medium", "high", "veryhigh"] {
            assert!(err.contains(alias), "bad={bad:?} missing {alias} in {err}");
        }
    }
}

#[test]
fn stabilize_strength_is_rejected_for_nlmeans_and_nlmeans_hq() {
    for value in ["medium", "6"] {
        let raw = RawParams {
            stabilize_strength: Some(value.to_string()),
            ..RawParams::default()
        };

        for kind in [AlgorithmKind::Nlmeans, AlgorithmKind::NlmeansHq] {
            let err = plane_options_from(&raw, kind).unwrap_err().to_string();

            assert!(
                err.contains("stabilize_strength"),
                "{kind:?} value={value}: error should name stabilize_strength, got {err}"
            );
        }
    }
}
