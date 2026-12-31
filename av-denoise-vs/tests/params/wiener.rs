use av_denoise::{Algorithm, StabilizeStrength, WienerStrength};
use av_denoise_vs::params::{AlgorithmKind, RawParams, plane_options_from};

#[test]
fn wiener_defaults_to_none() {
    for wiener_strength in [None, Some("off".to_string()), Some("OFF".to_string())] {
        let raw = RawParams {
            wiener_strength,
            ..RawParams::default()
        };
        let options = plane_options_from(&raw, AlgorithmKind::Nl4d).expect("valid nl4d params");
        let Algorithm::Nl4d(nl4d) = options.algorithm else {
            panic!("expected Algorithm::Nl4d");
        };

        assert_eq!(nl4d.wiener, None, "default/off wiener_strength");
        assert_eq!(options.luma_wiener, None, "default luma_wiener");
        assert_eq!(options.chroma_wiener, None, "default chroma_wiener");
    }
}

#[test]
fn wiener_strength_parses_numeric_levels() {
    for level in WienerStrength::MIN..=WienerStrength::MAX {
        let raw = RawParams {
            wiener_strength: Some(level.to_string()),
            ..RawParams::default()
        };
        let options = plane_options_from(&raw, AlgorithmKind::Nl4d).expect("valid numeric level");
        let Algorithm::Nl4d(nl4d) = options.algorithm else {
            panic!("expected Algorithm::Nl4d");
        };

        assert_eq!(
            nl4d.wiener,
            Some(WienerStrength::new(level).expect("valid level")),
            "level {level}"
        );
    }
}

#[test]
fn wiener_strength_parses_all_presets_case_insensitively() {
    let cases = [
        ("verylow", WienerStrength::VERY_LOW, 2_u8),
        ("VeryLow", WienerStrength::VERY_LOW, 2),
        ("low", WienerStrength::LOW, 4),
        ("LOW", WienerStrength::LOW, 4),
        ("medium", WienerStrength::MEDIUM, 6),
        ("Medium", WienerStrength::MEDIUM, 6),
        ("high", WienerStrength::HIGH, 8),
        ("HIGH", WienerStrength::HIGH, 8),
        ("veryhigh", WienerStrength::VERY_HIGH, 10),
        ("VeRyHiGh", WienerStrength::VERY_HIGH, 10),
    ];

    for (token, expected, level) in cases {
        let raw = RawParams {
            wiener_strength: Some(token.to_string()),
            ..RawParams::default()
        };
        let options = plane_options_from(&raw, AlgorithmKind::Nl4d).expect("valid preset alias");
        let Algorithm::Nl4d(nl4d) = options.algorithm else {
            panic!("expected Algorithm::Nl4d");
        };

        assert_eq!(nl4d.wiener, Some(expected), "alias {token:?}");
        assert_eq!(
            nl4d.wiener.expect("some wiener").level(),
            level,
            "alias {token:?} numeric level"
        );
    }
}

#[test]
fn wiener_strength_rejects_invalid_values() {
    let invalid = [
        "0", "11", "-1", "+5", "05", "1.5", "", "   ", " 6 ", "extreme", "very_low", "very-low",
    ];

    for bad in invalid {
        let raw = RawParams {
            wiener_strength: Some(bad.to_string()),
            ..RawParams::default()
        };
        let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
            .expect_err("invalid wiener_strength must error")
            .to_string();

        assert!(err.contains("wiener_strength"), "bad={bad:?} err={err}");
        assert!(err.contains(bad), "bad={bad:?} err={err}");
        assert!(err.contains("off"), "bad={bad:?} err={err}");
        assert!(err.contains("1..=10"), "bad={bad:?} err={err}");
        for alias in ["verylow", "low", "medium", "high", "veryhigh"] {
            assert!(err.contains(alias), "bad={bad:?} missing {alias} in {err}");
        }
    }
}

#[test]
fn wiener_params_rejected_for_nlmeans_and_nlmeans_hq() {
    let cases: [(&str, RawParams); 3] = [
        (
            "wiener_strength",
            RawParams {
                wiener_strength: Some("medium".to_string()),
                ..RawParams::default()
            },
        ),
        (
            "luma_wiener_strength",
            RawParams {
                luma_wiener_strength: Some("6".to_string()),
                ..RawParams::default()
            },
        ),
        (
            "chroma_wiener_strength",
            RawParams {
                chroma_wiener_strength: Some("off".to_string()),
                ..RawParams::default()
            },
        ),
    ];

    for kind in [AlgorithmKind::Nlmeans, AlgorithmKind::NlmeansHq] {
        for (name, raw) in &cases {
            let err = plane_options_from(raw, kind)
                .expect_err("wiener param must fail on NLM")
                .to_string();
            assert!(err.contains(name), "kind={kind:?} name={name} err={err}");
        }
    }
}

#[test]
fn per_plane_wiener_params_parse_override_force_off_and_reject_invalid() {
    let force_off_raw = RawParams {
        wiener_strength: Some("8".to_string()),
        luma_wiener_strength: Some("off".to_string()),
        ..RawParams::default()
    };
    let force_off = plane_options_from(&force_off_raw, AlgorithmKind::Nl4d).expect("valid force-off");
    let Algorithm::Nl4d(force_off_nl4d) = force_off.algorithm else {
        panic!("expected Algorithm::Nl4d");
    };
    assert_eq!(force_off_nl4d.wiener, Some(WienerStrength::HIGH));
    assert_eq!(force_off.luma_wiener, Some(None));
    assert_eq!(force_off.chroma_wiener, None);

    let overrides_raw = RawParams {
        luma_wiener_strength: Some("verylow".to_string()),
        chroma_wiener_strength: Some("10".to_string()),
        ..RawParams::default()
    };
    let overrides = plane_options_from(&overrides_raw, AlgorithmKind::Nl4d).expect("valid overrides");
    assert_eq!(overrides.luma_wiener, Some(Some(WienerStrength::VERY_LOW)));
    assert_eq!(overrides.chroma_wiener, Some(Some(WienerStrength::VERY_HIGH)));

    let bad_luma = RawParams {
        luma_wiener_strength: Some("11".to_string()),
        ..RawParams::default()
    };
    assert!(
        plane_options_from(&bad_luma, AlgorithmKind::Nl4d).is_err(),
        "invalid luma_wiener_strength must fail"
    );

    let bad_chroma = RawParams {
        chroma_wiener_strength: Some("0".to_string()),
        ..RawParams::default()
    };
    assert!(
        plane_options_from(&bad_chroma, AlgorithmKind::Nl4d).is_err(),
        "invalid chroma_wiener_strength must fail"
    );

    let combined_raw = RawParams {
        wiener_strength: Some("medium".to_string()),
        stabilize_strength: Some("high".to_string()),
        avds: Some("out.avds".to_string()),
        ..RawParams::default()
    };
    let combined = plane_options_from(&combined_raw, AlgorithmKind::Nl4d).expect("valid combined");
    let Algorithm::Nl4d(combined_nl4d) = combined.algorithm else {
        panic!("expected Algorithm::Nl4d");
    };
    assert_eq!(combined_nl4d.wiener, Some(WienerStrength::MEDIUM));
    assert_eq!(combined_nl4d.stabilize, Some(StabilizeStrength::HIGH));
    assert!(combined_nl4d.grain_data, "avds must enable grain_data");
}

#[test]
fn per_plane_wiener_params_rejected_for_unused_channel_mode() {
    for value in ["off", "6"] {
        let chroma_mode_raw = RawParams {
            channel_mode: Some("chroma".to_string()),
            luma_wiener_strength: Some(value.to_string()),
            ..RawParams::default()
        };
        let err = plane_options_from(&chroma_mode_raw, AlgorithmKind::Nl4d)
            .expect_err("luma_wiener_strength must fail on chroma mode")
            .to_string();
        assert!(err.contains("luma_wiener_strength"), "value={value} err={err}");

        let luma_mode_raw = RawParams {
            channel_mode: Some("luma".to_string()),
            chroma_wiener_strength: Some(value.to_string()),
            ..RawParams::default()
        };
        let err = plane_options_from(&luma_mode_raw, AlgorithmKind::Nl4d)
            .expect_err("chroma_wiener_strength must fail on luma mode")
            .to_string();
        assert!(err.contains("chroma_wiener_strength"), "value={value} err={err}");
    }
}

#[test]
fn wiener_strength_does_not_satisfy_stabilize_smoothing() {
    let raw = RawParams {
        wiener_strength: Some("medium".to_string()),
        stabilize_smoothing: Some("5".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
        .expect_err("stabilize_smoothing without stabilize_strength must fail")
        .to_string();

    assert!(err.contains("stabilize_smoothing"), "err={err}");
    assert!(err.contains("stabilize_strength"), "err={err}");
}
