use av_denoise::avds::PlanesMeasured;
use av_denoise::{
    ChannelIntent,
    ChromaLayout,
    ChromaSiting,
    DenoisingMode,
    Depth,
    FrameLayout,
    Nl4dOptions,
    Preset,
    StabilizeSmoothing,
    StabilizeStrength,
    Subsampling,
    nlmeans_temporal_radius_for,
};
use av_denoise_vs::params::{
    AlgorithmKind,
    RawParams,
    avds_meta_from_clip,
    chroma_siting_from_prop,
    plane_options_from,
};
use vapoursynth::prelude::Property;
use vapoursynth::video_info::Framerate;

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

// --- avds ---

#[test]
fn avds_enables_grain_data_on_nl4d_and_unset_leaves_it_false() {
    let unset = RawParams::default();
    let opts_unset = plane_options_from(&unset, AlgorithmKind::Nl4d).unwrap();
    match opts_unset.algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert!(!nl4d.grain_data),
        other => panic!("expected Nl4d, got {other:?}"),
    }

    let set = RawParams {
        avds: Some("out.avds".to_string()),
        ..RawParams::default()
    };
    let opts_set = plane_options_from(&set, AlgorithmKind::Nl4d).unwrap();
    match opts_set.algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => assert!(nl4d.grain_data),
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn avds_is_rejected_for_nlmeans_and_nlmeans_hq() {
    let raw = RawParams {
        avds: Some("out.avds".to_string()),
        ..RawParams::default()
    };

    for kind in [AlgorithmKind::Nlmeans, AlgorithmKind::NlmeansHq] {
        let err = plane_options_from(&raw, kind).unwrap_err().to_string();
        assert!(
            err.contains("avds"),
            "{kind:?}: error should name avds, got {err}"
        );
    }
}

#[test]
fn avds_is_rejected_with_chroma_channel_mode_and_accepted_with_luma_and_luma_chroma() {
    let chroma = RawParams {
        avds: Some("out.avds".to_string()),
        channel_mode: Some("chroma".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&chroma, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();
    assert!(err.contains("chroma"), "got {err}");

    for mode in ["luma", "luma,chroma"] {
        let raw = RawParams {
            avds: Some("out.avds".to_string()),
            channel_mode: Some(mode.to_string()),
            sigma: Some(6.0),
            stabilize_strength: Some("medium".to_string()),
            ..RawParams::default()
        };
        let opts = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap();
        match opts.algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => {
                assert!(nl4d.grain_data, "mode={mode}");
                assert_eq!(nl4d.sigma, Some((6.0_f64 / 255.0) as f32), "mode={mode}");
                assert_eq!(nl4d.stabilize, Some(StabilizeStrength::MEDIUM), "mode={mode}");
            },
            other => panic!("expected Nl4d, got {other:?}"),
        }
    }
}

#[test]
fn chroma_siting_from_prop_maps_vapoursynth_codes() {
    assert_eq!(chroma_siting_from_prop(Some(0)), ChromaSiting::Left);
    assert_eq!(chroma_siting_from_prop(Some(1)), ChromaSiting::Center);
    assert_eq!(chroma_siting_from_prop(Some(2)), ChromaSiting::TopLeft);
    for code in [Some(3), Some(4), Some(5), Some(-1), None] {
        assert_eq!(
            chroma_siting_from_prop(code),
            ChromaSiting::Unknown,
            "code={code:?}"
        );
    }
}

#[test]
fn avds_meta_from_clip_populates_fields_and_rejects_vfr() {
    let base_layout = FrameLayout {
        width: 1920,
        height: 1080,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Ten,
        chroma_siting: ChromaSiting::Left,
        full_range: false,
    };
    let fps = Property::Constant(Framerate {
        numerator: 24000,
        denominator: 1001,
    });

    let meta = avds_meta_from_clip(base_layout, ChannelIntent::LumaChroma, fps).unwrap();
    assert_eq!(
        meta.writer,
        format!("av-denoise-vs {}", env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(meta.frame_rate, (24000, 1001));
    assert_eq!(meta.width, 1920);
    assert_eq!(meta.height, 1080);
    assert_eq!(meta.bit_depth, Some(10));
    assert_eq!(meta.subsampling, ChromaLayout::Yuv420);
    assert_eq!(meta.chroma_siting, ChromaSiting::Left);
    assert_eq!(meta.frames, 0);
    assert_eq!(meta.planes_measured, PlanesMeasured::LumaChroma);

    let float_layout = FrameLayout {
        depth: Depth::Float,
        subsampling: Subsampling::Yuv444,
        ..base_layout
    };
    let luma_meta = avds_meta_from_clip(float_layout, ChannelIntent::Luma, fps).unwrap();
    assert_eq!(luma_meta.bit_depth, None);
    assert_eq!(luma_meta.subsampling, ChromaLayout::Yuv444);
    assert_eq!(luma_meta.planes_measured, PlanesMeasured::Luma);

    for (depth, expected) in [
        (Depth::Eight, Some(8)),
        (Depth::Ten, Some(10)),
        (Depth::Twelve, Some(12)),
        (Depth::Sixteen, Some(16)),
        (Depth::Float, None),
    ] {
        let layout = FrameLayout { depth, ..base_layout };
        let got = avds_meta_from_clip(layout, ChannelIntent::Luma, fps).unwrap();
        assert_eq!(got.bit_depth, expected, "depth={depth:?}");
    }

    let vfr_err = avds_meta_from_clip(base_layout, ChannelIntent::LumaChroma, Property::Variable)
        .unwrap_err()
        .to_string();
    assert!(vfr_err.contains("constant frame rate"), "got {vfr_err}");

    for bad_fps in [
        Framerate {
            numerator: 0,
            denominator: 1,
        },
        Framerate {
            numerator: 24,
            denominator: 0,
        },
    ] {
        let err = avds_meta_from_clip(
            base_layout,
            ChannelIntent::LumaChroma,
            Property::Constant(bad_fps),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("constant frame rate"), "got {err}");
    }

    let chroma_err = avds_meta_from_clip(base_layout, ChannelIntent::Chroma, fps)
        .unwrap_err()
        .to_string();
    assert!(chroma_err.contains("chroma"), "got {chroma_err}");
}

#[test]
fn stabilize_smoothing_defaults_to_off() {
    let cases = [
        RawParams::default(),
        RawParams {
            stabilize_smoothing: Some("0".to_string()),
            ..RawParams::default()
        },
        RawParams {
            stabilize_smoothing: Some("off".to_string()),
            ..RawParams::default()
        },
        RawParams {
            stabilize_smoothing: Some("OFF".to_string()),
            ..RawParams::default()
        },
        RawParams {
            stabilize_strength: Some("off".to_string()),
            stabilize_smoothing: Some("0".to_string()),
            ..RawParams::default()
        },
        RawParams {
            stabilize_strength: Some("off".to_string()),
            stabilize_smoothing: Some("off".to_string()),
            ..RawParams::default()
        },
    ];

    for raw in cases {
        let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

        match algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => {
                assert_eq!(nl4d.stabilize, None);
                assert_eq!(nl4d.stabilize_smoothing, StabilizeSmoothing::OFF);
            },
            other => panic!("expected Nl4d, got {other:?}"),
        }
    }
}

#[test]
fn stabilize_smoothing_parses_all_levels_and_aliases_with_strength() {
    for level in 0..=10_u8 {
        let raw = RawParams {
            stabilize_strength: Some("6".to_string()),
            stabilize_smoothing: Some(level.to_string()),
            ..RawParams::default()
        };
        let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

        match algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => {
                assert_eq!(
                    nl4d.stabilize_smoothing,
                    StabilizeSmoothing::new(level).expect("valid level"),
                    "level={level}"
                );
            },
            other => panic!("expected Nl4d, got {other:?}"),
        }
    }

    let aliases = [
        ("off", StabilizeSmoothing::OFF, 0_u8),
        ("OFF", StabilizeSmoothing::OFF, 0),
        ("verylow", StabilizeSmoothing::VERY_LOW, 2),
        ("VeryLow", StabilizeSmoothing::VERY_LOW, 2),
        ("low", StabilizeSmoothing::LOW, 4),
        ("LOW", StabilizeSmoothing::LOW, 4),
        ("medium", StabilizeSmoothing::MEDIUM, 6),
        ("Medium", StabilizeSmoothing::MEDIUM, 6),
        ("high", StabilizeSmoothing::HIGH, 8),
        ("HIGH", StabilizeSmoothing::HIGH, 8),
        ("veryhigh", StabilizeSmoothing::VERY_HIGH, 10),
        ("VeRyHiGh", StabilizeSmoothing::VERY_HIGH, 10),
    ];

    for (name, expected, level) in aliases {
        let raw = RawParams {
            stabilize_strength: Some("6".to_string()),
            stabilize_smoothing: Some(name.to_string()),
            ..RawParams::default()
        };
        let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

        match algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => {
                assert_eq!(nl4d.stabilize_smoothing, expected, "smoothing={name}");
                assert_eq!(
                    nl4d.stabilize_smoothing,
                    StabilizeSmoothing::new(level).expect("valid level"),
                    "smoothing={name} numeric equivalence"
                );
            },
            other => panic!("expected Nl4d, got {other:?}"),
        }
    }
}

#[test]
fn stabilize_smoothing_nonzero_rejected_without_strength_or_with_off() {
    for smoothing in ["1", "5", "10", "verylow", "medium", "veryhigh"] {
        for strength in [None, Some("off".to_string())] {
            let raw = RawParams {
                stabilize_strength: strength.clone(),
                stabilize_smoothing: Some(smoothing.to_string()),
                ..RawParams::default()
            };
            let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
                .unwrap_err()
                .to_string();

            assert!(
                err.contains("stabilize_smoothing") && err.contains("stabilize_strength"),
                "strength={strength:?} smoothing={smoothing}: got {err}"
            );
        }
    }
}

#[test]
fn stabilize_smoothing_rejects_invalid_values() {
    let invalid = [
        "-1", "+5", "05", "1.5", "11", "999", "", "   ", " 5 ", "extreme", "very_low", "very-low",
    ];

    for bad in invalid {
        let raw = RawParams {
            stabilize_strength: Some("6".to_string()),
            stabilize_smoothing: Some(bad.to_string()),
            ..RawParams::default()
        };
        let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
            .unwrap_err()
            .to_string();

        assert!(err.contains("stabilize_smoothing"), "bad={bad:?} got {err}");
        assert!(err.contains(bad), "bad={bad:?} got {err}");
        assert!(err.contains("off"), "bad={bad:?} got {err}");
        assert!(err.contains("0..=10"), "bad={bad:?} got {err}");
        for alias in ["verylow", "low", "medium", "high", "veryhigh"] {
            assert!(err.contains(alias), "bad={bad:?} missing {alias} in {err}");
        }
    }
}

#[test]
fn stabilize_smoothing_is_rejected_for_nlmeans_and_nlmeans_hq() {
    for value in ["0", "off", "medium", "5"] {
        let raw = RawParams {
            stabilize_smoothing: Some(value.to_string()),
            ..RawParams::default()
        };

        for kind in [AlgorithmKind::Nlmeans, AlgorithmKind::NlmeansHq] {
            let err = plane_options_from(&raw, kind).unwrap_err().to_string();

            assert!(
                err.contains("stabilize_smoothing"),
                "{kind:?} value={value}: error should name stabilize_smoothing, got {err}"
            );
        }
    }
}

#[test]
fn per_plane_stabilize_params_resolve_and_validate_truth_table() {
    let raw = RawParams {
        stabilize_strength: Some("8".to_string()),
        stabilize_smoothing: Some("5".to_string()),
        luma_stabilize_strength: Some("off".to_string()),
        ..RawParams::default()
    };
    let options = plane_options_from(&raw, AlgorithmKind::Nl4d).expect("luma off with shared smoothing");
    assert_eq!(options.luma_stabilize, Some(None));
    assert_eq!(options.chroma_stabilize, None);

    // Truth table row 11: shared stabilize_smoothing with luma-only strength must succeed.
    let row_11 = RawParams {
        luma_stabilize_strength: Some("8".to_string()),
        stabilize_smoothing: Some("5".to_string()),
        ..RawParams::default()
    };
    let options = plane_options_from(&row_11, AlgorithmKind::Nl4d)
        .expect("luma_stabilize_strength=8 with shared stabilize_smoothing=5 must succeed");
    assert_eq!(options.luma_stabilize, Some(Some(StabilizeStrength::HIGH)));

    let independent = RawParams {
        luma_stabilize_strength: Some("verylow".to_string()),
        chroma_stabilize_strength: Some("10".to_string()),
        luma_stabilize_smoothing: Some("off".to_string()),
        chroma_stabilize_smoothing: Some("medium".to_string()),
        ..RawParams::default()
    };
    let options = plane_options_from(&independent, AlgorithmKind::Nl4d).expect("independent overrides");
    assert_eq!(options.luma_stabilize, Some(Some(StabilizeStrength::VERY_LOW)));
    assert_eq!(options.chroma_stabilize, Some(Some(StabilizeStrength::VERY_HIGH)));
    assert_eq!(options.luma_stabilize_smoothing, Some(StabilizeSmoothing::OFF));
    assert_eq!(
        options.chroma_stabilize_smoothing,
        Some(StabilizeSmoothing::MEDIUM)
    );

    let dead_chroma = RawParams {
        chroma_stabilize_smoothing: Some("5".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&dead_chroma, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();
    assert!(err.contains("chroma_stabilize_smoothing"), "got {err}");

    let luma_off_with_smooth = RawParams {
        luma_stabilize_strength: Some("off".to_string()),
        luma_stabilize_smoothing: Some("low".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&luma_off_with_smooth, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();
    assert!(err.contains("luma_stabilize_smoothing"), "got {err}");

    let both_off_with_shared_smooth = RawParams {
        stabilize_strength: Some("8".to_string()),
        stabilize_smoothing: Some("5".to_string()),
        luma_stabilize_strength: Some("off".to_string()),
        chroma_stabilize_strength: Some("off".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&both_off_with_shared_smooth, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();
    assert!(err.contains("stabilize_smoothing"), "got {err}");

    let bad_strength = RawParams {
        luma_stabilize_strength: Some("11".to_string()),
        ..RawParams::default()
    };
    assert!(plane_options_from(&bad_strength, AlgorithmKind::Nl4d).is_err());

    let bad_smoothing = RawParams {
        chroma_stabilize_strength: Some("6".to_string()),
        chroma_stabilize_smoothing: Some("11".to_string()),
        ..RawParams::default()
    };
    assert!(plane_options_from(&bad_smoothing, AlgorithmKind::Nl4d).is_err());
}

#[test]
fn per_plane_stabilize_params_rejected_for_nlmeans_and_nlmeans_hq() {
    let cases = [
        (
            "luma_stabilize_strength",
            RawParams {
                luma_stabilize_strength: Some("off".to_string()),
                ..RawParams::default()
            },
        ),
        (
            "chroma_stabilize_strength",
            RawParams {
                chroma_stabilize_strength: Some("6".to_string()),
                ..RawParams::default()
            },
        ),
        (
            "luma_stabilize_smoothing",
            RawParams {
                luma_stabilize_smoothing: Some("0".to_string()),
                ..RawParams::default()
            },
        ),
        (
            "chroma_stabilize_smoothing",
            RawParams {
                chroma_stabilize_smoothing: Some("5".to_string()),
                ..RawParams::default()
            },
        ),
    ];

    for (name, raw) in cases {
        for kind in [AlgorithmKind::Nlmeans, AlgorithmKind::NlmeansHq] {
            let err = plane_options_from(&raw, kind).unwrap_err().to_string();
            assert!(err.contains(name), "{kind:?} {name}: got {err}");
        }
    }
}

#[test]
fn per_plane_stabilize_params_rejected_for_unused_channel_mode() {
    let chroma_mode_cases = [
        (
            "luma_stabilize_strength",
            RawParams {
                channel_mode: Some("chroma".to_string()),
                luma_stabilize_strength: Some("off".to_string()),
                ..RawParams::default()
            },
        ),
        (
            "luma_stabilize_smoothing",
            RawParams {
                channel_mode: Some("chroma".to_string()),
                luma_stabilize_smoothing: Some("0".to_string()),
                ..RawParams::default()
            },
        ),
    ];

    for (name, raw) in chroma_mode_cases {
        let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
            .unwrap_err()
            .to_string();
        assert!(err.contains(name), "chroma mode {name}: got {err}");
    }

    let luma_mode_cases = [
        (
            "chroma_stabilize_strength",
            RawParams {
                channel_mode: Some("luma".to_string()),
                chroma_stabilize_strength: Some("off".to_string()),
                ..RawParams::default()
            },
        ),
        (
            "chroma_stabilize_smoothing",
            RawParams {
                channel_mode: Some("luma".to_string()),
                chroma_stabilize_smoothing: Some("0".to_string()),
                ..RawParams::default()
            },
        ),
    ];

    for (name, raw) in luma_mode_cases {
        let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
            .unwrap_err()
            .to_string();
        assert!(err.contains(name), "luma mode {name}: got {err}");
    }
}
