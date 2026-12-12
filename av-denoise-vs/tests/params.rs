use av_denoise::{
    ChannelIntent,
    ChromaSiting,
    DenoisingMode,
    Depth,
    Nl4dOptions,
    PrefilterMode,
    Preset,
    StabiliseStrength,
    Subsampling,
    nlmeans_search_radius_for,
    nlmeans_temporal_radius_for,
};
use av_denoise_vs::params::{
    AlgorithmKind,
    RawFormat,
    RawParams,
    full_range_from_props,
    layout_from_format,
    plane_options_from,
};
use vapoursynth::format::{ColorFamily, SampleType};

fn test_format_yuv(subsampling_w: u8, subsampling_h: u8, bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Integer,
        bits_per_sample,
        subsampling_w,
        subsampling_h,
        color_family: ColorFamily::YUV,
    }
}

fn test_format_rgb(bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Integer,
        bits_per_sample,
        subsampling_w: 0,
        subsampling_h: 0,
        color_family: ColorFamily::RGB,
    }
}

fn test_format_yuv_float(subsampling_w: u8, subsampling_h: u8, bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Float,
        bits_per_sample,
        subsampling_w,
        subsampling_h,
        color_family: ColorFamily::YUV,
    }
}

fn test_format_gray_float(bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Float,
        bits_per_sample,
        subsampling_w: 0,
        subsampling_h: 0,
        color_family: ColorFamily::Gray,
    }
}

fn test_format_gray(bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Integer,
        bits_per_sample,
        subsampling_w: 0,
        subsampling_h: 0,
        color_family: ColorFamily::Gray,
    }
}

#[test]
fn channel_mode_yuv_is_unknown() {
    let raw = RawParams {
        channel_mode: Some("yuv".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert_eq!(
        err,
        "unknown channel_mode 'yuv', expected one of luma, chroma, lumachroma"
    );
}

#[test]
fn lumachroma_parses_to_luma_chroma() {
    let raw = RawParams {
        channel_mode: Some("lumachroma".to_string()),
        ..RawParams::default()
    };
    let options = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();

    assert_eq!(options.intent, ChannelIntent::LumaChroma);
}

#[test]
fn accepts_the_three_supported_subsamplings_at_eight_bit() {
    let cases = [
        (test_format_yuv(1, 1, 8), Subsampling::Yuv420),
        (test_format_yuv(1, 0, 8), Subsampling::Yuv422),
        (test_format_yuv(0, 0, 8), Subsampling::Yuv444),
    ];
    for (format, expected) in cases {
        let layout = layout_from_format(format, 160, 120).unwrap();

        assert_eq!(layout.subsampling, expected);
        assert_eq!(layout.depth, Depth::Eight);
        assert_eq!(layout.chroma_siting, ChromaSiting::Unknown);
        assert!(!layout.full_range);
    }
}

#[test]
fn the_range_props_set_full_range() {
    assert!(full_range_from_props(Some(1), None));
    assert!(!full_range_from_props(Some(0), None));
    assert!(full_range_from_props(None, Some(0)));
    assert!(!full_range_from_props(None, Some(1)));
    assert!(!full_range_from_props(None, None));
}

#[test]
fn the_range_prop_wins_over_the_colour_range_prop() {
    assert!(full_range_from_props(Some(1), Some(1)));
    assert!(!full_range_from_props(Some(0), Some(0)));
}

#[test]
fn accepts_sixteen_bit_integer_yuv() {
    let layout = layout_from_format(test_format_yuv(1, 1, 16), 160, 120).unwrap();
    assert_eq!(layout.depth.bits(), 16);
    assert_eq!(layout.luma_bytes(), 38400);
    assert_eq!(layout.chroma_bytes(), 9600);
}

#[test]
fn rejects_rgb_with_a_clear_message() {
    let format = test_format_rgb(8);
    let err = layout_from_format(format, 160, 120).unwrap_err().to_string();

    assert!(err.to_lowercase().contains("rgb"), "got {err}");
    assert!(
        err.to_lowercase().contains("yuv"),
        "error should say what to convert to, got {err}"
    );
}

#[test]
fn accepts_32_bit_float_yuv() {
    let cases = [
        (test_format_yuv_float(0, 0, 32), Subsampling::Yuv444),
        (test_format_yuv_float(1, 0, 32), Subsampling::Yuv422),
        (test_format_yuv_float(1, 1, 32), Subsampling::Yuv420),
    ];
    for (format, expected) in cases {
        let layout = layout_from_format(format, 160, 120).unwrap();

        assert_eq!(layout.subsampling, expected);
        assert_eq!(layout.depth, Depth::Float);
    }
}

#[test]
fn rejects_half_float_with_a_message_naming_32_bit() {
    let format = test_format_yuv_float(1, 1, 16);
    let err = layout_from_format(format, 160, 120).unwrap_err().to_string();

    assert!(err.contains("32-bit float"), "got {err}");
}

#[test]
fn rejects_gray_float_with_the_gray_message() {
    let format = test_format_gray_float(32);
    let err = layout_from_format(format, 160, 120).unwrap_err().to_string();

    assert!(err.to_lowercase().contains("gray"), "got {err}");
}

#[test]
fn rejects_gray_with_a_clear_message() {
    let format = test_format_gray(8);
    let err = layout_from_format(format, 160, 120).unwrap_err().to_string();

    assert!(err.to_lowercase().contains("gray"), "got {err}");
    assert!(
        err.to_lowercase().contains("yuv"),
        "error should say what is accepted, got {err}"
    );
}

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
            assert_eq!(nl4d.sigma, Some(6.0_f32));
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
            assert_eq!(hq.hq.sigma_override, Some(6.0_f32));
        },
        other => panic!("expected NlmeansHq algorithm, got {other:?}"),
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

// --- stabilise ---

#[test]
fn stabilise_defaults_to_none() {
    for raw in [
        RawParams::default(),
        RawParams {
            stabilise: Some(false),
            ..RawParams::default()
        },
    ] {
        let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

        match algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => assert_eq!(nl4d.stabilise, None),
            other => panic!("expected Nl4d, got {other:?}"),
        }
    }
}

#[test]
fn stabilise_true_defaults_to_medium_strength() {
    let raw = RawParams {
        stabilise: Some(true),
        ..RawParams::default()
    };
    let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

    match algorithm {
        av_denoise::Algorithm::Nl4d(nl4d) => {
            assert_eq!(nl4d.stabilise, Some(StabiliseStrength::Medium));
        },
        other => panic!("expected Nl4d, got {other:?}"),
    }
}

#[test]
fn stabilise_strength_parses_all_presets_case_insensitively() {
    let cases = [
        ("verylow", StabiliseStrength::VeryLow),
        ("VeryLow", StabiliseStrength::VeryLow),
        ("low", StabiliseStrength::Low),
        ("LOW", StabiliseStrength::Low),
        ("medium", StabiliseStrength::Medium),
        ("Medium", StabiliseStrength::Medium),
        ("high", StabiliseStrength::High),
        ("HIGH", StabiliseStrength::High),
        ("veryhigh", StabiliseStrength::VeryHigh),
        ("VeRyHiGh", StabiliseStrength::VeryHigh),
    ];

    for (name, expected) in cases {
        let raw = RawParams {
            stabilise: Some(true),
            stabilise_strength: Some(name.to_string()),
            ..RawParams::default()
        };
        let algorithm = plane_options_from(&raw, AlgorithmKind::Nl4d).unwrap().algorithm;

        match algorithm {
            av_denoise::Algorithm::Nl4d(nl4d) => {
                assert_eq!(nl4d.stabilise, Some(expected), "strength={name}");
            },
            other => panic!("expected Nl4d, got {other:?}"),
        }
    }
}

#[test]
fn stabilise_strength_rejects_unknown_value() {
    let raw = RawParams {
        stabilise: Some(true),
        stabilise_strength: Some("extreme".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
        .unwrap_err()
        .to_string();

    assert!(err.contains("stabilise_strength"), "got {err}");
    assert!(err.contains("extreme"), "got {err}");
}

#[test]
fn stabilise_strength_requires_stabilise_true() {
    for stabilise in [None, Some(false)] {
        let raw = RawParams {
            stabilise,
            stabilise_strength: Some("high".to_string()),
            ..RawParams::default()
        };
        let err = plane_options_from(&raw, AlgorithmKind::Nl4d)
            .unwrap_err()
            .to_string();

        assert!(err.contains("stabilise_strength"), "got {err}");
        assert!(err.contains("stabilise"), "got {err}");
    }
}

#[test]
fn stabilise_params_are_rejected_for_nlmeans_and_nlmeans_hq() {
    let cases = [
        (
            "stabilise",
            RawParams {
                stabilise: Some(true),
                ..RawParams::default()
            },
        ),
        (
            "stabilise_strength",
            RawParams {
                stabilise_strength: Some("medium".to_string()),
                ..RawParams::default()
            },
        ),
    ];

    for kind in [AlgorithmKind::Nlmeans, AlgorithmKind::NlmeansHq] {
        for (name, raw) in &cases {
            let err = plane_options_from(raw, kind).unwrap_err().to_string();

            assert!(
                err.contains(name),
                "{kind:?}: error should name {name}, got {err}"
            );
        }
    }
}
