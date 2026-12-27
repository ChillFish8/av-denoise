use av_denoise_core::{
    ChromaLayout,
    DenoisingMode,
    EngineSpec,
    Nl4dOptions,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    SampleFormat,
    StabilizeSmoothing,
    StabilizeStrength,
};

use crate::host::{Algorithm, ChannelIntent, DenoiserOptions, Depth};

fn spec_for(options: &DenoiserOptions) -> EngineSpec {
    options.engine_spec(32, 16)
}

fn expect_luma_nlmeans(spec: EngineSpec) -> NlmeansAlgorithm {
    match spec {
        EngineSpec::Nlmeans {
            luma: Some(algorithm),
            ..
        } => algorithm,
        other => panic!("expected an nlmeans spec cleaning luma, got {other:?}"),
    }
}

fn expect_luma_nl4d(spec: EngineSpec) -> Nl4dOptions {
    match spec {
        EngineSpec::Nl4d {
            luma: Some(options), ..
        } => options,
        other => panic!("expected an nl4d spec cleaning luma, got {other:?}"),
    }
}

fn gray_luma() -> DenoiserOptions {
    DenoiserOptions::builder()
        .intent(ChannelIntent::Luma)
        .chroma(ChromaLayout::Gray)
        .build()
}

#[test]
fn the_default_algorithm_is_the_fast_nlmeans_path() {
    let options = gray_luma();
    let expected = Algorithm::Nlmeans(NlmeansOptions::default());

    assert_eq!(options.algorithm, expected);
}

#[test]
fn the_geometry_carries_the_size_layout_and_depth() {
    let options = DenoiserOptions::builder()
        .intent(ChannelIntent::Chroma)
        .chroma(ChromaLayout::Yuv422)
        .depth(Depth::Ten)
        .build();

    let EngineSpec::Nlmeans {
        luma,
        chroma,
        geometry,
    } = spec_for(&options)
    else {
        panic!("expected an nlmeans spec");
    };

    assert!(luma.is_none(), "a chroma intent leaves luma uncleaned");
    assert!(chroma.is_some(), "a chroma intent cleans chroma");
    assert_eq!(geometry.width, 32);
    assert_eq!(geometry.height, 16);
    assert_eq!(geometry.chroma, ChromaLayout::Yuv422);
    assert_eq!(geometry.input, SampleFormat::U16 { depth: 10 });
    assert_eq!(geometry.output, SampleFormat::U16 { depth: 10 });
}

#[test]
fn each_intent_cleans_its_own_plane_groups() {
    let cases = [
        (ChannelIntent::Luma, true, false),
        (ChannelIntent::Chroma, false, true),
        (ChannelIntent::LumaChroma, true, true),
    ];

    for (intent, cleans_luma, cleans_chroma) in cases {
        let options = DenoiserOptions::builder()
            .intent(intent)
            .chroma(ChromaLayout::Yuv420)
            .build();

        let EngineSpec::Nlmeans { luma, chroma, .. } = spec_for(&options) else {
            panic!("expected an nlmeans spec");
        };

        assert_eq!(luma.is_some(), cleans_luma, "luma for {intent:?}");
        assert_eq!(chroma.is_some(), cleans_chroma, "chroma for {intent:?}");
    }
}

#[test]
fn the_denoising_mode_wins_over_the_fast_options_mode() {
    let fast_options = NlmeansOptions {
        mode: DenoisingMode::Temporal { radius: 5 },
        ..NlmeansOptions::default()
    };
    let algorithm = Algorithm::Nlmeans(fast_options);
    let options = DenoiserOptions::builder()
        .intent(ChannelIntent::Luma)
        .chroma(ChromaLayout::Gray)
        .mode(DenoisingMode::Spacial)
        .algorithm(algorithm)
        .build();

    let spec = spec_for(&options);
    let NlmeansAlgorithm::Fast(fast) = expect_luma_nlmeans(spec) else {
        panic!("expected the fast variant");
    };

    assert_eq!(fast.mode, DenoisingMode::Spacial);
}

#[test]
fn the_denoising_mode_wins_over_the_hq_options_mode() {
    let algorithm = Algorithm::NlmeansHq(NlmeansHqOptions::default());
    let options = DenoiserOptions::builder()
        .intent(ChannelIntent::Luma)
        .chroma(ChromaLayout::Gray)
        .mode(DenoisingMode::Temporal { radius: 3 })
        .algorithm(algorithm)
        .build();

    let spec = spec_for(&options);
    let NlmeansAlgorithm::Hq(hq) = expect_luma_nlmeans(spec) else {
        panic!("expected the hq variant");
    };

    assert_eq!(hq.nlm.mode, DenoisingMode::Temporal { radius: 3 });
}

#[test]
fn the_denoising_mode_sets_the_nl4d_temporal_radius() {
    for radius in [1u32, 4, 8] {
        let nl4d_options = Nl4dOptions {
            temporal_radius: 2,
            ..Nl4dOptions::default()
        };
        let algorithm = Algorithm::Nl4d(nl4d_options);
        let options = DenoiserOptions::builder()
            .intent(ChannelIntent::Luma)
            .chroma(ChromaLayout::Gray)
            .mode(DenoisingMode::Temporal { radius })
            .algorithm(algorithm)
            .build();

        let spec = spec_for(&options);
        let nl4d = expect_luma_nl4d(spec);

        assert_eq!(nl4d.temporal_radius, radius);
    }
}

#[test]
fn other_algorithm_options_pass_through_untouched() {
    let nl4d = Nl4dOptions {
        sigma: Some(0.02),
        spatial_radius: 3,
        ..Nl4dOptions::default()
    };
    let options = DenoiserOptions::builder()
        .intent(ChannelIntent::Luma)
        .chroma(ChromaLayout::Gray)
        .mode(DenoisingMode::Temporal { radius: 2 })
        .algorithm(Algorithm::Nl4d(nl4d))
        .build();

    let spec = spec_for(&options);
    let resolved = expect_luma_nl4d(spec);

    assert_eq!(resolved.sigma, Some(0.02));
    assert_eq!(resolved.spatial_radius, 3);
}

#[test]
fn grain_data_reaches_both_plane_groups() {
    let nl4d = Nl4dOptions {
        grain_data: true,
        ..Nl4dOptions::default()
    };
    let options = DenoiserOptions::builder()
        .intent(ChannelIntent::LumaChroma)
        .chroma(ChromaLayout::Yuv420)
        .mode(DenoisingMode::Temporal { radius: 2 })
        .algorithm(Algorithm::Nl4d(nl4d))
        .build();

    let EngineSpec::Nl4d {
        luma: Some(luma),
        chroma: Some(chroma),
        ..
    } = spec_for(&options)
    else {
        panic!("expected an nl4d spec cleaning both plane groups");
    };

    assert!(luma.grain_data);
    assert!(chroma.grain_data);
}

fn strength(level: u8) -> StabilizeStrength {
    StabilizeStrength::from_level(level).expect("valid strength")
}

fn smooth(level: u8) -> StabilizeSmoothing {
    StabilizeSmoothing::new(level).expect("valid smoothing")
}

#[test]
fn per_plane_stabilize_resolution_and_validation_truth_table() {
    type ExpectedPlane = (Option<StabilizeStrength>, StabilizeSmoothing);
    struct Case {
        name: &'static str,
        intent: ChannelIntent,
        shared_s: Option<StabilizeStrength>,
        shared_m: StabilizeSmoothing,
        luma_s: Option<Option<StabilizeStrength>>,
        luma_m: Option<StabilizeSmoothing>,
        chroma_s: Option<Option<StabilizeStrength>>,
        chroma_m: Option<StabilizeSmoothing>,
        expected: Result<(Option<ExpectedPlane>, Option<ExpectedPlane>), &'static str>,
    }

    let cases = [
        Case {
            name: "all unset",
            intent: ChannelIntent::LumaChroma,
            shared_s: None,
            shared_m: smooth(0),
            luma_s: None,
            luma_m: None,
            chroma_s: None,
            chroma_m: None,
            expected: Ok((Some((None, smooth(0))), Some((None, smooth(0))))),
        },
        Case {
            name: "shared strength and smoothing inherited by both",
            intent: ChannelIntent::LumaChroma,
            shared_s: Some(strength(8)),
            shared_m: smooth(5),
            luma_s: None,
            luma_m: None,
            chroma_s: None,
            chroma_m: None,
            expected: Ok((
                Some((Some(strength(8)), smooth(5))),
                Some((Some(strength(8)), smooth(5))),
            )),
        },
        Case {
            name: "luma only strength and smoothing",
            intent: ChannelIntent::LumaChroma,
            shared_s: None,
            shared_m: smooth(0),
            luma_s: Some(Some(strength(8))),
            luma_m: Some(smooth(4)),
            chroma_s: None,
            chroma_m: None,
            expected: Ok((Some((Some(strength(8)), smooth(4))), Some((None, smooth(0))))),
        },
        Case {
            name: "chroma only strength and smoothing",
            intent: ChannelIntent::LumaChroma,
            shared_s: None,
            shared_m: smooth(0),
            luma_s: None,
            luma_m: None,
            chroma_s: Some(Some(strength(8))),
            chroma_m: Some(smooth(6)),
            expected: Ok((Some((None, smooth(0))), Some((Some(strength(8)), smooth(6))))),
        },
        Case {
            name: "shared strength+smoothing with luma explicit off suppresses inherited smoothing",
            intent: ChannelIntent::LumaChroma,
            shared_s: Some(strength(8)),
            shared_m: smooth(5),
            luma_s: Some(None),
            luma_m: None,
            chroma_s: None,
            chroma_m: None,
            expected: Ok((Some((None, smooth(0))), Some((Some(strength(8)), smooth(5))))),
        },
        Case {
            name: "shared strength+smoothing with chroma explicit off suppresses inherited smoothing",
            intent: ChannelIntent::LumaChroma,
            shared_s: Some(strength(8)),
            shared_m: smooth(5),
            luma_s: None,
            luma_m: None,
            chroma_s: Some(None),
            chroma_m: None,
            expected: Ok((Some((Some(strength(8)), smooth(5))), Some((None, smooth(0))))),
        },
        Case {
            name: "shared strength+smoothing with luma off and explicit smoothing 0",
            intent: ChannelIntent::LumaChroma,
            shared_s: Some(strength(8)),
            shared_m: smooth(5),
            luma_s: Some(None),
            luma_m: Some(smooth(0)),
            chroma_s: None,
            chroma_m: None,
            expected: Ok((Some((None, smooth(0))), Some((Some(strength(8)), smooth(5))))),
        },
        Case {
            name: "luma off with explicit luma smoothing > 0 rejected",
            intent: ChannelIntent::LumaChroma,
            shared_s: Some(strength(8)),
            shared_m: smooth(0),
            luma_s: Some(None),
            luma_m: Some(smooth(3)),
            chroma_s: None,
            chroma_m: None,
            expected: Err("luma_stabilize_smoothing requires luma stabilize_strength to be enabled"),
        },
        Case {
            name: "chroma smoothing > 0 with no chroma strength rejected",
            intent: ChannelIntent::LumaChroma,
            shared_s: None,
            shared_m: smooth(0),
            luma_s: None,
            luma_m: None,
            chroma_s: None,
            chroma_m: Some(smooth(5)),
            expected: Err("chroma_stabilize_smoothing requires chroma stabilize_strength to be enabled"),
        },
        Case {
            name: "shared smoothing > 0 with both planes forced off rejected",
            intent: ChannelIntent::LumaChroma,
            shared_s: Some(strength(8)),
            shared_m: smooth(5),
            luma_s: Some(None),
            luma_m: None,
            chroma_s: Some(None),
            chroma_m: None,
            expected: Err("stabilize_smoothing requires stabilize_strength to be enabled"),
        },
        Case {
            name: "shared smoothing inherited by only active stabilized plane",
            intent: ChannelIntent::LumaChroma,
            shared_s: None,
            shared_m: smooth(5),
            luma_s: Some(Some(strength(8))),
            luma_m: None,
            chroma_s: None,
            chroma_m: None,
            expected: Ok((Some((Some(strength(8)), smooth(5))), Some((None, smooth(0))))),
        },
        Case {
            name: "shared strength with chroma-only smoothing override",
            intent: ChannelIntent::LumaChroma,
            shared_s: Some(strength(8)),
            shared_m: smooth(0),
            luma_s: None,
            luma_m: None,
            chroma_s: None,
            chroma_m: Some(smooth(5)),
            expected: Ok((
                Some((Some(strength(8)), smooth(0))),
                Some((Some(strength(8)), smooth(5))),
            )),
        },
        Case {
            name: "independent overrides on both planes beat shared baseline",
            intent: ChannelIntent::LumaChroma,
            shared_s: Some(strength(6)),
            shared_m: smooth(3),
            luma_s: Some(Some(strength(2))),
            luma_m: Some(smooth(0)),
            chroma_s: Some(Some(strength(10))),
            chroma_m: Some(smooth(8)),
            expected: Ok((
                Some((Some(strength(2)), smooth(0))),
                Some((Some(strength(10)), smooth(8))),
            )),
        },
        Case {
            name: "explicit per-plane smoothing 0 with no strength is no-op",
            intent: ChannelIntent::LumaChroma,
            shared_s: None,
            shared_m: smooth(0),
            luma_s: None,
            luma_m: Some(smooth(0)),
            chroma_s: None,
            chroma_m: Some(smooth(0)),
            expected: Ok((Some((None, smooth(0))), Some((None, smooth(0))))),
        },
        Case {
            name: "luma intent with shared smoothing and luma forced off rejected",
            intent: ChannelIntent::Luma,
            shared_s: Some(strength(8)),
            shared_m: smooth(5),
            luma_s: Some(None),
            luma_m: None,
            chroma_s: None,
            chroma_m: None,
            expected: Err("stabilize_smoothing requires stabilize_strength to be enabled"),
        },
        Case {
            name: "luma intent ignores inactive chroma overrides",
            intent: ChannelIntent::Luma,
            shared_s: Some(strength(8)),
            shared_m: smooth(0),
            luma_s: None,
            luma_m: None,
            chroma_s: Some(Some(strength(4))),
            chroma_m: Some(smooth(5)),
            expected: Ok((Some((Some(strength(8)), smooth(0))), None)),
        },
        Case {
            name: "chroma intent ignores inactive luma overrides",
            intent: ChannelIntent::Chroma,
            shared_s: Some(strength(8)),
            shared_m: smooth(0),
            luma_s: Some(Some(strength(4))),
            luma_m: Some(smooth(5)),
            chroma_s: None,
            chroma_m: None,
            expected: Ok((None, Some((Some(strength(8)), smooth(0))))),
        },
    ];

    for case in cases {
        let nl4d = Nl4dOptions {
            stabilize: case.shared_s,
            stabilize_smoothing: case.shared_m,
            ..Nl4dOptions::default()
        };
        let options = DenoiserOptions::builder()
            .intent(case.intent)
            .chroma(ChromaLayout::Yuv420)
            .mode(DenoisingMode::Temporal { radius: 2 })
            .algorithm(Algorithm::Nl4d(nl4d))
            .maybe_luma_stabilize(case.luma_s)
            .maybe_chroma_stabilize(case.chroma_s)
            .maybe_luma_stabilize_smoothing(case.luma_m)
            .maybe_chroma_stabilize_smoothing(case.chroma_m)
            .build();

        match case.expected {
            Ok((exp_luma, exp_chroma)) => {
                options
                    .validate_stabilize()
                    .unwrap_or_else(|err| panic!("case '{}' should validate, got {err}", case.name));
                let EngineSpec::Nl4d { luma, chroma, .. } = spec_for(&options) else {
                    panic!("expected nl4d spec");
                };
                assert_eq!(
                    luma.map(|opts| (opts.stabilize, opts.stabilize_smoothing)),
                    exp_luma,
                    "case '{}' luma",
                    case.name
                );
                assert_eq!(
                    chroma.map(|opts| (opts.stabilize, opts.stabilize_smoothing)),
                    exp_chroma,
                    "case '{}' chroma",
                    case.name
                );
            },
            Err(expected_fragment) => {
                let err = options
                    .validate_stabilize()
                    .expect_err(&format!("case '{}' must fail validation", case.name));
                let message = err.to_string();
                assert!(
                    message.contains(expected_fragment),
                    "case '{}' expected '{expected_fragment}', got '{message}'",
                    case.name
                );
                assert!(
                    !message.contains("invalid options, invalid"),
                    "case '{}' must not duplicate 'invalid': {message}",
                    case.name
                );
            },
        }
    }

    // Verify bon::Builder `.luma_stabilize(None)` sets Some(None) (explicit off).
    let forced_off = DenoiserOptions::builder()
        .intent(ChannelIntent::LumaChroma)
        .chroma(ChromaLayout::Yuv420)
        .mode(DenoisingMode::Temporal { radius: 2 })
        .algorithm(Algorithm::Nl4d(Nl4dOptions {
            stabilize: Some(strength(8)),
            stabilize_smoothing: smooth(5),
            ..Nl4dOptions::default()
        }))
        .luma_stabilize(None)
        .build();
    assert_eq!(forced_off.luma_stabilize, Some(None));
    assert!(forced_off.validate_stabilize().is_ok());
}
