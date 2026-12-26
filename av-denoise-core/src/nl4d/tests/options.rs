use crate::error::Error;
use crate::front::FrontParams;
use crate::nl4d::{
    Nl4dOptions,
    Nl4dParams,
    StabilizeSmoothing,
    StabilizeStrength,
    nl4d_default_lambda_ht,
    nl4d_pool_ratio,
    resolve_params,
};
use crate::options::ChannelMode;

const ALL_CHANNELS: [ChannelMode; 2] = [ChannelMode::Luma, ChannelMode::Chroma];

fn lambda_ht_for(options: &Nl4dOptions, channels: ChannelMode) -> f32 {
    let params = resolve_params(options, channels).expect("the options are valid");
    params.lambda_ht
}

#[test]
fn nl4d_default_lambda_ht_differs_between_luma_and_chroma() {
    let luma = nl4d_default_lambda_ht(ChannelMode::Luma);
    let chroma = nl4d_default_lambda_ht(ChannelMode::Chroma);

    assert!((luma - 4.158).abs() < f32::EPSILON);
    assert!((chroma - 3.234).abs() < f32::EPSILON);
    assert!(
        (chroma - luma).abs() > f32::EPSILON,
        "the two planes should not resolve to the same default"
    );
}

#[test]
fn nl4d_pool_ratio_gives_the_calibrated_threshold_at_each_default_lambda() {
    for channels in ALL_CHANNELS {
        let threshold = nl4d_pool_ratio(channels) * nl4d_default_lambda_ht(channels);
        assert!(
            (threshold - 2.42).abs() < 1.0e-6,
            "{channels:?} gives {threshold}"
        );
    }
}

#[test]
fn nl4d_options_default_to_pooling_on() {
    let options = Nl4dOptions::default();

    assert!(options.pooled_threshold);
}

#[test]
fn nl4d_options_default_temporal_radius_is_2() {
    let options = Nl4dOptions::default();

    assert_eq!(options.temporal_radius, 2);
}

#[test]
fn nl4d_options_default_matches_nl4d_params_default() {
    let options = Nl4dOptions::default();
    let params = Nl4dParams::default();
    let luma_lambda_ht = nl4d_default_lambda_ht(ChannelMode::Luma);

    assert_eq!(options.spatial_radius, params.spatial_radius);
    assert!((options.c_min - params.c_min).abs() < f32::EPSILON);
    assert_eq!(options.lambda_ht, None);
    assert!((params.lambda_ht - luma_lambda_ht).abs() < f32::EPSILON);
}

#[test]
fn resolve_lambda_ht_unset_uses_the_per_plane_default() {
    let options = Nl4dOptions::default();

    let luma = lambda_ht_for(&options, ChannelMode::Luma);
    let chroma = lambda_ht_for(&options, ChannelMode::Chroma);

    assert!((luma - 4.158).abs() < f32::EPSILON, "got {luma}");
    assert!((chroma - 3.234).abs() < f32::EPSILON, "got {chroma}");
}

#[test]
fn resolve_lambda_ht_explicit_value_overrides_every_plane() {
    let options = Nl4dOptions {
        lambda_ht: Some(4.4),
        ..Nl4dOptions::default()
    };

    for channels in ALL_CHANNELS {
        let got = lambda_ht_for(&options, channels);
        assert!(
            (got - 4.4).abs() < f32::EPSILON,
            "channels {channels:?} got {got}"
        );
    }
}

#[test]
fn resolve_lambda_ht_default_scale_leaves_the_value_alone() {
    let options = Nl4dOptions::default();

    for channels in ALL_CHANNELS {
        let got = lambda_ht_for(&options, channels);
        let want = nl4d_default_lambda_ht(channels);
        assert!(
            (got - want).abs() < f32::EPSILON,
            "channels {channels:?} got {got}"
        );
    }
}

#[test]
fn resolve_lambda_ht_scale_multiplies_the_per_plane_default() {
    let options = Nl4dOptions {
        lambda_ht_scale: 1.1,
        ..Nl4dOptions::default()
    };

    for channels in ALL_CHANNELS {
        let got = lambda_ht_for(&options, channels);
        let want = nl4d_default_lambda_ht(channels) * 1.1;
        assert!(
            (got - want).abs() < 1e-5,
            "channels {channels:?} got {got}, want {want}"
        );
    }
}

#[test]
fn resolve_lambda_ht_scale_multiplies_an_explicit_value() {
    let options = Nl4dOptions {
        lambda_ht: Some(4.0),
        lambda_ht_scale: 1.5,
        ..Nl4dOptions::default()
    };

    for channels in ALL_CHANNELS {
        let got = lambda_ht_for(&options, channels);
        assert!((got - 6.0).abs() < 1e-5, "channels {channels:?} got {got}");
    }
}

#[test]
fn resolve_lambda_ht_rejects_an_out_of_range_scale() {
    for bad in [0.0, -1.0, 0.05, 10.5, f32::NAN, f32::INFINITY] {
        let options = Nl4dOptions {
            lambda_ht_scale: bad,
            ..Nl4dOptions::default()
        };
        let result = resolve_params(&options, ChannelMode::Luma);

        let Err(Error::InvalidOptions(message)) = result else {
            panic!("lambda_ht_scale={bad} should be rejected");
        };
        assert!(
            message.contains("lambda_ht_scale"),
            "lambda_ht_scale={bad} gave {message}"
        );
    }
}

#[test]
fn nl4d_builds_the_front_ends_hq_params_from_its_own_fields() {
    let options = Nl4dOptions {
        sigma: Some(0.02),
        sigma_scale: 1.3,
        ..Nl4dOptions::default()
    };
    let params = resolve_params(&options, ChannelMode::Luma).expect("resolve");

    assert_eq!(params.hq.sigma_override, Some(0.02));
    assert!((params.hq.sigma_scale - 1.3).abs() < f32::EPSILON);
}

#[test]
fn nl4d_always_runs_the_motion_pass() {
    let options = Nl4dOptions::default();
    let params = resolve_params(&options, ChannelMode::Luma).expect("resolve");
    let front_params = FrontParams::new(params.channels, params.temporal_radius, Some(params.hq));

    assert!(front_params.compensates_motion());
}

#[test]
fn a_zero_temporal_radius_is_rejected() {
    let options = Nl4dOptions {
        temporal_radius: 0,
        ..Nl4dOptions::default()
    };
    let result = resolve_params(&options, ChannelMode::Luma);

    assert!(matches!(result, Err(Error::InvalidOptions(_))));
}

#[test]
fn the_temporal_radius_reaches_the_resolved_params() {
    let options = Nl4dOptions {
        temporal_radius: 3,
        ..Nl4dOptions::default()
    };
    let params = resolve_params(&options, ChannelMode::Luma).expect("resolve");

    assert_eq!(params.temporal_radius, 3);
}

#[test]
fn nl4d_options_default_to_stabilize_none() {
    let options = Nl4dOptions::default();
    let params = resolve_params(&options, ChannelMode::Luma).expect("resolve");

    assert_eq!(options.stabilize, None);
    assert_eq!(Nl4dParams::default().stabilize, None);
    assert_eq!(params.stabilize, None);
}

#[test]
fn resolve_params_propagates_stabilize_for_both_planes() {
    let options = Nl4dOptions {
        stabilize: Some(StabilizeStrength::HIGH),
        ..Nl4dOptions::default()
    };

    for channels in ALL_CHANNELS {
        let params = resolve_params(&options, channels).expect("resolve");
        assert_eq!(
            params.stabilize,
            Some(StabilizeStrength::HIGH),
            "channels {channels:?}"
        );
    }
}

#[test]
fn nl4d_options_default_to_stabilize_smoothing_off() {
    let options = Nl4dOptions::default();
    let params = resolve_params(&options, ChannelMode::Luma).expect("resolve");

    assert_eq!(options.stabilize_smoothing, StabilizeSmoothing::OFF);
    assert_eq!(Nl4dParams::default().stabilize_smoothing, StabilizeSmoothing::OFF);
    assert_eq!(params.stabilize_smoothing, StabilizeSmoothing::OFF);
}

#[test]
fn resolve_params_propagates_stabilize_smoothing_for_both_planes() {
    let smoothing = StabilizeSmoothing::new(7).expect("level 7");
    let options = Nl4dOptions {
        stabilize: Some(StabilizeStrength::HIGH),
        stabilize_smoothing: smoothing,
        ..Nl4dOptions::default()
    };

    for channels in ALL_CHANNELS {
        let params = resolve_params(&options, channels).expect("resolve");
        assert_eq!(params.stabilize_smoothing, smoothing, "channels {channels:?}");
    }
}

#[test]
fn resolve_params_rejects_smoothing_without_stabilize() {
    for level in 1..=10_u8 {
        let options = Nl4dOptions {
            stabilize: None,
            stabilize_smoothing: StabilizeSmoothing::new(level).expect("valid smoothing"),
            ..Nl4dOptions::default()
        };
        let result = resolve_params(&options, ChannelMode::Luma);

        let Err(Error::InvalidOptions(message)) = result else {
            panic!("level={level} without stabilize should return Error::InvalidOptions");
        };
        assert!(
            message.contains("stabilize_smoothing") && message.contains("stabilize_strength"),
            "level={level} message={message}"
        );
        assert!(
            !message.to_ascii_lowercase().contains("invalid"),
            "level={level} must not duplicate 'invalid': {message}"
        );
    }
}

#[test]
fn stabilize_strength_presets_match_spec() {
    let expected = [
        (
            StabilizeStrength::ALL[0],
            0.26_f32,
            0.12_f32 / 0.26_f32,
            0.90_f32 / 255.0_f32,
            1.65_f32 / 255.0_f32,
            0.15_f32,
            0.56_f32,
        ),
        (
            StabilizeStrength::ALL[1],
            0.36_f32,
            0.18_f32 / 0.36_f32,
            1.20_f32 / 255.0_f32,
            2.15_f32 / 255.0_f32,
            0.20_f32,
            0.48_f32,
        ),
        (
            StabilizeStrength::ALL[2],
            0.48_f32,
            0.25_f32 / 0.48_f32,
            1.60_f32 / 255.0_f32,
            2.80_f32 / 255.0_f32,
            0.27_f32,
            0.42_f32,
        ),
        (
            StabilizeStrength::ALL[3],
            0.60_f32,
            0.32_f32 / 0.60_f32,
            2.05_f32 / 255.0_f32,
            3.50_f32 / 255.0_f32,
            0.35_f32,
            0.34_f32,
        ),
        (
            StabilizeStrength::ALL[4],
            0.70_f32,
            0.40_f32 / 0.70_f32,
            2.50_f32 / 255.0_f32,
            4.25_f32 / 255.0_f32,
            0.44_f32,
            0.28_f32,
        ),
        (
            StabilizeStrength::ALL[5],
            0.78_f32,
            0.48_f32 / 0.78_f32,
            2.95_f32 / 255.0_f32,
            5.00_f32 / 255.0_f32,
            0.52_f32,
            0.22_f32,
        ),
        (
            StabilizeStrength::ALL[6],
            0.82_f32,
            0.56_f32 / 0.82_f32,
            3.35_f32 / 255.0_f32,
            5.55_f32 / 255.0_f32,
            0.58_f32,
            0.18_f32,
        ),
        (
            StabilizeStrength::ALL[7],
            0.85_f32,
            0.64_f32 / 0.85_f32,
            3.75_f32 / 255.0_f32,
            6.00_f32 / 255.0_f32,
            0.63_f32,
            0.15_f32,
        ),
        (
            StabilizeStrength::ALL[8],
            0.88_f32,
            0.70_f32 / 0.88_f32,
            4.15_f32 / 255.0_f32,
            6.50_f32 / 255.0_f32,
            0.69_f32,
            0.12_f32,
        ),
        (
            StabilizeStrength::ALL[9],
            0.90_f32,
            0.76_f32 / 0.90_f32,
            4.55_f32 / 255.0_f32,
            7.00_f32 / 255.0_f32,
            0.75_f32,
            0.10_f32,
        ),
    ];

    let presets: Vec<_> = expected
        .iter()
        .map(
            |&(strength, max_blend, detail_min_weight, th_mad_min, th_mad_max, sigma_scale, conf_floor)| {
                let preset = strength.preset();
                assert!(
                    (preset.max_blend - max_blend).abs() < f32::EPSILON,
                    "{strength:?} max_blend: got {}, want {max_blend}",
                    preset.max_blend
                );
                assert!(
                    (preset.detail_min_weight - detail_min_weight).abs() < 1e-6,
                    "{strength:?} detail_min_weight: got {}, want {detail_min_weight}",
                    preset.detail_min_weight
                );
                assert!(
                    (preset.th_mad_min - th_mad_min).abs() < f32::EPSILON,
                    "{strength:?} th_mad_min: got {}, want {th_mad_min}",
                    preset.th_mad_min
                );
                assert!(
                    (preset.th_mad_max - th_mad_max).abs() < f32::EPSILON,
                    "{strength:?} th_mad_max: got {}, want {th_mad_max}",
                    preset.th_mad_max
                );
                assert!(
                    (preset.sigma_scale - sigma_scale).abs() < f32::EPSILON,
                    "{strength:?} sigma_scale: got {}, want {sigma_scale}",
                    preset.sigma_scale
                );
                assert!(
                    (preset.conf_floor - conf_floor).abs() < f32::EPSILON,
                    "{strength:?} conf_floor: got {}, want {conf_floor}",
                    preset.conf_floor
                );
                preset
            },
        )
        .collect();

    for pair in presets.windows(2) {
        assert!(pair[0].max_blend < pair[1].max_blend);
        assert!(
            pair[0].max_blend * pair[0].detail_min_weight < pair[1].max_blend * pair[1].detail_min_weight
        );
        assert!(pair[0].detail_min_weight < pair[1].detail_min_weight);
        assert!(pair[0].th_mad_min < pair[1].th_mad_min);
        assert!(pair[0].th_mad_max < pair[1].th_mad_max);
        assert!(pair[0].sigma_scale < pair[1].sigma_scale);
        assert!(pair[0].conf_floor > pair[1].conf_floor);
    }
}
