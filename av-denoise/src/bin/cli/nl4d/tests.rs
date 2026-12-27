use av_denoise::StabilizeSmoothing;
use clap::Parser;

use super::*;
use crate::cli::Command;

/// Parses a `nl4d` argv reading stdin, with `extra` after the subcommand.
fn parse(extra: &[&str]) -> (Args, Nl4dArgs) {
    let mut argv = vec!["av-denoise", "nl4d", "-i", "-"];
    argv.extend_from_slice(extra);

    let args = Args::parse_from(argv);
    let nl4d = match &args.command {
        Command::Nl4d(nl4d) => Nl4dArgs::clone(nl4d),
        other => unreachable!("parse() always builds a nl4d argv, got {other:?}"),
    };

    (args, nl4d)
}

/// Parses a `nl4d` argv that clap is expected to reject.
fn parse_err(extra: &[&str]) -> clap::Error {
    let mut argv = vec!["av-denoise", "nl4d", "-i", "-"];
    argv.extend_from_slice(extra);

    Args::try_parse_from(argv).expect_err("expected clap to reject this argv")
}

#[test]
fn channel_mode_yuv_is_rejected() {
    let error = parse_err(&["--channel-mode", "yuv"]);

    assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
}

fn expect_nl4d(opts: &RunOptions) -> Nl4dOptions {
    match opts.planes.algorithm {
        Algorithm::Nl4d(nl4d) => nl4d,
        ref other => panic!("expected Algorithm::Nl4d, got {other:?}"),
    }
}

#[test]
fn nl4d_subcommand_parses_with_no_extra_flags() {
    let (_, nl4d) = parse(&[]);

    assert_eq!(nl4d.temporal_radius, None);
    assert_eq!(nl4d.spatial_radius, None);
    assert_eq!(nl4d.lambda_ht, None);
    assert_eq!(nl4d.luma_lambda_ht, None);
    assert_eq!(nl4d.chroma_lambda_ht, None);
    assert_eq!(nl4d.lambda_ht_scale, None);
    assert_eq!(nl4d.sigma, None);
    assert_eq!(nl4d.sigma_scale, None);
    assert_eq!(nl4d.c_min, None);
}

#[test]
fn nl4d_flags_parse_to_the_typed_values() {
    let (_, nl4d) = parse(&[
        "--temporal-radius",
        "3",
        "--spatial-radius",
        "12",
        "--lambda-ht",
        "2.0",
        "--lambda-ht-scale",
        "1.2",
        "--sigma",
        "6",
        "--sigma-scale",
        "1.1",
        "--c-min",
        "0.1",
    ]);

    assert_eq!(nl4d.temporal_radius, Some(3));
    assert_eq!(nl4d.spatial_radius, Some(12));
    assert!((nl4d.lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
    assert!((nl4d.lambda_ht_scale.unwrap() - 1.2).abs() < f32::EPSILON);
    assert!((nl4d.sigma.unwrap() - 6.0).abs() < f32::EPSILON);
    assert!((nl4d.sigma_scale.unwrap() - 1.1).abs() < f32::EPSILON);
    assert!((nl4d.c_min.unwrap() - 0.1).abs() < f32::EPSILON);
}

#[test]
fn lambda_ht_scale_flows_into_the_nl4d_algorithm() {
    let (args, nl4d) = parse(&["--lambda-ht-scale", "1.1"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert!((nl4d_options.lambda_ht_scale - 1.1).abs() < f32::EPSILON);
}

#[test]
fn unset_lambda_ht_scale_resolves_to_the_library_default() {
    let (args, nl4d) = parse(&[]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);
    let defaults = Nl4dOptions::default();

    assert!((nl4d_options.lambda_ht_scale - defaults.lambda_ht_scale).abs() < f32::EPSILON);
}

#[test]
fn the_removed_noise_map_and_texture_guard_flags_do_not_parse() {
    for flag in ["--no-noise-map", "--no-texture-guard"] {
        let error = parse_err(&[flag]);

        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument, "{flag}");
    }
}

#[test]
fn frame_spectrum_defaults_to_on() {
    let (args, nl4d) = parse(&[]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert!(nl4d_options.frame_spectrum);
}

#[test]
fn no_frame_spectrum_turns_it_off() {
    let (args, nl4d) = parse(&["--no-frame-spectrum"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert!(!nl4d_options.frame_spectrum);
}

#[test]
fn there_is_no_positive_frame_spectrum_flag() {
    let error = parse_err(&["--frame-spectrum"]);

    assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
}

#[test]
fn pooled_threshold_defaults_to_on() {
    let (args, nl4d) = parse(&[]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert!(nl4d_options.pooled_threshold);
}

#[test]
fn no_pooled_threshold_turns_it_off() {
    let (args, nl4d) = parse(&["--no-pooled-threshold"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert!(!nl4d_options.pooled_threshold);
}

#[test]
fn there_is_no_positive_pooled_threshold_flag() {
    let error = parse_err(&["--pooled-threshold"]);

    assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
}

/// nl4d never runs an NLM weighting pass, so the flags that only
/// configure one are rejected rather than silently ignored.
#[test]
fn nlmeans_only_flags_are_rejected() {
    let valued = [
        "--prefilter",
        "--search-radius",
        "--patch-radius",
        "--strength",
        "--luma-strength",
        "--chroma-strength",
        "--self-weight",
    ];
    let switches = ["--no-noise-floor", "--no-temporal-confidence"];

    for flag in valued {
        let error = parse_err(&[flag, "1"]);

        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::UnknownArgument,
            "{flag} should not exist under nl4d, got {error}"
        );
    }

    for flag in switches {
        let error = parse_err(&[flag]);

        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::UnknownArgument,
            "{flag} should not exist under nl4d, got {error}"
        );
    }
}

#[test]
fn the_removed_mismatch_options_are_rejected() {
    for flag in [
        "--no-confidence-variance",
        "--mismatch-scale=1.0",
        "--luma-mismatch-scale=1.0",
        "--chroma-mismatch-scale=1.0",
    ] {
        let error = parse_err(&[flag]);

        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::UnknownArgument,
            "{flag} must no longer parse, got {error}"
        );
    }
}

#[test]
fn the_removed_motion_search_flags_are_rejected() {
    for flag in [
        "--mc-blksize=16",
        "--mc-overlap=8",
        "--mc-search=4",
        "--mc-max-search-escalation=8",
        "--mc-pyramid-levels=2",
        "--hq-thsad-scale=1.0",
    ] {
        let error = parse_err(&[flag]);

        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::UnknownArgument,
            "{flag} must no longer parse, got {error}"
        );
    }
}

#[test]
fn an_explicit_temporal_radius_of_zero_is_rejected() {
    let (args, nl4d) = parse(&["--temporal-radius", "0"]);
    let error = nl4d
        .build_options(&args)
        .expect_err("radius 0 must be rejected under nl4d");

    assert!(error.to_string().contains("--temporal-radius"), "got {error}");
}

#[test]
fn a_preset_other_than_base_is_rejected() {
    for preset in ["veryfast", "fast", "slow", "veryslow"] {
        let (args, nl4d) = parse(&["--preset", preset]);
        let error = nl4d
            .build_options(&args)
            .expect_err("nl4d must reject presets other than base");

        assert!(
            error.to_string().contains("only runs the base preset"),
            "{preset}: got {error}"
        );
    }
}

#[test]
fn explicit_radii_outrank_the_defaults() {
    let (args, nl4d) = parse(&["--temporal-radius", "4", "--spatial-radius", "12"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert_eq!(opts.planes.mode, DenoisingMode::Temporal { radius: 4 });
    assert_eq!(nl4d_options.spatial_radius, 12);
}

#[test]
fn default_preset_builds_the_nl4d_algorithm_with_library_defaults() {
    let (args, nl4d) = parse(&[]);
    let opts = nl4d
        .build_options(&args)
        .expect("default preset should resolve for nl4d");
    let nl4d_options = expect_nl4d(&opts);
    let defaults = Nl4dOptions::default();

    assert_eq!(
        opts.planes.mode,
        DenoisingMode::Temporal { radius: 2 },
        "nl4d defaults to temporal radius 2"
    );
    assert_eq!(nl4d_options.spatial_radius, defaults.spatial_radius);
    assert_eq!(nl4d_options.sigma, defaults.sigma);
    assert!((nl4d_options.sigma_scale - defaults.sigma_scale).abs() < f32::EPSILON);
    assert_eq!(
        nl4d_options.lambda_ht, defaults.lambda_ht,
        "unset --lambda-ht should stay None here, resolved later per plane"
    );
    assert!((nl4d_options.c_min - defaults.c_min).abs() < f32::EPSILON);
}

#[test]
fn explicit_grouping_flags_override_the_library_defaults() {
    let (args, nl4d) = parse(&["--spatial-radius", "6", "--c-min", "0.2"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert_eq!(nl4d_options.spatial_radius, 6);
    assert!((nl4d_options.c_min - 0.2).abs() < f32::EPSILON);
}

#[test]
fn sigma_is_normalised_out_of_eight_bit_units() {
    let (args, nl4d) = parse(&["--sigma", "6"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    let sigma = nl4d_options.sigma.expect("--sigma should reach the options");

    assert!(
        (sigma - 6.0 / 255.0).abs() < f32::EPSILON,
        "expected 6/255, got {sigma}"
    );
}

#[test]
fn out_of_range_sigma_is_rejected() {
    let (args, nl4d) = parse(&["--sigma", "300"]);
    let error = nl4d.build_options(&args).expect_err("300 is out of range");

    assert!(error.to_string().contains("--sigma"), "got {error}");
}

#[test]
fn sigma_scale_flows_into_the_nl4d_algorithm() {
    let (args, nl4d) = parse(&["--sigma-scale", "1.2"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert!((nl4d_options.sigma_scale - 1.2).abs() < f32::EPSILON);
}

#[test]
fn per_plane_lambda_ht_flags_parse_to_the_typed_values() {
    let (_, nl4d) = parse(&["--luma-lambda-ht", "2.0", "--chroma-lambda-ht", "3.5"]);

    assert!((nl4d.luma_lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
    assert!((nl4d.chroma_lambda_ht.unwrap() - 3.5).abs() < f32::EPSILON);
}

/// The per-plane overrides reach `PlaneOptions` unresolved, because
/// they are resolved per plane later, so this only checks that flow.
#[test]
fn luma_lambda_ht_alone_flows_into_cli_options_luma_field_only() {
    let (args, nl4d) = parse(&["--luma-lambda-ht", "2.0"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");

    assert!((opts.planes.luma_lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
    assert_eq!(opts.planes.chroma_lambda_ht, None);
}

#[test]
fn chroma_lambda_ht_alone_flows_into_cli_options_chroma_field_only() {
    let (args, nl4d) = parse(&["--chroma-lambda-ht", "3.5"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");

    assert!((opts.planes.chroma_lambda_ht.unwrap() - 3.5).abs() < f32::EPSILON);
    assert_eq!(opts.planes.luma_lambda_ht, None);
}

#[test]
fn both_planes_lambda_ht_overrides_flow_into_cli_options_independently() {
    let (args, nl4d) = parse(&["--luma-lambda-ht", "2.0", "--chroma-lambda-ht", "3.5"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");

    assert!((opts.planes.luma_lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
    assert!((opts.planes.chroma_lambda_ht.unwrap() - 3.5).abs() < f32::EPSILON);
}

#[test]
fn unset_per_plane_overrides_leave_cli_options_fields_none() {
    let (args, nl4d) = parse(&[]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");

    assert_eq!(opts.planes.luma_lambda_ht, None);
    assert_eq!(opts.planes.chroma_lambda_ht, None);
    assert_eq!(opts.planes.luma_sigma_scale, None);
    assert_eq!(opts.planes.chroma_sigma_scale, None);
    assert_eq!(opts.planes.luma_lambda_ht_scale, None);
    assert_eq!(opts.planes.chroma_lambda_ht_scale, None);
}

#[test]
fn per_plane_scale_flags_flow_into_cli_options_independently() {
    let (args, nl4d) = parse(&[
        "--sigma-scale",
        "1.1",
        "--lambda-ht-scale",
        "0.9",
        "--luma-sigma-scale",
        "1.3",
        "--chroma-lambda-ht-scale",
        "1.2",
    ]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert_eq!(nl4d_options.sigma_scale, 1.1);
    assert_eq!(nl4d_options.lambda_ht_scale, 0.9);
    assert_eq!(opts.planes.luma_sigma_scale, Some(1.3));
    assert_eq!(opts.planes.chroma_sigma_scale, None);
    assert_eq!(opts.planes.luma_lambda_ht_scale, None);
    assert_eq!(opts.planes.chroma_lambda_ht_scale, Some(1.2));
}

#[test]
fn enable_psy_is_an_unknown_argument() {
    let error = parse_err(&["--enable-psy"]);

    assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
}

#[test]
fn the_pre_psy_strength_map_flags_are_rejected() {
    for flag in [
        "--flat-boost=2.0",
        "--chroma-flat-boost=1.2",
        "--shadow-soften=0.8",
        "--flat-texture-cut=0.3",
        "--line-ring=8",
    ] {
        let error = parse_err(&[flag]);

        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::UnknownArgument,
            "{flag} must no longer parse, got {error}"
        );
    }
}

#[test]
fn the_old_grain_flags_are_unknown() {
    for flag in ["--unstable-export-av1-fgs", "--unstable-grain-report"] {
        let error = parse_err(&[flag, "out"]);

        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::UnknownArgument,
            "{flag} must no longer parse, got {error}"
        );
    }
}

#[test]
fn export_avds_sets_the_path_and_turns_grain_data_on() {
    let (args, nl4d) = parse(&["--export-avds", "run.avds"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);
    let expected = std::path::Path::new("run.avds");

    assert_eq!(opts.avds.as_deref(), Some(expected));
    assert!(nl4d_options.grain_data);
}

#[test]
fn export_avds_works_with_a_fixed_sigma() {
    let (args, nl4d) = parse(&["--sigma", "4", "--export-avds", "run.avds"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert!(nl4d_options.grain_data);
}

#[test]
fn export_avds_is_rejected_in_chroma_only_runs() {
    let (args, nl4d) = parse(&["--channel-mode", "chroma", "--export-avds", "run.avds"]);
    let error = nl4d
        .build_options(&args)
        .expect_err("chroma only cannot measure luma grain");

    assert!(error.to_string().contains("--export-avds"), "got {error}");
}

#[test]
fn grain_measurement_is_off_without_export_avds() {
    let (args, nl4d) = parse(&[]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert_eq!(opts.avds, None);
    assert!(!nl4d_options.grain_data);
}

#[test]
fn stabilize_defaults_to_none() {
    let (args, nl4d) = parse(&[]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert_eq!(nl4d.stabilize_strength, None);
    assert_eq!(nl4d_options.stabilize, None);
}

#[test]
fn stabilize_strength_off_maps_to_none() {
    for flag in ["off", "OFF"] {
        let (args, nl4d) = parse(&["--stabilize-strength", flag]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(
            nl4d.stabilize_strength,
            Some(CliStabilizeStrength(None)),
            "flag={flag}"
        );
        assert_eq!(nl4d_options.stabilize, None, "flag={flag}");
    }
}

#[test]
fn stabilize_strength_maps_numeric_levels_and_aliases() {
    for level in 1..=10_u8 {
        let flag = level.to_string();
        let (args, nl4d) = parse(&["--stabilize-strength", &flag]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(
            nl4d_options.stabilize,
            Some(StabilizeStrength::new(level).expect("valid level")),
            "level={level}"
        );
    }

    let aliases = [
        ("verylow", StabilizeStrength::VERY_LOW),
        ("VeryLow", StabilizeStrength::VERY_LOW),
        ("low", StabilizeStrength::LOW),
        ("LOW", StabilizeStrength::LOW),
        ("medium", StabilizeStrength::MEDIUM),
        ("Medium", StabilizeStrength::MEDIUM),
        ("high", StabilizeStrength::HIGH),
        ("HIGH", StabilizeStrength::HIGH),
        ("veryhigh", StabilizeStrength::VERY_HIGH),
        ("VeRyHiGh", StabilizeStrength::VERY_HIGH),
    ];

    for (flag, expected) in aliases {
        let (args, nl4d) = parse(&["--stabilize-strength", flag]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(nl4d_options.stabilize, Some(expected), "flag={flag}");
    }
}

#[test]
fn stabilize_strength_accepts_british_alias() {
    for flag in ["medium", "6"] {
        let (args, nl4d) = parse(&["--stabilise-strength", flag]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(
            nl4d.stabilize_strength,
            Some(CliStabilizeStrength(Some(StabilizeStrength::MEDIUM))),
            "flag={flag}"
        );
        assert_eq!(
            nl4d_options.stabilize,
            Some(StabilizeStrength::MEDIUM),
            "flag={flag}"
        );
    }
}

#[test]
fn stabilize_strength_rejects_invalid_values() {
    let invalid_invocations: &[&[&str]] = &[
        &["--stabilize-strength", "0"],
        &["--stabilize-strength", "11"],
        &["--stabilize-strength", "99"],
        &["--stabilize-strength=-1"],
        &["--stabilize-strength", "-1"],
        &["--stabilize-strength", "1.5"],
        &["--stabilize-strength", "extreme"],
        &["--stabilize-strength", ""],
        &["--stabilize-strength", "--sigma", "3"],
    ];

    for argv in invalid_invocations {
        let _ = parse_err(argv);
    }

    for bad in ["0", "11", "extreme"] {
        let rendered = parse_err(&["--stabilize-strength", bad]).to_string();
        assert!(
            rendered.contains("stabilize_strength"),
            "bad={bad} err={rendered}"
        );
        assert!(rendered.contains("off"), "bad={bad} err={rendered}");
        assert!(rendered.contains("1..=10"), "bad={bad} err={rendered}");
    }
}

#[test]
fn stabilize_flag_is_rejected() {
    let error = parse_err(&["--stabilize"]);

    assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
}

#[test]
fn stabilize_smoothing_defaults_to_off() {
    let (args, nl4d) = parse(&[]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert_eq!(nl4d.stabilize_smoothing, None);
    assert_eq!(nl4d_options.stabilize_smoothing, StabilizeSmoothing::OFF);
}

#[test]
fn stabilize_smoothing_maps_levels_with_strength_and_accepts_british_alias() {
    for level in 0..=10_u8 {
        let flag = level.to_string();
        let (args, nl4d) = parse(&["--stabilize-strength", "6", "--stabilize-smoothing", &flag]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(
            nl4d_options.stabilize_smoothing,
            StabilizeSmoothing::new(level).expect("valid level"),
            "level={level}"
        );
    }

    let aliases = [
        ("off", StabilizeSmoothing::OFF),
        ("OFF", StabilizeSmoothing::OFF),
        ("verylow", StabilizeSmoothing::VERY_LOW),
        ("VeryLow", StabilizeSmoothing::VERY_LOW),
        ("low", StabilizeSmoothing::LOW),
        ("LOW", StabilizeSmoothing::LOW),
        ("medium", StabilizeSmoothing::MEDIUM),
        ("Medium", StabilizeSmoothing::MEDIUM),
        ("high", StabilizeSmoothing::HIGH),
        ("HIGH", StabilizeSmoothing::HIGH),
        ("veryhigh", StabilizeSmoothing::VERY_HIGH),
        ("VeRyHiGh", StabilizeSmoothing::VERY_HIGH),
    ];

    for (raw, expected) in aliases {
        let (args, nl4d) = parse(&["--stabilize-strength", "6", "--stabilize-smoothing", raw]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(nl4d_options.stabilize_smoothing, expected, "alias={raw}");
    }

    let (args, nl4d) = parse(&["--stabilize-strength", "6", "--stabilise-smoothing", "medium"]);
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let nl4d_options = expect_nl4d(&opts);

    assert_eq!(nl4d_options.stabilize_smoothing, StabilizeSmoothing::MEDIUM);
}

#[test]
fn stabilize_smoothing_zero_allowed_without_strength_or_with_off() {
    for argv in [
        &["--stabilize-smoothing", "0"][..],
        &["--stabilize-smoothing", "off"][..],
        &["--stabilize-smoothing", "OFF"][..],
        &["--stabilize-strength", "off", "--stabilize-smoothing", "0"][..],
        &["--stabilize-strength", "off", "--stabilize-smoothing", "off"][..],
    ] {
        let (args, nl4d) = parse(argv);
        let opts = nl4d.build_options(&args).expect("smoothing 0 should be allowed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(nl4d_options.stabilize, None);
        assert_eq!(nl4d_options.stabilize_smoothing, StabilizeSmoothing::OFF);
    }
}

#[test]
fn stabilize_smoothing_nonzero_rejected_without_strength_or_with_off() {
    for level in 1..=10_u8 {
        let flag = level.to_string();
        for argv in [
            vec!["--stabilize-smoothing", flag.as_str()],
            vec![
                "--stabilize-strength",
                "off",
                "--stabilize-smoothing",
                flag.as_str(),
            ],
        ] {
            let (args, nl4d) = parse(&argv);
            let error = nl4d
                .build_options(&args)
                .expect_err("nonzero smoothing without strength must fail");
            let rendered = error.to_string();

            assert!(
                rendered.contains("stabilize_smoothing") && rendered.contains("stabilize_strength"),
                "argv={argv:?} err={rendered}"
            );
        }
    }
}

#[test]
fn stabilize_smoothing_rejects_invalid_values() {
    let invalid_invocations: &[&[&str]] = &[
        &["--stabilize-smoothing", "-1"],
        &["--stabilize-smoothing=-1"],
        &["--stabilize-smoothing", "11"],
        &["--stabilize-smoothing", "1.5"],
        &["--stabilize-smoothing", "extreme"],
        &["--stabilize-smoothing", "very_low"],
        &["--stabilize-smoothing", "very-low"],
        &["--stabilize-smoothing", ""],
        &["--stabilize-smoothing", "+5"],
        &["--stabilize-smoothing", "05"],
        &["--stabilize-smoothing", "--sigma", "3"],
    ];

    for argv in invalid_invocations {
        let _ = parse_err(argv);
    }

    for bad in ["11", "extreme"] {
        let rendered = parse_err(&["--stabilize-smoothing", bad]).to_string();
        assert!(
            rendered.contains("stabilize_smoothing"),
            "bad={bad} err={rendered}"
        );
        assert!(rendered.contains("off"), "bad={bad} err={rendered}");
        assert!(rendered.contains("0..=10"), "bad={bad} err={rendered}");
        for alias in ["verylow", "low", "medium", "high", "veryhigh"] {
            assert!(
                rendered.contains(alias),
                "bad={bad} missing {alias} in {rendered}"
            );
        }
    }
}

#[test]
fn nlmeans_and_nlmeans_hq_reject_stabilize_smoothing() {
    for subcommand in ["nlmeans", "nlmeans-hq"] {
        for flag_args in [
            ["--stabilize-smoothing", "0"],
            ["--stabilize-smoothing", "5"],
            ["--stabilise-smoothing", "5"],
        ] {
            let mut argv = vec!["av-denoise", subcommand, "-i", "-"];
            argv.extend_from_slice(&flag_args);
            let error = Args::try_parse_from(argv).expect_err("subcommand must reject stabilize_smoothing");

            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "subcommand={subcommand} args={flag_args:?} err={error}"
            );
        }
    }
}
