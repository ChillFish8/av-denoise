use av_denoise::{Algorithm, DenoisingMode};
use clap::{CommandFactory, Parser};
use clap_complete::{Shell, generate};

use crate::cli::tune::TuneAlgorithm;
use crate::cli::{Args, Command};

const GLOBAL_FLAGS: &[&str] = &["accelerators", "channel-mode", "device", "preset", "progress"];

const COMMON_FLAGS: &[&str] = &[
    "deterministic",
    "frame-budget",
    "input",
    "no-index-cache",
    "shared-device",
    "timing-report",
    "tune",
    "workers",
];

const TUNE_GLOBAL_FLAGS: &[&str] = &["clear", "force", "report", "show"];

const NL4D_VISIBLE_FLAGS: &[&str] = &[
    "chroma-lambda-ht-scale",
    "chroma-stabilize-smoothing",
    "chroma-stabilize-strength",
    "chroma-wiener-strength",
    "export-avds",
    "lambda-ht-scale",
    "luma-lambda-ht-scale",
    "luma-stabilize-smoothing",
    "luma-stabilize-strength",
    "luma-wiener-strength",
    "stabilize-smoothing",
    "stabilize-strength",
    "wiener-strength",
];

const NL4D_HIDDEN_FLAGS: &[&str] = &[
    "c-min",
    "chroma-lambda-ht",
    "chroma-sigma-scale",
    "kaiser-beta",
    "lambda-ht",
    "luma-lambda-ht",
    "luma-sigma-scale",
    "no-frame-spectrum",
    "no-pooled-threshold",
    "sigma",
    "sigma-scale",
    "spatial-radius",
    "temporal-radius",
];

const NLMEANS_VISIBLE_FLAGS: &[&str] = &[
    "chroma-strength",
    "luma-strength",
    "patch-radius",
    "prefilter",
    "search-radius",
    "self-weight",
    "strength",
    "temporal-radius",
];

const NLMEANS_HQ_VISIBLE_FLAGS: &[&str] = &[
    "chroma-sigma-scale",
    "chroma-strength",
    "luma-sigma-scale",
    "luma-strength",
    "prefilter",
    "sigma-scale",
    "strength",
];

const NLMEANS_HQ_HIDDEN_FLAGS: &[&str] = &[
    "no-noise-floor",
    "no-temporal-confidence",
    "patch-radius",
    "search-radius",
    "self-weight",
    "sigma",
    "temporal-radius",
];

fn find_subcommand_mut<'a>(cmd: &'a mut clap::Command, path: &[&str]) -> &'a mut clap::Command {
    let mut current = cmd;

    for segment in path {
        current = current
            .find_subcommand_mut(segment)
            .unwrap_or_else(|| panic!("subcommand {path:?} missing segment {segment}"));
    }

    current
}

fn subcommand_flag_sets(cmd: &clap::Command, path: &[&str]) -> (Vec<String>, Vec<String>) {
    let mut current = cmd;

    for segment in path {
        current = current
            .find_subcommand(segment)
            .unwrap_or_else(|| panic!("subcommand {path:?} missing segment {segment}"));
    }

    let mut visible = Vec::new();
    let mut hidden = Vec::new();

    for arg in current.get_arguments() {
        let Some(long) = arg.get_long() else {
            continue;
        };

        if matches!(long, "help" | "version") {
            continue;
        }

        if arg.is_hide_set() {
            hidden.push(long.to_owned());
        } else {
            visible.push(long.to_owned());
        }
    }

    visible.sort();
    hidden.sort();

    (visible, hidden)
}

fn extract_option_header_long_name(line: &str) -> Option<&str> {
    let after_long = strip_option_header_prefix(line)?;
    let name = after_long.split([' ', '\t', '<', '=', '[']).next()?;

    if name.is_empty() || matches!(name, "help" | "version") {
        return None;
    }

    Some(name)
}

fn strip_option_header_prefix(line: &str) -> Option<&str> {
    if let Some(rest) = line.strip_prefix("      --") {
        return Some(rest);
    }

    if let Some(rest) = line.strip_prefix("  --") {
        return Some(rest);
    }

    let rest = line.strip_prefix("  -")?;
    let mut chars = rest.chars();
    let _short = chars.next()?;

    chars.as_str().strip_prefix(", --")
}

fn option_header_long_names(rendered: &str) -> Vec<String> {
    let mut names: Vec<String> = rendered
        .lines()
        .filter_map(extract_option_header_long_name)
        .map(str::to_owned)
        .collect();
    names.sort();

    names
}

fn sorted_union(groups: &[&[&str]]) -> Vec<String> {
    let mut combined: Vec<String> = groups
        .iter()
        .flat_map(|group| group.iter().copied())
        .map(str::to_owned)
        .collect();
    combined.sort();

    combined
}

#[test]
fn cli_command_passes_clap_debug_assert() {
    Args::command().debug_assert();
}

#[test]
fn subcommand_metadata_matches_visible_and_hidden_flag_sets() {
    let mut cmd = Args::command();
    cmd.build();

    let cases: &[(&[&str], Vec<String>, Vec<String>)] = &[
        (
            &["nl4d"],
            sorted_union(&[GLOBAL_FLAGS, COMMON_FLAGS, NL4D_VISIBLE_FLAGS]),
            sorted_union(&[NL4D_HIDDEN_FLAGS]),
        ),
        (
            &["nlmeans"],
            sorted_union(&[GLOBAL_FLAGS, COMMON_FLAGS, NLMEANS_VISIBLE_FLAGS]),
            Vec::new(),
        ),
        (
            &["nlmeans-hq"],
            sorted_union(&[GLOBAL_FLAGS, COMMON_FLAGS, NLMEANS_HQ_VISIBLE_FLAGS]),
            sorted_union(&[NLMEANS_HQ_HIDDEN_FLAGS]),
        ),
        (
            &["tune", "nl4d"],
            sorted_union(&[GLOBAL_FLAGS, TUNE_GLOBAL_FLAGS, COMMON_FLAGS, NL4D_VISIBLE_FLAGS]),
            sorted_union(&[NL4D_HIDDEN_FLAGS]),
        ),
        (
            &["tune", "nlmeans"],
            sorted_union(&[
                GLOBAL_FLAGS,
                TUNE_GLOBAL_FLAGS,
                COMMON_FLAGS,
                NLMEANS_VISIBLE_FLAGS,
            ]),
            Vec::new(),
        ),
        (
            &["tune", "nlmeans-hq"],
            sorted_union(&[
                GLOBAL_FLAGS,
                TUNE_GLOBAL_FLAGS,
                COMMON_FLAGS,
                NLMEANS_HQ_VISIBLE_FLAGS,
            ]),
            sorted_union(&[NLMEANS_HQ_HIDDEN_FLAGS]),
        ),
    ];

    for (path, expected_visible, expected_hidden) in cases {
        let (visible, hidden) = subcommand_flag_sets(&cmd, path);

        assert_eq!(visible, *expected_visible, "visible flags for {path:?}");
        assert_eq!(hidden, *expected_hidden, "hidden flags for {path:?}");
    }

    for path in [&["nlmeans-hq"][..], &["tune", "nlmeans-hq"][..]] {
        let (visible, hidden) = subcommand_flag_sets(&cmd, path);

        assert!(
            !visible.iter().any(|name| name == "no-auto-strength"),
            "no-auto-strength must not be visible on {path:?}"
        );
        assert!(
            !hidden.iter().any(|name| name == "no-auto-strength"),
            "no-auto-strength must not be hidden on {path:?}"
        );
    }
}

#[test]
fn command_for_update_preserves_nlmeans_hq_hidden_flag_sets() {
    let mut cmd = Args::command_for_update();
    cmd.build();

    let (visible, hidden) = subcommand_flag_sets(&cmd, &["nlmeans-hq"]);
    let expected_visible = sorted_union(&[GLOBAL_FLAGS, COMMON_FLAGS, NLMEANS_HQ_VISIBLE_FLAGS]);
    let expected_hidden = sorted_union(&[NLMEANS_HQ_HIDDEN_FLAGS]);

    assert_eq!(visible, expected_visible);
    assert_eq!(hidden, expected_hidden);
}

#[test]
fn rendered_short_and_long_help_match_visible_option_headers() {
    let mut cmd = Args::command();
    cmd.build();

    let cases: &[(&[&str], Vec<String>, &[&str])] = &[
        (
            &["nl4d"],
            sorted_union(&[GLOBAL_FLAGS, COMMON_FLAGS, NL4D_VISIBLE_FLAGS]),
            NL4D_HIDDEN_FLAGS,
        ),
        (
            &["nlmeans"],
            sorted_union(&[GLOBAL_FLAGS, COMMON_FLAGS, NLMEANS_VISIBLE_FLAGS]),
            &[],
        ),
        (
            &["nlmeans-hq"],
            sorted_union(&[GLOBAL_FLAGS, COMMON_FLAGS, NLMEANS_HQ_VISIBLE_FLAGS]),
            NLMEANS_HQ_HIDDEN_FLAGS,
        ),
        (
            &["tune", "nl4d"],
            sorted_union(&[GLOBAL_FLAGS, TUNE_GLOBAL_FLAGS, COMMON_FLAGS, NL4D_VISIBLE_FLAGS]),
            NL4D_HIDDEN_FLAGS,
        ),
        (
            &["tune", "nlmeans"],
            sorted_union(&[
                GLOBAL_FLAGS,
                TUNE_GLOBAL_FLAGS,
                COMMON_FLAGS,
                NLMEANS_VISIBLE_FLAGS,
            ]),
            &[],
        ),
        (
            &["tune", "nlmeans-hq"],
            sorted_union(&[
                GLOBAL_FLAGS,
                TUNE_GLOBAL_FLAGS,
                COMMON_FLAGS,
                NLMEANS_HQ_VISIBLE_FLAGS,
            ]),
            NLMEANS_HQ_HIDDEN_FLAGS,
        ),
    ];

    for (path, expected_visible, expected_hidden) in cases {
        let sub = find_subcommand_mut(&mut cmd, path);
        let short_help = sub.render_help().to_string();
        let long_help = sub.render_long_help().to_string();

        for (kind, rendered) in [("short -h", short_help), ("long --help", long_help)] {
            let headers = option_header_long_names(&rendered);

            assert_eq!(headers, *expected_visible, "{kind} option headers for {path:?}");

            for hidden in *expected_hidden {
                assert!(
                    !headers.iter().any(|name| name == hidden),
                    "{kind} for {path:?} must not display hidden flag --{hidden}"
                );
            }

            assert!(
                !headers.iter().any(|name| name == "no-auto-strength"),
                "{kind} for {path:?} must not display removed flag --no-auto-strength"
            );
        }
    }
}

#[test]
fn shell_completions_omit_removed_no_auto_strength() {
    let mut cmd = Args::command();
    let mut buf = Vec::new();
    generate(Shell::Bash, &mut cmd, "av-denoise", &mut buf);

    let script = String::from_utf8(buf).expect("bash completions must be valid UTF-8");

    assert!(!script.is_empty(), "bash completions must be non-empty");
    assert!(script.contains("nl4d"), "completions must include nl4d");
    assert!(script.contains("nlmeans"), "completions must include nlmeans");
    assert!(
        script.contains("nlmeans-hq"),
        "completions must include nlmeans-hq"
    );
    assert!(
        !script.contains("--no-auto-strength"),
        "completions must omit removed --no-auto-strength"
    );
}

#[test]
fn update_from_arg_matches_updates_hidden_nlmeans_hq_flags() {
    let mut args = Args::parse_from(["av-denoise", "nlmeans-hq", "-i", "-"]);

    args.try_update_from([
        "av-denoise",
        "nlmeans-hq",
        "-i",
        "-",
        "--temporal-radius",
        "4",
        "--search-radius",
        "3",
        "--patch-radius",
        "2",
        "--self-weight",
        "0.5",
    ])
    .expect("updating hidden nlmeans-hq flags should succeed");

    let Command::NlmeansHq(hq) = &args.command else {
        panic!("expected NlmeansHq command");
    };
    let options = hq.build_options(&args).expect("build_options should succeed");
    let Algorithm::NlmeansHq(hq_options) = options.planes.algorithm else {
        panic!("expected NlmeansHq algorithm");
    };

    assert_eq!(options.planes.mode, DenoisingMode::Temporal { radius: 4 });
    assert_eq!(hq_options.nlm.tuning.search_radius, Some(3));
    assert_eq!(hq_options.nlm.tuning.patch_radius, Some(2));
    assert_eq!(hq_options.nlm.tuning.self_weight, Some(0.5));
}

#[test]
fn tune_subcommands_still_parse_hidden_flags() {
    let nl4d_args = Args::parse_from([
        "av-denoise",
        "tune",
        "nl4d",
        "-i",
        "-",
        "--temporal-radius",
        "4",
        "--spatial-radius",
        "6",
        "--kaiser-beta",
        "3.5",
    ]);
    let Command::Tune(tune) = &nl4d_args.command else {
        panic!("expected Tune command");
    };
    let Some(TuneAlgorithm::Nl4d(nl4d)) = &tune.algorithm else {
        panic!("expected TuneAlgorithm::Nl4d");
    };
    let nl4d_opts = nl4d
        .build_options(&nl4d_args)
        .expect("tune nl4d build_options should succeed");
    let Algorithm::Nl4d(nl4d_algo) = nl4d_opts.planes.algorithm else {
        panic!("expected Algorithm::Nl4d");
    };

    assert_eq!(nl4d_opts.planes.mode, DenoisingMode::Temporal { radius: 4 });
    assert_eq!(nl4d_algo.temporal_radius, 4);
    assert_eq!(nl4d_algo.spatial_radius, 6);
    assert!((nl4d_algo.kaiser_beta - 3.5).abs() < f32::EPSILON);

    let hq_args = Args::parse_from([
        "av-denoise",
        "tune",
        "nlmeans-hq",
        "-i",
        "-",
        "--temporal-radius",
        "4",
        "--search-radius",
        "3",
        "--patch-radius",
        "2",
        "--sigma",
        "5",
    ]);
    let Command::Tune(tune) = &hq_args.command else {
        panic!("expected Tune command");
    };
    let Some(TuneAlgorithm::NlmeansHq(hq)) = &tune.algorithm else {
        panic!("expected TuneAlgorithm::NlmeansHq");
    };
    let hq_opts = hq
        .build_options(&hq_args)
        .expect("tune nlmeans-hq build_options should succeed");
    let Algorithm::NlmeansHq(hq_algo) = hq_opts.planes.algorithm else {
        panic!("expected Algorithm::NlmeansHq");
    };

    assert_eq!(hq_opts.planes.mode, DenoisingMode::Temporal { radius: 4 });
    assert_eq!(hq_algo.nlm.tuning.search_radius, Some(3));
    assert_eq!(hq_algo.nlm.tuning.patch_radius, Some(2));
    assert!(
        matches!(
            hq_algo.hq.sigma_override,
            Some(sigma) if (sigma - 5.0 / 255.0).abs() < f32::EPSILON
        ),
        "expected sigma_override Some(5/255), got {:?}",
        hq_algo.hq.sigma_override
    );
}

#[test]
fn hidden_nl4d_flags_still_parse_and_flow_into_options() {
    let args = Args::parse_from([
        "av-denoise",
        "nl4d",
        "-i",
        "-",
        "--temporal-radius",
        "3",
        "--spatial-radius",
        "6",
        "--lambda-ht",
        "2.5",
        "--luma-lambda-ht",
        "2.8",
        "--chroma-lambda-ht",
        "2.1",
        "--sigma",
        "5",
        "--sigma-scale",
        "1.2",
        "--luma-sigma-scale",
        "1.1",
        "--chroma-sigma-scale",
        "0.9",
        "--c-min",
        "0.15",
        "--kaiser-beta",
        "3.5",
        "--no-frame-spectrum",
        "--no-pooled-threshold",
    ]);
    let Command::Nl4d(nl4d) = &args.command else {
        panic!("expected Nl4d command");
    };
    let opts = nl4d.build_options(&args).expect("build_options should succeed");
    let Algorithm::Nl4d(nl4d_opts) = opts.planes.algorithm else {
        panic!("expected Algorithm::Nl4d");
    };

    assert_eq!(opts.planes.mode, DenoisingMode::Temporal { radius: 3 });
    assert_eq!(nl4d_opts.temporal_radius, 3);
    assert_eq!(nl4d_opts.spatial_radius, 6);
    assert_eq!(nl4d_opts.lambda_ht, Some(2.5));
    assert_eq!(opts.planes.luma_lambda_ht, Some(2.8));
    assert_eq!(opts.planes.chroma_lambda_ht, Some(2.1));
    assert!(
        matches!(
            nl4d_opts.sigma,
            Some(sigma) if (sigma - 5.0 / 255.0).abs() < f32::EPSILON
        ),
        "expected sigma Some(5/255), got {:?}",
        nl4d_opts.sigma
    );
    assert!((nl4d_opts.sigma_scale - 1.2).abs() < f32::EPSILON);
    assert_eq!(opts.planes.luma_sigma_scale, Some(1.1));
    assert_eq!(opts.planes.chroma_sigma_scale, Some(0.9));
    assert!((nl4d_opts.c_min - 0.15).abs() < f32::EPSILON);
    assert!((nl4d_opts.kaiser_beta - 3.5).abs() < f32::EPSILON);
    assert!(!nl4d_opts.frame_spectrum);
    assert!(!nl4d_opts.pooled_threshold);
}
