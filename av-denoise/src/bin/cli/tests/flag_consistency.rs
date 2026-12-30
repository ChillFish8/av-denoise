use std::collections::BTreeMap;
use std::path::PathBuf;

use av_denoise::Device;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use av_denoise::accelerate::Accelerator;
use clap::error::ErrorKind;
use clap::{CommandFactory, Parser};
use clap_complete::Shell;

use crate::cli::tune::TuneAlgorithm;
use crate::cli::{Args, Command, InputSource, SynthesizeKind};

const ALLOWED_SHORTS: &[char] = &['A', 'd', 'i', 'o', 'W', 'h', 'V'];

const EXPECTED_COMMAND_PATHS: &[&[&str]] = &[
    &[],
    &["completions"],
    &["list-devices"],
    &["nl4d"],
    &["nlmeans"],
    &["nlmeans-hq"],
    &["synthesize"],
    &["synthesize", "av1-apply"],
    &["synthesize", "av1-fgs"],
    &["synthesize", "report"],
    &["tune"],
    &["tune", "nl4d"],
    &["tune", "nlmeans"],
    &["tune", "nlmeans-hq"],
];

fn expected_long_for_short(short: char) -> &'static str {
    match short {
        'A' => "accelerators",
        'd' => "device",
        'i' => "input",
        'o' => "output",
        'W' => "workers",
        'h' => "help",
        'V' => "version",
        other => panic!("unexpected short flag -{other}"),
    }
}

fn assert_command_short_flags(cmd: &clap::Command, path: &[&str]) {
    let mut seen_shorts: BTreeMap<char, String> = BTreeMap::new();

    for arg in cmd.get_arguments() {
        let long = arg.get_long();

        match long {
            Some("input") => assert_eq!(
                arg.get_short(),
                Some('i'),
                "command {path:?}: --input must define short -i"
            ),
            Some("output") => assert_eq!(
                arg.get_short(),
                Some('o'),
                "command {path:?}: --output must define short -o"
            ),
            Some("workers") => assert_eq!(
                arg.get_short(),
                Some('W'),
                "command {path:?}: --workers must define short -W"
            ),
            Some("accelerators") => assert_eq!(
                arg.get_short(),
                Some('A'),
                "command {path:?}: --accelerators must define short -A"
            ),
            Some("device") => assert_eq!(
                arg.get_short(),
                Some('d'),
                "command {path:?}: --device must define short -d"
            ),
            _ => {},
        }

        let shorts = arg
            .get_short()
            .into_iter()
            .chain(arg.get_all_short_aliases().into_iter().flatten());

        for short in shorts {
            assert!(
                ALLOWED_SHORTS.contains(&short),
                "command {path:?}: arg {:?} uses non-canonical short flag -{short}",
                arg.get_id()
            );
            assert_eq!(
                long,
                Some(expected_long_for_short(short)),
                "command {path:?}: short flag -{short} must belong to --{}, found {long:?}",
                expected_long_for_short(short)
            );

            if let Some(previous) = seen_shorts.insert(short, arg.get_id().to_string()) {
                panic!(
                    "command {path:?}: duplicate short flag -{short} on args {previous:?} and {:?}",
                    arg.get_id()
                );
            }
        }
    }
}

fn walk_commands(cmd: &clap::Command, prefix: &[&str], visited: &mut Vec<Vec<String>>) {
    visited.push(prefix.iter().map(|segment| (*segment).to_owned()).collect());
    assert_command_short_flags(cmd, prefix);

    for sub in cmd.get_subcommands() {
        let name = sub.get_name();
        if name == "help" {
            continue;
        }

        let mut next = prefix.to_vec();
        next.push(name);
        walk_commands(sub, &next, visited);
    }
}

fn extract_common(args: &Args) -> (&InputSource, Option<usize>) {
    match &args.command {
        Command::Nlmeans(nlmeans) => (&nlmeans.common.input, nlmeans.common.workers),
        Command::NlmeansHq(hq) => (&hq.common.input, hq.common.workers),
        Command::Nl4d(nl4d) => (&nl4d.common.input, nl4d.common.workers),
        Command::Tune(tune) => match &tune.algorithm {
            Some(TuneAlgorithm::Nlmeans(nlmeans)) => (&nlmeans.common.input, nlmeans.common.workers),
            Some(TuneAlgorithm::NlmeansHq(hq)) => (&hq.common.input, hq.common.workers),
            Some(TuneAlgorithm::Nl4d(nl4d)) => (&nl4d.common.input, nl4d.common.workers),
            None => panic!("expected a tune algorithm subcommand"),
        },
        other => panic!("expected a denoising or tune algorithm command, got {other:?}"),
    }
}

#[test]
fn cli_tree_has_no_conflicts_and_follows_short_flag_convention() {
    Args::command().debug_assert();

    let mut root = Args::command();
    root.build();

    let mut visited = Vec::new();
    walk_commands(&root, &[], &mut visited);
    visited.sort();

    let expected: Vec<Vec<String>> = EXPECTED_COMMAND_PATHS
        .iter()
        .map(|path| path.iter().map(|segment| (*segment).to_owned()).collect())
        .collect();

    assert_eq!(
        visited, expected,
        "visited CLI command paths must stay exhaustive"
    );
}

#[test]
fn synthesize_av1_fgs_short_and_long_flags_parse_identically() {
    let short = Args::try_parse_from([
        "av-denoise",
        "synthesize",
        "av1-fgs",
        "-i",
        "run.avds",
        "-o",
        "grain.tbl",
        "-d",
        "cpu",
    ])
    .expect("short flags parse on synthesize av1-fgs");
    let long = Args::try_parse_from([
        "av-denoise",
        "-d",
        "cpu",
        "synthesize",
        "av1-fgs",
        "--input",
        "run.avds",
        "--output",
        "grain.tbl",
    ])
    .expect("long flags parse on synthesize av1-fgs");

    let Command::Synthesize(short_synth) = &short.command else {
        panic!("expected synthesize command for short flags");
    };
    let SynthesizeKind::Av1Fgs(short_fgs) = &short_synth.kind else {
        panic!("expected av1-fgs subcommand for short flags");
    };
    let Command::Synthesize(long_synth) = &long.command else {
        panic!("expected synthesize command for long flags");
    };
    let SynthesizeKind::Av1Fgs(long_fgs) = &long_synth.kind else {
        panic!("expected av1-fgs subcommand for long flags");
    };

    assert_eq!(short_fgs.input, PathBuf::from("run.avds"));
    assert_eq!(short_fgs.output, PathBuf::from("grain.tbl"));
    assert_eq!(short.device, Device::Cpu);
    assert_eq!(short_fgs.input, long_fgs.input);
    assert_eq!(short_fgs.output, long_fgs.output);
    assert_eq!(short.device, long.device);

    #[cfg(feature = "vulkan")]
    {
        let short_accel = Args::try_parse_from([
            "av-denoise",
            "synthesize",
            "av1-fgs",
            "-i",
            "run.avds",
            "-o",
            "grain.tbl",
            "-A",
            "vulkan",
        ])
        .expect("short -A vulkan parses on synthesize av1-fgs");
        let long_accel = Args::try_parse_from([
            "av-denoise",
            "--accelerators",
            "vulkan",
            "synthesize",
            "av1-fgs",
            "--input",
            "run.avds",
            "--output",
            "grain.tbl",
        ])
        .expect("long --accelerators vulkan parses on synthesize av1-fgs");

        assert_eq!(short_accel.accelerators, vec![Accelerator::Vulkan]);
        assert_eq!(short_accel.accelerators, long_accel.accelerators);
    }

    #[cfg(feature = "metal")]
    {
        let short_accel = Args::try_parse_from([
            "av-denoise",
            "synthesize",
            "av1-fgs",
            "-i",
            "run.avds",
            "-o",
            "grain.tbl",
            "-A",
            "metal",
        ])
        .expect("short -A metal parses on synthesize av1-fgs");
        let long_accel = Args::try_parse_from([
            "av-denoise",
            "--accelerators",
            "metal",
            "synthesize",
            "av1-fgs",
            "--input",
            "run.avds",
            "--output",
            "grain.tbl",
        ])
        .expect("long --accelerators metal parses on synthesize av1-fgs");

        assert_eq!(short_accel.accelerators, vec![Accelerator::Metal]);
        assert_eq!(short_accel.accelerators, long_accel.accelerators);
    }
}

#[test]
fn synthesize_report_short_and_long_flags_parse_identically() {
    let short = Args::try_parse_from([
        "av-denoise",
        "synthesize",
        "report",
        "-i",
        "run.avds",
        "-o",
        "report.jsonl",
        "-d",
        "cpu",
    ])
    .expect("short flags parse on synthesize report");
    let long = Args::try_parse_from([
        "av-denoise",
        "-d",
        "cpu",
        "synthesize",
        "report",
        "--input",
        "run.avds",
        "--output",
        "report.jsonl",
    ])
    .expect("long flags parse on synthesize report");

    let Command::Synthesize(short_synth) = &short.command else {
        panic!("expected synthesize command for short flags");
    };
    let SynthesizeKind::Report(short_report) = &short_synth.kind else {
        panic!("expected report subcommand for short flags");
    };
    let Command::Synthesize(long_synth) = &long.command else {
        panic!("expected synthesize command for long flags");
    };
    let SynthesizeKind::Report(long_report) = &long_synth.kind else {
        panic!("expected report subcommand for long flags");
    };

    assert_eq!(short_report.input, PathBuf::from("run.avds"));
    assert_eq!(short_report.output, PathBuf::from("report.jsonl"));
    assert_eq!(short.device, Device::Cpu);
    assert_eq!(short_report.input, long_report.input);
    assert_eq!(short_report.output, long_report.output);
    assert_eq!(short.device, long.device);
}

#[test]
fn synthesize_av1_apply_short_and_long_flags_parse_identically_and_table_conflicts_with_short_workers() {
    let short = Args::try_parse_from([
        "av-denoise",
        "synthesize",
        "av1-apply",
        "-i",
        "enc.ivf",
        "--avds",
        "src.avds",
        "-o",
        "out.ivf",
        "-W",
        "2",
        "-d",
        "cpu",
    ])
    .expect("short flags parse on synthesize av1-apply");
    let long = Args::try_parse_from([
        "av-denoise",
        "--device",
        "cpu",
        "synthesize",
        "av1-apply",
        "--input",
        "enc.ivf",
        "--avds",
        "src.avds",
        "--output",
        "out.ivf",
        "--workers",
        "2",
    ])
    .expect("long flags parse on synthesize av1-apply");

    let Command::Synthesize(short_synth) = &short.command else {
        panic!("expected synthesize command for short flags");
    };
    let SynthesizeKind::Av1Apply(short_apply) = &short_synth.kind else {
        panic!("expected av1-apply subcommand for short flags");
    };
    let Command::Synthesize(long_synth) = &long.command else {
        panic!("expected synthesize command for long flags");
    };
    let SynthesizeKind::Av1Apply(long_apply) = &long_synth.kind else {
        panic!("expected av1-apply subcommand for long flags");
    };

    assert_eq!(short_apply.input, PathBuf::from("enc.ivf"));
    assert_eq!(short_apply.output, PathBuf::from("out.ivf"));
    assert_eq!(short_apply.workers, Some(2));
    assert_eq!(short.device, Device::Cpu);
    assert_eq!(short_apply.input, long_apply.input);
    assert_eq!(short_apply.output, long_apply.output);
    assert_eq!(short_apply.workers, long_apply.workers);
    assert_eq!(short.device, long.device);

    let conflict = Args::try_parse_from([
        "av-denoise",
        "synthesize",
        "av1-apply",
        "-i",
        "enc.ivf",
        "--table",
        "grain.tbl",
        "-o",
        "out.ivf",
        "-W",
        "2",
    ])
    .expect_err("--table must conflict with short -W");

    assert_eq!(conflict.kind(), ErrorKind::ArgumentConflict);
}

#[test]
fn denoise_and_tune_subcommands_parse_short_and_long_flags_identically() {
    let prefixes: &[&[&str]] = &[
        &["nlmeans"],
        &["nlmeans-hq"],
        &["nl4d"],
        &["tune", "nlmeans"],
        &["tune", "nlmeans-hq"],
        &["tune", "nl4d"],
    ];

    for prefix in prefixes {
        let mut short_argv = vec!["av-denoise"];
        short_argv.extend_from_slice(prefix);
        short_argv.extend_from_slice(&["-i", "clip.mkv", "-W", "2", "-d", "cpu"]);

        let mut long_argv = vec!["av-denoise"];
        long_argv.extend_from_slice(prefix);
        long_argv.extend_from_slice(&["--input", "clip.mkv", "--workers", "2", "--device", "cpu"]);

        let short = Args::try_parse_from(&short_argv)
            .unwrap_or_else(|error| panic!("short flags failed for {prefix:?}: {error}"));
        let long = Args::try_parse_from(&long_argv)
            .unwrap_or_else(|error| panic!("long flags failed for {prefix:?}: {error}"));

        let (short_input, short_workers) = extract_common(&short);
        let (long_input, long_workers) = extract_common(&long);

        assert_eq!(short_input, &InputSource::File(PathBuf::from("clip.mkv")));
        assert_eq!(short_workers, Some(2));
        assert_eq!(short.device, Device::Cpu);
        assert_eq!(short_input, long_input, "input parity for {prefix:?}");
        assert_eq!(short_workers, long_workers, "workers parity for {prefix:?}");
        assert_eq!(short.device, long.device, "device parity for {prefix:?}");
    }

    let show_short = Args::try_parse_from(["av-denoise", "tune", "--show", "-d", "cpu"])
        .expect("tune --show -d cpu parses");
    let show_long = Args::try_parse_from(["av-denoise", "tune", "--show", "--device", "cpu"])
        .expect("tune --show --device cpu parses");
    assert_eq!(show_short.device, Device::Cpu);
    assert_eq!(show_short.device, show_long.device);

    let clear_short = Args::try_parse_from(["av-denoise", "tune", "--clear", "-d", "cpu"])
        .expect("tune --clear -d cpu parses");
    let clear_long = Args::try_parse_from(["av-denoise", "tune", "--clear", "--device", "cpu"])
        .expect("tune --clear --device cpu parses");
    assert_eq!(clear_short.device, Device::Cpu);
    assert_eq!(clear_short.device, clear_long.device);

    let list_short = Args::try_parse_from(["av-denoise", "list-devices", "-d", "cpu"])
        .expect("list-devices -d cpu parses");
    let list_long = Args::try_parse_from(["av-denoise", "list-devices", "--device", "cpu"])
        .expect("list-devices --device cpu parses");
    assert_eq!(list_short.device, Device::Cpu);
    assert_eq!(list_short.device, list_long.device);

    let comp_short = Args::try_parse_from(["av-denoise", "completions", "bash", "-d", "cpu"])
        .expect("completions bash -d cpu parses");
    let comp_long = Args::try_parse_from(["av-denoise", "completions", "bash", "--device", "cpu"])
        .expect("completions bash --device cpu parses");
    let Command::Completions { shell: short_shell } = comp_short.command else {
        panic!("expected completions for short flags");
    };
    let Command::Completions { shell: long_shell } = comp_long.command else {
        panic!("expected completions for long flags");
    };

    assert_eq!(short_shell, Shell::Bash);
    assert_eq!(short_shell, long_shell);
    assert_eq!(comp_short.device, Device::Cpu);
    assert_eq!(comp_short.device, comp_long.device);
}

#[test]
fn workers_zero_is_rejected_at_parse_time_on_every_subcommand() {
    let bases: &[&[&str]] = &[
        &["nlmeans", "-i", "clip.mkv"],
        &["nlmeans-hq", "-i", "clip.mkv"],
        &["nl4d", "-i", "clip.mkv"],
        &["tune", "nlmeans", "-i", "clip.mkv"],
        &["tune", "nlmeans-hq", "-i", "clip.mkv"],
        &["tune", "nl4d", "-i", "clip.mkv"],
        &[
            "synthesize",
            "av1-apply",
            "-i",
            "enc.ivf",
            "--avds",
            "src.avds",
            "-o",
            "out.ivf",
        ],
    ];

    for base in bases {
        for flag in ["--workers", "-W"] {
            let mut argv = vec!["av-denoise"];
            argv.extend_from_slice(base);
            argv.extend_from_slice(&[flag, "0"]);

            let Err(err) = Args::try_parse_from(&argv) else {
                panic!("{base:?} with {flag} 0 must fail at parse time");
            };

            assert_eq!(
                err.kind(),
                ErrorKind::ValueValidation,
                "{base:?} with {flag} 0 must fail with ValueValidation, got {err}"
            );
        }
    }
}
