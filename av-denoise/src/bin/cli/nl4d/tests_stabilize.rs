use std::fmt::Debug;
use std::sync::{Arc, Mutex};

use av_denoise::{StabilizeSmoothing, StabilizeStrength};
use clap::Parser;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

use super::*;
use crate::cli::Command;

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

fn parse_err(extra: &[&str]) -> clap::Error {
    let mut argv = vec!["av-denoise", "nl4d", "-i", "-"];
    argv.extend_from_slice(extra);

    Args::try_parse_from(argv).expect_err("expected clap to reject this argv")
}

#[derive(Default)]
struct WarningCapture {
    messages: Arc<Mutex<Vec<String>>>,
}

#[derive(Default)]
struct MessageVisitor {
    message: String,
}

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }
}

impl Subscriber for WarningCapture {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        if *event.metadata().level() != Level::WARN {
            return;
        }

        let mut visitor = MessageVisitor::default();
        event.record(&mut visitor);
        self.messages.lock().expect("lock warnings").push(visitor.message);
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

#[test]
fn primary_and_british_per_plane_stabilize_flags_parse_levels_presets_and_off() {
    let (args, nl4d) = parse(&[
        "--luma-stabilize-strength",
        "high",
        "--chroma-stabilize-strength",
        "off",
        "--luma-stabilize-smoothing",
        "4",
        "--chroma-stabilize-smoothing",
        "0",
    ]);
    let run = nl4d.build_options(&args).expect("build primary flags");
    assert_eq!(run.planes.luma_stabilize, Some(Some(StabilizeStrength::HIGH)));
    assert_eq!(run.planes.chroma_stabilize, Some(None));
    assert_eq!(
        run.planes.luma_stabilize_smoothing,
        Some(StabilizeSmoothing::new(4).expect("level 4"))
    );
    assert_eq!(
        run.planes.chroma_stabilize_smoothing,
        Some(StabilizeSmoothing::OFF)
    );

    let (uk_args, uk_nl4d) = parse(&[
        "--luma-stabilise-strength",
        "2",
        "--chroma-stabilise-strength",
        "10",
        "--luma-stabilise-smoothing",
        "0",
        "--chroma-stabilise-smoothing",
        "7",
    ]);
    let uk_run = uk_nl4d.build_options(&uk_args).expect("build british aliases");
    assert_eq!(
        uk_run.planes.luma_stabilize,
        Some(Some(StabilizeStrength::VERY_LOW))
    );
    assert_eq!(
        uk_run.planes.chroma_stabilize,
        Some(Some(StabilizeStrength::VERY_HIGH))
    );
    assert_eq!(
        uk_run.planes.luma_stabilize_smoothing,
        Some(StabilizeSmoothing::OFF)
    );
    assert_eq!(
        uk_run.planes.chroma_stabilize_smoothing,
        Some(StabilizeSmoothing::new(7).expect("level 7"))
    );

    let (alias_args, alias_nl4d) = parse(&[
        "--luma-stabilize-strength",
        "high",
        "--chroma-stabilize-strength",
        "medium",
        "--luma-stabilize-smoothing",
        "Low",
        "--chroma-stabilise-smoothing",
        "VERYHIGH",
    ]);
    let alias_run = alias_nl4d
        .build_options(&alias_args)
        .expect("build per-plane smoothing aliases");
    assert_eq!(
        alias_run.planes.luma_stabilize_smoothing,
        Some(StabilizeSmoothing::LOW)
    );
    assert_eq!(
        alias_run.planes.chroma_stabilize_smoothing,
        Some(StabilizeSmoothing::VERY_HIGH)
    );

    let (off_args, off_nl4d) = parse(&[
        "--luma-stabilize-smoothing",
        "off",
        "--chroma-stabilise-smoothing",
        "OFF",
    ]);
    let off_run = off_nl4d
        .build_options(&off_args)
        .expect("build per-plane smoothing off");
    assert_eq!(
        off_run.planes.luma_stabilize_smoothing,
        Some(StabilizeSmoothing::OFF)
    );
    assert_eq!(
        off_run.planes.chroma_stabilize_smoothing,
        Some(StabilizeSmoothing::OFF)
    );
}

#[test]
fn per_plane_stabilize_build_options_truth_table() {
    let accept_cases: &[(&[&str], Option<Option<StabilizeStrength>>)] = &[
        (
            &[
                "--stabilize-strength",
                "8",
                "--stabilize-smoothing",
                "5",
                "--luma-stabilize-strength",
                "off",
            ],
            Some(None),
        ),
        (
            &["--luma-stabilize-strength", "8", "--stabilize-smoothing", "5"],
            Some(Some(StabilizeStrength::HIGH)),
        ),
        (&["--luma-stabilize-smoothing", "0"], None),
    ];

    for (flags, expected_luma) in accept_cases {
        let (args, nl4d) = parse(flags);
        let run = nl4d
            .build_options(&args)
            .unwrap_or_else(|err| panic!("expected {flags:?} to succeed, got {err}"));
        assert_eq!(run.planes.luma_stabilize, *expected_luma, "flags={flags:?}");
    }

    let reject_cases: &[(&[&str], &str)] = &[
        (
            &["--chroma-stabilize-smoothing", "5"],
            "chroma_stabilize_smoothing",
        ),
        (
            &[
                "--luma-stabilize-strength",
                "off",
                "--luma-stabilize-smoothing",
                "3",
            ],
            "luma_stabilize_smoothing",
        ),
        (
            &[
                "--stabilize-strength",
                "8",
                "--stabilize-smoothing",
                "5",
                "--luma-stabilize-strength",
                "off",
                "--chroma-stabilize-strength",
                "off",
            ],
            "stabilize_smoothing requires stabilize_strength",
        ),
    ];

    for (flags, expected) in reject_cases {
        let (args, nl4d) = parse(flags);
        let err = nl4d
            .build_options(&args)
            .expect_err(&format!("expected {flags:?} to fail"));
        assert!(
            err.to_string().contains(expected),
            "flags={flags:?}: expected '{expected}', got '{err}'"
        );
    }

    assert_eq!(
        parse_err(&["--luma-stabilize-strength", "11"]).kind(),
        clap::error::ErrorKind::ValueValidation
    );
    assert_eq!(
        parse_err(&["--chroma-stabilize-smoothing", "11"]).kind(),
        clap::error::ErrorKind::ValueValidation
    );
}

#[test]
fn dead_per_plane_stabilize_flags_emit_warnings_for_inactive_channel_mode() {
    let luma_capture = WarningCapture::default();
    let luma_messages = Arc::clone(&luma_capture.messages);
    tracing::subscriber::with_default(luma_capture, || {
        let (args, nl4d) = parse(&[
            "--channel-mode",
            "luma",
            "--stabilize-strength",
            "8",
            "--chroma-stabilize-strength",
            "4",
            "--chroma-stabilize-smoothing",
            "5",
        ]);
        nl4d.build_options(&args)
            .expect("luma mode with dead chroma flags");
    });

    let warnings = luma_messages.lock().expect("lock");
    assert!(
        warnings
            .iter()
            .any(|msg| msg.contains("--chroma-stabilize-strength")),
        "expected warning for --chroma-stabilize-strength, got {warnings:?}"
    );
    assert!(
        warnings
            .iter()
            .any(|msg| msg.contains("--chroma-stabilize-smoothing")),
        "expected warning for --chroma-stabilize-smoothing, got {warnings:?}"
    );
    drop(warnings);

    let chroma_capture = WarningCapture::default();
    let chroma_messages = Arc::clone(&chroma_capture.messages);
    tracing::subscriber::with_default(chroma_capture, || {
        let (args, nl4d) = parse(&[
            "--channel-mode",
            "chroma",
            "--stabilize-strength",
            "8",
            "--luma-stabilize-strength",
            "4",
            "--luma-stabilize-smoothing",
            "5",
        ]);
        nl4d.build_options(&args)
            .expect("chroma mode with dead luma flags");
    });

    let warnings = chroma_messages.lock().expect("lock");
    assert!(
        warnings
            .iter()
            .any(|msg| msg.contains("--luma-stabilize-strength")),
        "expected warning for --luma-stabilize-strength, got {warnings:?}"
    );
    assert!(
        warnings
            .iter()
            .any(|msg| msg.contains("--luma-stabilize-smoothing")),
        "expected warning for --luma-stabilize-smoothing, got {warnings:?}"
    );
}

#[test]
fn nlmeans_and_nlmeans_hq_reject_per_plane_stabilize_flags_and_aliases() {
    let flags = [
        "--luma-stabilize-strength",
        "--chroma-stabilize-strength",
        "--luma-stabilize-smoothing",
        "--chroma-stabilize-smoothing",
        "--luma-stabilise-strength",
        "--chroma-stabilise-strength",
        "--luma-stabilise-smoothing",
        "--chroma-stabilise-smoothing",
    ];

    for subcommand in ["nlmeans", "nlmeans-hq"] {
        for flag in flags {
            let err = Args::try_parse_from(["av-denoise", subcommand, "-i", "-", flag, "4"])
                .expect_err(&format!("{subcommand} must reject {flag}"));
            assert_eq!(
                err.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{subcommand} {flag}"
            );
        }
    }
}

#[test]
fn tune_nl4d_forwards_per_plane_stabilize_flags_identically() {
    let tune_args = Args::parse_from([
        "av-denoise",
        "tune",
        "nl4d",
        "-i",
        "-",
        "--luma-stabilize-strength",
        "off",
        "--chroma-stabilize-strength",
        "8",
        "--luma-stabilize-smoothing",
        "0",
        "--chroma-stabilize-smoothing",
        "6",
    ]);
    let Command::Tune(tune) = &tune_args.command else {
        panic!("expected tune command");
    };
    let Some(crate::cli::tune::TuneAlgorithm::Nl4d(tune_nl4d)) = &tune.algorithm else {
        panic!("expected tune nl4d algorithm");
    };

    let tune_run = tune_nl4d
        .build_options(&tune_args)
        .expect("build tune nl4d options");

    let (direct_args, direct_nl4d) = parse(&[
        "--luma-stabilize-strength",
        "off",
        "--chroma-stabilize-strength",
        "8",
        "--luma-stabilize-smoothing",
        "0",
        "--chroma-stabilize-smoothing",
        "6",
    ]);
    let direct_run = direct_nl4d
        .build_options(&direct_args)
        .expect("build direct nl4d options");

    assert_eq!(tune_run.planes.luma_stabilize, direct_run.planes.luma_stabilize);
    assert_eq!(
        tune_run.planes.chroma_stabilize,
        direct_run.planes.chroma_stabilize
    );
    assert_eq!(
        tune_run.planes.luma_stabilize_smoothing,
        direct_run.planes.luma_stabilize_smoothing
    );
    assert_eq!(
        tune_run.planes.chroma_stabilize_smoothing,
        direct_run.planes.chroma_stabilize_smoothing
    );
}
