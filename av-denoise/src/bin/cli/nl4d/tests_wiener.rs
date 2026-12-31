use std::fmt::Debug;
use std::sync::{Arc, Mutex};

use av_denoise::{Algorithm, StabilizeSmoothing, StabilizeStrength, WienerStrength};
use clap::Parser;
use clap::error::ErrorKind;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

use super::*;
use crate::cli::Command;
use crate::cli::tune::TuneAlgorithm;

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
fn wiener_strength_flags_parse_off_numeric_levels_and_case_insensitive_aliases() {
    let (args, nl4d) = parse(&[]);
    let run = nl4d.build_options(&args).expect("default nl4d");
    let Algorithm::Nl4d(opts) = run.planes.algorithm else {
        panic!("expected Algorithm::Nl4d");
    };
    assert_eq!(opts.wiener, None);
    assert_eq!(run.planes.luma_wiener, None);
    assert_eq!(run.planes.chroma_wiener, None);

    let (args, nl4d) = parse(&[
        "--wiener-strength",
        "off",
        "--luma-wiener-strength",
        "HIGH",
        "--chroma-wiener-strength",
        "off",
    ]);
    let run = nl4d.build_options(&args).expect("parse off and overrides");
    let Algorithm::Nl4d(opts) = run.planes.algorithm else {
        panic!("expected Algorithm::Nl4d");
    };
    assert_eq!(opts.wiener, None);
    assert_eq!(run.planes.luma_wiener, Some(Some(WienerStrength::HIGH)));
    assert_eq!(run.planes.chroma_wiener, Some(None));

    for level in WienerStrength::MIN..=WienerStrength::MAX {
        let token = level.to_string();
        let (args, nl4d) = parse(&["--wiener-strength", &token]);
        let run = nl4d.build_options(&args).expect("numeric level");
        let Algorithm::Nl4d(opts) = run.planes.algorithm else {
            panic!("expected Algorithm::Nl4d");
        };
        assert_eq!(opts.wiener, Some(WienerStrength::new(level).expect("valid")));
    }

    let aliases = [
        ("verylow", WienerStrength::VERY_LOW),
        ("VeryLow", WienerStrength::VERY_LOW),
        ("low", WienerStrength::LOW),
        ("LOW", WienerStrength::LOW),
        ("medium", WienerStrength::MEDIUM),
        ("Medium", WienerStrength::MEDIUM),
        ("high", WienerStrength::HIGH),
        ("HIGH", WienerStrength::HIGH),
        ("veryhigh", WienerStrength::VERY_HIGH),
        ("VeRyHiGh", WienerStrength::VERY_HIGH),
    ];

    for (raw, expected) in aliases {
        let (args, nl4d) = parse(&["--wiener-strength", raw]);
        let run = nl4d.build_options(&args).expect("alias");
        let Algorithm::Nl4d(opts) = run.planes.algorithm else {
            panic!("expected Algorithm::Nl4d");
        };
        assert_eq!(opts.wiener, Some(expected), "alias={raw}");
    }
}

#[test]
fn wiener_strength_flags_reject_invalid_tokens() {
    let rejected = ["0", "11", "very-low", "very-high", "very_low", "very_high", ""];
    for flag in [
        "--wiener-strength",
        "--luma-wiener-strength",
        "--chroma-wiener-strength",
    ] {
        for bad in rejected {
            let err = parse_err(&[flag, bad]);
            assert_eq!(
                err.kind(),
                ErrorKind::ValueValidation,
                "flag={flag} bad={bad:?} got {err}"
            );
        }
    }
}

#[test]
fn wiener_strength_does_not_satisfy_stabilize_smoothing_and_coexists_with_stabilize() {
    let (args, nl4d) = parse(&["--wiener-strength", "medium", "--stabilize-smoothing", "5"]);
    let err = nl4d
        .build_options(&args)
        .expect_err("wiener + stabilize-smoothing without stabilize-strength must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("stabilize_smoothing") && msg.contains("stabilize_strength"),
        "unexpected error: {msg}"
    );

    let (ok_args, ok_nl4d) = parse(&[
        "--wiener-strength",
        "medium",
        "--stabilize-strength",
        "low",
        "--stabilize-smoothing",
        "5",
    ]);
    let run = ok_nl4d
        .build_options(&ok_args)
        .expect("wiener + stabilize + smoothing succeeds");
    let Algorithm::Nl4d(opts) = run.planes.algorithm else {
        panic!("expected Algorithm::Nl4d");
    };
    assert_eq!(opts.wiener, Some(WienerStrength::MEDIUM));
    assert_eq!(opts.stabilize, Some(StabilizeStrength::LOW));
    assert_eq!(
        opts.stabilize_smoothing,
        StabilizeSmoothing::new(5).expect("level 5")
    );
}

#[test]
fn tune_nl4d_forwards_wiener_flags_and_nlmeans_rejects_them() {
    let tune_args = Args::parse_from([
        "av-denoise",
        "tune",
        "nl4d",
        "-i",
        "-",
        "--wiener-strength",
        "high",
        "--luma-wiener-strength",
        "veryhigh",
        "--chroma-wiener-strength",
        "off",
    ]);
    let Command::Tune(tune) = &tune_args.command else {
        panic!("expected Command::Tune");
    };
    let Some(TuneAlgorithm::Nl4d(nl4d)) = &tune.algorithm else {
        panic!("expected TuneAlgorithm::Nl4d");
    };
    let run = nl4d.build_options(&tune_args).expect("tune nl4d build_options");
    let Algorithm::Nl4d(opts) = run.planes.algorithm else {
        panic!("expected Algorithm::Nl4d");
    };
    assert_eq!(opts.wiener, Some(WienerStrength::HIGH));
    assert_eq!(run.planes.luma_wiener, Some(Some(WienerStrength::VERY_HIGH)));
    assert_eq!(run.planes.chroma_wiener, Some(None));

    for subcmd in ["nlmeans", "nlmeans-hq"] {
        for flag in [
            "--wiener-strength",
            "--luma-wiener-strength",
            "--chroma-wiener-strength",
        ] {
            let err = Args::try_parse_from(["av-denoise", subcmd, "-i", "-", flag, "medium"])
                .expect_err("nlmeans must reject wiener flags");
            assert_eq!(
                err.kind(),
                ErrorKind::UnknownArgument,
                "{subcmd} {flag} got {err}"
            );
        }
    }
}

#[test]
fn dead_per_plane_wiener_flags_emit_warnings() {
    let capture = WarningCapture::default();
    let messages = Arc::clone(&capture.messages);

    tracing::subscriber::with_default(capture, || {
        let (luma_args, luma_nl4d) = parse(&["--channel-mode", "luma", "--chroma-wiener-strength", "high"]);
        let _ = luma_nl4d.build_options(&luma_args).expect("luma build");

        let (chroma_args, chroma_nl4d) =
            parse(&["--channel-mode", "chroma", "--luma-wiener-strength", "high"]);
        let _ = chroma_nl4d.build_options(&chroma_args).expect("chroma build");
    });

    let recorded = messages.lock().expect("lock warnings");
    assert!(
        recorded
            .iter()
            .any(|msg| msg.contains("--chroma-wiener-strength") && msg.contains("chroma")),
        "expected dead chroma wiener warning, got {recorded:?}"
    );
    assert!(
        recorded
            .iter()
            .any(|msg| msg.contains("--luma-wiener-strength") && msg.contains("luma")),
        "expected dead luma wiener warning, got {recorded:?}"
    );
}
