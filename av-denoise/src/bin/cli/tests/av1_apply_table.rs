use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use clap::error::ErrorKind;
use clap::{CommandFactory, Parser};

use crate::cli::synthesize::warn_explicit_global_flags;
use crate::cli::{Args, Av1ApplyArgs, Command, ExplicitGlobalFlags, SynthesizeKind};

fn parse(extra: &[&str]) -> Result<Args, clap::Error> {
    let mut argv = vec!["av-denoise", "synthesize"];
    argv.extend_from_slice(extra);
    Args::try_parse_from(argv)
}

fn parsed_av1_apply(extra: &[&str]) -> Av1ApplyArgs {
    let args = parse(extra).expect("the arguments parse");
    let Command::Synthesize(synthesize) = args.command else {
        panic!("expected synthesize");
    };
    let SynthesizeKind::Av1Apply(av1_apply) = synthesize.kind else {
        panic!("expected av1-apply");
    };

    av1_apply
}

#[derive(Clone, Default)]
struct LogBuffer(Arc<Mutex<Vec<u8>>>);

impl io::Write for LogBuffer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0
            .lock()
            .expect("the log buffer is not poisoned")
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn capture_log<R>(run: impl FnOnce() -> R) -> String {
    let buffer = LogBuffer::default();
    let writer = buffer.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || writer.clone())
        .with_ansi(false)
        .without_time()
        .finish();
    let _ = tracing::subscriber::with_default(subscriber, run);
    let bytes = buffer.0.lock().expect("the log buffer is not poisoned");

    String::from_utf8_lossy(&bytes).into_owned()
}

#[test]
fn cli_command_passes_clap_debug_assert() {
    Args::command().debug_assert();
}

#[test]
fn av1_apply_table_parses_without_avds() {
    let apply = parsed_av1_apply(&[
        "av1-apply",
        "-i",
        "enc.ivf",
        "--table",
        "grain.tbl",
        "-o",
        "out.ivf",
    ]);

    assert_eq!(apply.input, PathBuf::from("enc.ivf"));
    assert_eq!(apply.table, Some(PathBuf::from("grain.tbl")));
    assert_eq!(apply.avds, None);
    assert_eq!(apply.fps, None);
    assert_eq!(apply.output, PathBuf::from("out.ivf"));
}

#[test]
fn av1_apply_requires_either_avds_or_table() {
    let err = parse(&["av1-apply", "-i", "enc.ivf", "-o", "out.ivf"])
        .expect_err("omitting both --avds and --table must fail");
    assert_eq!(err.kind(), ErrorKind::MissingRequiredArgument);
}

#[test]
fn av1_apply_table_conflicts_with_avds_and_all_fitting_and_closed_loop_flags() {
    let base = [
        "av1-apply",
        "-i",
        "enc.ivf",
        "--table",
        "grain.tbl",
        "-o",
        "out.ivf",
    ];
    let conflicting: &[&[&str]] = &[
        &["--avds", "src.avds"],
        &["--export-table", "out.tbl"],
        &["--passes", "2"],
        &["--window-frames", "16"],
        &["--tolerance", "0.1"],
        &["--temp-dir", "/tmp"],
        &["--workers", "2"],
        &["--tune", "off"],
        &["--deterministic"],
        &["--shared-device"],
        &["--skip-base-scan"],
        &["--base-cache-mb", "512"],
        &["--planes", "luma"],
        &["--fine-noise-floor", "0.3"],
        &["--strength", "0.8"],
        &["--bit-depth", "10"],
        &["--static"],
        &["--no-static"],
        &["--static-scenes", "0"],
        &["--static-frames", "0:10"],
    ];

    for extra in conflicting {
        let mut argv = base.to_vec();
        argv.extend_from_slice(extra);
        let err = parse(&argv).expect_err(&format!("expected conflict for {extra:?}"));
        assert_eq!(
            err.kind(),
            ErrorKind::ArgumentConflict,
            "expected ArgumentConflict for {extra:?}, got {err}"
        );
    }
}

#[test]
fn av1_apply_fps_parses_integers_and_rationals_rejects_invalid_and_conflicts_with_avds() {
    let int_fps = parsed_av1_apply(&[
        "av1-apply",
        "-i",
        "enc.ivf",
        "--table",
        "grain.tbl",
        "-o",
        "out.ivf",
        "--fps",
        "24",
    ]);
    assert_eq!(int_fps.fps, Some((24, 1)));

    let rational_fps = parsed_av1_apply(&[
        "av1-apply",
        "-i",
        "enc.ivf",
        "--table",
        "grain.tbl",
        "-o",
        "out.ivf",
        "--fps",
        "24000/1001",
    ]);
    assert_eq!(rational_fps.fps, Some((24_000, 1_001)));

    let base = [
        "av1-apply",
        "-i",
        "enc.ivf",
        "--table",
        "grain.tbl",
        "-o",
        "out.ivf",
    ];
    for bad in ["0", "0/1", "24/0", "-24", "23.976", "24/1/1", "abc"] {
        let mut argv = base.to_vec();
        argv.extend_from_slice(&["--fps", bad]);
        let err = parse(&argv).expect_err(&format!("--fps {bad} must fail"));
        assert_eq!(err.kind(), ErrorKind::ValueValidation, "got {err}");
    }

    let conflict = parse(&[
        "av1-apply",
        "-i",
        "enc.ivf",
        "--avds",
        "src.avds",
        "-o",
        "out.ivf",
        "--fps",
        "24",
    ])
    .expect_err("--fps must conflict with --avds");
    assert_eq!(conflict.kind(), ErrorKind::ArgumentConflict);
}

#[test]
fn av1_apply_table_mode_warns_accurately_on_explicit_global_flags() {
    let explicit = ExplicitGlobalFlags {
        channel_mode: true,
        preset: true,
    };

    let log = capture_log(|| warn_explicit_global_flags(explicit, true));
    assert!(log.contains("--channel-mode"), "got {log}");
    assert!(log.contains("--preset"), "got {log}");
    assert!(
        log.contains("av1-apply --table"),
        "table-mode warning must mention av1-apply --table, got {log}"
    );
    assert!(
        !log.contains("--planes"),
        "table-mode warning must not suggest conflicting --planes, got {log}"
    );
    assert!(
        !log.contains("nl4d"),
        "table-mode warning must not mention closed-loop nl4d, got {log}"
    );
}

#[test]
fn av1_apply_base_cache_mb_defaults_and_validates_bounds() {
    let default_args = parsed_av1_apply(&[
        "av1-apply",
        "-i",
        "enc.ivf",
        "--avds",
        "src.avds",
        "-o",
        "out.ivf",
    ]);
    assert_eq!(default_args.base_cache_mb, 1024);
    assert_eq!(default_args.base_cache_bytes(), 1024 * 1024 * 1024);

    let zero_args = parsed_av1_apply(&[
        "av1-apply",
        "-i",
        "enc.ivf",
        "--avds",
        "src.avds",
        "-o",
        "out.ivf",
        "--base-cache-mb",
        "0",
    ]);
    assert_eq!(zero_args.base_cache_mb, 0);
    assert_eq!(zero_args.base_cache_bytes(), 0);

    let custom_args = parsed_av1_apply(&[
        "av1-apply",
        "-i",
        "enc.ivf",
        "--avds",
        "src.avds",
        "-o",
        "out.ivf",
        "--base-cache-mb",
        "2048",
    ]);
    assert_eq!(custom_args.base_cache_mb, 2048);
    assert_eq!(custom_args.base_cache_bytes(), 2048 * 1024 * 1024);

    for bad in ["-1", "65537", "999999999999999999999", "abc"] {
        let err = parse(&[
            "av1-apply",
            "-i",
            "enc.ivf",
            "--avds",
            "src.avds",
            "-o",
            "out.ivf",
            "--base-cache-mb",
            bad,
        ])
        .expect_err(&format!("--base-cache-mb {bad} must fail"));
        assert_eq!(err.kind(), ErrorKind::ValueValidation, "got {err}");
    }
}
