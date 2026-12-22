//! The `av-denoise` command line tool.

mod cli;
mod pipeline;
mod progress;
mod y4m_format;

use avtbx_bestsource::IndexCache;
use clap::{CommandFactory, FromArgMatches};
use tracing_subscriber::EnvFilter;

use self::cli::{
    Args,
    Command,
    ExplicitGlobalFlags,
    InputSource,
    RunOptions,
    run_list_devices,
    run_synthesize,
    run_tune,
};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Runs the scene-parallel pipeline on an input.
fn run_input(
    opts: &RunOptions,
    input: &InputSource,
    cache: IndexCache,
    workers: Option<usize>,
    frame_budget: Option<u64>,
) -> Result<(), anyhow::Error> {
    tracing::info!(input = %input, "reading input");

    pipeline::run(opts, input, cache, workers, frame_budget)
}

fn main() -> anyhow::Result<()> {
    let matches = Args::command().get_matches();
    let explicit_globals = ExplicitGlobalFlags::from_matches(&matches);
    let args = Args::from_arg_matches(&matches)?;

    if std::env::var("RUST_LOG").is_err() {
        let default_filter = match args.command {
            Command::ListDevices => "warn",
            _ => "info,wgpu_hal=warn,naga=warn",
        };

        // SAFETY: still single-threaded, no other thread can race the env mutation.
        unsafe { std::env::set_var("RUST_LOG", default_filter) };
    }

    let env_filter = EnvFilter::from_default_env();
    let log_writer = progress::tracing_writer();
    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_writer(log_writer)
        .init();

    if matches!(args.command, Command::ListDevices) {
        let table = run_list_devices(&args.accelerators);
        print!("{table}");
        return Ok(());
    }

    if let Command::Completions { shell } = &args.command {
        let mut cmd = Args::command();
        clap_complete::generate(*shell, &mut cmd, "av-denoise", &mut std::io::stdout());
        return Ok(());
    }

    if let Command::Synthesize(synthesize) = &args.command {
        return run_synthesize(synthesize, &args, explicit_globals);
    }

    run_command(&args)
}

/// Runs a command that denoises or tunes, once the kernel cache is installed.
fn run_command(args: &Args) -> anyhow::Result<()> {
    if let Command::Tune(tune) = &args.command {
        return run_tune(tune, args);
    }

    let (opts, input, cache, workers, frame_budget) = match &args.command {
        Command::Nlmeans(nlm) => (
            nlm.build_options(args)?,
            &nlm.common.input,
            nlm.common.index_cache(),
            nlm.common.workers,
            nlm.common.frame_budget,
        ),
        Command::NlmeansHq(hq) => (
            hq.build_options(args)?,
            &hq.common.input,
            hq.common.index_cache(),
            hq.common.workers,
            hq.common.frame_budget,
        ),
        Command::Nl4d(nl4d) => (
            nl4d.build_options(args)?,
            &nl4d.common.input,
            nl4d.common.index_cache(),
            nl4d.common.workers,
            nl4d.common.frame_budget,
        ),
        // Handled above, before any denoising options are built.
        Command::ListDevices => unreachable!(),
        // Handled above, before any denoising options are built.
        Command::Tune(_) => unreachable!(),
        // Handled before the kernel cache is installed.
        Command::Synthesize(_) => unreachable!(),
        // Handled above, before any denoising options are built.
        Command::Completions { .. } => unreachable!(),
    };

    run_input(&opts, input, cache, workers, frame_budget)
}
