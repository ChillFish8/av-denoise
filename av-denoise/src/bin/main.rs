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

struct DenoiseRunConfig<'a> {
    opts: RunOptions,
    input: &'a InputSource,
    cache: IndexCache,
    workers: Option<usize>,
    frame_budget: Option<u64>,
}

fn resolve_denoise_run<'a>(args: &'a Args) -> anyhow::Result<DenoiseRunConfig<'a>> {
    match &args.command {
        Command::Nlmeans(nlm) => Ok(DenoiseRunConfig {
            opts: nlm.build_options(args)?,
            input: &nlm.common.input,
            cache: nlm.common.index_cache(),
            workers: nlm.common.workers,
            frame_budget: nlm.common.frame_budget,
        }),
        Command::NlmeansHq(hq) => Ok(DenoiseRunConfig {
            opts: hq.build_options(args)?,
            input: &hq.common.input,
            cache: hq.common.index_cache(),
            workers: hq.common.workers,
            frame_budget: hq.common.frame_budget,
        }),
        Command::Nl4d(nl4d) => Ok(DenoiseRunConfig {
            opts: nl4d.build_options(args)?,
            input: &nl4d.common.input,
            cache: nl4d.common.index_cache(),
            workers: nl4d.common.workers,
            frame_budget: nl4d.common.frame_budget,
        }),
        // Handled above, before any denoising options are built.
        Command::ListDevices | Command::Tune(_) | Command::Synthesize(_) | Command::Completions { .. } => {
            unreachable!()
        },
    }
}

/// Runs a command that denoises or tunes, once the kernel cache is installed.
fn run_command(args: &Args) -> anyhow::Result<()> {
    if let Command::Tune(tune) = &args.command {
        return run_tune(tune, args);
    }

    let config = resolve_denoise_run(args)?;
    run_input(
        &config.opts,
        config.input,
        config.cache,
        config.workers,
        config.frame_budget,
    )
}
