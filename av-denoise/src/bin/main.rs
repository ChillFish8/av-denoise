//! The `av-denoise` command line tool.

mod cli;
#[cfg(feature = "cuda")]
mod libdevice;
mod pipeline;
mod progress;
mod warm_start;
mod y4m_format;

use avtbx_bestsource::IndexCache;
use clap::{CommandFactory, Parser};
use tracing_subscriber::EnvFilter;

use self::cli::{Args, Command, InputSource, RunOptions, run_list_devices, run_synthesize, run_tune};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Scene workers used when `--workers` is not given.
const DEFAULT_WORKERS: usize = 2;

/// Frame budget in bytes used when `--frame-budget` is not given, 1.5 GiB.
const DEFAULT_FRAME_BUDGET_BYTES: u64 = 1536 << 20;

/// Runs the scene-parallel pipeline on an input, with defaults for unset worker and budget flags.
fn run_input(
    opts: &RunOptions,
    input: &InputSource,
    cache: IndexCache,
    workers: Option<usize>,
    frame_budget: Option<u64>,
) -> Result<(), anyhow::Error> {
    let workers = workers.unwrap_or(DEFAULT_WORKERS);
    let frame_budget = frame_budget.unwrap_or(DEFAULT_FRAME_BUDGET_BYTES);

    tracing::info!(input = %input, "reading input");

    pipeline::run(opts, input, cache, workers, frame_budget)
}

fn main() -> anyhow::Result<()> {
    // SAFETY: still single-threaded, no other thread can race the env mutation.
    unsafe { av_denoise::raise_codegen_stack_limit() };

    // SAFETY: still single-threaded, no other thread can race the env mutation.
    #[cfg(feature = "cuda")]
    let libdevice_outcome = unsafe { self::libdevice::point_cuda_path_at_bundle() };

    let args = Args::parse();

    if let Command::Tune(tune) = &args.command
        && let Err(error) = tune.check_conflicts()
    {
        error.exit();
    }

    if std::env::var("RUST_LOG").is_err() {
        // `list-devices` prints only a table, so it runs quieter than a denoising run. The GPU
        // libraries log their own start-up at info level, so a denoising run keeps them to
        // warnings. A target matches by prefix, so `wgpu` also covers `wgpu_core` and `wgpu_hal`.
        let default_filter = match args.command {
            Command::ListDevices => "warn",
            _ => "info,cubecl=warn,wgpu=warn,naga=warn,pliron=warn",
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

    #[cfg(feature = "cuda")]
    if let Err(error) = libdevice_outcome {
        tracing::debug!(%error, "cannot install the bundled libdevice");
    }

    // Listing devices compiles no kernels, so it skips the kernel cache.
    if matches!(args.command, Command::ListDevices) {
        let table = run_list_devices(&args.accelerators);
        print!("{table}");
        return Ok(());
    }

    // Generate shell completions.
    if let Command::Completions { shell } = &args.command {
        let mut cmd = Args::command();
        clap_complete::generate(*shell, &mut cmd, "av-denoise", &mut std::io::stdout());
        return Ok(());
    }

    // Synthesizing reads only the grain data file and opens no device.
    if let Command::Synthesize(synthesize) = &args.command {
        return run_synthesize(synthesize);
    }

    // The first CubeCL client locks the global config, so the cache must be installed before
    // any denoiser is created.
    match av_denoise::install_compilation_cache() {
        Ok(Some(path)) => tracing::info!(?path, "caching compiled kernels"),
        Ok(None) => tracing::info!(
            "kernel caching is off, every run recompiles. Unset {} to turn it back on.",
            av_denoise::CACHE_ENV,
        ),
        Err(error) => {
            let error = anyhow::Error::new(error).context("unable to install the kernel cache");
            return Err(error);
        },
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
