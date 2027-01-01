use std::collections::HashSet;
use std::ops::Deref;

use av_denoise::TuningMode;
use av_denoise::tune::tuning_mode_from_env;
use avtbx_bestsource::IndexCache;

use super::InputSource;

/// Flags shared by every denoising subcommand.
#[derive(Debug, Clone, clap::Args)]
pub struct CommonArgs {
    /// Where to read frames from.
    ///
    /// A path opens the file with BestSource. Any container or codec
    /// supported by FFmpeg works.
    ///
    /// `-` or `pipe:0` reads a y4m stream from standard input.
    ///
    /// `pipe:N` for `N` of 3 or above reads a y4m stream from an
    /// inherited file descriptor.
    ///
    /// Every input is split by scene, piped or not.
    ///
    /// A file whose name would otherwise be read as a pipe is
    /// reachable by prefixing it, for example `./-`.
    ///
    /// The source's bit depth is detected automatically. 8, 10, and
    /// 12-bit sources are supported and the output keeps the source's
    /// depth. Other depths are rejected with an error.
    #[arg(short, long)]
    pub input: InputSource,

    /// How many scenes to clean in parallel.
    ///
    /// Each worker uses its own GPU memory for the frame ring
    /// buffer, so higher values trade GPU memory for throughput.
    /// On Vulkan with two or more workers, workers share one device
    /// with per-worker compute queues when the GPU exposes at least
    /// two, and otherwise open separate devices unless
    /// `--shared-device` is set.
    ///
    /// `1` is valid and useful for debugging. When unset, defaults to 1 for 4K
    /// inputs or GPUs with 4 GiB or less of working memory, and 2 otherwise.
    #[arg(short = 'W', long, value_parser = parse_workers)]
    pub workers: Option<usize>,

    /// How much memory frames in flight may occupy.
    ///
    /// A frame counts against this from the moment it is decoded until
    /// it has been written, so the budget covers the staging queues,
    /// each worker's GPU pipeline, and the reordering buffer together.
    ///
    /// Takes a size such as `8GB`, `4.5GiB`, or `512MB`, or a plain
    /// byte count. `GB` is 10^9 while `GiB` is 2^30, and the two differ
    /// by 7%.
    ///
    /// Lower it when several `av-denoise` processes share a machine, as
    /// Av1an chunking does. Raise it when one run has the machine to
    /// itself and the decoder is the bottleneck.
    ///
    /// When unset, defaults to 1 GiB on GPUs with 8 GiB or less of working
    /// memory, and 1.625 GiB otherwise.
    #[arg(long, value_name = "SIZE", value_parser = parse_frame_budget)]
    pub frame_budget: Option<u64>,

    /// Whether to tune the kernels for this device before denoising.
    ///
    /// `auto` times several kernel variants on the first frames when this configuration has no
    /// stored results, saves the fastest correct ones next to the kernel cache, then denoises.
    /// Later runs on the same device load them and skip tuning. `cached` uses stored results only.
    /// `off` always runs the untuned kernels.
    ///
    /// Tuning carries over between runs only while the compilation cache is on. With
    /// `AV_DENOISE_CACHE=off`, every run tunes from scratch and stores nothing.
    ///
    /// Some tuned kernels add in a different order, so output can differ from `off` by rounding, and
    /// `--deterministic` keeps it bit identical.
    ///
    /// The `AV_DENOISE_TUNE` environment variable overrides this flag.
    #[arg(long, value_name = "MODE", default_value = "auto", value_parser = parse_tuning_mode)]
    pub tune: TuningMode,

    /// Runs only kernels whose output is bit identical to the untuned kernels.
    #[arg(long)]
    pub deterministic: bool,

    /// Prints where the time went at the end of the run.
    ///
    /// Shows, per plane and per frame, the host time blocked on GPU
    /// readbacks and the host time spent building and queuing work. It
    /// also shows how busy the GPU was where the device has timestamps,
    /// and the frames per second. The report goes to stderr.
    #[arg(long)]
    pub timing_report: bool,

    /// Forces every worker onto one shared GPU device.
    ///
    /// On Vulkan GPUs with two or more compute queues, workers already
    /// share one device with per-worker queues by default (unless
    /// `--deterministic` is set). On single-queue GPUs, this flag
    /// prevents extra workers from opening separate devices, saving
    /// about 30 MiB of GPU memory per extra worker.
    #[arg(long)]
    pub shared_device: bool,

    /// Never read or write a BestSource index beside the input file.
    #[arg(long)]
    pub no_index_cache: bool,
}

pub(super) fn parse_tuning_mode(raw: &str) -> Result<TuningMode, String> {
    raw.parse()
}

pub(super) fn parse_workers(raw: &str) -> Result<usize, String> {
    let workers: usize = raw.parse().map_err(|_| format!("{raw} is not a whole number"))?;
    if workers == 0 {
        return Err("--workers must be at least 1".to_owned());
    }

    Ok(workers)
}

impl CommonArgs {
    /// Where BestSource keeps its index for a file input.
    pub fn index_cache(&self) -> IndexCache {
        if self.no_index_cache {
            return IndexCache::Disabled;
        }

        IndexCache::BesideSource
    }

    /// The tuning mode, with `AV_DENOISE_TUNE` applied.
    pub fn tuning_mode(&self) -> TuningMode {
        tuning_mode_from_env(self.tune)
    }
}

/// Reads a size string such as `8GB` into a byte count.
fn parse_frame_budget(raw: &str) -> Result<u64, String> {
    raw.parse::<bytesize::ByteSize>()
        .map(|size| size.as_u64())
        .map_err(|_| {
            format!(
                "invalid frame budget '{raw}'. Give a size such as 8GB, 4.5GiB, or 512MB, or a plain \
                 byte count"
            )
        })
}

/// Wraps a flattened [clap::Args] struct so every argument it registers is hidden from `--help`.
#[derive(Debug, Clone)]
pub struct HiddenArgs<T>(pub T);

impl<T> Deref for HiddenArgs<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T: clap::FromArgMatches> clap::FromArgMatches for HiddenArgs<T> {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        T::from_arg_matches(matches).map(Self)
    }

    fn from_arg_matches_mut(matches: &mut clap::ArgMatches) -> Result<Self, clap::Error> {
        T::from_arg_matches_mut(matches).map(Self)
    }

    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        self.0.update_from_arg_matches(matches)
    }

    fn update_from_arg_matches_mut(&mut self, matches: &mut clap::ArgMatches) -> Result<(), clap::Error> {
        self.0.update_from_arg_matches_mut(matches)
    }
}

impl<T: clap::Args> clap::Args for HiddenArgs<T> {
    fn augment_args(cmd: clap::Command) -> clap::Command {
        hide_added_args(cmd, T::augment_args)
    }

    fn augment_args_for_update(cmd: clap::Command) -> clap::Command {
        hide_added_args(cmd, T::augment_args_for_update)
    }

    fn group_id() -> Option<clap::Id> {
        T::group_id()
    }
}

fn hide_added_args(cmd: clap::Command, augment: fn(clap::Command) -> clap::Command) -> clap::Command {
    let existing: HashSet<clap::Id> = cmd.get_arguments().map(|arg| arg.get_id().clone()).collect();
    let cmd = augment(cmd);

    cmd.mut_args(|arg| {
        if existing.contains(arg.get_id()) {
            arg
        } else {
            arg.hide(true)
        }
    })
}
