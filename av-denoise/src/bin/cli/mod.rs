mod common;
mod input;
mod list_devices;
mod nl4d;
mod nlmeans;
mod nlmeans_hq;
mod synthesize;
mod tune;

#[cfg(test)]
mod tests;

use std::path::PathBuf;

pub use av_denoise::Preset;
use av_denoise::accelerate::{Accelerator, get_default_accelerators};
use av_denoise::{ChannelIntent, Device, PlaneOptions};
use clap::{Parser, Subcommand};
use clap_complete::Shell;

pub use self::common::CommonArgs;
pub use self::input::InputSource;
pub use self::list_devices::run_list_devices;
pub use self::nl4d::Nl4dArgs;
pub use self::nlmeans::NlmeansArgs;
pub use self::nlmeans_hq::NlmeansHqArgs;
pub use self::synthesize::{
    Av1ApplyArgs,
    ExplicitGlobalFlags,
    SynthesizeArgs,
    log_runs,
    run_synthesize,
    seed_scorer,
};
#[cfg(all(test, feature = "vulkan"))]
pub use self::synthesize::{Av1FgsArgs, ReportArgs, report_text};
#[cfg(test)]
pub use self::synthesize::{DEFAULT_BASE_CACHE_MB, GrainFitArgs, GrainPlane, SynthesizeKind};
pub use self::tune::{TuneArgs, run_tune};

/// Controls which progress indicators are drawn on a terminal.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ProgressMode {
    /// Shows indexing and tuning progress, leaving denoising off.
    #[default]
    Auto,
    /// Shows indexing, tuning, and denoising progress.
    On,
    /// Disables all progress indicators.
    Off,
}

/// The options a denoising run takes.
#[derive(Debug, Clone)]
pub struct RunOptions {
    pub planes: PlaneOptions,
    /// Which progress indicators to draw.
    pub progress: ProgressMode,
    /// Where to write the grain data file, when one was asked for.
    pub avds: Option<PathBuf>,
    /// Whether to print the timing report at the end of the run.
    pub timing_report: bool,
    /// Whether every worker shares one GPU device.
    pub shared_device: bool,
}

/// Which planes to clean up.
#[derive(Debug, Copy, Clone, PartialEq, Eq, clap::ValueEnum)]
pub enum CliChannelMode {
    /// Clean only the brightness plane (Y). Colour passes through.
    Luma,
    /// Clean only the colour planes (U, V). Brightness passes through.
    Chroma,
}

/// Turns the `--channel-mode` list into the planes to denoise.
pub fn resolve_channel_intent(modes: &[CliChannelMode]) -> Result<ChannelIntent, anyhow::Error> {
    if modes.is_empty() {
        anyhow::bail!("--channel-mode must contain at least one value");
    }

    let has_luma = modes.contains(&CliChannelMode::Luma);
    let has_chroma = modes.contains(&CliChannelMode::Chroma);
    let luma_count = modes.iter().filter(|mode| **mode == CliChannelMode::Luma).count();
    let chroma_count = modes
        .iter()
        .filter(|mode| **mode == CliChannelMode::Chroma)
        .count();

    if luma_count > 1 || chroma_count > 1 {
        anyhow::bail!("--channel-mode entries must be unique");
    }

    let intent = match (has_luma, has_chroma) {
        (true, true) => ChannelIntent::LumaChroma,
        (true, false) => ChannelIntent::Luma,
        (false, true) => ChannelIntent::Chroma,
        (false, false) => unreachable!("empty list rejected above"),
    };

    Ok(intent)
}

/// The help heading of the global options that set up denoising.
const DENOISE_OPTIONS: &str = "Denoise options";

#[derive(Debug, Parser)]
#[command(about = "Fast and efficient video denoising", long_about = None, version)]
pub struct Args {
    /// Speed vs quality dial for `nlmeans` and `nlmeans-hq`.
    ///
    /// `veryfast` is the fastest and lowest-quality end of the dial.
    /// It uses no temporal window.
    ///
    /// Going up the list widens the temporal window, from a 1-frame
    /// radius at `fast` to an 8-frame radius at `veryslow`. `slow` and
    /// `veryslow` also widen the search radius.
    ///
    /// `nl4d` runs only `base`, the default.
    #[arg(
        long,
        env = "AVD_PRESET",
        default_value = "base",
        global = true,
        help_heading = DENOISE_OPTIONS
    )]
    pub preset: Preset,

    /// Which hardware backends to try, in order of preference.
    ///
    /// The first backend that initialises is used. If none work the
    /// program exits with an error.
    ///
    /// The list is comma-separated, for example `vulkan` or `metal`.
    #[arg(
        short = 'A',
        long,
        env = "AVD_ACCELERATORS",
        value_delimiter = ',',
        default_values_t = get_default_accelerators(),
        global = true,
        help_heading = DENOISE_OPTIONS
    )]
    pub accelerators: Vec<Accelerator>,

    /// Which device to use on the chosen backend.
    ///
    /// `default` lets the backend pick.
    ///
    /// `discrete[:N]` picks the Nth discrete GPU (default 0).
    /// Works on CUDA, ROCm, and Vulkan.
    ///
    /// `integrated[:N]` picks the Nth integrated GPU. Vulkan only.
    ///
    /// `virtual[:N]` picks the Nth virtual GPU. Vulkan only.
    ///
    /// `cpu` picks a software device where the platform offers one,
    /// such as lavapipe under Vulkan. It is for testing the pipeline,
    /// not for real encodes.
    #[arg(
        short,
        long,
        env = "AVD_DEVICE",
        default_value = "default",
        global = true,
        help_heading = DENOISE_OPTIONS
    )]
    pub device: Device,

    /// Which planes of the video to clean (comma-separated).
    ///
    /// `luma` cleans only the brightness plane. Colour passes through
    /// untouched, which is cheaper when only luma carries grain.
    ///
    /// `chroma` cleans only the colour planes at their native size.
    ///
    /// `luma,chroma` cleans both as two independent passes. This is the
    /// default and is usually what you want for noisy footage.
    #[arg(
        long,
        env = "AVD_CHANNEL_MODE",
        value_enum,
        value_delimiter = ',',
        default_value = "luma,chroma",
        global = true,
        help_heading = DENOISE_OPTIONS
    )]
    pub channel_mode: Vec<CliChannelMode>,

    /// Controls which progress indicators are drawn on a terminal.
    ///
    /// `auto` (default) shows indexing and tuning progress in a terminal while keeping denoising
    /// progress off, so piped encodes stay readable.
    ///
    /// `on` enables indexing, tuning, and denoising progress in a terminal.
    ///
    /// `off` disables all progress indicators. When stderr is not a terminal, all progress
    /// indicators are disabled regardless of this setting.
    #[arg(
        long,
        env = "AVD_PROGRESS",
        value_enum,
        default_value_t = ProgressMode::Auto,
        global = true,
        help_heading = DENOISE_OPTIONS
    )]
    pub progress: ProgressMode,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Denoise with plain non-local means.
    ///
    /// `nlmeans` compares small patches of pixels and averages the ones
    /// that look alike, either inside a single frame or across a
    /// temporal window. Its weighting is fixed and takes no noise measurement.
    Nlmeans(NlmeansArgs),

    /// Denoise with non-local means that measures the noise itself.
    ///
    /// `nlmeans-hq` takes the same patch search as `nlmeans`, and calibrates
    /// its weighting to the noise level measured in each scene. It follows
    /// motion between frames and weights each neighbour by how well it
    /// matched.
    #[command(name = "nlmeans-hq")]
    NlmeansHq(NlmeansHqArgs),

    /// Denoise by grouping matching patches across several noisy frames.
    ///
    /// Patches are grouped straight out of the noisy frames, and no
    /// non-local means pass runs. `nl4d` measures the noise level,
    /// tracks motion, and scores how well each neighbour frame matches,
    /// the same way `nlmeans-hq` does. Each group searches the centre
    /// frame spatially and each neighbour frame around where a patch is
    /// predicted to have moved, then the group's coefficients are shrunk
    /// jointly.
    ///
    /// Motion tracking is always on, and the temporal window always
    /// reaches at least one frame, which this algorithm needs.
    Nl4d(Nl4dArgs),

    /// Tune the kernels for this device ahead of a denoising run.
    ///
    /// Denoising runs tune on their own first frames when nothing is stored, which slows their
    /// start. Running this once beforehand, with the same options and a representative clip,
    /// moves that cost out of the encode. `--show` prints what is stored and `--clear` deletes it.
    Tune(TuneArgs),

    /// Build grain outputs from a grain data file written by `--export-avds`.
    ///
    /// `report` and `av1-apply --table` run strictly on CPU. `av1-fgs` uses a GPU for fast 512x512
    /// FFT seed scoring when available (honoring `--accelerators` and `--device`, with automatic CPU
    /// fallback). `av1-apply --avds` uses `--accelerators`, `--device`, and `--progress` for
    /// closed-loop GPU grain measurement and seed scoring.
    Synthesize(SynthesizeArgs),

    /// List the devices each backend can see on this machine.
    ///
    /// Every row names a device in the spelling `--device` takes, next
    /// to the backends that offer it. `--accelerators` narrows which
    /// backends are asked.
    ///
    /// Ordinals are counted per backend, so the same row under two
    /// backends is not always the same physical card.
    ListDevices,

    /// Generate shell completions for the given shell.
    ///
    /// Prints the completion script to stdout. Redirect to a file
    /// or source directory as needed by your shell.
    Completions { shell: Shell },
}
