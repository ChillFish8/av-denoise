use std::fs::File;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};

use anyhow::Context;
use av_denoise::avds::{
    AV1_CHROMA_TABLE_GROUPS,
    AV1_TABLE_GROUPS,
    AvdsFrame,
    AvdsGroup,
    AvdsMeta,
    DEFAULT_FINE_NOISE,
    DEFAULT_STRENGTH,
    FitOptions,
    GrainMode,
    GrainRun,
    MAX_STRENGTH,
    REPORT_GROUPS,
    StaticGrain,
    av1_table_with_scorer,
    chroma_unavailable,
    read_avds_groups,
    report_rows,
};
use av_denoise::grain::{
    CpuSeedScorer,
    DEFAULT_APPLY_PASSES,
    DEFAULT_TOLERANCE,
    DEFAULT_WINDOW_FRAMES,
    GpuSeedScorer,
    MAX_APPLY_PASSES,
    MAX_TOLERANCE,
    MAX_WINDOW_FRAMES,
    MIN_TOLERANCE,
    MIN_WINDOW_FRAMES,
    RefineOptions,
    SeedScorer,
};
use av_denoise::tune::tuning_mode_from_env;
use av_denoise::{FrameGrain, TuningMode, open_client};
use clap::parser::ValueSource;

use super::Args;
use super::common::{parse_tuning_mode, parse_workers};
use crate::pipeline::StagedFile;

/// Default RAM budget in MiB for cached grain-free base windows (`1 GiB`).
pub const DEFAULT_BASE_CACHE_MB: usize = 1024;
const MAX_BASE_CACHE_MB: usize = 65_536;

/// Builds grain outputs from a grain data file.
#[derive(Debug, clap::Args)]
pub struct SynthesizeArgs {
    /// The output to build.
    #[command(subcommand)]
    pub kind: SynthesizeKind,
}

#[derive(Debug, clap::Subcommand)]
pub enum SynthesizeKind {
    /// Write an AV1 film grain table.
    ///
    /// Apply it directly to an AV1 IVF bitstream with `av-denoise synthesize av1-apply --table <PATH>`.
    /// Its timestamps suit constant frame rate video.
    Av1Fgs(Av1FgsArgs),
    /// Apply AV1 film grain directly to an AV1 IVF bitstream from an `.avds` file or a `filmgrn1` table.
    #[command(name = "av1-apply")]
    Av1Apply(Av1ApplyArgs),
    /// Write the per-frame grain report as JSON lines.
    Report(ReportArgs),
}

/// Grain-fitting options shared between `synthesize av1-fgs` and `synthesize av1-apply`.
#[derive(Debug, Clone, clap::Args)]
pub struct GrainFitArgs {
    /// Which planes get grain (comma-separated), `luma` or `luma,chroma`.
    ///
    /// Chroma grain needs 4:2:0 video with chroma measured. Otherwise a warning is logged and only
    /// luma gets grain.
    #[arg(long, value_enum, value_delimiter = ',', default_value = "luma,chroma")]
    pub planes: Vec<GrainPlane>,

    /// How much of the fine, fresh scan noise floor is left out of the grain's texture, between 0
    /// and 1.
    ///
    /// The floor is the white, uncorrelated part of the measured grain. `0` (default) preserves
    /// the measured texture faithfully. Values like `0.3` to `0.5` strip white scanner noise on
    /// coarse film scans while keeping the measured strength.
    #[arg(
        long,
        value_name = "AMOUNT",
        default_value_t = DEFAULT_FINE_NOISE,
        value_parser = parse_fine_noise_floor,
        allow_negative_numbers = true
    )]
    pub fine_noise_floor: f64,

    /// How strong the grain is, as a multiple of the source's, between 0 and 4.
    ///
    /// 1 matches the source's grain. A lower value suits an encode that keeps some grain itself.
    #[arg(
        long,
        value_name = "FACTOR",
        default_value_t = DEFAULT_STRENGTH,
        value_parser = parse_strength,
        allow_negative_numbers = true
    )]
    pub strength: f64,

    /// The bit depth the source was stored at, between 1 and 16, replacing the one in the file.
    ///
    /// The grain strength is read with the source's rounding to whole codes taken into account.
    /// The file holds the depth for integer sources, and a float source writes none, so nothing is
    /// rounded unless this is set.
    #[arg(long, value_name = "BITS", value_parser = parse_bit_depth)]
    pub bit_depth: Option<u32>,

    /// Treat the whole clip's grain as static, one pattern held on every frame.
    #[arg(
        long = "static",
        conflicts_with_all = ["no_static", "static_scenes", "static_frames"]
    )]
    pub static_grain: bool,

    /// Turn static grain detection off, so only declared scenes and frames are static.
    #[arg(long)]
    pub no_static: bool,

    /// Scenes whose grain is static (comma-separated), each a scene number or a `first:last` range.
    ///
    /// Scene numbers are the ones `synthesize report` prints. A range includes both ends.
    #[arg(
        long,
        value_name = "SCENES",
        value_delimiter = ',',
        value_parser = parse_scene_range
    )]
    pub static_scenes: Vec<RangeInclusive<u64>>,

    /// Frames whose grain is static (comma-separated), each a frame number or a `first:last` range.
    ///
    /// Frame numbers count output frames from 0. A range includes both ends.
    #[arg(
        long,
        value_name = "FRAMES",
        value_delimiter = ',',
        value_parser = parse_frame_range
    )]
    pub static_frames: Vec<RangeInclusive<u64>>,
}

/// The options of `synthesize av1-fgs`.
#[derive(Debug, clap::Args)]
pub struct Av1FgsArgs {
    /// The grain data file written by `--export-avds`.
    #[arg(short, long, value_name = "PATH")]
    pub input: PathBuf,

    /// Where to write the `filmgrn1` table.
    #[arg(short, long, value_name = "PATH")]
    pub output: PathBuf,

    #[command(flatten)]
    pub fit: GrainFitArgs,
}

/// The options of `synthesize av1-apply`.
#[derive(Debug, clap::Args)]
pub struct Av1ApplyArgs {
    /// Input AV1 `.ivf` bitstream file.
    #[arg(short, long, value_name = "PATH")]
    pub input: PathBuf,

    /// Source `.avds` grain data file written by `nl4d --export-avds`.
    #[arg(
        long,
        value_name = "PATH",
        required_unless_present = "table",
        conflicts_with = "table"
    )]
    pub avds: Option<PathBuf>,

    /// Pre-built AV1 `filmgrn1` grain table file to apply verbatim (CPU-only, no fitting or GPU).
    #[arg(
        long,
        value_name = "PATH",
        required_unless_present = "avds",
        conflicts_with_all = [
            "avds",
            "export_table",
            "passes",
            "window_frames",
            "tolerance",
            "temp_dir",
            "workers",
            "tune",
            "deterministic",
            "shared_device",
            "skip_base_scan",
            "base_cache_mb",
            "planes",
            "fine_noise_floor",
            "strength",
            "bit_depth",
            "static_grain",
            "no_static",
            "static_scenes",
            "static_frames",
        ]
    )]
    pub table: Option<PathBuf>,

    /// Override stream frame rate when mapping `--table` timestamps (`NUM` or `NUM/DEN`, e.g. `24000/1001`).
    #[arg(
        long,
        value_name = "NUM[/DEN]",
        value_parser = parse_fps,
        conflicts_with = "avds",
        allow_negative_numbers = true
    )]
    pub fps: Option<(u64, u64)>,

    /// Output AV1 `.ivf` file with converged film grain synthesis parameters.
    #[arg(short, long, value_name = "PATH")]
    pub output: PathBuf,

    /// Optional path to also export the converged `filmgrn1` grain table.
    #[arg(long, value_name = "PATH")]
    pub export_table: Option<PathBuf>,

    /// Maximum closed-loop refinement passes (`0` applies safeguarded open-loop without GPU).
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_APPLY_PASSES,
        value_parser = parse_passes
    )]
    pub passes: u32,

    /// Representative frames sampled per unconverged scene/segment (`8` to `48`).
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_WINDOW_FRAMES,
        value_parser = parse_window_frames
    )]
    pub window_frames: u32,

    /// Relative luma sigma convergence tolerance (`0.01` to `0.5`).
    #[arg(
        long,
        value_name = "FRAC",
        default_value_t = DEFAULT_TOLERANCE,
        value_parser = parse_tolerance,
        allow_negative_numbers = true
    )]
    pub tolerance: f64,

    /// Optional directory for temporary pass IVFs (defaults to system temp directory).
    #[arg(long, value_name = "PATH")]
    pub temp_dir: Option<PathBuf>,

    /// How many GPU measurement workers to run in parallel during closed-loop passes.
    #[arg(short = 'W', long, value_parser = parse_workers)]
    pub workers: Option<usize>,

    /// Whether to tune kernels before closed-loop GPU measurement (`auto`, `cached`, or `off`).
    #[arg(long, value_name = "MODE", default_value = "auto", value_parser = parse_tuning_mode)]
    pub tune: TuningMode,

    /// Runs only kernels whose output is bit identical to the untuned kernels.
    #[arg(long)]
    pub deterministic: bool,

    /// Forces every worker onto one shared GPU device.
    #[arg(long)]
    pub shared_device: bool,

    /// Skip the Pass-0 nl4d base scan of the input IVF. Assumes the encode is already grain-free
    /// and runs Passes 1..=N with zero nl4d denoising.
    #[arg(long)]
    pub skip_base_scan: bool,

    /// Maximum RAM budget in MiB for cached grain-free base windows (`0` disables caching).
    #[arg(
        long,
        value_name = "MB",
        default_value_t = DEFAULT_BASE_CACHE_MB,
        value_parser = parse_base_cache_mb,
        allow_negative_numbers = true
    )]
    pub base_cache_mb: usize,

    #[command(flatten)]
    pub fit: GrainFitArgs,
}

/// Which global denoising flags were explicitly passed on the command line (ignoring env vars and
/// defaults).
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct ExplicitGlobalFlags {
    pub channel_mode: bool,
    pub preset: bool,
}

impl ExplicitGlobalFlags {
    /// Inspects `matches` to record whether `--channel-mode` or `--preset` came from CLI args.
    pub fn from_matches(matches: &clap::ArgMatches) -> Self {
        Self::from_sources(
            matches.value_source("channel_mode"),
            matches.value_source("preset"),
        )
    }

    /// Classifies explicit CLI flags from their `clap` value sources, ignoring env vars and
    /// defaults.
    pub fn from_sources(channel_mode: Option<ValueSource>, preset: Option<ValueSource>) -> Self {
        Self {
            channel_mode: channel_mode == Some(ValueSource::CommandLine),
            preset: preset == Some(ValueSource::CommandLine),
        }
    }
}

/// The options of `synthesize report`.
#[derive(Debug, clap::Args)]
pub struct ReportArgs {
    /// The grain data file written by `--export-avds`.
    #[arg(short, long, value_name = "PATH")]
    pub input: PathBuf,

    /// Where to write the report, one JSON line per frame.
    ///
    /// Each line holds the source's luma grain strength, the Cb and Cr strengths when chroma was
    /// denoised, and how much grain stays unchanged from 1 to 8 frames either side of the frame.
    #[arg(short, long, value_name = "PATH")]
    pub output: PathBuf,
}

/// A plane that can get grain.
#[derive(Debug, Copy, Clone, PartialEq, Eq, clap::ValueEnum)]
pub enum GrainPlane {
    Luma,
    Chroma,
}

impl GrainFitArgs {
    /// The fit options the arguments ask for, refusing chroma without luma.
    pub fn fit_options(&self) -> Result<FitOptions, anyhow::Error> {
        if !self.planes.contains(&GrainPlane::Luma) {
            anyhow::bail!("--planes needs luma, chroma grain follows the luma entries");
        }

        let chroma = self.planes.contains(&GrainPlane::Chroma);
        let static_grain = if self.static_grain {
            StaticGrain::All
        } else if self.no_static {
            StaticGrain::Off
        } else {
            StaticGrain::Detect
        };
        let options = FitOptions::with_fine_noise(self.fine_noise_floor)
            .with_chroma(chroma)
            .with_strength(self.strength)
            .with_static_grain(static_grain)
            .with_static_scenes(self.static_scenes.clone())
            .with_static_frames(self.static_frames.clone());

        let Some(bit_depth) = self.bit_depth else {
            return Ok(options);
        };

        let depth_options = options.with_bit_depth(bit_depth);
        Ok(depth_options)
    }
}

impl Av1FgsArgs {
    /// The fit options the arguments ask for, refusing chroma without luma.
    pub(super) fn fit_options(&self) -> Result<FitOptions, anyhow::Error> {
        self.fit.fit_options()
    }
}

impl Av1ApplyArgs {
    /// Closed-loop refinement options derived from these arguments.
    pub fn refine_options(&self) -> RefineOptions {
        RefineOptions {
            max_passes: self.passes,
            window_frames: self.window_frames,
            tolerance: self.tolerance,
        }
    }

    /// Tuning mode with `AV_DENOISE_TUNE` applied.
    pub fn tuning_mode(&self) -> TuningMode {
        tuning_mode_from_env(self.tune)
    }

    /// Maximum RAM budget in bytes for cached grain-free base windows.
    pub fn base_cache_bytes(&self) -> usize {
        self.base_cache_mb.saturating_mul(1024 * 1024)
    }
}

/// Runs `av-denoise synthesize`.
pub fn run_synthesize(
    args: &SynthesizeArgs,
    globals: &Args,
    explicit: ExplicitGlobalFlags,
) -> Result<(), anyhow::Error> {
    match &args.kind {
        SynthesizeKind::Av1Fgs(av1_fgs) => write_av1_table(av1_fgs, globals),
        SynthesizeKind::Av1Apply(av1_apply) => {
            warn_explicit_global_flags(explicit, av1_apply.table.is_some());
            crate::pipeline::run_av1_apply(av1_apply, globals)
        },
        SynthesizeKind::Report(report) => write_report(report),
    }
}

pub(super) fn warn_explicit_global_flags(explicit: ExplicitGlobalFlags, table_mode: bool) {
    if explicit.channel_mode {
        if table_mode {
            tracing::warn!("--channel-mode is ignored by synthesize av1-apply --table");
        } else {
            tracing::warn!("--channel-mode is ignored by synthesize av1-apply; use --planes instead");
        }
    }

    if explicit.preset {
        if table_mode {
            tracing::warn!("--preset is ignored by synthesize av1-apply --table");
        } else {
            tracing::warn!(
                "--preset is ignored by synthesize av1-apply; closed-loop measurement always runs nl4d base"
            );
        }
    }
}

/// Builds the GPU seed scorer for `globals`, falling back to CPU FFT when no GPU is available.
pub fn seed_scorer(globals: &Args) -> Box<dyn SeedScorer> {
    match open_client(&globals.accelerators, &globals.device)
        .map_err(anyhow::Error::from)
        .and_then(|client| GpuSeedScorer::new(client).map_err(anyhow::Error::from))
    {
        Ok(gpu) => Box::new(gpu),
        Err(error) => {
            tracing::info!(%error, "GPU seed scoring unavailable; falling back to CPU FFT");
            Box::new(CpuSeedScorer)
        },
    }
}

fn write_av1_table(args: &Av1FgsArgs, globals: &Args) -> Result<(), anyhow::Error> {
    let mut options = args.fit_options()?;
    let output = StagedFile::create(&args.output, "grain table")?;
    let groups: &[AvdsGroup] = if options.chroma {
        &AV1_CHROMA_TABLE_GROUPS
    } else {
        &AV1_TABLE_GROUPS
    };
    let (meta, rows) = read_file(&args.input, groups)?;

    if options.chroma {
        let unavailable = chroma_unavailable(&meta, &rows);
        if let Some(reason) = unavailable {
            tracing::warn!("chroma grain is not written, {reason}");
            options = options.with_chroma(false);
        }
    }

    let mut scorer = seed_scorer(globals);
    let table = av1_table_with_scorer(&meta, rows, &options, scorer.as_mut())?;
    warn_on_empty_table(&table.text);
    log_runs(&table.runs);

    output.commit(table.text.as_bytes())
}

/// Logs one line for every run of frames.
pub fn log_runs(runs: &[GrainRun]) {
    for run in runs {
        let first_frame = run.first_frame;
        let last_frame = run.last_frame;
        let mode = match run.mode {
            GrainMode::Fresh => "fresh",
            GrainMode::Frozen => "frozen",
        };

        tracing::info!("frames {first_frame} to {last_frame} {mode}");
    }
}

fn write_report(args: &ReportArgs) -> Result<(), anyhow::Error> {
    let output = StagedFile::create(&args.output, "grain report")?;
    let (_, rows) = read_file(&args.input, &REPORT_GROUPS)?;

    let report = report_rows(rows);
    let text = report_text(&report)?;

    output.commit(text.as_bytes())
}

/// Warns when `table` is a `filmgrn1` table with no entries.
fn warn_on_empty_table(table: &str) {
    if table == "filmgrn1\n" {
        tracing::warn!("no grain could be measured, writing an empty grain table");
    }
}

/// The report text, one JSON line per row.
pub fn report_text(rows: &[FrameGrain]) -> Result<String, anyhow::Error> {
    let mut text = String::new();
    for row in rows {
        let line = serde_json::to_string(row).context("unable to encode a grain report row")?;
        text.push_str(&line);
        text.push('\n');
    }

    Ok(text)
}

/// The file's metadata and rows, with only the columns of `groups`.
pub(super) fn read_file(
    path: &Path,
    groups: &[AvdsGroup],
) -> Result<(AvdsMeta, Vec<AvdsFrame>), anyhow::Error> {
    let shown_path = path.display();
    let file =
        File::open(path).with_context(|| format!("unable to open the grain data file at {shown_path}"))?;

    read_avds_groups(file, groups)
        .with_context(|| format!("unable to read the grain data file at {shown_path}"))
}

fn parse_fine_noise_floor(text: &str) -> Result<f64, String> {
    let amount: f64 = text.parse().map_err(|_| format!("{text} is not a number"))?;
    if !(0.0..=1.0).contains(&amount) {
        return Err(format!("{amount} is not between 0 and 1"));
    }

    Ok(amount)
}

fn parse_bit_depth(text: &str) -> Result<u32, String> {
    let bits: u32 = text
        .parse()
        .map_err(|_| format!("{text} is not a whole number"))?;
    if !(1..=16).contains(&bits) {
        return Err(format!("{bits} is not between 1 and 16"));
    }

    Ok(bits)
}

fn parse_strength(text: &str) -> Result<f64, String> {
    let factor: f64 = text.parse().map_err(|_| format!("{text} is not a number"))?;
    if !(0.0..=MAX_STRENGTH).contains(&factor) {
        return Err(format!("{factor} is not between 0 and {MAX_STRENGTH}"));
    }

    Ok(factor)
}

fn parse_scene_range(text: &str) -> Result<RangeInclusive<u64>, String> {
    parse_range(text, "scene")
}

fn parse_frame_range(text: &str) -> Result<RangeInclusive<u64>, String> {
    parse_range(text, "frame")
}

/// A `first:last` range, or a lone number as a range of one.
fn parse_range(text: &str, kind: &str) -> Result<RangeInclusive<u64>, String> {
    let not_a_range = || format!("{text:?} is not a {kind} range");
    let (first_text, last_text) = text.split_once(':').unwrap_or((text, text));

    let first: u64 = first_text.parse().map_err(|_| not_a_range())?;
    let last: u64 = last_text.parse().map_err(|_| not_a_range())?;
    if last < first {
        return Err(format!("the {kind} range {text:?} ends before it starts"));
    }

    Ok(first..=last)
}

fn parse_passes(text: &str) -> Result<u32, String> {
    let passes: u32 = text
        .parse()
        .map_err(|_| format!("{text} is not a whole number"))?;
    if passes > MAX_APPLY_PASSES {
        return Err(format!("{passes} is not between 0 and {MAX_APPLY_PASSES}"));
    }

    Ok(passes)
}

fn parse_window_frames(text: &str) -> Result<u32, String> {
    let frames: u32 = text
        .parse()
        .map_err(|_| format!("{text} is not a whole number"))?;
    if !(MIN_WINDOW_FRAMES..=MAX_WINDOW_FRAMES).contains(&frames) {
        return Err(format!(
            "{frames} is not between {MIN_WINDOW_FRAMES} and {MAX_WINDOW_FRAMES}"
        ));
    }

    Ok(frames)
}

fn parse_tolerance(text: &str) -> Result<f64, String> {
    let tol: f64 = text.parse().map_err(|_| format!("{text} is not a number"))?;
    if !(MIN_TOLERANCE..=MAX_TOLERANCE).contains(&tol) {
        return Err(format!(
            "{tol} is not between {MIN_TOLERANCE} and {MAX_TOLERANCE}"
        ));
    }

    Ok(tol)
}

fn parse_base_cache_mb(text: &str) -> Result<usize, String> {
    let mb: usize = text
        .parse()
        .map_err(|_| format!("{text} is not a whole number"))?;
    if mb > MAX_BASE_CACHE_MB {
        return Err(format!("{mb} is not between 0 and {MAX_BASE_CACHE_MB}"));
    }

    Ok(mb)
}

fn parse_fps(text: &str) -> Result<(u64, u64), String> {
    let invalid = || {
        format!(
            "invalid frame rate {text:?}; expected a positive integer NUM or rational NUM/DEN (e.g. 24000/1001)"
        )
    };

    if let Some((num_text, den_text)) = text.split_once('/') {
        let num: u64 = num_text.parse().map_err(|_| invalid())?;
        let den: u64 = den_text.parse().map_err(|_| invalid())?;
        if num == 0 || den == 0 {
            return Err(invalid());
        }

        return Ok((num, den));
    }

    let num: u64 = text.parse().map_err(|_| invalid())?;
    if num == 0 {
        return Err(invalid());
    }

    Ok((num, 1))
}
