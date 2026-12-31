use av_denoise::{
    ChannelIntent,
    DenoisingMode,
    NlmTuning,
    NlmeansOptions,
    PlaneOptions,
    PrefilterMode,
    nlmeans_search_radius_for,
    nlmeans_temporal_radius_for,
    parse_prefilter,
};

use super::{Args, CommonArgs, Preset, RunOptions, resolve_channel_intent};

/// The everyday flags `nlmeans` and `nlmeans-hq` both display.
#[derive(Debug, Clone, clap::Args)]
pub struct NlmeansSharedArgs {
    /// Reference image used when comparing patches.
    ///
    /// Omitted (the default) means no prefilter.
    ///
    /// `none` forces the noisy input directly (the cheapest option).
    /// This is the same as leaving the flag unset.
    ///
    /// `nlm` or `nlm:<strength_scale>` runs a windowed spatial NLM
    /// pass first and compares patches against that cleaner image.
    /// `strength_scale` multiplies the main pass strength for the
    /// pilot pass. Bare `nlm` uses the calibrated default.
    ///
    /// `bilateral:<sigma_s>,<sigma_r>` runs a quick on-GPU bilateral
    /// blur first, then compares patches against that cleaner image.
    ///
    /// `sigma_s` is the spatial blur radius in pixels, greater than 0
    /// and at most 11.0.
    ///
    /// `sigma_r` is the colour-similarity threshold, greater than 0.
    /// Values above `0` and up to `1` are typical for normalised
    /// pixel data. There is no enforced upper bound.
    ///
    /// A good starting point is `bilateral:3.0,0.02`.
    ///
    /// Prefiltering keeps more detail at the cost of one extra GPU
    /// pass per frame.
    #[arg(long)]
    pub prefilter: Option<String>,

    /// Cleaning strength. Higher numbers smooth more.
    ///
    /// Must be a finite number greater than 0.
    ///
    /// `nlmeans` reads it as an absolute value and defaults to 1.2.
    /// `nlmeans-hq` reads it as a multiplier on the measured noise
    /// level. Its default is calibrated automatically, adapting to the
    /// temporal radius and to which plane (luma or chroma) is being
    /// denoised.
    ///
    /// This value applies to both planes unless `--luma-strength`
    /// or `--chroma-strength` is set.
    #[arg(long)]
    pub strength: Option<f32>,

    /// Strength override for the brightness plane only.
    ///
    /// Falls back to `--strength` (or the library default) when not
    /// set.
    ///
    /// Ignored when luma is not being denoised.
    #[arg(long)]
    pub luma_strength: Option<f32>,

    /// Strength override for the colour planes only.
    ///
    /// Falls back to `--strength` (or the library default) when not
    /// set.
    ///
    /// Ignored when chroma is not being denoised.
    #[arg(long)]
    pub chroma_strength: Option<f32>,
}

/// The patch-search and window tuning flags shared by `nlmeans` and `nlmeans-hq`.
#[derive(Debug, Clone, clap::Args)]
pub struct NlmeansTuningArgs {
    /// How many neighbouring frames to look at on each side when
    /// cleaning a frame.
    ///
    /// `0` means no temporal blending. Each frame is cleaned on its
    /// own.
    ///
    /// Values above `0` look at that many frames before and after
    /// the current one.
    ///
    /// Larger values give stronger cleanup but use more memory and
    /// add latency.
    ///
    /// When `--input` names a file this is reset at every scene
    /// change, so raising it never causes blending across cuts.
    ///
    /// Defaults to whatever `--preset` selects.
    #[arg(long)]
    pub temporal_radius: Option<u32>,

    /// How far away to look for similar patches inside a frame.
    ///
    /// Larger values find more matches but cost quadratically more
    /// work.
    ///
    /// Defaults to whatever `--preset` selects.
    #[arg(long)]
    pub search_radius: Option<u32>,

    /// Radius of each patch being compared.
    ///
    /// The patch is `(2*patch_radius + 1)` pixels square. Larger patches
    /// preserve fine structure better but cost more GPU memory. Library
    /// default is 4.
    #[arg(long)]
    pub patch_radius: Option<u32>,

    /// How much weight to give the centre pixel itself when
    /// averaging.
    ///
    /// Library default is 1.0. Must be a finite number `>= 0`.
    ///
    /// Setting to 0 gives pure NLM (centre pixel only counts if a
    /// similar patch was found nearby).
    #[arg(long)]
    pub self_weight: Option<f32>,
}

/// `--temporal-radius` and `--search-radius` resolved from either an explicit flag or the active
/// `--preset`.
#[derive(Debug, Copy, Clone)]
pub struct ResolvedPreset {
    pub temporal_radius: u32,
    pub search_radius: u32,
}

impl ResolvedPreset {
    /// The temporal mode the resolved radius selects.
    pub fn denoising_mode(&self) -> DenoisingMode {
        if self.temporal_radius == 0 {
            DenoisingMode::Spacial
        } else {
            DenoisingMode::Temporal {
                radius: self.temporal_radius,
            }
        }
    }
}

impl NlmeansTuningArgs {
    /// Fills the unset dial-driven flags in from `preset`.
    pub fn resolve_preset(&self, preset: Preset) -> ResolvedPreset {
        ResolvedPreset {
            temporal_radius: self
                .temporal_radius
                .unwrap_or_else(|| nlmeans_temporal_radius_for(preset)),
            search_radius: self
                .search_radius
                .unwrap_or_else(|| nlmeans_search_radius_for(preset)),
        }
    }
}

impl NlmeansSharedArgs {
    /// Parses `--prefilter`, which is no prefilter when unset.
    pub fn prefilter_mode(&self) -> Result<PrefilterMode, anyhow::Error> {
        let mode = self
            .prefilter
            .as_deref()
            .map(parse_prefilter)
            .transpose()?
            .unwrap_or(PrefilterMode::None);

        Ok(mode)
    }

    /// Builds the NLM options these flags describe.
    ///
    /// The search radius always resolves, from the flag or the preset, so it always overrides the
    /// library tuning.
    pub fn nlm_options(
        &self,
        tuning: &NlmeansTuningArgs,
        resolved: ResolvedPreset,
        mode: DenoisingMode,
        prefilter: PrefilterMode,
    ) -> NlmeansOptions {
        let tuning = NlmTuning {
            search_radius: Some(resolved.search_radius),
            patch_radius: tuning.patch_radius,
            strength: self.strength,
            self_weight: tuning.self_weight,
        };

        NlmeansOptions {
            prefilter,
            tuning,
            mode,
        }
    }
}

/// Warns about per-plane flags that the channel intent leaves unused.
///
/// Each list pairs a flag with whether it was set.
pub fn warn_on_dead_per_plane_flags(
    intent: ChannelIntent,
    luma_flags: &[(&str, bool)],
    chroma_flags: &[(&str, bool)],
) {
    let (dead_flags, plane) = match intent {
        ChannelIntent::Luma => (chroma_flags, "chroma"),
        ChannelIntent::Chroma => (luma_flags, "luma"),
        ChannelIntent::LumaChroma => return,
    };

    for (flag, is_set) in dead_flags {
        if *is_set {
            tracing::warn!("{flag} is ignored when {plane} is not being denoised");
        }
    }
}

/// Wraps planes and the shared flags into the options of a run that writes no grain data.
pub fn run_options(
    common: &CommonArgs,
    globals: &Args,
    planes: PlaneOptions,
) -> Result<RunOptions, anyhow::Error> {
    Ok(RunOptions {
        planes,
        progress: globals.progress,
        avds: None,
        timing_report: common.timing_report,
        shared_device: common.shared_device,
    })
}

#[derive(Debug, Clone, clap::Args)]
pub struct NlmeansArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    #[command(flatten)]
    pub shared: NlmeansSharedArgs,

    #[command(flatten)]
    pub tuning: NlmeansTuningArgs,
}

impl NlmeansArgs {
    /// Builds the run options from these flags and the global flags.
    pub fn build_options(&self, globals: &Args) -> Result<RunOptions, anyhow::Error> {
        let resolved = self.tuning.resolve_preset(globals.preset);
        let mode = resolved.denoising_mode();
        let prefilter = self.shared.prefilter_mode()?;
        let intent = resolve_channel_intent(&globals.channel_mode)?;
        let nlm = self.shared.nlm_options(&self.tuning, resolved, mode, prefilter);

        let luma_flags = [("--luma-strength", self.shared.luma_strength.is_some())];
        let chroma_flags = [("--chroma-strength", self.shared.chroma_strength.is_some())];
        warn_on_dead_per_plane_flags(intent, &luma_flags, &chroma_flags);

        let planes = PlaneOptions {
            accelerators: globals.accelerators.clone(),
            device: globals.device,
            intent,
            mode,
            algorithm: av_denoise::Algorithm::Nlmeans(nlm),
            luma_strength: self.shared.luma_strength,
            chroma_strength: self.shared.chroma_strength,
            // `nlmeans` has no grouping stage for a threshold to apply to.
            luma_lambda_ht: None,
            chroma_lambda_ht: None,
            luma_sigma_scale: None,
            chroma_sigma_scale: None,
            luma_lambda_ht_scale: None,
            chroma_lambda_ht_scale: None,
            luma_wiener: None,
            chroma_wiener: None,
            luma_stabilize: None,
            chroma_stabilize: None,
            luma_stabilize_smoothing: None,
            chroma_stabilize_smoothing: None,
            tuning: self.common.tuning_mode(),
            deterministic: self.common.deterministic,
        };

        run_options(&self.common, globals, planes)
    }
}

#[cfg(test)]
mod tests {
    use av_denoise::DEFAULT_PILOT_STRENGTH_SCALE;
    use clap::Parser;

    use super::*;
    use crate::cli::{Args, CliChannelMode, Command, InputSource, Preset};

    /// Parses a `nlmeans` argv reading stdin, with `extra` after the subcommand.
    ///
    /// `extra` follows the subcommand because the subcommand's own flags only exist there.
    fn parse(extra: &[&str]) -> (Args, NlmeansArgs) {
        let mut argv = vec!["av-denoise", "nlmeans", "-i", "-"];
        argv.extend_from_slice(extra);

        let args = Args::parse_from(argv);
        let nlm = match &args.command {
            Command::Nlmeans(nlm) => NlmeansArgs::clone(nlm),
            other => unreachable!("parse() always builds a nlmeans argv, got {other:?}"),
        };

        (args, nlm)
    }

    /// Parses a `nlmeans` argv whose `-i`/`-W` values come from `extra`.
    fn parse_input(extra: &[&str]) -> NlmeansArgs {
        let mut argv = vec!["av-denoise", "nlmeans"];
        argv.extend_from_slice(extra);

        let args = Args::parse_from(argv);
        match &args.command {
            Command::Nlmeans(nlm) => NlmeansArgs::clone(nlm),
            other => unreachable!("parse_input() always builds a nlmeans argv, got {other:?}"),
        }
    }

    fn resolve(extra: &[&str]) -> ResolvedPreset {
        let (args, nlm) = parse(extra);
        nlm.tuning.resolve_preset(args.preset)
    }

    #[test]
    fn the_motion_compensation_flag_is_gone() {
        let argv = ["av-denoise", "nlmeans", "-i", "-", "--motion-compensation"];
        let parsed = Args::try_parse_from(argv);

        assert!(parsed.is_err(), "--motion-compensation still parses");
    }

    #[test]
    fn variant_flag_is_gone() {
        let argv = ["av-denoise", "nlmeans", "-i", "-", "--variant", "hq"];
        let parsed = Args::try_parse_from(argv);

        assert!(parsed.is_err(), "--variant still parses");
    }

    #[test]
    fn nlmeans_rejects_hq_flags() {
        let flags = [
            ["--sigma", "4"],
            ["--sigma-scale", "1.2"],
            ["--luma-sigma-scale", "1.2"],
            ["--chroma-sigma-scale", "1.2"],
            ["--hq-sigma", "4"],
        ];

        for flag in flags {
            let argv = ["av-denoise", "nlmeans", "-i", "-", flag[0], flag[1]];
            let error = Args::try_parse_from(argv).expect_err("an hq flag parsed on nlmeans");

            assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument, "{flag:?}");
        }
    }

    #[test]
    fn default_preset_is_base() {
        let resolved = resolve(&[]);

        assert_eq!(resolved.temporal_radius, 2);
        assert_eq!(resolved.search_radius, 2);
    }

    #[test]
    fn explicit_temporal_radius_overrides_the_preset() {
        let resolved = resolve(&["--preset", "base", "--temporal-radius", "6"]);

        assert_eq!(resolved.temporal_radius, 6);
        assert_eq!(resolved.search_radius, 2);
    }

    #[test]
    fn explicit_search_radius_overrides_the_preset() {
        let resolved = resolve(&["--preset", "veryslow", "--search-radius", "1"]);

        assert_eq!(resolved.temporal_radius, 8);
        assert_eq!(resolved.search_radius, 1);
    }

    #[test]
    fn globals_parse_before_the_subcommand() {
        let args = Args::parse_from(["av-denoise", "--preset", "slow", "nlmeans", "-i", "-"]);

        assert!(matches!(args.preset, Preset::Slow));
    }

    // The five tests below check that every global flag is accepted before the `nlmeans`
    // token, the shape the `Justfile` uses for `-A vulkan,cpu`. They pass with or without
    // `global = true`, because clap accepts `Args`'s own fields in the leading position either
    // way. `global = true` controls the trailing position, which the
    // `*_parses_after_the_subcommand` tests cover.

    /// The repeated `vulkan` tests the comma split without needing a second backend feature,
    /// since `Vulkan` is the only variant a default build is guaranteed to have. Gated because
    /// that variant only exists with the `vulkan` feature.
    #[cfg(feature = "vulkan")]
    #[test]
    fn accelerators_are_accepted_before_the_subcommand() {
        let args = Args::parse_from([
            "av-denoise",
            "--accelerators",
            "vulkan,vulkan",
            "nlmeans",
            "-i",
            "-",
        ]);

        assert_eq!(
            args.accelerators,
            vec![
                av_denoise::accelerate::Accelerator::Vulkan,
                av_denoise::accelerate::Accelerator::Vulkan
            ]
        );
    }

    /// Gated because it names the `Vulkan` accelerator variant, which
    /// only exists when the `vulkan` feature is enabled.
    #[cfg(feature = "vulkan")]
    #[test]
    fn short_accelerators_flag_is_accepted_before_the_subcommand() {
        let args = Args::parse_from(["av-denoise", "-A", "vulkan", "nlmeans", "-i", "-"]);

        assert_eq!(
            args.accelerators,
            vec![av_denoise::accelerate::Accelerator::Vulkan]
        );
    }

    #[test]
    fn device_is_accepted_before_the_subcommand() {
        let args = Args::parse_from(["av-denoise", "--device", "cpu", "nlmeans", "-i", "-"]);

        assert!(matches!(args.device, av_denoise::Device::Cpu));
    }

    #[test]
    fn channel_mode_is_accepted_before_the_subcommand() {
        let args = Args::parse_from(["av-denoise", "--channel-mode", "chroma", "nlmeans", "-i", "-"]);

        assert_eq!(args.channel_mode, vec![CliChannelMode::Chroma]);
    }

    #[test]
    fn progress_flag_is_accepted_before_the_subcommand() {
        let args = Args::parse_from(["av-denoise", "--progress", "on", "nlmeans", "-i", "-"]);

        assert_eq!(args.progress, crate::cli::ProgressMode::On);
    }

    /// `--strength` belongs to the `nlmeans` subcommand rather than
    /// being global, so it must be rejected before `nlmeans` even
    /// though the globals above are accepted there.
    #[test]
    fn a_subcommand_owned_flag_is_rejected_before_the_subcommand() {
        let error = Args::try_parse_from(["av-denoise", "--strength", "1.2", "nlmeans", "-i", "-"])
            .expect_err("--strength is subcommand-owned, not global");

        assert!(error.to_string().contains("strength"), "got {error}");
    }

    /// Depends on `--accelerators` being `global = true`. Without it, a
    /// flag after `nlmeans` is rejected as unknown to the subcommand,
    /// and the `denoise-file` recipe in the `Justfile` passes user flags
    /// in exactly this position. Gated because it names the `Vulkan`
    /// accelerator variant, which only exists with its feature.
    #[cfg(feature = "vulkan")]
    #[test]
    fn accelerators_parses_after_the_subcommand() {
        let (args, _) = parse(&["--accelerators", "vulkan"]);

        assert_eq!(
            args.accelerators,
            vec![av_denoise::accelerate::Accelerator::Vulkan]
        );
    }

    /// Same `global = true` dependency as
    /// [accelerators_parses_after_the_subcommand], for `--device`.
    #[test]
    fn device_parses_after_the_subcommand() {
        let (args, _) = parse(&["--device", "cpu"]);

        assert!(matches!(args.device, av_denoise::Device::Cpu));
    }

    /// Same `global = true` dependency as
    /// [accelerators_parses_after_the_subcommand], for `--channel-mode`.
    #[test]
    fn channel_mode_parses_after_the_subcommand() {
        let (args, _) = parse(&["--channel-mode", "chroma"]);

        assert_eq!(args.channel_mode, vec![CliChannelMode::Chroma]);
    }

    #[test]
    fn channel_mode_defaults_to_luma_and_chroma() {
        let (args, _) = parse(&[]);

        assert_eq!(
            args.channel_mode,
            vec![CliChannelMode::Luma, CliChannelMode::Chroma]
        );
    }

    #[test]
    fn default_channel_mode_resolves_to_the_luma_chroma_intent() {
        let (args, _) = parse(&[]);
        let intent = resolve_channel_intent(&args.channel_mode).expect("default should resolve");

        assert!(
            matches!(intent, av_denoise::ChannelIntent::LumaChroma),
            "expected LumaChroma, got {intent:?}",
        );
    }

    #[test]
    fn progress_defaults_to_auto() {
        let (args, _) = parse(&[]);

        assert_eq!(args.progress, crate::cli::ProgressMode::Auto);
    }

    #[test]
    fn progress_flag_parses_on_off_and_auto() {
        let (on_args, _) = parse(&["--progress", "on"]);
        let (off_args, _) = parse(&["--progress", "off"]);
        let (auto_args, _) = parse(&["--progress", "auto"]);

        assert_eq!(on_args.progress, crate::cli::ProgressMode::On);
        assert_eq!(off_args.progress, crate::cli::ProgressMode::Off);
        assert_eq!(auto_args.progress, crate::cli::ProgressMode::Auto);
    }

    #[test]
    fn none_and_empty_prefilters() {
        let none = parse_prefilter("none").unwrap();
        let empty = parse_prefilter("").unwrap();

        assert!(matches!(none, PrefilterMode::None));
        assert!(matches!(empty, PrefilterMode::None));
    }

    #[test]
    fn bilateral_with_values() {
        let mode = parse_prefilter("bilateral:3.0,0.02").unwrap();

        assert!(matches!(
            mode,
            PrefilterMode::Bilateral {
                sigma_s,
                sigma_r,
            } if (sigma_s - 3.0).abs() < f32::EPSILON && (sigma_r - 0.02).abs() < f32::EPSILON
        ));
    }

    #[test]
    fn bare_nlm_uses_default_strength_scale() {
        let mode = parse_prefilter("nlm").unwrap();

        assert!(matches!(
            mode,
            PrefilterMode::NlmSpatial { strength_scale }
                if (strength_scale - DEFAULT_PILOT_STRENGTH_SCALE).abs() < f32::EPSILON
        ));
    }

    #[test]
    fn nlm_with_explicit_strength_scale() {
        let mode = parse_prefilter("nlm:0.8").unwrap();

        assert!(matches!(
            mode,
            PrefilterMode::NlmSpatial { strength_scale } if (strength_scale - 0.8).abs() < f32::EPSILON
        ));
    }

    #[test]
    fn malformed_nlm_scale_is_rejected() {
        let error = parse_prefilter("nlm:x").expect_err("expected parse failure");

        assert!(error.to_string().contains("nlm"));
    }

    #[test]
    fn unknown_prefilter_is_rejected() {
        let result = parse_prefilter("garbage");

        assert!(result.is_err());
    }

    #[test]
    fn the_old_subcommands_are_rejected() {
        let stdin_result = Args::try_parse_from(["av-denoise", "stdin"]);
        let file_result = Args::try_parse_from(["av-denoise", "file", "-i", "noisy.mkv"]);

        assert!(stdin_result.is_err());
        assert!(file_result.is_err());
    }

    #[test]
    fn a_path_parses_as_a_file_source() {
        let nlm = parse_input(&["--input", "noisy.mkv"]);
        let path = std::path::PathBuf::from("noisy.mkv");

        assert_eq!(nlm.common.input, InputSource::File(path));
    }

    #[test]
    fn a_dash_parses_as_stdin() {
        let nlm = parse_input(&["-i", "-"]);

        assert_eq!(nlm.common.input, InputSource::Stdin);
    }

    #[test]
    fn a_pipe_parses_as_a_descriptor() {
        let nlm = parse_input(&["-i", "pipe:3"]);

        assert_eq!(nlm.common.input, InputSource::Fd(3));
    }

    #[test]
    fn an_unreadable_descriptor_fails_to_parse() {
        let error = Args::try_parse_from(["av-denoise", "nlmeans", "-i", "pipe:1"])
            .expect_err("pipe:1 is our own stdout");

        assert!(error.to_string().contains("stdout"), "got {error}");
    }

    #[test]
    fn workers_is_unset_by_default() {
        let nlm = parse_input(&["-i", "noisy.mkv"]);

        assert_eq!(nlm.common.workers, None);
    }

    #[test]
    fn workers_carries_the_typed_value() {
        let nlm = parse_input(&["-i", "noisy.mkv", "--workers", "4"]);

        assert_eq!(nlm.common.workers, Some(4));
    }

    #[test]
    fn frame_budget_is_unset_by_default() {
        let nlm = parse_input(&["-i", "noisy.mkv"]);

        assert_eq!(nlm.common.frame_budget, None);
    }

    #[test]
    fn frame_budget_reads_decimal_and_binary_units_apart() {
        let decimal = parse_input(&["-i", "noisy.mkv", "--frame-budget", "8GB"]);

        assert_eq!(decimal.common.frame_budget, Some(8_000_000_000));

        let binary = parse_input(&["-i", "noisy.mkv", "--frame-budget", "8GiB"]);

        assert_eq!(binary.common.frame_budget, Some(8_589_934_592));
    }

    #[test]
    fn frame_budget_reads_a_bare_number_as_bytes() {
        let nlm = parse_input(&["-i", "noisy.mkv", "--frame-budget", "512"]);

        assert_eq!(nlm.common.frame_budget, Some(512));
    }

    #[test]
    fn a_malformed_frame_budget_is_rejected() {
        let error = Args::try_parse_from([
            "av-denoise",
            "nlmeans",
            "-i",
            "noisy.mkv",
            "--frame-budget",
            "banana",
        ])
        .expect_err("banana is not a size");

        assert!(
            error.to_string().contains("banana"),
            "error should name the value: {error}"
        );
    }

    #[test]
    fn nlmeans_has_no_export_avds_flag() {
        let argv = ["av-denoise", "nlmeans", "-i", "-", "--export-avds", "x"];
        let error = Args::try_parse_from(argv).expect_err("only nl4d measures grain");

        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
    }

    #[test]
    fn nlmeans_never_asks_for_grain_data() {
        let (args, nlm) = parse(&[]);
        let opts = nlm.build_options(&args).expect("build_options should succeed");

        assert_eq!(opts.avds, None);
    }
}
