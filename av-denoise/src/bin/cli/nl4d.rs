use std::path::PathBuf;

use av_denoise::{
    Algorithm,
    ChannelIntent,
    DenoisingMode,
    Nl4dOptions,
    PlaneOptions,
    StabilizeStrength,
    parse_stabilize_strength,
};

use super::{Args, CommonArgs, Preset, RunOptions, resolve_channel_intent};

/// Parsed value of `--stabilize-strength` (`off`, `1..=10`, or a named preset alias).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct CliStabilizeStrength(pub Option<StabilizeStrength>);

fn parse_cli_stabilize_strength(raw: &str) -> Result<CliStabilizeStrength, String> {
    parse_stabilize_strength(raw)
        .map(CliStabilizeStrength)
        .map_err(|err| err.to_string())
}

/// Flags for the `nl4d` subcommand.
///
/// nl4d never weights or averages patches the NLM way, so none of the NLM flags appear here.
#[derive(Debug, Clone, clap::Args)]
pub struct Nl4dArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    /// How many neighbouring frames to look at on each side when
    /// cleaning a frame.
    ///
    /// Larger values find more matches for a patch but use more memory
    /// and add latency. Between `1` and `8`.
    ///
    /// This is reset at every scene change, so raising it never causes
    /// blending across cuts.
    ///
    /// Defaults to `2`.
    #[arg(long, hide = true)]
    pub temporal_radius: Option<u32>,

    /// Half-width of the spatial candidate window searched in the
    /// centre frame.
    ///
    /// This is where most of the search work goes, since the window
    /// covers `(2 * radius + 1)^2` positions. Larger values find more
    /// matches but cost quadratically more. Between `1` and `16`.
    ///
    /// Defaults to `9`.
    #[arg(long, hide = true)]
    pub spatial_radius: Option<u32>,

    /// How aggressively small transform coefficients are zeroed out.
    ///
    /// Higher removes more noise and more fine detail. The library
    /// default differs between luma and chroma.
    ///
    /// Setting this applies one value to both planes, unless
    /// `--luma-lambda-ht` or `--chroma-lambda-ht` overrides it.
    #[arg(long, hide = true)]
    pub lambda_ht: Option<f32>,

    /// `--lambda-ht` override for the brightness plane only.
    ///
    /// Falls back to `--lambda-ht`, or to the per-plane library default,
    /// when not set.
    ///
    /// Ignored when luma is not being denoised.
    #[arg(long, hide = true)]
    pub luma_lambda_ht: Option<f32>,

    /// `--lambda-ht` override for the colour planes only.
    ///
    /// Falls back to `--lambda-ht`, or to the per-plane library default,
    /// when not set.
    ///
    /// Ignored when chroma is not being denoised.
    #[arg(long, hide = true)]
    pub chroma_lambda_ht: Option<f32>,

    /// Multiplies the `--lambda-ht` in effect for each plane.
    ///
    /// `1.0` (the library default) changes nothing. Raise it to remove
    /// more noise and more fine detail with it. Lower it to keep more
    /// detail.
    ///
    /// This is the single dial for moving both planes together, since
    /// luma and chroma have different defaults. It applies on top of
    /// `--lambda-ht` and the per-plane overrides as well, so pinning one
    /// plane and scaling both works. Between `0.1` and `10.0`.
    #[arg(long)]
    pub lambda_ht_scale: Option<f32>,

    /// `--lambda-ht-scale` override for the luma plane only.
    ///
    /// Replaces `--lambda-ht-scale` for luma rather than multiplying it.
    /// Falls back to `--lambda-ht-scale` when not set.
    ///
    /// Ignored when luma is not being denoised.
    #[arg(long)]
    pub luma_lambda_ht_scale: Option<f32>,

    /// `--lambda-ht-scale` override for the colour planes only.
    ///
    /// Replaces `--lambda-ht-scale` for chroma rather than multiplying
    /// it. Falls back to `--lambda-ht-scale` when not set.
    ///
    /// Ignored when chroma is not being denoised.
    #[arg(long)]
    pub chroma_lambda_ht_scale: Option<f32>,

    /// How noisy the source is. Leave it unset for almost all uses.
    ///
    /// The noise level is measured automatically per scene when this
    /// is not set. Set it only when the automatic estimate misjudges
    /// a source and you want to pin the value.
    ///
    /// Small values mean light grain and larger values mean heavier
    /// noise. `3` is subtle grain, `6` is clearly visible grain, `12`
    /// and up is heavy noise.
    ///
    /// Always expressed on an 8-bit scale from 0 to 255, no matter the
    /// source's actual bit depth.
    #[arg(long, hide = true)]
    pub sigma: Option<f32>,

    /// Nudges the automatically measured noise level up or down.
    ///
    /// `1.0` (the library default) keeps the measurement as-is. Raise
    /// it a little when the cleaned result still looks noisy. Lower
    /// it when detail is getting scrubbed.
    ///
    /// Has no effect when `--sigma` pins the noise level.
    #[arg(long, hide = true)]
    pub sigma_scale: Option<f32>,

    /// `--sigma-scale` override for the luma plane only.
    ///
    /// Replaces `--sigma-scale` for luma rather than multiplying it.
    /// Falls back to `--sigma-scale` when not set.
    ///
    /// Ignored when luma is not being denoised, or when `--sigma` pins
    /// the noise level.
    #[arg(long, hide = true)]
    pub luma_sigma_scale: Option<f32>,

    /// `--sigma-scale` override for the colour planes only.
    ///
    /// Replaces `--sigma-scale` for chroma rather than multiplying it.
    /// Falls back to `--sigma-scale` when not set.
    ///
    /// Ignored when chroma is not being denoised, or when `--sigma` pins
    /// the noise level.
    #[arg(long, hide = true)]
    pub chroma_sigma_scale: Option<f32>,

    /// The confidence floor below which a whole neighbour block is
    /// skipped rather than scored.
    ///
    /// Between `0` and `1`, not including `1`. Library default is
    /// 0.05. A block below the floor is never scored, and a volume
    /// left short of frames by the skip makes its group filter from
    /// the centre frame alone.
    #[arg(long, hide = true)]
    pub c_min: Option<f32>,

    /// Tapers each filtered patch toward its edges as it is blended
    /// back into the frame, with a Kaiser window of this `beta`.
    ///
    /// Between `0` and `8`. Library default is 2, BM3D's own value. A
    /// pixel is covered by many patches, each of which made its own
    /// threshold decision, and a taper blends those decisions instead of
    /// letting each one reach its patch boundary at full strength.
    /// Larger tapers harder. `0` blends every patch uniformly.
    #[arg(long, hide = true)]
    pub kaiser_beta: Option<f32>,

    /// Turns off the frame spectrum, which raises the luma threshold per frequency band on frames
    /// whose grain is stronger than their neighbours'. It evens out grain that pulses from frame
    /// to frame.
    #[arg(long, hide = true)]
    pub no_frame_spectrum: bool,

    /// Turns off the pooled threshold, which judges each frequency together with its neighbours
    /// so faint texture survives.
    #[arg(long, hide = true)]
    pub no_pooled_threshold: bool,

    /// Writes every grain measurement of the run to a grain data file.
    ///
    /// The file is Parquet with one row per output frame, and any Parquet reader can open it.
    /// `av-denoise synthesize` turns it into an AV1 film grain table or a grain report. It needs
    /// luma to be denoised.
    #[arg(long, value_name = "PATH")]
    pub export_avds: Option<PathBuf>,

    /// Post-denoising temporal stabilization strength across neighbouring frames.
    ///
    /// Accepts `off`, an integer from `1` to `10`, or a named preset alias (`verylow` = 2,
    /// `low` = 4, `medium` = 6, `high` = 8, `veryhigh` = 10). Defaults to `off`.
    #[arg(
        long,
        alias = "stabilise-strength",
        value_name = "LEVEL",
        value_parser = parse_cli_stabilize_strength,
    )]
    pub stabilize_strength: Option<CliStabilizeStrength>,
}

impl Nl4dArgs {
    /// How far the temporal window reaches, from the explicit flag or the library default.
    ///
    /// nl4d groups patches across neighbouring frames, so a radius of 0 leaves it nothing to do.
    /// Only an explicit `--temporal-radius 0` can ask for one, and it is rejected here rather
    /// than left to fail deep inside construction.
    fn temporal_radius(&self, defaults: &Nl4dOptions) -> Result<u32, anyhow::Error> {
        let radius = self.temporal_radius.unwrap_or(defaults.temporal_radius);

        if radius == 0 {
            anyhow::bail!(
                "nl4d groups patches across neighbouring frames, so --temporal-radius has to \
                 be 1 or more"
            );
        }

        Ok(radius)
    }

    /// Builds the run options from these flags and the global flags.
    pub fn build_options(&self, globals: &Args) -> Result<RunOptions, anyhow::Error> {
        if globals.preset != Preset::Base {
            anyhow::bail!(
                "nl4d only runs the base preset, use --temporal-radius and --spatial-radius to \
                 trade speed for quality"
            );
        }

        let defaults = Nl4dOptions::default();
        let intent = resolve_channel_intent(&globals.channel_mode)?;

        let exports_avds = self.export_avds.is_some();
        if exports_avds && intent == ChannelIntent::Chroma {
            anyhow::bail!("--export-avds measures luma grain, so it needs luma to be denoised");
        }

        // Checked in 8-bit units so the error reports the number the user typed. The library's
        // own check runs after the /255 normalisation, in 0..=1 units.
        if let Some(sigma) = self.sigma
            && (!sigma.is_finite() || sigma <= 0.0 || sigma > 255.0)
        {
            anyhow::bail!(
                "--sigma must be a finite value above 0 and at most 255 in 8-bit units (got {sigma})"
            );
        }

        if self.sigma.is_some() && self.sigma_scale.is_some_and(|scale| scale != 1.0) {
            tracing::warn!("--sigma-scale has no effect when --sigma pins the noise level");
        }

        let per_plane_sigma_scale = self.luma_sigma_scale.is_some() || self.chroma_sigma_scale.is_some();
        if self.sigma.is_some() && per_plane_sigma_scale {
            tracing::warn!(
                "--luma-sigma-scale and --chroma-sigma-scale have no effect when --sigma pins the \
                 noise level"
            );
        }

        self.warn_on_dead_per_plane_flags(intent);

        let temporal_radius = self.temporal_radius(&defaults)?;

        let spatial_radius = self.spatial_radius.unwrap_or(defaults.spatial_radius);
        let stabilize = self.stabilize_strength.and_then(|value| value.0);

        let nl4d_options = Nl4dOptions {
            temporal_radius,
            sigma: self.sigma.map(|sigma| sigma / 255.0),
            sigma_scale: self.sigma_scale.unwrap_or(defaults.sigma_scale),
            spatial_radius,
            // Left unset here because the default depends on the plane being denoised, which
            // is not known yet. The per-plane overrides and defaults apply once it is.
            lambda_ht: self.lambda_ht,
            lambda_ht_scale: self.lambda_ht_scale.unwrap_or(defaults.lambda_ht_scale),
            c_min: self.c_min.unwrap_or(defaults.c_min),
            kaiser_beta: self.kaiser_beta.unwrap_or(defaults.kaiser_beta),
            frame_spectrum: defaults.frame_spectrum && !self.no_frame_spectrum,
            pooled_threshold: defaults.pooled_threshold && !self.no_pooled_threshold,
            grain_data: exports_avds,
            stabilize,
            stabilize_smoothing: defaults.stabilize_smoothing,
        };
        let mode = DenoisingMode::Temporal {
            radius: temporal_radius,
        };

        let planes = PlaneOptions {
            accelerators: globals.accelerators.clone(),
            device: globals.device,
            intent,
            mode,
            algorithm: Algorithm::Nl4d(nl4d_options),
            // nl4d has no NLM weighting pass for a strength to apply to.
            luma_strength: None,
            chroma_strength: None,
            luma_lambda_ht: self.luma_lambda_ht,
            chroma_lambda_ht: self.chroma_lambda_ht,
            luma_sigma_scale: self.luma_sigma_scale,
            chroma_sigma_scale: self.chroma_sigma_scale,
            luma_lambda_ht_scale: self.luma_lambda_ht_scale,
            chroma_lambda_ht_scale: self.chroma_lambda_ht_scale,
            tuning: self.common.tuning_mode(),
            deterministic: self.common.deterministic,
        };

        Ok(RunOptions {
            planes,
            progress: globals.progress,
            avds: self.export_avds.clone(),
            timing_report: self.common.timing_report,
            shared_device: self.common.shared_device,
        })
    }

    /// Warns when a per-plane override was set but the resolved
    /// `--channel-mode` means it has no effect.
    fn warn_on_dead_per_plane_flags(&self, intent: ChannelIntent) {
        let chroma_flags = [
            ("--chroma-lambda-ht", self.chroma_lambda_ht.is_some()),
            ("--chroma-lambda-ht-scale", self.chroma_lambda_ht_scale.is_some()),
            ("--chroma-sigma-scale", self.chroma_sigma_scale.is_some()),
        ];
        let luma_flags = [
            ("--luma-lambda-ht", self.luma_lambda_ht.is_some()),
            ("--luma-lambda-ht-scale", self.luma_lambda_ht_scale.is_some()),
            ("--luma-sigma-scale", self.luma_sigma_scale.is_some()),
        ];

        let (dead_flags, plane) = match intent {
            ChannelIntent::Luma => (chroma_flags, "chroma"),
            ChannelIntent::Chroma => (luma_flags, "luma"),
            ChannelIntent::LumaChroma => return,
        };

        for (flag, is_set) in dead_flags {
            if is_set {
                tracing::warn!("{flag} is ignored when {plane} is not being denoised");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::cli::Command;

    /// Parses a `nl4d` argv reading stdin, with `extra` after the subcommand.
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

    /// Parses a `nl4d` argv that clap is expected to reject.
    fn parse_err(extra: &[&str]) -> clap::Error {
        let mut argv = vec!["av-denoise", "nl4d", "-i", "-"];
        argv.extend_from_slice(extra);

        Args::try_parse_from(argv).expect_err("expected clap to reject this argv")
    }

    #[test]
    fn channel_mode_yuv_is_rejected() {
        let error = parse_err(&["--channel-mode", "yuv"]);

        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
    }

    fn expect_nl4d(opts: &RunOptions) -> Nl4dOptions {
        match opts.planes.algorithm {
            Algorithm::Nl4d(nl4d) => nl4d,
            ref other => panic!("expected Algorithm::Nl4d, got {other:?}"),
        }
    }

    #[test]
    fn nl4d_subcommand_parses_with_no_extra_flags() {
        let (_, nl4d) = parse(&[]);

        assert_eq!(nl4d.temporal_radius, None);
        assert_eq!(nl4d.spatial_radius, None);
        assert_eq!(nl4d.lambda_ht, None);
        assert_eq!(nl4d.luma_lambda_ht, None);
        assert_eq!(nl4d.chroma_lambda_ht, None);
        assert_eq!(nl4d.lambda_ht_scale, None);
        assert_eq!(nl4d.sigma, None);
        assert_eq!(nl4d.sigma_scale, None);
        assert_eq!(nl4d.c_min, None);
    }

    #[test]
    fn nl4d_flags_parse_to_the_typed_values() {
        let (_, nl4d) = parse(&[
            "--temporal-radius",
            "3",
            "--spatial-radius",
            "12",
            "--lambda-ht",
            "2.0",
            "--lambda-ht-scale",
            "1.2",
            "--sigma",
            "6",
            "--sigma-scale",
            "1.1",
            "--c-min",
            "0.1",
        ]);

        assert_eq!(nl4d.temporal_radius, Some(3));
        assert_eq!(nl4d.spatial_radius, Some(12));
        assert!((nl4d.lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
        assert!((nl4d.lambda_ht_scale.unwrap() - 1.2).abs() < f32::EPSILON);
        assert!((nl4d.sigma.unwrap() - 6.0).abs() < f32::EPSILON);
        assert!((nl4d.sigma_scale.unwrap() - 1.1).abs() < f32::EPSILON);
        assert!((nl4d.c_min.unwrap() - 0.1).abs() < f32::EPSILON);
    }

    #[test]
    fn lambda_ht_scale_flows_into_the_nl4d_algorithm() {
        let (args, nl4d) = parse(&["--lambda-ht-scale", "1.1"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!((nl4d_options.lambda_ht_scale - 1.1).abs() < f32::EPSILON);
    }

    #[test]
    fn unset_lambda_ht_scale_resolves_to_the_library_default() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);
        let defaults = Nl4dOptions::default();

        assert!((nl4d_options.lambda_ht_scale - defaults.lambda_ht_scale).abs() < f32::EPSILON);
    }

    #[test]
    fn the_removed_noise_map_and_texture_guard_flags_do_not_parse() {
        for flag in ["--no-noise-map", "--no-texture-guard"] {
            let error = parse_err(&[flag]);

            assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument, "{flag}");
        }
    }

    #[test]
    fn frame_spectrum_defaults_to_on() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(nl4d_options.frame_spectrum);
    }

    #[test]
    fn no_frame_spectrum_turns_it_off() {
        let (args, nl4d) = parse(&["--no-frame-spectrum"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(!nl4d_options.frame_spectrum);
    }

    #[test]
    fn there_is_no_positive_frame_spectrum_flag() {
        let error = parse_err(&["--frame-spectrum"]);

        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
    }

    #[test]
    fn pooled_threshold_defaults_to_on() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(nl4d_options.pooled_threshold);
    }

    #[test]
    fn no_pooled_threshold_turns_it_off() {
        let (args, nl4d) = parse(&["--no-pooled-threshold"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(!nl4d_options.pooled_threshold);
    }

    #[test]
    fn there_is_no_positive_pooled_threshold_flag() {
        let error = parse_err(&["--pooled-threshold"]);

        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
    }

    /// nl4d never runs an NLM weighting pass, so the flags that only
    /// configure one are rejected rather than silently ignored.
    #[test]
    fn nlmeans_only_flags_are_rejected() {
        let valued = [
            "--prefilter",
            "--search-radius",
            "--patch-radius",
            "--strength",
            "--luma-strength",
            "--chroma-strength",
            "--self-weight",
        ];
        let switches = ["--no-noise-floor", "--no-temporal-confidence"];

        for flag in valued {
            let error = parse_err(&[flag, "1"]);

            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag} should not exist under nl4d, got {error}"
            );
        }

        for flag in switches {
            let error = parse_err(&[flag]);

            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag} should not exist under nl4d, got {error}"
            );
        }
    }

    #[test]
    fn the_removed_mismatch_options_are_rejected() {
        for flag in [
            "--no-confidence-variance",
            "--mismatch-scale=1.0",
            "--luma-mismatch-scale=1.0",
            "--chroma-mismatch-scale=1.0",
        ] {
            let error = parse_err(&[flag]);

            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag} must no longer parse, got {error}"
            );
        }
    }

    #[test]
    fn the_removed_motion_search_flags_are_rejected() {
        for flag in [
            "--mc-blksize=16",
            "--mc-overlap=8",
            "--mc-search=4",
            "--mc-max-search-escalation=8",
            "--mc-pyramid-levels=2",
            "--hq-thsad-scale=1.0",
        ] {
            let error = parse_err(&[flag]);

            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag} must no longer parse, got {error}"
            );
        }
    }

    #[test]
    fn an_explicit_temporal_radius_of_zero_is_rejected() {
        let (args, nl4d) = parse(&["--temporal-radius", "0"]);
        let error = nl4d
            .build_options(&args)
            .expect_err("radius 0 must be rejected under nl4d");

        assert!(error.to_string().contains("--temporal-radius"), "got {error}");
    }

    #[test]
    fn a_preset_other_than_base_is_rejected() {
        for preset in ["veryfast", "fast", "slow", "veryslow"] {
            let (args, nl4d) = parse(&["--preset", preset]);
            let error = nl4d
                .build_options(&args)
                .expect_err("nl4d must reject presets other than base");

            assert!(
                error.to_string().contains("only runs the base preset"),
                "{preset}: got {error}"
            );
        }
    }

    #[test]
    fn explicit_radii_outrank_the_defaults() {
        let (args, nl4d) = parse(&["--temporal-radius", "4", "--spatial-radius", "12"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(opts.planes.mode, DenoisingMode::Temporal { radius: 4 });
        assert_eq!(nl4d_options.spatial_radius, 12);
    }

    #[test]
    fn default_preset_builds_the_nl4d_algorithm_with_library_defaults() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d
            .build_options(&args)
            .expect("default preset should resolve for nl4d");
        let nl4d_options = expect_nl4d(&opts);
        let defaults = Nl4dOptions::default();

        assert_eq!(
            opts.planes.mode,
            DenoisingMode::Temporal { radius: 2 },
            "nl4d defaults to temporal radius 2"
        );
        assert_eq!(nl4d_options.spatial_radius, defaults.spatial_radius);
        assert_eq!(nl4d_options.sigma, defaults.sigma);
        assert!((nl4d_options.sigma_scale - defaults.sigma_scale).abs() < f32::EPSILON);
        assert_eq!(
            nl4d_options.lambda_ht, defaults.lambda_ht,
            "unset --lambda-ht should stay None here, resolved later per plane"
        );
        assert!((nl4d_options.c_min - defaults.c_min).abs() < f32::EPSILON);
    }

    #[test]
    fn explicit_grouping_flags_override_the_library_defaults() {
        let (args, nl4d) = parse(&["--spatial-radius", "6", "--c-min", "0.2"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(nl4d_options.spatial_radius, 6);
        assert!((nl4d_options.c_min - 0.2).abs() < f32::EPSILON);
    }

    #[test]
    fn sigma_is_normalised_out_of_eight_bit_units() {
        let (args, nl4d) = parse(&["--sigma", "6"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        let sigma = nl4d_options.sigma.expect("--sigma should reach the options");

        assert!(
            (sigma - 6.0 / 255.0).abs() < f32::EPSILON,
            "expected 6/255, got {sigma}"
        );
    }

    #[test]
    fn out_of_range_sigma_is_rejected() {
        let (args, nl4d) = parse(&["--sigma", "300"]);
        let error = nl4d.build_options(&args).expect_err("300 is out of range");

        assert!(error.to_string().contains("--sigma"), "got {error}");
    }

    #[test]
    fn sigma_scale_flows_into_the_nl4d_algorithm() {
        let (args, nl4d) = parse(&["--sigma-scale", "1.2"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!((nl4d_options.sigma_scale - 1.2).abs() < f32::EPSILON);
    }

    #[test]
    fn per_plane_lambda_ht_flags_parse_to_the_typed_values() {
        let (_, nl4d) = parse(&["--luma-lambda-ht", "2.0", "--chroma-lambda-ht", "3.5"]);

        assert!((nl4d.luma_lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
        assert!((nl4d.chroma_lambda_ht.unwrap() - 3.5).abs() < f32::EPSILON);
    }

    /// The per-plane overrides reach `PlaneOptions` unresolved, because
    /// they are resolved per plane later, so this only checks that flow.
    #[test]
    fn luma_lambda_ht_alone_flows_into_cli_options_luma_field_only() {
        let (args, nl4d) = parse(&["--luma-lambda-ht", "2.0"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");

        assert!((opts.planes.luma_lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
        assert_eq!(opts.planes.chroma_lambda_ht, None);
    }

    #[test]
    fn chroma_lambda_ht_alone_flows_into_cli_options_chroma_field_only() {
        let (args, nl4d) = parse(&["--chroma-lambda-ht", "3.5"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");

        assert!((opts.planes.chroma_lambda_ht.unwrap() - 3.5).abs() < f32::EPSILON);
        assert_eq!(opts.planes.luma_lambda_ht, None);
    }

    #[test]
    fn both_planes_lambda_ht_overrides_flow_into_cli_options_independently() {
        let (args, nl4d) = parse(&["--luma-lambda-ht", "2.0", "--chroma-lambda-ht", "3.5"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");

        assert!((opts.planes.luma_lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
        assert!((opts.planes.chroma_lambda_ht.unwrap() - 3.5).abs() < f32::EPSILON);
    }

    #[test]
    fn unset_per_plane_overrides_leave_cli_options_fields_none() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");

        assert_eq!(opts.planes.luma_lambda_ht, None);
        assert_eq!(opts.planes.chroma_lambda_ht, None);
        assert_eq!(opts.planes.luma_sigma_scale, None);
        assert_eq!(opts.planes.chroma_sigma_scale, None);
        assert_eq!(opts.planes.luma_lambda_ht_scale, None);
        assert_eq!(opts.planes.chroma_lambda_ht_scale, None);
    }

    #[test]
    fn per_plane_scale_flags_flow_into_cli_options_independently() {
        let (args, nl4d) = parse(&[
            "--sigma-scale",
            "1.1",
            "--lambda-ht-scale",
            "0.9",
            "--luma-sigma-scale",
            "1.3",
            "--chroma-lambda-ht-scale",
            "1.2",
        ]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(nl4d_options.sigma_scale, 1.1);
        assert_eq!(nl4d_options.lambda_ht_scale, 0.9);
        assert_eq!(opts.planes.luma_sigma_scale, Some(1.3));
        assert_eq!(opts.planes.chroma_sigma_scale, None);
        assert_eq!(opts.planes.luma_lambda_ht_scale, None);
        assert_eq!(opts.planes.chroma_lambda_ht_scale, Some(1.2));
    }

    #[test]
    fn enable_psy_is_an_unknown_argument() {
        let error = parse_err(&["--enable-psy"]);

        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
    }

    #[test]
    fn the_pre_psy_strength_map_flags_are_rejected() {
        for flag in [
            "--flat-boost=2.0",
            "--chroma-flat-boost=1.2",
            "--shadow-soften=0.8",
            "--flat-texture-cut=0.3",
            "--line-ring=8",
        ] {
            let error = parse_err(&[flag]);

            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag} must no longer parse, got {error}"
            );
        }
    }

    #[test]
    fn the_old_grain_flags_are_unknown() {
        for flag in ["--unstable-export-av1-fgs", "--unstable-grain-report"] {
            let error = parse_err(&[flag, "out"]);

            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag} must no longer parse, got {error}"
            );
        }
    }

    #[test]
    fn export_avds_sets_the_path_and_turns_grain_data_on() {
        let (args, nl4d) = parse(&["--export-avds", "run.avds"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);
        let expected = std::path::Path::new("run.avds");

        assert_eq!(opts.avds.as_deref(), Some(expected));
        assert!(nl4d_options.grain_data);
    }

    #[test]
    fn export_avds_works_with_a_fixed_sigma() {
        let (args, nl4d) = parse(&["--sigma", "4", "--export-avds", "run.avds"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(nl4d_options.grain_data);
    }

    #[test]
    fn export_avds_is_rejected_in_chroma_only_runs() {
        let (args, nl4d) = parse(&["--channel-mode", "chroma", "--export-avds", "run.avds"]);
        let error = nl4d
            .build_options(&args)
            .expect_err("chroma only cannot measure luma grain");

        assert!(error.to_string().contains("--export-avds"), "got {error}");
    }

    #[test]
    fn grain_measurement_is_off_without_export_avds() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(opts.avds, None);
        assert!(!nl4d_options.grain_data);
    }

    #[test]
    fn stabilize_defaults_to_none() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(nl4d.stabilize_strength, None);
        assert_eq!(nl4d_options.stabilize, None);
    }

    #[test]
    fn stabilize_strength_off_maps_to_none() {
        for flag in ["off", "OFF"] {
            let (args, nl4d) = parse(&["--stabilize-strength", flag]);
            let opts = nl4d.build_options(&args).expect("build_options should succeed");
            let nl4d_options = expect_nl4d(&opts);

            assert_eq!(
                nl4d.stabilize_strength,
                Some(CliStabilizeStrength(None)),
                "flag={flag}"
            );
            assert_eq!(nl4d_options.stabilize, None, "flag={flag}");
        }
    }

    #[test]
    fn stabilize_strength_maps_numeric_levels_and_aliases() {
        for level in 1..=10_u8 {
            let flag = level.to_string();
            let (args, nl4d) = parse(&["--stabilize-strength", &flag]);
            let opts = nl4d.build_options(&args).expect("build_options should succeed");
            let nl4d_options = expect_nl4d(&opts);

            assert_eq!(
                nl4d_options.stabilize,
                Some(StabilizeStrength::new(level).expect("valid level")),
                "level={level}"
            );
        }

        let aliases = [
            ("verylow", StabilizeStrength::VERY_LOW),
            ("VeryLow", StabilizeStrength::VERY_LOW),
            ("low", StabilizeStrength::LOW),
            ("LOW", StabilizeStrength::LOW),
            ("medium", StabilizeStrength::MEDIUM),
            ("Medium", StabilizeStrength::MEDIUM),
            ("high", StabilizeStrength::HIGH),
            ("HIGH", StabilizeStrength::HIGH),
            ("veryhigh", StabilizeStrength::VERY_HIGH),
            ("VeRyHiGh", StabilizeStrength::VERY_HIGH),
        ];

        for (flag, expected) in aliases {
            let (args, nl4d) = parse(&["--stabilize-strength", flag]);
            let opts = nl4d.build_options(&args).expect("build_options should succeed");
            let nl4d_options = expect_nl4d(&opts);

            assert_eq!(nl4d_options.stabilize, Some(expected), "flag={flag}");
        }
    }

    #[test]
    fn stabilize_strength_accepts_british_alias() {
        for flag in ["medium", "6"] {
            let (args, nl4d) = parse(&["--stabilise-strength", flag]);
            let opts = nl4d.build_options(&args).expect("build_options should succeed");
            let nl4d_options = expect_nl4d(&opts);

            assert_eq!(
                nl4d.stabilize_strength,
                Some(CliStabilizeStrength(Some(StabilizeStrength::MEDIUM))),
                "flag={flag}"
            );
            assert_eq!(
                nl4d_options.stabilize,
                Some(StabilizeStrength::MEDIUM),
                "flag={flag}"
            );
        }
    }

    #[test]
    fn stabilize_strength_rejects_invalid_values() {
        let invalid_invocations: &[&[&str]] = &[
            &["--stabilize-strength", "0"],
            &["--stabilize-strength", "11"],
            &["--stabilize-strength", "99"],
            &["--stabilize-strength=-1"],
            &["--stabilize-strength", "-1"],
            &["--stabilize-strength", "1.5"],
            &["--stabilize-strength", "extreme"],
            &["--stabilize-strength", ""],
            &["--stabilize-strength", "--sigma", "3"],
        ];

        for argv in invalid_invocations {
            let _ = parse_err(argv);
        }

        for bad in ["0", "11", "extreme"] {
            let rendered = parse_err(&["--stabilize-strength", bad]).to_string();
            assert!(
                rendered.contains("stabilize_strength"),
                "bad={bad} err={rendered}"
            );
            assert!(rendered.contains("off"), "bad={bad} err={rendered}");
            assert!(rendered.contains("1..=10"), "bad={bad} err={rendered}");
        }
    }

    #[test]
    fn stabilize_flag_is_rejected() {
        let error = parse_err(&["--stabilize"]);

        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
    }
}
