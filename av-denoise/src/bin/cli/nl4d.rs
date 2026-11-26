use std::path::PathBuf;

use av_denoise::{Algorithm, ChannelIntent, DenoisingMode, Nl4dOptions, PlaneOptions, search_escalation_for};

use super::{Args, CommonArgs, MotionArgs, Preset, RunOptions, resolve_channel_intent};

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
    #[arg(long)]
    pub temporal_radius: Option<u32>,

    /// Half-width of the spatial candidate window searched in the
    /// centre frame.
    ///
    /// This is where most of the search work goes, since the window
    /// covers `(2 * radius + 1)^2` positions. Larger values find more
    /// matches but cost quadratically more. Between `1` and `16`.
    ///
    /// Defaults to `9`.
    #[arg(long)]
    pub spatial_radius: Option<u32>,

    /// Half-width of the refine window searched around each neighbour
    /// frame's motion-predicted position.
    ///
    /// Raise it when motion tracking lands close but not exact.
    /// Between `1` and `4`. Library default is 2.
    #[arg(long)]
    pub refine: Option<u32>,

    /// How aggressively small transform coefficients are zeroed out.
    ///
    /// Higher removes more noise and more fine detail. The library
    /// default differs between luma and chroma.
    ///
    /// Setting this applies one value to both planes, unless
    /// `--luma-lambda-ht` or `--chroma-lambda-ht` overrides it.
    #[arg(long)]
    pub lambda_ht: Option<f32>,

    /// `--lambda-ht` override for the brightness plane only.
    ///
    /// Falls back to `--lambda-ht`, or to the per-plane library default,
    /// when not set.
    ///
    /// Ignored when luma is not being denoised.
    #[arg(long)]
    pub luma_lambda_ht: Option<f32>,

    /// `--lambda-ht` override for the colour planes only.
    ///
    /// Falls back to `--lambda-ht`, or to the per-plane library default,
    /// when not set.
    ///
    /// Ignored when chroma is not being denoised.
    #[arg(long)]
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
    #[arg(long)]
    pub sigma: Option<f32>,

    /// Nudges the automatically measured noise level up or down.
    ///
    /// `1.0` (the library default) keeps the measurement as-is. Raise
    /// it a little when the cleaned result still looks noisy. Lower
    /// it when detail is getting scrubbed.
    ///
    /// Has no effect when `--sigma` pins the noise level.
    #[arg(long)]
    pub sigma_scale: Option<f32>,

    /// `--sigma-scale` override for the luma plane only.
    ///
    /// Replaces `--sigma-scale` for luma rather than multiplying it.
    /// Falls back to `--sigma-scale` when not set.
    ///
    /// Ignored when luma is not being denoised, or when `--sigma` pins
    /// the noise level.
    #[arg(long)]
    pub luma_sigma_scale: Option<f32>,

    /// `--sigma-scale` override for the colour planes only.
    ///
    /// Replaces `--sigma-scale` for chroma rather than multiplying it.
    /// Falls back to `--sigma-scale` when not set.
    ///
    /// Ignored when chroma is not being denoised, or when `--sigma` pins
    /// the noise level.
    #[arg(long)]
    pub chroma_sigma_scale: Option<f32>,

    /// How badly a neighbour frame may match before its patches stop
    /// being trusted.
    ///
    /// Higher values tolerate larger mismatches. Library default is 1.0.
    #[arg(long)]
    pub thsad_scale: Option<f32>,

    /// The confidence floor below which a whole neighbour block is
    /// skipped rather than scored.
    ///
    /// Between `0` and `1`, not including `1`. Library default is
    /// 0.05. A block below the floor is never scored, and a volume
    /// left short of frames by the skip makes its group filter from
    /// the centre frame alone.
    #[arg(long)]
    pub c_min: Option<f32>,

    /// Tapers each filtered patch toward its edges as it is blended
    /// back into the frame, with a Kaiser window of this `beta`.
    ///
    /// Between `0` and `8`. Library default is 2, BM3D's own value. A
    /// pixel is covered by many patches, each of which made its own
    /// threshold decision, and a taper blends those decisions instead of
    /// letting each one reach its patch boundary at full strength.
    /// Larger tapers harder. `0` blends every patch uniformly.
    #[arg(long)]
    pub kaiser_beta: Option<f32>,

    /// How strongly motion vectors are pulled toward their neighbours.
    ///
    /// `1.0` (the library default) is the shipped calibration and
    /// smooths the tracked field. Raise it to smooth out stray vectors
    /// on noisy or flat content, at the cost of following small
    /// objects less closely. `0` leaves the tracked field as it is.
    #[arg(long)]
    pub field_lambda: Option<f32>,

    /// Turns off the luma noise map, which sets the luma threshold from a per-8x8-cell noise level
    /// read from the frames around each frame, capped where a faint texture persists. Also turns
    /// off the luma colour gains.
    #[arg(long)]
    pub no_noise_map: bool,

    /// Turns off the frame spectrum, which raises the luma threshold per frequency band on frames
    /// whose grain is stronger than their neighbours'. It evens out grain that pulses from frame
    /// to frame.
    #[arg(long)]
    pub no_frame_spectrum: bool,

    /// Turns off the texture guard, which lowers the luma noise map where faint still texture
    /// holds across frames so the texture survives. It only acts with the noise map on.
    #[arg(long)]
    pub no_texture_guard: bool,

    /// Turns off the pooled threshold, which judges each frequency together with its neighbours
    /// so faint texture survives.
    #[arg(long)]
    pub no_pooled_threshold: bool,

    /// Writes every grain measurement of the run to a grain data file.
    ///
    /// The file is Parquet with one row per output frame, and any Parquet reader can open it.
    /// `av-denoise synthesize` turns it into an AV1 film grain table or a grain report. It needs
    /// luma to be denoised.
    #[arg(long, value_name = "PATH")]
    pub export_avds: Option<PathBuf>,

    #[command(flatten)]
    pub motion: MotionArgs,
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
        if !matches!(globals.preset, Preset::Base | Preset::Slow) {
            anyhow::bail!(
                "nl4d only runs the base and slow presets, use --temporal-radius and \
                 --spatial-radius to trade speed for quality"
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
        let preset_ceiling = search_escalation_for(globals.preset);

        let spatial_radius = self.spatial_radius.unwrap_or(defaults.spatial_radius);
        let nl4d_options = Nl4dOptions {
            motion: self.motion.to_motion_search(preset_ceiling),
            temporal_radius,
            sigma: self.sigma.map(|sigma| sigma / 255.0),
            sigma_scale: self.sigma_scale.unwrap_or(defaults.sigma_scale),
            thsad_scale: self.thsad_scale.unwrap_or(defaults.thsad_scale),
            refine: self.refine.unwrap_or(defaults.refine),
            spatial_radius,
            // Left unset here because the default depends on the plane being denoised, which
            // is not known yet. The per-plane overrides and defaults apply once it is.
            lambda_ht: self.lambda_ht,
            lambda_ht_scale: self.lambda_ht_scale.unwrap_or(defaults.lambda_ht_scale),
            c_min: self.c_min.unwrap_or(defaults.c_min),
            kaiser_beta: self.kaiser_beta.unwrap_or(defaults.kaiser_beta),
            field_lambda: self.field_lambda.unwrap_or(defaults.field_lambda),
            noise_map: defaults.noise_map && !self.no_noise_map,
            frame_spectrum: defaults.frame_spectrum && !self.no_frame_spectrum,
            texture_guard: defaults.texture_guard && !self.no_texture_guard,
            pooled_threshold: defaults.pooled_threshold && !self.no_pooled_threshold,
            grain_data: exports_avds,
        };
        let mode = DenoisingMode::Temporal {
            radius: temporal_radius,
        };

        let planes = PlaneOptions {
            accelerators: globals.accelerators.clone(),
            device: globals.device.clone(),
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
            tune_budget: self.common.checked_tune_budget()?,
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
        assert_eq!(nl4d.refine, None);
        assert_eq!(nl4d.spatial_radius, None);
        assert_eq!(nl4d.lambda_ht, None);
        assert_eq!(nl4d.luma_lambda_ht, None);
        assert_eq!(nl4d.chroma_lambda_ht, None);
        assert_eq!(nl4d.lambda_ht_scale, None);
        assert_eq!(nl4d.sigma, None);
        assert_eq!(nl4d.sigma_scale, None);
        assert_eq!(nl4d.thsad_scale, None);
        assert_eq!(nl4d.c_min, None);
        assert!(!nl4d.motion.any_set());
    }

    #[test]
    fn nl4d_flags_parse_to_the_typed_values() {
        let (_, nl4d) = parse(&[
            "--temporal-radius",
            "3",
            "--refine",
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
            "--thsad-scale",
            "0.8",
            "--c-min",
            "0.1",
        ]);

        assert_eq!(nl4d.temporal_radius, Some(3));
        assert_eq!(nl4d.refine, Some(3));
        assert_eq!(nl4d.spatial_radius, Some(12));
        assert!((nl4d.lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
        assert!((nl4d.lambda_ht_scale.unwrap() - 1.2).abs() < f32::EPSILON);
        assert!((nl4d.sigma.unwrap() - 6.0).abs() < f32::EPSILON);
        assert!((nl4d.sigma_scale.unwrap() - 1.1).abs() < f32::EPSILON);
        assert!((nl4d.thsad_scale.unwrap() - 0.8).abs() < f32::EPSILON);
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
    fn field_lambda_flows_into_the_nl4d_algorithm() {
        let (args, nl4d) = parse(&["--field-lambda", "0.7"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!((nl4d.field_lambda.unwrap() - 0.7).abs() < f32::EPSILON);
        assert!((nl4d_options.field_lambda - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn unset_field_lambda_resolves_to_the_library_default() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);
        let defaults = Nl4dOptions::default();

        assert_eq!(nl4d.field_lambda, None);
        assert!((nl4d_options.field_lambda - defaults.field_lambda).abs() < f32::EPSILON);
    }

    #[test]
    fn noise_map_defaults_to_on() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(nl4d_options.noise_map);
    }

    #[test]
    fn no_noise_map_turns_it_off() {
        let (args, nl4d) = parse(&["--no-noise-map"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(!nl4d_options.noise_map);
    }

    #[test]
    fn there_is_no_positive_noise_map_flag() {
        let error = parse_err(&["--noise-map"]);

        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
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
    fn no_noise_map_leaves_the_frame_spectrum_on() {
        let (args, nl4d) = parse(&["--no-noise-map"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(nl4d_options.frame_spectrum);
    }

    #[test]
    fn there_is_no_positive_frame_spectrum_flag() {
        let error = parse_err(&["--frame-spectrum"]);

        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
    }

    #[test]
    fn texture_guard_defaults_to_on() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(nl4d_options.texture_guard);
    }

    #[test]
    fn no_texture_guard_turns_it_off() {
        let (args, nl4d) = parse(&["--no-texture-guard"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!(!nl4d_options.texture_guard);
    }

    #[test]
    fn there_is_no_positive_texture_guard_flag() {
        let error = parse_err(&["--texture-guard"]);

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
            "--variant",
            "--prefilter",
            "--search-radius",
            "--patch-radius",
            "--strength",
            "--luma-strength",
            "--chroma-strength",
            "--self-weight",
            "--hq-sigma",
            "--hq-sigma-scale",
            "--hq-thsad-scale",
        ];
        let switches = [
            "--motion-compensation",
            "--hq-no-auto-strength",
            "--hq-no-noise-floor",
            "--hq-no-temporal-confidence",
        ];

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
    fn motion_flags_flow_into_the_motion_search() {
        let (args, nl4d) = parse(&[
            "--mc-blksize",
            "32",
            "--mc-overlap",
            "16",
            "--mc-search",
            "6",
            "--mc-max-search-escalation",
            "7",
            "--mc-pyramid-levels",
            "1",
        ]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let motion = expect_nl4d(&opts).motion;

        assert_eq!(motion.blksize, 32);
        assert_eq!(motion.overlap, 16);
        assert_eq!(motion.search_radius, 6);
        assert_eq!(motion.max_search_escalation, 7);
        assert_eq!(motion.pyramid_levels, 1);
    }

    #[test]
    fn the_escalation_ceiling_defaults_to_the_search_radius() {
        let (args, nl4d) = parse(&[]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let motion = expect_nl4d(&opts).motion;

        assert_eq!(motion.search_radius, 4);
        assert_eq!(motion.max_search_escalation, 4);
    }

    #[test]
    fn an_unset_escalation_ceiling_follows_a_narrower_search() {
        let (args, nl4d) = parse(&["--mc-search", "2"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let motion = expect_nl4d(&opts).motion;

        assert_eq!(motion.search_radius, 2);
        assert_eq!(motion.max_search_escalation, 2);
    }

    #[test]
    fn an_unset_escalation_ceiling_follows_a_wider_search() {
        let (args, nl4d) = parse(&["--mc-search", "6"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let motion = expect_nl4d(&opts).motion;

        assert_eq!(motion.search_radius, 6);
        assert_eq!(motion.max_search_escalation, 6);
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
    fn a_preset_other_than_base_or_slow_is_rejected() {
        for preset in ["veryfast", "fast", "veryslow"] {
            let (args, nl4d) = parse(&["--preset", preset]);
            let error = nl4d
                .build_options(&args)
                .expect_err("nl4d must reject presets other than base and slow");

            assert!(
                error.to_string().contains("base and slow presets"),
                "{preset}: got {error}"
            );
        }
    }

    #[test]
    fn the_slow_preset_is_base_with_a_ceiling_of_eight() {
        let (base_args, base_nl4d) = parse(&[]);
        let (slow_args, slow_nl4d) = parse(&["--preset", "slow"]);
        let base_opts = base_nl4d.build_options(&base_args).expect("base should resolve");
        let slow_opts = slow_nl4d.build_options(&slow_args).expect("slow should resolve");
        let base = expect_nl4d(&base_opts);
        let slow = expect_nl4d(&slow_opts);

        let base_with_ceiling = av_denoise::MotionSearch {
            max_search_escalation: 8,
            ..base.motion
        };
        assert_eq!(slow.motion, base_with_ceiling);

        let slow_with_base_motion = Nl4dOptions {
            motion: base.motion,
            ..slow
        };
        assert_eq!(slow_with_base_motion, base);
        assert_eq!(slow_opts.planes.mode, base_opts.planes.mode);
    }

    #[test]
    fn explicit_motion_flags_outrank_the_slow_preset() {
        let (args, nl4d) = parse(&["--preset", "slow", "--mc-search", "6"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let motion = expect_nl4d(&opts).motion;

        assert_eq!(motion.search_radius, 6);
        assert_eq!(motion.max_search_escalation, 8);

        let (args, nl4d) = parse(&["--preset", "slow", "--mc-max-search-escalation", "5"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let motion = expect_nl4d(&opts).motion;

        assert_eq!(motion.max_search_escalation, 5);
    }

    #[test]
    fn an_explicit_ceiling_below_the_search_radius_is_rejected_under_slow() {
        let (args, nl4d) = parse(&[
            "--preset",
            "slow",
            "--mc-search",
            "6",
            "--mc-max-search-escalation",
            "5",
        ]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let motion = expect_nl4d(&opts).motion;
        let mode = av_denoise::MotionCompensationMode::from(motion);

        assert!(
            mode.validate().is_err(),
            "a ceiling of 5 below a radius of 6 must fail"
        );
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
        assert_eq!(nl4d_options.motion, defaults.motion);
        assert_eq!(nl4d_options.refine, defaults.refine);
        assert_eq!(nl4d_options.spatial_radius, defaults.spatial_radius);
        assert_eq!(nl4d_options.sigma, defaults.sigma);
        assert!((nl4d_options.sigma_scale - defaults.sigma_scale).abs() < f32::EPSILON);
        assert!((nl4d_options.thsad_scale - defaults.thsad_scale).abs() < f32::EPSILON);
        assert_eq!(
            nl4d_options.lambda_ht, defaults.lambda_ht,
            "unset --lambda-ht should stay None here, resolved later per plane"
        );
        assert!((nl4d_options.c_min - defaults.c_min).abs() < f32::EPSILON);
    }

    #[test]
    fn explicit_grouping_flags_override_the_library_defaults() {
        let (args, nl4d) = parse(&["--refine", "4", "--spatial-radius", "6", "--c-min", "0.2"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert_eq!(nl4d_options.refine, 4);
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
    fn sigma_scale_and_thsad_scale_flow_into_the_nl4d_algorithm() {
        let (args, nl4d) = parse(&["--sigma-scale", "1.2", "--thsad-scale", "0.7"]);
        let opts = nl4d.build_options(&args).expect("build_options should succeed");
        let nl4d_options = expect_nl4d(&opts);

        assert!((nl4d_options.sigma_scale - 1.2).abs() < f32::EPSILON);
        assert!((nl4d_options.thsad_scale - 0.7).abs() < f32::EPSILON);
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
}
