use av_denoise::{ChannelIntent, HqParams, NlmeansHqOptions, PlaneOptions, PrefilterMode};

use super::common::HiddenArgs;
use super::nlmeans::{NlmeansSharedArgs, NlmeansTuningArgs, run_options, warn_on_dead_per_plane_flags};
use super::{Args, CommonArgs, RunOptions, resolve_channel_intent};

#[derive(Debug, Clone, clap::Args)]
pub struct NlmeansHqArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    #[command(flatten)]
    pub shared: NlmeansSharedArgs,

    #[command(flatten)]
    pub tuning: HiddenArgs<NlmeansTuningArgs>,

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

    /// Keep the expected-noise floor inside patch distances instead
    /// of subtracting it.
    #[arg(long, hide = true)]
    pub no_noise_floor: bool,

    /// Disable per-block temporal confidence weighting.
    ///
    /// By default each temporal neighbour is weighted by how well the
    /// motion pass matched it against the centre frame, so a poor match
    /// suppresses that neighbour's contribution instead of blurring in
    /// occluded or changed content. Setting this applies temporal
    /// weights uniformly no matter how well a neighbour matches.
    ///
    /// Only takes effect with `--temporal-radius` above 0.
    #[arg(long, hide = true)]
    pub no_temporal_confidence: bool,

    /// Nudges the automatically measured noise level up or down.
    ///
    /// `1.0` (the library default) keeps the measurement as-is. Raise
    /// it a little when the cleaned result still looks noisy. Lower
    /// it when detail is getting scrubbed.
    ///
    /// This differs from `--strength` because the noise level also
    /// sets the patch-distance noise floor, not just the weighting.
    ///
    /// Has no effect when `--sigma` pins the noise level.
    #[arg(long)]
    pub sigma_scale: Option<f32>,

    /// `--sigma-scale` override for the luma plane only.
    ///
    /// Replaces `--sigma-scale` for luma rather than multiplying it.
    /// Falls back to `--sigma-scale` when not set.
    ///
    /// Ignored when luma is not being denoised, or when `--sigma`
    /// pins the noise level.
    #[arg(long)]
    pub luma_sigma_scale: Option<f32>,

    /// `--sigma-scale` override for the colour planes only.
    ///
    /// Replaces `--sigma-scale` for chroma rather than multiplying
    /// it. Falls back to `--sigma-scale` when not set.
    ///
    /// Ignored when chroma is not being denoised, or when `--sigma`
    /// pins the noise level.
    #[arg(long)]
    pub chroma_sigma_scale: Option<f32>,
}

impl NlmeansHqArgs {
    /// Builds the library's [HqParams] from the noise flags.
    ///
    /// Flags that are set but do nothing for this configuration are reported as warnings.
    pub fn resolve_hq_params(&self) -> Result<HqParams, anyhow::Error> {
        // Checked in 8-bit units so the error reports the number the user typed. The
        // library's own check runs after the /255 normalisation, in 0..=1 units.
        if let Some(sigma) = self.sigma
            && (!sigma.is_finite() || sigma <= 0.0 || sigma > 255.0)
        {
            anyhow::bail!(
                "--sigma must be a finite value above 0 and at most 255 in 8-bit units (got {sigma})"
            );
        }

        let sigma_scale_is_set = self.sigma_scale.is_some_and(|scale| scale != 1.0);
        let per_plane_sigma_scale_is_set =
            self.luma_sigma_scale.is_some() || self.chroma_sigma_scale.is_some();

        if self.sigma.is_some() && sigma_scale_is_set {
            tracing::warn!("--sigma-scale has no effect when --sigma pins the noise level");
        }

        if self.sigma.is_some() && per_plane_sigma_scale_is_set {
            tracing::warn!(
                "--luma-sigma-scale and --chroma-sigma-scale have no effect when --sigma pins the \
                 noise level"
            );
        }

        let params = HqParams {
            noise_floor: !self.no_noise_floor,
            sigma_override: self.sigma.map(|sigma| sigma / 255.0),
            temporal_confidence: !self.no_temporal_confidence,
            sigma_scale: self.sigma_scale.unwrap_or(1.0),
            ..HqParams::default()
        };

        Ok(params)
    }

    /// Builds the run options from these flags and the global flags.
    pub fn build_options(&self, globals: &Args) -> Result<RunOptions, anyhow::Error> {
        let resolved = self.tuning.resolve_preset(globals.preset);
        let mode = resolved.denoising_mode();
        let prefilter = self.shared.prefilter_mode()?;
        let intent = resolve_channel_intent(&globals.channel_mode)?;
        let nlm = self.shared.nlm_options(&self.tuning, resolved, mode, prefilter);
        let hq = self.resolve_hq_params()?;

        // HQ follows motion across any temporal window, which the luma motion pass guides.
        let guides_motion = resolved.temporal_radius > 0;
        self.warn_on_dead_per_plane_flags(intent);
        self.warn_on_guide_pilot_strength(intent, prefilter, guides_motion);

        let options = NlmeansHqOptions { nlm, hq };
        let planes = PlaneOptions {
            accelerators: globals.accelerators.clone(),
            device: globals.device,
            intent,
            mode,
            algorithm: av_denoise::Algorithm::NlmeansHq(options),
            luma_strength: self.shared.luma_strength,
            chroma_strength: self.shared.chroma_strength,
            // `nlmeans-hq` has no grouping stage for a threshold to apply to.
            luma_lambda_ht: None,
            chroma_lambda_ht: None,
            luma_sigma_scale: self.luma_sigma_scale,
            chroma_sigma_scale: self.chroma_sigma_scale,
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

    fn warn_on_dead_per_plane_flags(&self, intent: ChannelIntent) {
        let luma_flags = [
            ("--luma-strength", self.shared.luma_strength.is_some()),
            ("--luma-sigma-scale", self.luma_sigma_scale.is_some()),
        ];
        let chroma_flags = [
            ("--chroma-strength", self.shared.chroma_strength.is_some()),
            ("--chroma-sigma-scale", self.chroma_sigma_scale.is_some()),
        ];

        warn_on_dead_per_plane_flags(intent, &luma_flags, &chroma_flags);
    }

    /// Warns when a chroma only run's luma motion follows a per-plane strength.
    ///
    /// The luma guide of a chroma only run takes the chroma strength, and the NLM pilot it searches
    /// on scales with that strength. Its motion, and so the chroma output, then differs from a
    /// `luma,chroma` run's.
    fn warn_on_guide_pilot_strength(
        &self,
        intent: ChannelIntent,
        prefilter: PrefilterMode,
        guides_motion: bool,
    ) {
        let pilot = matches!(prefilter, PrefilterMode::NlmSpatial { .. });
        let per_plane_strength = self.shared.luma_strength.is_some() || self.shared.chroma_strength.is_some();
        let chroma_only = intent == ChannelIntent::Chroma;

        if chroma_only && pilot && guides_motion && per_plane_strength {
            tracing::warn!(
                "--prefilter nlm with --channel-mode chroma searches luma motion on a pilot at the \
                 chroma strength, so chroma differs from a luma,chroma run with per-plane strengths"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::cli::Command;

    /// Parses a `nlmeans-hq` argv reading stdin, with `extra` after the subcommand.
    fn parse(extra: &[&str]) -> (Args, NlmeansHqArgs) {
        let mut argv = vec!["av-denoise", "nlmeans-hq", "-i", "-"];
        argv.extend_from_slice(extra);

        let args = Args::parse_from(argv);
        let hq = match &args.command {
            Command::NlmeansHq(hq) => NlmeansHqArgs::clone(hq),
            other => unreachable!("parse() always builds a nlmeans-hq argv, got {other:?}"),
        };

        (args, hq)
    }

    fn hq_params(extra: &[&str]) -> HqParams {
        let (_, hq) = parse(extra);

        hq.resolve_hq_params().expect("resolution should succeed")
    }

    #[test]
    fn nlmeans_hq_parses_unprefixed_flags() {
        let (args, hq) = parse(&["--sigma", "4", "--sigma-scale", "1.2"]);
        let options = hq.build_options(&args).expect("build_options should succeed");

        let av_denoise::Algorithm::NlmeansHq(options) = options.planes.algorithm else {
            panic!("expected NlmeansHq");
        };
        let sigma = options.hq.sigma_override.expect("sigma should be pinned");

        assert!((sigma - 4.0 / 255.0).abs() < f32::EPSILON);
        assert_eq!(options.hq.sigma_scale, 1.2);
    }

    #[test]
    fn the_hq_prefixed_flags_are_gone() {
        let argv = ["av-denoise", "nlmeans-hq", "-i", "-", "--hq-sigma-scale", "1.2"];
        let parsed = Args::try_parse_from(argv);

        assert!(parsed.is_err(), "--hq-sigma-scale still parses");
    }

    #[test]
    fn the_motion_compensation_flag_is_gone() {
        let argv = ["av-denoise", "nlmeans-hq", "-i", "-", "--motion-compensation"];
        let parsed = Args::try_parse_from(argv);

        assert!(parsed.is_err(), "--motion-compensation still parses");
    }

    #[test]
    fn unset_sigma_scale_resolves_to_the_library_default_of_one() {
        let params = hq_params(&[]);

        assert_eq!(params.sigma_scale, 1.0);
        assert_eq!(params.sigma_override, None);
    }

    #[test]
    fn the_off_switches_clear_their_params() {
        let params = hq_params(&["--no-noise-floor", "--no-temporal-confidence"]);

        assert!(params.auto_strength);
        assert!(!params.noise_floor);
        assert!(!params.temporal_confidence);
    }

    #[test]
    fn no_auto_strength_flag_is_gone() {
        for argv in [
            &["av-denoise", "nlmeans-hq", "-i", "-", "--no-auto-strength"][..],
            &[
                "av-denoise",
                "tune",
                "nlmeans-hq",
                "-i",
                "-",
                "--no-auto-strength",
            ][..],
        ] {
            let error = Args::try_parse_from(argv).expect_err("--no-auto-strength must not parse");

            assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument, "{argv:?}");
        }
    }

    #[test]
    fn hidden_tuning_flags_still_parse_and_flow_into_options() {
        let (args, hq) = parse(&[
            "--temporal-radius",
            "4",
            "--search-radius",
            "3",
            "--patch-radius",
            "2",
            "--self-weight",
            "0.5",
            "--sigma",
            "5",
            "--no-noise-floor",
            "--no-temporal-confidence",
        ]);
        let options = hq.build_options(&args).expect("build_options should succeed");
        let av_denoise::Algorithm::NlmeansHq(hq_options) = options.planes.algorithm else {
            panic!("expected NlmeansHq");
        };

        assert_eq!(
            options.planes.mode,
            av_denoise::DenoisingMode::Temporal { radius: 4 }
        );
        assert_eq!(hq_options.nlm.tuning.search_radius, Some(3));
        assert_eq!(hq_options.nlm.tuning.patch_radius, Some(2));
        assert_eq!(hq_options.nlm.tuning.self_weight, Some(0.5));
        assert!(
            matches!(
                hq_options.hq.sigma_override,
                Some(sigma) if (sigma - 5.0 / 255.0).abs() < f32::EPSILON
            ),
            "expected sigma_override Some(5/255), got {:?}",
            hq_options.hq.sigma_override
        );
        assert!(hq_options.hq.auto_strength);
        assert!(!hq_options.hq.noise_floor);
        assert!(!hq_options.hq.temporal_confidence);
    }

    #[test]
    fn per_plane_sigma_scales_flow_into_options_independently() {
        let (args, hq) = parse(&["--sigma-scale", "1.1", "--luma-sigma-scale", "1.4"]);
        let options = hq.build_options(&args).expect("build_options should succeed");

        match options.planes.algorithm {
            av_denoise::Algorithm::NlmeansHq(hq) => assert_eq!(hq.hq.sigma_scale, 1.1),
            other => panic!("expected NlmeansHq, got {other:?}"),
        }
        assert_eq!(options.planes.luma_sigma_scale, Some(1.4));
        assert_eq!(options.planes.chroma_sigma_scale, None);
    }

    #[test]
    fn sigma_and_sigma_scale_both_resolve() {
        let params = hq_params(&["--sigma", "6", "--sigma-scale", "2.0"]);

        assert!(
            matches!(
                params.sigma_override,
                Some(sigma) if (sigma - 6.0 / 255.0).abs() < f32::EPSILON
            ),
            "expected sigma_override Some(6/255), got {:?}",
            params.sigma_override,
        );
        assert_eq!(params.sigma_scale, 2.0);
    }

    #[test]
    fn out_of_range_sigma_is_rejected() {
        let (_, hq) = parse(&["--sigma", "300"]);
        let error = hq.resolve_hq_params().expect_err("300 is out of range");

        assert!(error.to_string().contains("--sigma"), "got {error}");
    }

    #[test]
    fn presets_resolve_radii_for_both_commands() {
        let rows = [
            ("veryfast", 0, 2),
            ("fast", 1, 2),
            ("base", 2, 2),
            ("slow", 4, 4),
            ("veryslow", 8, 4),
        ];

        for (name, temporal_radius, search_radius) in rows {
            let (args, hq) = parse(&["--preset", name]);
            let resolved = hq.tuning.resolve_preset(args.preset);

            assert_eq!(resolved.temporal_radius, temporal_radius, "{name}");
            assert_eq!(resolved.search_radius, search_radius, "{name}");

            let argv = ["av-denoise", "nlmeans", "-i", "-", "--preset", name];
            let args = Args::parse_from(argv);
            let Command::Nlmeans(nlm) = &args.command else {
                unreachable!("the argv names nlmeans");
            };
            let resolved = nlm.tuning.resolve_preset(args.preset);

            assert_eq!(resolved.temporal_radius, temporal_radius, "{name}");
            assert_eq!(resolved.search_radius, search_radius, "{name}");
        }
    }

    #[test]
    fn veryfast_runs_nlmeans_hq_without_a_temporal_window() {
        let (args, hq) = parse(&["--preset", "veryfast"]);
        let options = hq.build_options(&args).expect("build_options should succeed");

        assert_eq!(options.planes.mode, av_denoise::DenoisingMode::Spacial);
        assert!(matches!(
            options.planes.algorithm,
            av_denoise::Algorithm::NlmeansHq(_)
        ));
    }
}
