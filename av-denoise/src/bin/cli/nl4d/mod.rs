#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_stabilize;
#[cfg(test)]
mod tests_wiener;

use std::path::PathBuf;

use av_denoise::{
    Algorithm,
    ChannelIntent,
    DenoisingMode,
    Nl4dOptions,
    PlaneOptions,
    StabilizeSmoothing,
    StabilizeStrength,
    WienerStrength,
    parse_stabilize_smoothing,
    parse_stabilize_strength,
    parse_wiener_strength,
};

use super::{Args, CommonArgs, Preset, RunOptions, resolve_channel_intent};

/// Parsed value of `--wiener-strength` (`off`, `1..=10`, or a named preset alias).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct CliWienerStrength(pub Option<WienerStrength>);

fn parse_cli_wiener_strength(raw: &str) -> Result<CliWienerStrength, String> {
    parse_wiener_strength(raw)
        .map(CliWienerStrength)
        .map_err(|err| err.to_string())
}

/// Parsed value of `--stabilize-strength` (`off`, `1..=10`, or a named preset alias).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct CliStabilizeStrength(pub Option<StabilizeStrength>);

fn parse_cli_stabilize_strength(raw: &str) -> Result<CliStabilizeStrength, String> {
    parse_stabilize_strength(raw)
        .map(CliStabilizeStrength)
        .map_err(|err| err.to_string())
}

fn parse_cli_stabilize_smoothing(raw: &str) -> Result<StabilizeSmoothing, String> {
    parse_stabilize_smoothing(raw).map_err(|err| err.to_string())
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

    /// Post-denoising frequency-domain residual Wiener strength across neighbouring frames.
    ///
    /// Accepts `off`, an integer from `1` to `10`, or a named preset alias (`verylow` = 2,
    /// `low` = 4, `medium` = 6, `high` = 8, `veryhigh` = 10). Defaults to `off`.
    #[arg(
        long,
        value_name = "LEVEL",
        value_parser = parse_cli_wiener_strength,
    )]
    pub wiener_strength: Option<CliWienerStrength>,

    /// `--wiener-strength` override for the luma plane only.
    ///
    /// Accepts `off`, an integer from `1` to `10`, or a named preset alias (`verylow` = 2,
    /// `low` = 4, `medium` = 6, `high` = 8, `veryhigh` = 10). Falls back to
    /// `--wiener-strength` when not set. Ignored when luma is not being denoised.
    #[arg(
        long,
        value_name = "LEVEL",
        value_parser = parse_cli_wiener_strength,
    )]
    pub luma_wiener_strength: Option<CliWienerStrength>,

    /// `--wiener-strength` override for the colour planes only.
    ///
    /// Accepts `off`, an integer from `1` to `10`, or a named preset alias (`verylow` = 2,
    /// `low` = 4, `medium` = 6, `high` = 8, `veryhigh` = 10). Falls back to
    /// `--wiener-strength` when not set. Ignored when chroma is not being denoised.
    #[arg(
        long,
        value_name = "LEVEL",
        value_parser = parse_cli_wiener_strength,
    )]
    pub chroma_wiener_strength: Option<CliWienerStrength>,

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

    /// Smoothing level relaxing temporal stabilization thresholds.
    ///
    /// Accepts `off`, an integer from `0` to `10`, or a named preset alias (`verylow` = 2,
    /// `low` = 4, `medium` = 6, `high` = 8, `veryhigh` = 10). `off` / `0` (default) keeps
    /// the preset stabilization threshold unchanged. Higher values relax the block error
    /// threshold for deeper residual-grain cleanup on moving textures while keeping cut,
    /// occlusion, flash, parallax, and moving-edge protection intact. Requires
    /// `--stabilize-strength` when enabled (`1..=10` or a named alias other than `off`).
    #[arg(
        long,
        alias = "stabilise-smoothing",
        value_name = "LEVEL",
        value_parser = parse_cli_stabilize_smoothing,
    )]
    pub stabilize_smoothing: Option<StabilizeSmoothing>,

    /// `--stabilize-strength` override for the luma plane only.
    ///
    /// Accepts `off`, an integer from `1` to `10`, or a named preset alias (`verylow` = 2,
    /// `low` = 4, `medium` = 6, `high` = 8, `veryhigh` = 10). Falls back to
    /// `--stabilize-strength` when not set. Ignored when luma is not being denoised.
    #[arg(
        long,
        alias = "luma-stabilise-strength",
        value_name = "LEVEL",
        value_parser = parse_cli_stabilize_strength,
    )]
    pub luma_stabilize_strength: Option<CliStabilizeStrength>,

    /// `--stabilize-strength` override for the colour planes only.
    ///
    /// Accepts `off`, an integer from `1` to `10`, or a named preset alias (`verylow` = 2,
    /// `low` = 4, `medium` = 6, `high` = 8, `veryhigh` = 10). Falls back to
    /// `--stabilize-strength` when not set. Ignored when chroma is not being denoised.
    #[arg(
        long,
        alias = "chroma-stabilise-strength",
        value_name = "LEVEL",
        value_parser = parse_cli_stabilize_strength,
    )]
    pub chroma_stabilize_strength: Option<CliStabilizeStrength>,

    /// `--stabilize-smoothing` override for the luma plane only.
    ///
    /// Accepts `off`, an integer from `0` to `10`, or a named preset alias (`verylow` = 2,
    /// `low` = 4, `medium` = 6, `high` = 8, `veryhigh` = 10). Replaces `--stabilize-smoothing`
    /// for luma when set. Requires luma stabilization to be enabled when non-zero. Ignored
    /// when luma is not being denoised.
    #[arg(
        long,
        alias = "luma-stabilise-smoothing",
        value_name = "LEVEL",
        value_parser = parse_cli_stabilize_smoothing,
    )]
    pub luma_stabilize_smoothing: Option<StabilizeSmoothing>,

    /// `--stabilize-smoothing` override for the colour planes only.
    ///
    /// Accepts `off`, an integer from `0` to `10`, or a named preset alias (`verylow` = 2,
    /// `low` = 4, `medium` = 6, `high` = 8, `veryhigh` = 10). Replaces `--stabilize-smoothing`
    /// for chroma when set. Requires chroma stabilization to be enabled when non-zero. Ignored
    /// when chroma is not being denoised.
    #[arg(
        long,
        alias = "chroma-stabilise-smoothing",
        value_name = "LEVEL",
        value_parser = parse_cli_stabilize_smoothing,
    )]
    pub chroma_stabilize_smoothing: Option<StabilizeSmoothing>,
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
        let wiener = self.wiener_strength.and_then(|value| value.0);
        let stabilize = self.stabilize_strength.and_then(|value| value.0);
        let stabilize_smoothing = self.stabilize_smoothing.unwrap_or(defaults.stabilize_smoothing);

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
            grain_persistence: defaults.grain_persistence,
            wiener,
            stabilize,
            stabilize_smoothing,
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
            luma_wiener: self.luma_wiener_strength.map(|value| value.0),
            chroma_wiener: self.chroma_wiener_strength.map(|value| value.0),
            luma_stabilize: self.luma_stabilize_strength.map(|value| value.0),
            chroma_stabilize: self.chroma_stabilize_strength.map(|value| value.0),
            luma_stabilize_smoothing: self.luma_stabilize_smoothing,
            chroma_stabilize_smoothing: self.chroma_stabilize_smoothing,
            tuning: self.common.tuning_mode(),
            deterministic: self.common.deterministic,
        };

        planes.validate_stabilize()?;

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
            ("--chroma-wiener-strength", self.chroma_wiener_strength.is_some()),
            (
                "--chroma-stabilize-strength",
                self.chroma_stabilize_strength.is_some(),
            ),
            (
                "--chroma-stabilize-smoothing",
                self.chroma_stabilize_smoothing.is_some(),
            ),
        ];
        let luma_flags = [
            ("--luma-lambda-ht", self.luma_lambda_ht.is_some()),
            ("--luma-lambda-ht-scale", self.luma_lambda_ht_scale.is_some()),
            ("--luma-sigma-scale", self.luma_sigma_scale.is_some()),
            ("--luma-wiener-strength", self.luma_wiener_strength.is_some()),
            (
                "--luma-stabilize-strength",
                self.luma_stabilize_strength.is_some(),
            ),
            (
                "--luma-stabilize-smoothing",
                self.luma_stabilize_smoothing.is_some(),
            ),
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
