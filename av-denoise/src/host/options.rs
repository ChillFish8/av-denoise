use av_denoise_core::{
    ChromaLayout,
    ChromaSiting,
    DenoisingMode,
    EngineSpec,
    Error as CoreError,
    Geometry,
    HqParams,
    Nl4dOptions,
    NlmTuning,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    StabilizeSmoothing,
    StabilizeStrength,
    WienerStrength,
    validate_stabilize_options,
};

use super::Depth;
use crate::tune::TuningMode;

/// Which plane group an option is resolved for.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum PlaneGroup {
    Luma,
    Chroma,
}

/// Which planes a caller wants cleaned.
///
/// A plane that is not cleaned comes out exactly as it went in.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ChannelIntent {
    /// Denoise luma only. Chroma passes through.
    Luma,
    /// Denoise chroma only. Luma passes through.
    Chroma,
    /// Denoise luma and chroma, each with its own options.
    ///
    /// Chroma runs at the source's native subsampled resolution.
    LumaChroma,
}

impl ChannelIntent {
    pub(crate) fn cleans_luma(self) -> bool {
        matches!(self, ChannelIntent::Luma | ChannelIntent::LumaChroma)
    }

    pub(crate) fn cleans_chroma(self) -> bool {
        matches!(self, ChannelIntent::Chroma | ChannelIntent::LumaChroma)
    }
}

/// How a [HostDenoiser](crate::HostDenoiser) should be set up.
///
/// Build one with `DenoiserOptions::builder()`. Only `intent` and `chroma` are required. Every other
/// field has a default.
#[derive(Debug, Clone, bon::Builder)]
pub struct DenoiserOptions {
    /// Which planes of the frame to denoise.
    pub intent: ChannelIntent,
    /// How the frame stores its colour planes, which sets how many planes each frame has.
    pub chroma: ChromaLayout,
    /// Whether to clean each frame on its own or across a temporal window.
    ///
    /// This wins over any mode or temporal radius set inside `algorithm`.
    #[builder(default = DenoisingMode::Spacial)]
    pub mode: DenoisingMode,
    /// Which algorithm to run, along with the settings only that algorithm reads.
    #[builder(default)]
    pub algorithm: Algorithm,
    /// Strength override for luma, which wins over the algorithm's `tuning.strength`.
    ///
    /// Only the two NLM algorithms read it.
    pub luma_strength: Option<f32>,
    /// Strength override for chroma, which wins over the algorithm's `tuning.strength`.
    ///
    /// Only the two NLM algorithms read it.
    pub chroma_strength: Option<f32>,
    /// Luma override for nl4d's `lambda_ht`, which wins over the algorithm's value.
    ///
    /// When this and the algorithm's `lambda_ht` are both unset, the engine picks a calibrated luma
    /// default.
    pub luma_lambda_ht: Option<f32>,
    /// Chroma override for nl4d's `lambda_ht`, which wins over the algorithm's value.
    ///
    /// When this and the algorithm's `lambda_ht` are both unset, the engine picks a calibrated chroma
    /// default.
    pub chroma_lambda_ht: Option<f32>,
    /// Luma override for the `sigma_scale` of nl4d and NLMeans HQ, which wins over the algorithm's
    /// value.
    pub luma_sigma_scale: Option<f32>,
    /// Chroma override for the `sigma_scale` of nl4d and NLMeans HQ, which wins over the
    /// algorithm's value.
    pub chroma_sigma_scale: Option<f32>,
    /// Luma override for nl4d's `lambda_ht_scale`, which wins over the algorithm's value.
    pub luma_lambda_ht_scale: Option<f32>,
    /// Chroma override for nl4d's `lambda_ht_scale`, which wins over the algorithm's value.
    pub chroma_lambda_ht_scale: Option<f32>,
    /// Luma override for nl4d's `wiener`.
    ///
    /// `None` inherits `nl4d.wiener`, `Some(None)` forces luma Wiener filtering off, and
    /// `Some(Some(strength))` sets luma Wiener filtering to `strength`.
    pub luma_wiener: Option<Option<WienerStrength>>,
    /// Chroma override for nl4d's `wiener`.
    ///
    /// `None` inherits `nl4d.wiener`, `Some(None)` forces chroma Wiener filtering off, and
    /// `Some(Some(strength))` sets chroma Wiener filtering to `strength`.
    pub chroma_wiener: Option<Option<WienerStrength>>,
    /// Luma override for nl4d's `stabilize`.
    ///
    /// `None` inherits `nl4d.stabilize`, `Some(None)` forces luma stabilization off, and
    /// `Some(Some(strength))` sets luma stabilization to `strength`.
    pub luma_stabilize: Option<Option<StabilizeStrength>>,
    /// Chroma override for nl4d's `stabilize`.
    ///
    /// `None` inherits `nl4d.stabilize`, `Some(None)` forces chroma stabilization off, and
    /// `Some(Some(strength))` sets chroma stabilization to `strength`.
    pub chroma_stabilize: Option<Option<StabilizeStrength>>,
    /// Luma override for nl4d's `stabilize_smoothing`, replacing `nl4d.stabilize_smoothing` when set.
    pub luma_stabilize_smoothing: Option<StabilizeSmoothing>,
    /// Chroma override for nl4d's `stabilize_smoothing`, replacing `nl4d.stabilize_smoothing` when set.
    pub chroma_stabilize_smoothing: Option<StabilizeSmoothing>,
    /// The bit depth of the wire bytes going in and coming out.
    #[builder(default = Depth::Eight)]
    pub depth: Depth,
    /// Where the chroma samples sit. It is carried on the engine geometry and never changes the output.
    #[builder(default)]
    pub chroma_siting: ChromaSiting,
    /// Whether the samples use the full code range rather than the TV range.
    #[builder(default)]
    pub full_range: bool,
    /// Whether the engines use tuned kernels.
    ///
    /// [TuningMode::Cached] and [TuningMode::Auto] both build from stored results.
    #[builder(default = TuningMode::Cached)]
    pub tuning: TuningMode,
    /// Picks only bit-identical candidates and the baseline profile.
    #[builder(default)]
    pub deterministic: bool,
}

impl DenoiserOptions {
    /// Validates shared and per-plane stabilization settings for active plane groups.
    pub fn validate_stabilize(&self) -> Result<(), CoreError> {
        validate_stabilize_fields(
            self.algorithm,
            self.intent,
            self.luma_stabilize,
            self.chroma_stabilize,
            self.luma_stabilize_smoothing,
            self.chroma_stabilize_smoothing,
        )
    }

    /// The temporal radius `mode` asks for.
    pub(crate) fn temporal_radius(&self) -> u32 {
        match self.mode {
            DenoisingMode::Spacial => 0,
            DenoisingMode::Temporal { radius } => radius,
        }
    }

    /// The engine to build for a `width` by `height` frame.
    ///
    /// `mode` is copied into each plane's options, so it wins over whatever `algorithm` holds. Each
    /// plane group then takes its own strength, `lambda_ht` and scale overrides.
    pub(crate) fn engine_spec(&self, width: u32, height: u32) -> EngineSpec {
        let format = self.depth.sample_format();
        let geometry = Geometry {
            width,
            height,
            chroma: self.chroma,
            input: format,
            output: format,
            chroma_siting: self.chroma_siting,
            full_range: self.full_range,
        };
        let cleans_luma = self.intent.cleans_luma();
        let cleans_chroma = self.intent.cleans_chroma();

        match self.algorithm {
            Algorithm::Nlmeans(nlm) => {
                let luma = cleans_luma.then(|| self.plane_fast(nlm, PlaneGroup::Luma));
                let chroma = cleans_chroma.then(|| self.plane_fast(nlm, PlaneGroup::Chroma));

                EngineSpec::Nlmeans {
                    luma,
                    chroma,
                    geometry,
                }
            },
            Algorithm::NlmeansHq(hq) => {
                let luma = cleans_luma.then(|| self.plane_hq(hq, PlaneGroup::Luma));
                let chroma = cleans_chroma.then(|| self.plane_hq(hq, PlaneGroup::Chroma));

                EngineSpec::Nlmeans {
                    luma,
                    chroma,
                    geometry,
                }
            },
            Algorithm::Nl4d(nl4d) => {
                let luma = cleans_luma.then(|| self.plane_nl4d(nl4d, PlaneGroup::Luma));
                let chroma = cleans_chroma.then(|| self.plane_nl4d(nl4d, PlaneGroup::Chroma));

                EngineSpec::Nl4d {
                    luma,
                    chroma,
                    geometry,
                }
            },
        }
    }

    /// Picks the luma or chroma value of a per-plane setting.
    fn per_plane<T>(group: PlaneGroup, luma: T, chroma: T) -> T {
        match group {
            PlaneGroup::Luma => luma,
            PlaneGroup::Chroma => chroma,
        }
    }

    /// `nlm` with this run's mode and the strength override of `group`.
    fn plane_nlm(&self, nlm: NlmeansOptions, group: PlaneGroup) -> NlmeansOptions {
        let strength = Self::per_plane(group, self.luma_strength, self.chroma_strength);
        let with_strength = with_plane_strength(nlm, strength);

        NlmeansOptions {
            mode: self.mode,
            ..with_strength
        }
    }

    fn plane_fast(&self, nlm: NlmeansOptions, group: PlaneGroup) -> NlmeansAlgorithm {
        let options = self.plane_nlm(nlm, group);
        NlmeansAlgorithm::Fast(options)
    }

    fn plane_hq(&self, hq: NlmeansHqOptions, group: PlaneGroup) -> NlmeansAlgorithm {
        let nlm = self.plane_nlm(hq.nlm, group);
        let plane_sigma_scale = Self::per_plane(group, self.luma_sigma_scale, self.chroma_sigma_scale);
        let hq_params = HqParams {
            sigma_scale: plane_sigma_scale.unwrap_or(hq.hq.sigma_scale),
            ..hq.hq
        };
        let options = NlmeansHqOptions { nlm, hq: hq_params };

        NlmeansAlgorithm::Hq(options)
    }

    /// `nl4d` with this run's temporal radius and the `lambda_ht`, scale, and stabilize overrides
    /// of `group`.
    ///
    /// An unset `lambda_ht` stays `None`, so the engine resolves it to the plane's own default.
    /// Grain data reaches both plane groups.
    fn plane_nl4d(&self, nl4d: Nl4dOptions, group: PlaneGroup) -> Nl4dOptions {
        let plane_lambda_ht = Self::per_plane(group, self.luma_lambda_ht, self.chroma_lambda_ht);
        let plane_sigma_scale = Self::per_plane(group, self.luma_sigma_scale, self.chroma_sigma_scale);
        let plane_lambda_ht_scale =
            Self::per_plane(group, self.luma_lambda_ht_scale, self.chroma_lambda_ht_scale);
        let plane_wiener_override = Self::per_plane(group, self.luma_wiener, self.chroma_wiener);
        let wiener = plane_wiener_override.unwrap_or(nl4d.wiener);
        let plane_stabilize_override = Self::per_plane(group, self.luma_stabilize, self.chroma_stabilize);
        let plane_smoothing_override = Self::per_plane(
            group,
            self.luma_stabilize_smoothing,
            self.chroma_stabilize_smoothing,
        );
        let (stabilize, stabilize_smoothing) = resolve_plane_stabilize(
            nl4d.stabilize,
            nl4d.stabilize_smoothing,
            plane_stabilize_override,
            plane_smoothing_override,
        );

        Nl4dOptions {
            temporal_radius: self.temporal_radius(),
            lambda_ht: plane_lambda_ht.or(nl4d.lambda_ht),
            sigma_scale: plane_sigma_scale.unwrap_or(nl4d.sigma_scale),
            lambda_ht_scale: plane_lambda_ht_scale.unwrap_or(nl4d.lambda_ht_scale),
            wiener,
            stabilize,
            stabilize_smoothing,
            ..nl4d
        }
    }
}

/// Resolves one plane group's effective `(stabilize, stabilize_smoothing)` from shared settings and
/// optional per-plane overrides.
fn resolve_plane_stabilize(
    shared_stabilize: Option<StabilizeStrength>,
    shared_smoothing: StabilizeSmoothing,
    plane_stabilize_override: Option<Option<StabilizeStrength>>,
    plane_smoothing_override: Option<StabilizeSmoothing>,
) -> (Option<StabilizeStrength>, StabilizeSmoothing) {
    let stabilize = plane_stabilize_override.unwrap_or(shared_stabilize);
    let smoothing = match (plane_smoothing_override, stabilize) {
        (Some(explicit), _) => explicit,
        (None, Some(_)) => shared_smoothing,
        (None, None) => StabilizeSmoothing::OFF,
    };

    (stabilize, smoothing)
}

/// Validates shared and per-plane stabilization fields for active plane groups.
pub(crate) fn validate_stabilize_fields(
    algorithm: Algorithm,
    intent: ChannelIntent,
    luma_stabilize: Option<Option<StabilizeStrength>>,
    chroma_stabilize: Option<Option<StabilizeStrength>>,
    luma_stabilize_smoothing: Option<StabilizeSmoothing>,
    chroma_stabilize_smoothing: Option<StabilizeSmoothing>,
) -> Result<(), CoreError> {
    let Algorithm::Nl4d(nl4d) = algorithm else {
        return Ok(());
    };

    let mut any_active_stabilised = false;
    let active_planes = [
        (
            intent.cleans_luma(),
            "luma",
            luma_stabilize,
            luma_stabilize_smoothing,
        ),
        (
            intent.cleans_chroma(),
            "chroma",
            chroma_stabilize,
            chroma_stabilize_smoothing,
        ),
    ];

    for (active, plane, plane_stabilize, plane_smoothing) in active_planes {
        if !active {
            continue;
        }

        let (eff_stabilize, eff_smoothing) = resolve_plane_stabilize(
            nl4d.stabilize,
            nl4d.stabilize_smoothing,
            plane_stabilize,
            plane_smoothing,
        );

        if eff_stabilize.is_some() {
            any_active_stabilised = true;
        } else if eff_smoothing.is_enabled() {
            let message =
                format!("{plane}_stabilize_smoothing requires {plane} stabilize_strength to be enabled");
            return Err(CoreError::InvalidOptions(message));
        }
    }

    if nl4d.stabilize_smoothing.is_enabled() && !any_active_stabilised {
        validate_stabilize_options(None, nl4d.stabilize_smoothing)?;
    }

    Ok(())
}

/// Replaces `nlm`'s strength with the per-plane override, when there is one.
fn with_plane_strength(nlm: NlmeansOptions, strength: Option<f32>) -> NlmeansOptions {
    match strength {
        None => nlm,
        Some(strength) => {
            let tuning = NlmTuning {
                strength: Some(strength),
                ..nlm.tuning
            };

            NlmeansOptions { tuning, ..nlm }
        },
    }
}

/// Which denoising algorithm to run.
///
/// Each variant carries its own settings, so a knob one algorithm has no use for cannot be set on it.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Algorithm {
    /// The fast NLMeans path, with fixed weighting and no noise measurement.
    Nlmeans(NlmeansOptions),
    /// NLMeans with its weighting matched to the measured noise level.
    NlmeansHq(NlmeansHqOptions),
    /// Groups 8x8 patches across the motion-compensated temporal window.
    Nl4d(Nl4dOptions),
}

impl Default for Algorithm {
    fn default() -> Self {
        let options = NlmeansOptions::default();
        Self::Nlmeans(options)
    }
}
