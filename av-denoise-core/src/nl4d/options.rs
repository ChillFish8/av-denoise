use super::{Nl4dParams, StabilizeSmoothing, StabilizeStrength, WienerStrength, validate_stabilize_options};
use crate::error::Error;
use crate::options::{ChannelMode, HqParams};

/// Settings for the nl4d denoiser.
///
/// The HQ front end runs only for its frame ring, motion field and noise estimate, so no NLM
/// weighting knobs appear here. The shared motion pass always runs, because the grouping kernel
/// reads the motion field and confidence scores it produces.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Nl4dOptions {
    /// A fixed noise standard deviation between 0 and 1, replacing the per-frame estimate.
    ///
    /// `None`, the default, measures the noise in each pushed frame and smooths it over time.
    pub sigma: Option<f32>,
    /// A multiplier on the measured noise level. Defaults to 1.0.
    ///
    /// It does nothing when `sigma` is set, because the estimator never runs.
    pub sigma_scale: f32,
    /// Half-width of the spatial candidate window in the centre frame, in `1..=16`. Defaults to 9.
    pub spatial_radius: u32,
    /// Hard-threshold multiplier on the propagated coefficient sigma.
    ///
    /// Higher removes more noise and more fine detail. `None` resolves per plane to the plane's own
    /// default.
    pub lambda_ht: Option<f32>,
    /// A multiplier on the resolved `lambda_ht`, in `0.1..=10.0`. Defaults to 1.0.
    ///
    /// It scales an explicit `lambda_ht` and the per-plane default alike, so one value moves both
    /// planes together.
    pub lambda_ht_scale: f32,
    /// The confidence floor below which a whole neighbour block is skipped, in `0.0..1.0`. Defaults
    /// to 0.05.
    ///
    /// A volume left short of frames by the skip makes its group filter from the centre frame
    /// alone.
    pub c_min: f32,
    /// The `beta` of the Kaiser window each filtered patch is tapered with as it is aggregated.
    ///
    /// Defaults to 2.0, and `0.0` is uniform aggregation. See
    /// [Nl4dParams::kaiser_beta](crate::nl4d::Nl4dParams::kaiser_beta).
    pub kaiser_beta: f32,
    /// See [Nl4dParams::frame_spectrum](crate::nl4d::Nl4dParams::frame_spectrum).
    pub frame_spectrum: bool,
    /// See [Nl4dParams::pooled_threshold](crate::nl4d::Nl4dParams::pooled_threshold).
    pub pooled_threshold: bool,
    /// Whether the denoiser keeps every grain measurement per frame for a grain data file.
    ///
    /// The luma pass measures the grain table statistics, the strength and the persistence. The
    /// chroma pass measures each chroma plane's strength. Both keep each frame's noise reading and
    /// colour fit, and the report rows come from the luma pass. Measured chunks stay on the GPU
    /// until drained, so callers drain after each flush.
    pub grain_data: bool,
    /// Whether grain data export also runs temporal persistence measurement (`grain_project`,
    /// `grain_persist`, `grain_persist_reduce`). Defaults to `true`.
    pub grain_persistence: bool,
    /// How many frames on each side of the centre frame the temporal window reaches, in `1..=8`.
    pub temporal_radius: u32,
    /// Post-denoising frequency-domain residual Wiener strength, or `None` when disabled.
    pub wiener: Option<WienerStrength>,
    /// Post-denoising temporal stabilization strength, or `None` when disabled.
    pub stabilize: Option<StabilizeStrength>,
    /// Smoothing level (`0..=10`) relaxing temporal stabilization thresholds when stabilization is enabled.
    pub stabilize_smoothing: StabilizeSmoothing,
}

impl Nl4dOptions {
    /// Number of active post-NL4D temporal stages (`0`, `1`, or `2`).
    pub(crate) fn post_stage_count(&self) -> u8 {
        u8::from(self.wiener.is_some()) + u8::from(self.stabilize.is_some())
    }
}

impl Default for Nl4dOptions {
    fn default() -> Self {
        let defaults = Nl4dParams::default();
        let hq = HqParams::default();

        Self {
            sigma: hq.sigma_override,
            sigma_scale: hq.sigma_scale,
            spatial_radius: defaults.spatial_radius,
            // Resolved per plane at construction, once the plane is known.
            lambda_ht: None,
            lambda_ht_scale: 1.0,
            c_min: defaults.c_min,
            kaiser_beta: defaults.kaiser_beta,
            frame_spectrum: defaults.frame_spectrum,
            pooled_threshold: defaults.pooled_threshold,
            grain_data: defaults.grain_data,
            grain_persistence: defaults.grain_persistence,
            temporal_radius: 2,
            wiener: defaults.wiener,
            stabilize: defaults.stabilize,
            stabilize_smoothing: defaults.stabilize_smoothing,
        }
    }
}

/// The default `lambda_ht` for nl4d's hard-threshold stage, per plane.
///
/// `lambda_ht` is how many standard deviations of estimated noise a transform coefficient must
/// clear to survive. Raising it removes more noise and more fine detail, so the value is a trade.
///
/// The values were picked by eye on real film grain, accepting some lost detail for less remaining
/// noise on heavy grain. Encoders lose more detail to leftover grain than the denoiser does.
pub(crate) fn nl4d_default_lambda_ht(channels: ChannelMode) -> f32 {
    match channels {
        ChannelMode::Luma => 4.158,
        ChannelMode::Chroma => 3.234,
    }
}

/// The pooled threshold at each plane's default lambda, calibrated on real grain.
const NL4D_POOLED_THRESHOLD: f32 = 2.42;

/// The ratio of nl4d's pooled threshold to its lambda for one plane.
///
/// At the default lambda this gives the calibrated pooled threshold, and it scales with any
/// other lambda.
pub(crate) fn nl4d_pool_ratio(channels: ChannelMode) -> f32 {
    NL4D_POOLED_THRESHOLD / nl4d_default_lambda_ht(channels)
}

/// Resolves `lambda_ht` for one plane and applies `lambda_ht_scale`.
///
/// The scale is range-checked here because [Nl4dParams] only sees the product, where a bad scale
/// would surface as a complaint about a `lambda_ht` the caller never set.
fn resolve_lambda_ht(opts: &Nl4dOptions, channels: ChannelMode) -> Result<f32, String> {
    if !(opts.lambda_ht_scale.is_finite() && (0.1..=10.0).contains(&opts.lambda_ht_scale)) {
        let scale = opts.lambda_ht_scale;
        let message = format!("lambda_ht_scale must be finite and in 0.1..=10.0, got {scale}");
        return Err(message);
    }

    let lambda_ht = opts.lambda_ht.unwrap_or_else(|| nl4d_default_lambda_ht(channels));

    Ok(lambda_ht * opts.lambda_ht_scale)
}

/// The front end's HQ parameters for these options.
pub(crate) fn hq_params(options: &Nl4dOptions) -> HqParams {
    HqParams {
        sigma_override: options.sigma,
        sigma_scale: options.sigma_scale,
        ..HqParams::default()
    }
}

/// Resolves the options into an nl4d denoiser's parameters, with calibrated defaults for
/// `channels`.
pub(crate) fn resolve_params(options: &Nl4dOptions, channels: ChannelMode) -> Result<Nl4dParams, Error> {
    if options.temporal_radius == 0 {
        let message = "nl4d needs a temporal radius of at least 1".to_string();
        return Err(Error::InvalidOptions(message));
    }

    validate_stabilize_options(options.stabilize, options.stabilize_smoothing)?;

    let lambda_ht = resolve_lambda_ht(options, channels).map_err(Error::InvalidOptions)?;
    let hq = hq_params(options);

    Ok(Nl4dParams {
        channels,
        hq,
        temporal_radius: options.temporal_radius,
        spatial_radius: options.spatial_radius,
        lambda_ht,
        c_min: options.c_min,
        kaiser_beta: options.kaiser_beta,
        frame_spectrum: options.frame_spectrum,
        pooled_threshold: options.pooled_threshold,
        grain_data: options.grain_data,
        grain_persistence: options.grain_persistence,
        wiener: options.wiener,
        stabilize: options.stabilize,
        stabilize_smoothing: options.stabilize_smoothing,
        local_eb_map: false,
    })
}
