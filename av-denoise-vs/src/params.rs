use av_denoise::accelerate::{Accelerator, get_default_accelerators};
use av_denoise::avds::{AvdsMeta, PlanesMeasured};
use av_denoise::{
    Algorithm,
    ChannelIntent,
    ChromaSiting,
    DenoisingMode,
    Depth,
    Device,
    FrameLayout,
    HqParams,
    Nl4dOptions,
    NlmTuning,
    NlmeansHqOptions,
    NlmeansOptions,
    PlaneOptions,
    PrefilterMode,
    Preset,
    Subsampling,
    TuningMode,
    nlmeans_search_radius_for,
    nlmeans_temporal_radius_for,
    parse_prefilter,
    parse_stabilize_smoothing,
    parse_stabilize_strength,
    parse_wiener_strength,
};
use vapoursynth::format::{ColorFamily, SampleType};
use vapoursynth::prelude::Property;
use vapoursynth::video_info::Framerate;

/// The format fields [layout_from_format] reads.
///
/// `vapoursynth::format::Format` wraps a pointer only a running VapourSynth core can hand out, so it
/// cannot be built in a unit test.
#[derive(Debug, Clone, Copy)]
pub struct RawFormat {
    pub sample_type: SampleType,
    pub bits_per_sample: u8,
    pub subsampling_w: u8,
    pub subsampling_h: u8,
    pub color_family: ColorFamily,
}

/// Validates a clip's format and turns it into a [FrameLayout].
///
/// Accepts YUV420, YUV422 and YUV444 sources as 8, 10, 12 or 16-bit integer or 32-bit float. RGB is
/// rejected because the denoiser's channel distance weights are calibrated for YUV. GRAY is rejected
/// because [Subsampling] has no "no chroma" variant, and representing it as YUV444 would push
/// full-size neutral chroma every frame, four times the data volume of true 4:2:0 chroma.
pub fn layout_from_format(format: RawFormat, width: u32, height: u32) -> Result<FrameLayout, anyhow::Error> {
    match format.color_family {
        ColorFamily::YUV => {},
        ColorFamily::Gray => {
            anyhow::bail!(
                "GRAY clips are not supported, av-denoise-vs only accepts YUV420, YUV422, and YUV444 sources. Convert the input to YUV first, for example with `ffmpeg -pix_fmt yuv420p`"
            );
        },
        other => {
            anyhow::bail!(
                "{other:?} clips are not supported, av-denoise's channel distance weights are calibrated for YUV. Convert the input to YUV first, for example with `ffmpeg -pix_fmt yuv420p`"
            );
        },
    }

    let depth = match format.sample_type {
        SampleType::Float if format.bits_per_sample == 32 => Depth::Float,
        SampleType::Float => {
            let bits = format.bits_per_sample;
            anyhow::bail!(
                "{bits}-bit float clips are not supported, av-denoise-vs accepts 32-bit float or 8, 10, 12 and 16-bit integer YUV"
            );
        },
        SampleType::Integer => Depth::from_bits(format.bits_per_sample as usize)?,
    };

    let subsampling = match (format.subsampling_w, format.subsampling_h) {
        (0, 0) => Subsampling::Yuv444,
        (1, 0) => Subsampling::Yuv422,
        (1, 1) => Subsampling::Yuv420,
        (subsampling_w, subsampling_h) => {
            anyhow::bail!(
                "unsupported chroma subsampling (subsampling_w={subsampling_w}, subsampling_h={subsampling_h}), av-denoise-vs accepts YUV420, YUV422, and YUV444"
            );
        },
    };

    Ok(FrameLayout {
        width,
        height,
        subsampling,
        depth,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    })
}

/// Whether a frame whose `_Range` prop is `range` and whose `_ColorRange` prop is `color_range` is
/// full range.
///
/// `_Range` is 1 for full range and wins when both are set. `_ColorRange` is 0 for full range. A frame
/// with neither is TV range.
pub fn full_range_from_props(range: Option<i64>, color_range: Option<i64>) -> bool {
    match (range, color_range) {
        (Some(range), _) => range == 1,
        (None, Some(color_range)) => color_range == 0,
        (None, None) => false,
    }
}

/// Maps VapourSynth's 0-based `_ChromaLocation` frame property to [ChromaSiting].
///
/// VapourSynth uses `0 = left`, `1 = center`, `2 = top_left` (`VSChromaLocation`), unlike FFmpeg's
/// 1-based `AVChromaLocation`.
pub fn chroma_siting_from_prop(chroma_location: Option<i64>) -> ChromaSiting {
    match chroma_location {
        Some(0) => ChromaSiting::Left,
        Some(1) => ChromaSiting::Center,
        Some(2) => ChromaSiting::TopLeft,
        _ => ChromaSiting::Unknown,
    }
}

/// Builds [AvdsMeta] from a clip's layout, channel intent, and VapourSynth framerate.
pub fn avds_meta_from_clip(
    layout: FrameLayout,
    intent: ChannelIntent,
    framerate: Property<Framerate>,
) -> Result<AvdsMeta, anyhow::Error> {
    let frame_rate = match framerate {
        Property::Constant(fps) if fps.numerator > 0 && fps.denominator > 0 => {
            (fps.numerator, fps.denominator)
        },
        _ => {
            anyhow::bail!(
                "avds export requires a constant frame rate clip; set a constant fps with AssumeFPS first"
            );
        },
    };

    let planes_measured = match intent {
        ChannelIntent::Luma => PlanesMeasured::Luma,
        ChannelIntent::LumaChroma => PlanesMeasured::LumaChroma,
        ChannelIntent::Chroma => {
            anyhow::bail!("avds measures luma grain, so it cannot be used with channel_mode=\"chroma\"");
        },
    };

    let bit_depth = match layout.depth {
        Depth::Float => None,
        depth => Some(depth.bits() as u32),
    };

    Ok(AvdsMeta {
        writer: format!("av-denoise-vs {}", env!("CARGO_PKG_VERSION")),
        frame_rate,
        width: layout.width,
        height: layout.height,
        bit_depth,
        subsampling: layout.subsampling.chroma_layout(),
        chroma_siting: layout.chroma_siting,
        frames: 0,
        planes_measured,
    })
}

/// Which denoising algorithm a filter function runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlgorithmKind {
    Nlmeans,
    NlmeansHq,
    Nl4d,
}

/// Parses a `preset` name with the parser the CLI's `--preset` flag uses, so both accept the same
/// names.
fn parse_preset(raw: &str) -> Result<Preset, anyhow::Error> {
    raw.parse::<Preset>().map_err(|_| {
        anyhow::anyhow!("unknown preset '{raw}', expected one of veryfast, fast, base, slow, veryslow")
    })
}

/// The script arguments a filter function receives, before they are validated.
///
/// An unset field falls back to the library's own default for the algorithm being built.
#[derive(Debug, Clone, Default)]
pub struct RawParams {
    pub strength: Option<f64>,
    pub preset: Option<String>,
    pub prefilter: Option<String>,
    pub channel_mode: Option<String>,
    pub luma_strength: Option<f64>,
    pub chroma_strength: Option<f64>,
    pub luma_lambda_ht: Option<f64>,
    pub chroma_lambda_ht: Option<f64>,
    pub device: Option<String>,
    pub accelerators: Option<Vec<String>>,
    pub search_radius: Option<i64>,
    pub patch_radius: Option<i64>,
    pub temporal_radius: Option<i64>,
    pub sigma: Option<f64>,
    pub sigma_scale: Option<f64>,
    pub lambda_ht: Option<f64>,
    pub lambda_ht_scale: Option<f64>,
    pub spatial_radius: Option<i64>,
    pub frame_spectrum: Option<bool>,
    pub pooled_threshold: Option<bool>,
    /// The kernel tuning mode, `auto`, `cached` or `off`.
    ///
    /// Some tuned kernels add in a different order, so output can differ from `off` by rounding, and
    /// `deterministic` keeps it bit identical.
    pub tune: Option<String>,
    pub deterministic: Option<bool>,
    pub luma_sigma_scale: Option<f64>,
    pub chroma_sigma_scale: Option<f64>,
    pub luma_lambda_ht_scale: Option<f64>,
    pub chroma_lambda_ht_scale: Option<f64>,
    pub wiener_strength: Option<String>,
    pub luma_wiener_strength: Option<String>,
    pub chroma_wiener_strength: Option<String>,
    pub stabilize_strength: Option<String>,
    pub stabilize_smoothing: Option<String>,
    pub luma_stabilize_strength: Option<String>,
    pub chroma_stabilize_strength: Option<String>,
    pub luma_stabilize_smoothing: Option<String>,
    pub chroma_stabilize_smoothing: Option<String>,
    pub avds: Option<String>,
}

fn nonnegative(value: i64, field: &str) -> Result<u32, anyhow::Error> {
    u32::try_from(value).map_err(|_| anyhow::anyhow!("{field} must not be negative, got {value}"))
}

/// Parses a `channel_mode` name.
fn parse_channel_mode(raw: &str) -> Result<ChannelIntent, anyhow::Error> {
    let intent = match raw.to_ascii_lowercase().as_str() {
        "luma" => ChannelIntent::Luma,
        "chroma" => ChannelIntent::Chroma,
        "luma,chroma" | "chroma,luma" => ChannelIntent::LumaChroma,
        other => {
            anyhow::bail!("unknown channel_mode '{other}', expected one of 'luma', 'chroma', 'luma,chroma'");
        },
    };

    Ok(intent)
}

/// Rejects a parameter set on an algorithm that never reads it.
///
/// A script parameter dictionary has no way to warn that a parameter silently does nothing, so this
/// is an error instead. The strength, patch and search radius and prefilter parameters only feed the
/// NLM weighting pass, which nl4d never runs. The `lambda_ht` family and the nl4d dials only feed
/// nl4d.
///
/// `sigma_scale` alongside `sigma` is accepted even though the estimator it nudges never runs, to
/// match the CLI, which only warns about that combination. `temporal_radius` and `preset` are
/// accepted everywhere because every algorithm reads them.
fn reject_mismatched_params(raw: &RawParams, algorithm_kind: AlgorithmKind) -> Result<(), anyhow::Error> {
    let nlm_only_params: &[(&str, bool)] = &[
        ("strength", raw.strength.is_some()),
        ("luma_strength", raw.luma_strength.is_some()),
        ("chroma_strength", raw.chroma_strength.is_some()),
        ("patch_radius", raw.patch_radius.is_some()),
        ("search_radius", raw.search_radius.is_some()),
        ("prefilter", raw.prefilter.is_some()),
    ];
    let nl4d_only_params: &[(&str, bool)] = &[
        ("luma_lambda_ht", raw.luma_lambda_ht.is_some()),
        ("chroma_lambda_ht", raw.chroma_lambda_ht.is_some()),
        ("lambda_ht", raw.lambda_ht.is_some()),
        ("lambda_ht_scale", raw.lambda_ht_scale.is_some()),
        ("luma_lambda_ht_scale", raw.luma_lambda_ht_scale.is_some()),
        ("chroma_lambda_ht_scale", raw.chroma_lambda_ht_scale.is_some()),
        ("spatial_radius", raw.spatial_radius.is_some()),
        ("frame_spectrum", raw.frame_spectrum.is_some()),
        ("pooled_threshold", raw.pooled_threshold.is_some()),
        ("wiener_strength", raw.wiener_strength.is_some()),
        ("luma_wiener_strength", raw.luma_wiener_strength.is_some()),
        ("chroma_wiener_strength", raw.chroma_wiener_strength.is_some()),
        ("stabilize_strength", raw.stabilize_strength.is_some()),
        ("stabilize_smoothing", raw.stabilize_smoothing.is_some()),
        ("luma_stabilize_strength", raw.luma_stabilize_strength.is_some()),
        (
            "chroma_stabilize_strength",
            raw.chroma_stabilize_strength.is_some(),
        ),
        ("luma_stabilize_smoothing", raw.luma_stabilize_smoothing.is_some()),
        (
            "chroma_stabilize_smoothing",
            raw.chroma_stabilize_smoothing.is_some(),
        ),
        ("avds", raw.avds.is_some()),
    ];

    match algorithm_kind {
        AlgorithmKind::Nl4d => {
            for (name, is_set) in nlm_only_params {
                if *is_set {
                    anyhow::bail!(
                        "{name} has no effect on nl4d, which has no NLM weighting pass to configure"
                    );
                }
            }
        },
        AlgorithmKind::Nlmeans | AlgorithmKind::NlmeansHq => {
            let label = match algorithm_kind {
                AlgorithmKind::Nlmeans => "NLMeans",
                AlgorithmKind::NlmeansHq => "NLMeansHQ",
                AlgorithmKind::Nl4d => unreachable!("nl4d is matched above"),
            };

            for (name, is_set) in nl4d_only_params {
                if *is_set {
                    anyhow::bail!("{name} has no effect on {label}, which only nl4d reads");
                }
            }
        },
    }

    Ok(())
}

/// Rejects a per-plane strength or scale for a plane group that is not denoised.
fn reject_unused_plane_params(raw: &RawParams, intent: ChannelIntent) -> Result<(), anyhow::Error> {
    let luma_params = [
        ("luma_strength", raw.luma_strength.is_some()),
        ("luma_sigma_scale", raw.luma_sigma_scale.is_some()),
        ("luma_lambda_ht_scale", raw.luma_lambda_ht_scale.is_some()),
        ("luma_wiener_strength", raw.luma_wiener_strength.is_some()),
        ("luma_stabilize_strength", raw.luma_stabilize_strength.is_some()),
        ("luma_stabilize_smoothing", raw.luma_stabilize_smoothing.is_some()),
    ];
    let chroma_params = [
        ("chroma_strength", raw.chroma_strength.is_some()),
        ("chroma_sigma_scale", raw.chroma_sigma_scale.is_some()),
        ("chroma_lambda_ht_scale", raw.chroma_lambda_ht_scale.is_some()),
        ("chroma_wiener_strength", raw.chroma_wiener_strength.is_some()),
        (
            "chroma_stabilize_strength",
            raw.chroma_stabilize_strength.is_some(),
        ),
        (
            "chroma_stabilize_smoothing",
            raw.chroma_stabilize_smoothing.is_some(),
        ),
    ];

    let (unused_params, mode, plane) = match intent {
        ChannelIntent::Chroma => (luma_params, "chroma", "luma"),
        ChannelIntent::Luma => (chroma_params, "luma", "chroma"),
        ChannelIntent::LumaChroma => return Ok(()),
    };

    for (name, is_set) in unused_params {
        if is_set {
            anyhow::bail!("{name} has no effect on channel_mode=\"{mode}\", which does not denoise {plane}");
        }
    }

    Ok(())
}

/// Validates `raw` and builds the denoiser's [PlaneOptions].
pub fn plane_options_from(
    raw: &RawParams,
    algorithm_kind: AlgorithmKind,
) -> Result<PlaneOptions, anyhow::Error> {
    // An explicit `temporal_radius` or `search_radius` overrides what the preset picks, matching the
    // CLI's precedence.
    let preset = match &raw.preset {
        None => Preset::default(),
        Some(name) => parse_preset(name)?,
    };

    if algorithm_kind == AlgorithmKind::Nl4d && preset != Preset::Base {
        anyhow::bail!(
            "Nl4d only runs the base preset, use temporal_radius and spatial_radius to trade speed \
             for quality"
        );
    }

    let intent = match raw.channel_mode.as_deref() {
        None => ChannelIntent::LumaChroma,
        Some(mode) => parse_channel_mode(mode)?,
    };

    reject_mismatched_params(raw, algorithm_kind)?;
    reject_unused_plane_params(raw, intent)?;

    if raw.avds.is_some() && intent == ChannelIntent::Chroma {
        anyhow::bail!("avds measures luma grain, so it cannot be used with channel_mode=\"chroma\"");
    }

    let device = match &raw.device {
        None => Device::default(),
        Some(name) => name
            .parse()
            .map_err(|error| anyhow::anyhow!("invalid device '{name}': {error}"))?,
    };

    let accelerators = match &raw.accelerators {
        None => get_default_accelerators(),
        Some(names) => names
            .iter()
            .map(|name| {
                name.parse::<Accelerator>()
                    .map_err(|error| anyhow::anyhow!("invalid accelerator '{name}': {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?,
    };

    // An explicit `temporal_radius` overrides the default, the same way the CLI resolves it. nl4d has
    // no spatial-only mode, so only the nlmeans `veryfast` preset picks the spatial mode by default.
    let preset_temporal_radius = match algorithm_kind {
        AlgorithmKind::Nlmeans | AlgorithmKind::NlmeansHq => nlmeans_temporal_radius_for(preset),
        AlgorithmKind::Nl4d => Nl4dOptions::default().temporal_radius,
    };

    let mode = match raw.temporal_radius {
        None if preset_temporal_radius == 0 => DenoisingMode::Spacial,
        None => DenoisingMode::Temporal {
            radius: preset_temporal_radius,
        },
        Some(0) => DenoisingMode::Spacial,
        Some(radius) => DenoisingMode::Temporal {
            radius: nonnegative(radius, "temporal_radius")?,
        },
    };

    let algorithm = match algorithm_kind {
        AlgorithmKind::Nlmeans | AlgorithmKind::NlmeansHq => {
            build_nlmeans_algorithm(raw, algorithm_kind, preset, intent, mode)?
        },
        AlgorithmKind::Nl4d => build_nl4d_algorithm(raw)?,
    };

    let tuning = match raw.tune.as_deref() {
        None => TuningMode::Auto,
        Some(text) => text
            .parse::<TuningMode>()
            .map_err(|error| anyhow::anyhow!("invalid tune: {error}"))?,
    };
    let deterministic = raw.deterministic.unwrap_or(false);

    let luma_wiener = raw
        .luma_wiener_strength
        .as_deref()
        .map(parse_wiener_strength)
        .transpose()?;
    let chroma_wiener = raw
        .chroma_wiener_strength
        .as_deref()
        .map(parse_wiener_strength)
        .transpose()?;
    let luma_stabilize = raw
        .luma_stabilize_strength
        .as_deref()
        .map(parse_stabilize_strength)
        .transpose()?;
    let chroma_stabilize = raw
        .chroma_stabilize_strength
        .as_deref()
        .map(parse_stabilize_strength)
        .transpose()?;
    let luma_stabilize_smoothing = raw
        .luma_stabilize_smoothing
        .as_deref()
        .map(parse_stabilize_smoothing)
        .transpose()?;
    let chroma_stabilize_smoothing = raw
        .chroma_stabilize_smoothing
        .as_deref()
        .map(parse_stabilize_smoothing)
        .transpose()?;

    let options = PlaneOptions {
        accelerators,
        device,
        intent,
        mode,
        algorithm,
        luma_strength: raw.luma_strength.map(|value| value as f32),
        chroma_strength: raw.chroma_strength.map(|value| value as f32),
        luma_lambda_ht: raw.luma_lambda_ht.map(|value| value as f32),
        chroma_lambda_ht: raw.chroma_lambda_ht.map(|value| value as f32),
        luma_sigma_scale: raw.luma_sigma_scale.map(|value| value as f32),
        chroma_sigma_scale: raw.chroma_sigma_scale.map(|value| value as f32),
        luma_lambda_ht_scale: raw.luma_lambda_ht_scale.map(|value| value as f32),
        chroma_lambda_ht_scale: raw.chroma_lambda_ht_scale.map(|value| value as f32),
        luma_wiener,
        chroma_wiener,
        luma_stabilize,
        chroma_stabilize,
        luma_stabilize_smoothing,
        chroma_stabilize_smoothing,
        tuning,
        deterministic,
    };

    options.validate_stabilize()?;

    Ok(options)
}

/// Validates an optional `sigma` in 8-bit units and normalizes it to `0.0..=1.0`.
fn parse_sigma(sigma: Option<f64>) -> Result<Option<f32>, anyhow::Error> {
    let Some(sigma) = sigma else {
        return Ok(None);
    };

    // Checked in 8-bit units so the error reports the number the user passed. The library's
    // own check runs after the /255 normalisation, in 0..=1 units.
    let normalized = (sigma / 255.0) as f32;
    if !sigma.is_finite() || sigma <= 0.0 || sigma > 255.0 || !normalized.is_finite() || normalized <= 0.0 {
        anyhow::bail!("sigma must be a finite value above 0 and at most 255 in 8-bit units (got {sigma})");
    }

    Ok(Some(normalized))
}

fn build_nlmeans_algorithm(
    raw: &RawParams,
    algorithm_kind: AlgorithmKind,
    preset: Preset,
    intent: ChannelIntent,
    mode: DenoisingMode,
) -> anyhow::Result<Algorithm> {
    let search_radius = match raw.search_radius {
        None => nlmeans_search_radius_for(preset),
        Some(radius) => nonnegative(radius, "search_radius")?,
    };

    let tuning = NlmTuning {
        search_radius: Some(search_radius),
        patch_radius: raw
            .patch_radius
            .map(|radius| nonnegative(radius, "patch_radius"))
            .transpose()?,
        strength: raw.strength.map(|value| value as f32),
        ..NlmTuning::default()
    };

    let prefilter = match &raw.prefilter {
        None => PrefilterMode::None,
        Some(spec) => parse_prefilter(spec)?,
    };

    // HQ follows motion across any temporal window, which the luma motion pass guides.
    let hq = algorithm_kind == AlgorithmKind::NlmeansHq;
    let guides_motion = hq && mode != DenoisingMode::Spacial;
    let pilot = matches!(prefilter, PrefilterMode::NlmSpatial { .. });
    let per_plane_strength = raw.luma_strength.is_some() || raw.chroma_strength.is_some();
    if intent == ChannelIntent::Chroma && pilot && guides_motion && per_plane_strength {
        tracing::warn!(
            "prefilter nlm with channel_mode chroma searches luma motion on a pilot at the \
             chroma strength, so chroma differs from a luma,chroma run with per-plane strengths"
        );
    }

    let nlm = NlmeansOptions {
        prefilter,
        tuning,
        mode,
    };

    if hq {
        let sigma_override = parse_sigma(raw.sigma)?;
        let hq_params = HqParams {
            sigma_override,
            sigma_scale: raw
                .sigma_scale
                .map(|value| value as f32)
                .unwrap_or_else(|| HqParams::default().sigma_scale),
            ..HqParams::default()
        };

        let options = NlmeansHqOptions { nlm, hq: hq_params };
        Ok(Algorithm::NlmeansHq(options))
    } else {
        Ok(Algorithm::Nlmeans(nlm))
    }
}

fn build_nl4d_algorithm(raw: &RawParams) -> anyhow::Result<Algorithm> {
    let sigma = parse_sigma(raw.sigma)?;

    let wiener = match raw.wiener_strength.as_deref() {
        None => Nl4dOptions::default().wiener,
        Some(name) => parse_wiener_strength(name)?,
    };

    let stabilize = match raw.stabilize_strength.as_deref() {
        None => None,
        Some(name) => parse_stabilize_strength(name)?,
    };

    let stabilize_smoothing = match raw.stabilize_smoothing.as_deref() {
        None => Nl4dOptions::default().stabilize_smoothing,
        Some(name) => parse_stabilize_smoothing(name)?,
    };

    let options = Nl4dOptions {
        sigma,
        sigma_scale: raw
            .sigma_scale
            .map(|value| value as f32)
            .unwrap_or_else(|| Nl4dOptions::default().sigma_scale),
        lambda_ht: raw.lambda_ht.map(|value| value as f32),
        lambda_ht_scale: raw
            .lambda_ht_scale
            .map(|value| value as f32)
            .unwrap_or_else(|| Nl4dOptions::default().lambda_ht_scale),
        spatial_radius: match raw.spatial_radius {
            Some(radius) => nonnegative(radius, "spatial_radius")?,
            None => Nl4dOptions::default().spatial_radius,
        },
        frame_spectrum: match raw.frame_spectrum {
            Some(enabled) => enabled,
            None => Nl4dOptions::default().frame_spectrum,
        },
        pooled_threshold: match raw.pooled_threshold {
            Some(enabled) => enabled,
            None => Nl4dOptions::default().pooled_threshold,
        },
        wiener,
        stabilize,
        stabilize_smoothing,
        grain_data: raw.avds.is_some(),
        ..Nl4dOptions::default()
    };

    Ok(Algorithm::Nl4d(options))
}
