/// Speed vs quality dial.
///
/// `nlmeans` and `nlmeans-hq` fill in their knobs from it with
/// [nlmeans_temporal_radius_for](crate::nlmeans_temporal_radius_for) and
/// [nlmeans_search_radius_for](crate::nlmeans_search_radius_for).
/// `nl4d` runs only `base`, which is its library defaults.
///
/// Both front ends parse the same names from this one type, so a preset
/// resolves to the same dials everywhere it is used.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, strum_macros::EnumString)]
#[strum(ascii_case_insensitive)]
pub enum Preset {
    /// Fastest and lowest quality.
    Veryfast,
    /// One step up from `veryfast`.
    Fast,
    /// The default, favouring quality over speed.
    #[default]
    Base,
    /// One step down from `veryslow`.
    Slow,
    /// Slowest and highest quality.
    Veryslow,
}

/// Whether a frame is cleaned on its own or alongside its neighbours.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub enum DenoisingMode {
    /// Cleans each frame using only its own pixels.
    #[default]
    Spacial,
    /// Cleans each frame using a window of `2 * radius + 1` frames.
    Temporal { radius: u32 },
}

/// Which channels of a frame the denoiser works on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelMode {
    /// The single brightness channel, with distances scaled by 3.0.
    Luma,
    /// The two colour channels, U and V, with distances scaled by 1.5.
    Chroma,
}

impl ChannelMode {
    /// How many channels take part in the distance and the output.
    pub fn count(self) -> u32 {
        match self {
            ChannelMode::Luma => 1,
            ChannelMode::Chroma => 2,
        }
    }

    /// The offset that moves an f32 sample of this channel to between 0 and 1.
    pub fn float_bias(self) -> f32 {
        match self {
            ChannelMode::Luma => 0.0,
            ChannelMode::Chroma => 0.5,
        }
    }
}

/// Parameters for the quality-focused `nlmeans-hq` variant and shared noise front end.
///
/// The measured noise level drives both the effective strength and the distance floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HqParams {
    /// Reads `strength` as a multiplier on the noise level. Defaults to true.
    ///
    /// The FFmpeg-style strength becomes `strength * sigma_eff * 255`.
    pub auto_strength: bool,
    /// Subtracts the expected noise floor from patch distances before weighting. Defaults to true.
    ///
    /// A match is then not penalised for the noise it carries.
    pub noise_floor: bool,
    /// A fixed noise sigma between 0 and 1 in place of the automatic estimate.
    ///
    /// `None`, the default, measures each pushed frame and smooths the result over time.
    pub sigma_override: Option<f32>,
    /// Weights each temporal neighbour by how well the motion pass matched it to the centre frame.
    /// Defaults to true.
    ///
    /// Occlusion or a change of content then collapses a neighbour's contribution rather than
    /// blurring it in. It only has an effect with motion compensation on and `temporal_radius`
    /// above 0.
    pub temporal_confidence: bool,
    /// A multiplier on each channel's measured sigma before it joins the running estimate. Defaults
    /// to 1.0.
    ///
    /// It has no effect with `sigma_override` set, because the estimator never runs.
    pub sigma_scale: f32,
}

impl Default for HqParams {
    fn default() -> Self {
        Self {
            auto_strength: true,
            noise_floor: true,
            sigma_override: None,
            temporal_confidence: true,
            sigma_scale: 1.0,
        }
    }
}

impl HqParams {
    /// The HQ defaults with a fixed noise sigma between 0 and 1, which skips automatic estimation.
    pub fn with_sigma(sigma: f32) -> Self {
        Self {
            sigma_override: Some(sigma),
            ..Self::default()
        }
    }

    /// Rejects an out-of-range `sigma_override` or `sigma_scale`.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if let Some(sigma) = self.sigma_override
            && (!sigma.is_finite() || sigma <= 0.0 || sigma > 1.0)
        {
            anyhow::bail!(
                "hq sigma_override must be finite, above 0 and at most 1 in normalised units, got {}",
                sigma,
            );
        }

        if !(self.sigma_scale.is_finite() && (0.1..=10.0).contains(&self.sigma_scale)) {
            anyhow::bail!(
                "hq sigma_scale must be finite and in 0.1..=10.0, got {}",
                self.sigma_scale,
            );
        }

        Ok(())
    }
}

/// The smallest supported frame side.
///
/// The Immerkær estimate's 3x3 mask only reads interior pixels, and a frame under 3 pixels across
/// has none.
pub const MIN_FRAME_DIM: u32 = 3;

/// Rejects frame dimensions the kernels cannot handle.
pub fn validate_dimensions(width: u32, height: u32) -> Result<(), anyhow::Error> {
    if width < MIN_FRAME_DIM || height < MIN_FRAME_DIM {
        anyhow::bail!(
            "frame dimensions {width}x{height} are below the supported minimum of \
             {MIN_FRAME_DIM}x{MIN_FRAME_DIM}, because the noise estimate needs at \
             least one interior pixel"
        );
    }

    Ok(())
}
