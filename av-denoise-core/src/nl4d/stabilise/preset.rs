use super::{StabilizeSmoothing, StabilizeStrength};

/// Multiplicative `th_mad` expansion added at smoothing 10 (`1.0x -> 1.8x`).
const SMOOTH_TH_MAD_GAIN: f32 = 0.80;

/// Normalised scene-sigma floor (`2.0 / 255.0`) below which `th_mad` stays bit-exact to `resolve`.
const SIGMA_TH_MAD_FLOOR: f32 = 2.0 / 255.0;

/// Maximum excess normalised scene sigma (`12.0 / 255.0`, saturating at `14.0 / 255.0`)
/// contributing to `th_mad` expansion so extreme grain never defeats wake or hair rejection.
const SIGMA_TH_MAD_EXCESS_CAP: f32 = 12.0 / 255.0;

/// Multiplier converting `max_blend`-weighted excess scene sigma into the quadrature `th_mad` term.
const SIGMA_TH_MAD_GAIN: f32 = 0.80;

/// Resolved gate parameters pushed into `nl4d_stabilise_weights`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct ResolvedStabiliseParams {
    pub th_mad: f32,
    pub max_blend: f32,
}

/// Per-preset parameters for MDegrain temporal stabilisation.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct StabilisePreset {
    pub th_mad: f32,
    pub max_blend: f32,
}

impl StabilisePreset {
    /// Resolves `th_mad` and `max_blend` for `smoothing`.
    pub(crate) fn resolve(self, smoothing: StabilizeSmoothing) -> ResolvedStabiliseParams {
        if !smoothing.is_enabled() {
            return ResolvedStabiliseParams {
                th_mad: self.th_mad,
                max_blend: self.max_blend,
            };
        }

        let smooth = smoothing.factor();
        ResolvedStabiliseParams {
            th_mad: self.th_mad * (1.0 + SMOOTH_TH_MAD_GAIN * smooth),
            max_blend: self.max_blend,
        }
    }

    /// Resolves `th_mad` and `max_blend` for `smoothing` and per-frame `scene_sigma`.
    pub(crate) fn resolve_with_sigma(
        self,
        smoothing: StabilizeSmoothing,
        scene_sigma: f32,
    ) -> ResolvedStabiliseParams {
        let resolved = self.resolve(smoothing);
        if !scene_sigma.is_finite() || scene_sigma <= SIGMA_TH_MAD_FLOOR {
            return resolved;
        }

        let excess = (scene_sigma - SIGMA_TH_MAD_FLOOR).min(SIGMA_TH_MAD_EXCESS_CAP);
        let noise_mad = SIGMA_TH_MAD_GAIN * self.max_blend * excess;
        let th_mad = (resolved.th_mad * resolved.th_mad + noise_mad * noise_mad).sqrt();

        ResolvedStabiliseParams {
            th_mad,
            max_blend: resolved.max_blend,
        }
    }
}

const PRESETS: [StabilisePreset; 10] = [
    StabilisePreset {
        th_mad: 60.0 / 16_320.0,
        max_blend: 0.30,
    },
    StabilisePreset {
        th_mad: 85.0 / 16_320.0,
        max_blend: 0.40,
    },
    StabilisePreset {
        th_mad: 110.0 / 16_320.0,
        max_blend: 0.50,
    },
    StabilisePreset {
        th_mad: 140.0 / 16_320.0,
        max_blend: 0.60,
    },
    StabilisePreset {
        th_mad: 170.0 / 16_320.0,
        max_blend: 0.70,
    },
    StabilisePreset {
        th_mad: 200.0 / 16_320.0,
        max_blend: 0.78,
    },
    StabilisePreset {
        th_mad: 245.0 / 16_320.0,
        max_blend: 0.82,
    },
    StabilisePreset {
        th_mad: 295.0 / 16_320.0,
        max_blend: 0.85,
    },
    StabilisePreset {
        th_mad: 355.0 / 16_320.0,
        max_blend: 0.88,
    },
    StabilisePreset {
        th_mad: 420.0 / 16_320.0,
        max_blend: 0.90,
    },
];

impl StabilizeStrength {
    /// Returns the MDegrain stabilisation parameters for this preset.
    pub(crate) fn preset(self) -> StabilisePreset {
        PRESETS[(self.0 - 1) as usize]
    }
}
