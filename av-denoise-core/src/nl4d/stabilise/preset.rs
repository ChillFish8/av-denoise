use super::{StabilizeSmoothing, StabilizeStrength};

/// Multiplicative `th_mad` expansion added at smoothing 10 (`1.0x -> 1.8x`).
const SMOOTH_TH_MAD_GAIN: f32 = 0.80;

/// Fractional reduction applied to `conf_floor` at smoothing 10 (`1.0x -> 0.5x`).
const SMOOTH_CONF_FLOOR_REDUCTION: f32 = 0.50;

/// Resolved gate parameters pushed into `nl4d_stabilise_weights`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct ResolvedStabiliseParams {
    pub th_mad: f32,
    pub max_blend: f32,
    pub conf_floor: f32,
}

/// Per-preset parameters for MDegrain temporal stabilisation.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct StabilisePreset {
    pub th_mad: f32,
    pub max_blend: f32,
    pub conf_floor: f32,
}

impl StabilisePreset {
    /// Resolves `th_mad`, `max_blend`, and `conf_floor` for `smoothing`.
    pub(crate) fn resolve(self, smoothing: StabilizeSmoothing) -> ResolvedStabiliseParams {
        if !smoothing.is_enabled() {
            return ResolvedStabiliseParams {
                th_mad: self.th_mad,
                max_blend: self.max_blend,
                conf_floor: self.conf_floor,
            };
        }

        let smooth = smoothing.factor();
        ResolvedStabiliseParams {
            th_mad: self.th_mad * (1.0 + SMOOTH_TH_MAD_GAIN * smooth),
            max_blend: self.max_blend,
            conf_floor: self.conf_floor * (1.0 - SMOOTH_CONF_FLOOR_REDUCTION * smooth),
        }
    }
}

const PRESETS: [StabilisePreset; 10] = [
    StabilisePreset {
        th_mad: 60.0 / 16_320.0,
        max_blend: 0.30,
        conf_floor: 0.40,
    },
    StabilisePreset {
        th_mad: 85.0 / 16_320.0,
        max_blend: 0.40,
        conf_floor: 0.36,
    },
    StabilisePreset {
        th_mad: 110.0 / 16_320.0,
        max_blend: 0.50,
        conf_floor: 0.32,
    },
    StabilisePreset {
        th_mad: 140.0 / 16_320.0,
        max_blend: 0.60,
        conf_floor: 0.28,
    },
    StabilisePreset {
        th_mad: 170.0 / 16_320.0,
        max_blend: 0.70,
        conf_floor: 0.25,
    },
    StabilisePreset {
        th_mad: 200.0 / 16_320.0,
        max_blend: 0.78,
        conf_floor: 0.22,
    },
    StabilisePreset {
        th_mad: 245.0 / 16_320.0,
        max_blend: 0.82,
        conf_floor: 0.19,
    },
    StabilisePreset {
        th_mad: 295.0 / 16_320.0,
        max_blend: 0.85,
        conf_floor: 0.16,
    },
    StabilisePreset {
        th_mad: 355.0 / 16_320.0,
        max_blend: 0.88,
        conf_floor: 0.13,
    },
    StabilisePreset {
        th_mad: 420.0 / 16_320.0,
        max_blend: 0.90,
        conf_floor: 0.10,
    },
];

impl StabilizeStrength {
    /// Returns the MDegrain stabilisation parameters for this preset.
    pub(crate) fn preset(self) -> StabilisePreset {
        PRESETS[(self.0 - 1) as usize]
    }
}
