use super::{StabilizeSmoothing, StabilizeStrength};

/// Baseline upper cutoff ratio (`1.5 * th_mad`) for `w_pixel` at smoothing 0.
const BASE_W_PIXEL_HI_RATIO: f32 = 1.5;

/// Additional `w_pixel` upper cutoff ratio added at smoothing 10 (`1.5 -> 1.85`).
const SMOOTH_W_PIXEL_HI_DELTA: f32 = 0.35;

/// Multiplicative `th_mad` expansion added at smoothing 10 (`1.0x -> 1.35x`).
const SMOOTH_TH_MAD_GAIN: f32 = 0.35;

/// Baseline forward-backward confidence saturation point at smoothing 0.
const BASE_CONF_FULL_WEIGHT: f32 = 0.78;

/// Reduction to confidence saturation point at smoothing 10 (`0.78 -> 0.48`).
const SMOOTH_CONF_FULL_DELTA: f32 = 0.30;

/// Fractional reduction applied to `conf_floor` at smoothing 10 (`1.0x -> 0.50x`).
const SMOOTH_CONF_FLOOR_REDUCTION: f32 = 0.50;

/// Smoothing- and noise-resolved gate parameters pushed into `nl4d_stabilise_fir`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct ResolvedStabiliseParams {
    pub max_blend: f32,
    pub detail_min_weight: f32,
    pub th_mad: f32,
    pub conf_floor: f32,
    pub w_pixel_hi_ratio: f32,
    pub conf_full_weight: f32,
}

/// Per-preset parameters for the symmetric multi-frame FIR temporal stabilisation pass.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct StabilisePreset {
    pub max_blend: f32,
    pub detail_min_weight: f32,
    pub th_mad_min: f32,
    pub th_mad_max: f32,
    pub sigma_scale: f32,
    pub conf_floor: f32,
}

impl StabilisePreset {
    /// Resolves the noise-adaptive 5x5 patch MAD threshold from a normalized frame sigma estimate.
    pub(crate) fn resolve_th_mad(self, sigma_est: f32) -> f32 {
        let sigma = if sigma_est.is_finite() {
            sigma_est.max(0.0)
        } else {
            0.0
        };

        (self.th_mad_min + self.sigma_scale * sigma).clamp(self.th_mad_min, self.th_mad_max)
    }

    /// Resolves all FIR gate parameters for `smoothing` and `sigma_est`.
    pub(crate) fn resolve(self, smoothing: StabilizeSmoothing, sigma_est: f32) -> ResolvedStabiliseParams {
        let base_th_mad = self.resolve_th_mad(sigma_est);
        if !smoothing.is_enabled() {
            return ResolvedStabiliseParams {
                max_blend: self.max_blend,
                detail_min_weight: self.detail_min_weight,
                th_mad: base_th_mad,
                conf_floor: self.conf_floor,
                w_pixel_hi_ratio: BASE_W_PIXEL_HI_RATIO,
                conf_full_weight: BASE_CONF_FULL_WEIGHT,
            };
        }

        let smooth = smoothing.factor();
        let detail_min_weight = self.detail_min_weight + (1.0 - self.detail_min_weight) * smooth;
        let th_mad = base_th_mad * (1.0 + SMOOTH_TH_MAD_GAIN * smooth);
        let conf_floor = self.conf_floor * (1.0 - SMOOTH_CONF_FLOOR_REDUCTION * smooth);
        let w_pixel_hi_ratio = BASE_W_PIXEL_HI_RATIO + SMOOTH_W_PIXEL_HI_DELTA * smooth;
        let conf_full_weight = BASE_CONF_FULL_WEIGHT - SMOOTH_CONF_FULL_DELTA * smooth;

        ResolvedStabiliseParams {
            max_blend: self.max_blend,
            detail_min_weight,
            th_mad,
            conf_floor,
            w_pixel_hi_ratio,
            conf_full_weight,
        }
    }
}

const PRESETS: [StabilisePreset; 10] = [
    StabilisePreset {
        max_blend: 0.26,
        detail_min_weight: 0.12 / 0.26,
        th_mad_min: 0.90 / 255.0,
        th_mad_max: 1.65 / 255.0,
        sigma_scale: 0.15,
        conf_floor: 0.56,
    },
    StabilisePreset {
        max_blend: 0.36,
        detail_min_weight: 0.18 / 0.36,
        th_mad_min: 1.20 / 255.0,
        th_mad_max: 2.15 / 255.0,
        sigma_scale: 0.20,
        conf_floor: 0.48,
    },
    StabilisePreset {
        max_blend: 0.48,
        detail_min_weight: 0.25 / 0.48,
        th_mad_min: 1.60 / 255.0,
        th_mad_max: 2.80 / 255.0,
        sigma_scale: 0.27,
        conf_floor: 0.42,
    },
    StabilisePreset {
        max_blend: 0.60,
        detail_min_weight: 0.32 / 0.60,
        th_mad_min: 2.05 / 255.0,
        th_mad_max: 3.50 / 255.0,
        sigma_scale: 0.35,
        conf_floor: 0.34,
    },
    StabilisePreset {
        max_blend: 0.70,
        detail_min_weight: 0.40 / 0.70,
        th_mad_min: 2.50 / 255.0,
        th_mad_max: 4.25 / 255.0,
        sigma_scale: 0.44,
        conf_floor: 0.28,
    },
    StabilisePreset {
        max_blend: 0.78,
        detail_min_weight: 0.48 / 0.78,
        th_mad_min: 2.95 / 255.0,
        th_mad_max: 5.00 / 255.0,
        sigma_scale: 0.52,
        conf_floor: 0.22,
    },
    StabilisePreset {
        max_blend: 0.82,
        detail_min_weight: 0.56 / 0.82,
        th_mad_min: 3.35 / 255.0,
        th_mad_max: 5.55 / 255.0,
        sigma_scale: 0.58,
        conf_floor: 0.18,
    },
    StabilisePreset {
        max_blend: 0.85,
        detail_min_weight: 0.64 / 0.85,
        th_mad_min: 3.75 / 255.0,
        th_mad_max: 6.00 / 255.0,
        sigma_scale: 0.63,
        conf_floor: 0.15,
    },
    StabilisePreset {
        max_blend: 0.88,
        detail_min_weight: 0.70 / 0.88,
        th_mad_min: 4.15 / 255.0,
        th_mad_max: 6.50 / 255.0,
        sigma_scale: 0.69,
        conf_floor: 0.12,
    },
    StabilisePreset {
        max_blend: 0.90,
        detail_min_weight: 0.76 / 0.90,
        th_mad_min: 4.55 / 255.0,
        th_mad_max: 7.00 / 255.0,
        sigma_scale: 0.75,
        conf_floor: 0.10,
    },
];

impl StabilizeStrength {
    /// Returns the FIR stabilisation parameters for this preset.
    pub(crate) fn preset(self) -> StabilisePreset {
        PRESETS[(self.0 - 1) as usize]
    }
}
