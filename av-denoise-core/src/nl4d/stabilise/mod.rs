/// Strength preset for post-denoising temporal stabilisation.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum StabiliseStrength {
    VeryLow,
    Low,
    Medium,
    High,
    VeryHigh,
}

/// Per-preset parameters for the temporal stabilisation pass.
#[cfg_attr(not(test), expect(dead_code, reason = "consumed by the stabiliser stage"))]
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct StabilisePreset {
    pub th_mad: f32,
    pub max_blend: f32,
    pub conf_floor: f32,
}

impl StabiliseStrength {
    /// Returns the MAD threshold, maximum neighbour blend, and confidence floor for this preset.
    #[cfg_attr(not(test), expect(dead_code, reason = "consumed by the stabiliser stage"))]
    pub(crate) fn preset(self) -> StabilisePreset {
        match self {
            Self::VeryLow => StabilisePreset {
                th_mad: 60.0 / 16320.0,
                max_blend: 0.25,
                conf_floor: 0.50,
            },
            Self::Low => StabilisePreset {
                th_mad: 100.0 / 16320.0,
                max_blend: 0.40,
                conf_floor: 0.40,
            },
            Self::Medium => StabilisePreset {
                th_mad: 150.0 / 16320.0,
                max_blend: 0.55,
                conf_floor: 0.30,
            },
            Self::High => StabilisePreset {
                th_mad: 220.0 / 16320.0,
                max_blend: 0.70,
                conf_floor: 0.25,
            },
            Self::VeryHigh => StabilisePreset {
                th_mad: 320.0 / 16320.0,
                max_blend: 0.85,
                conf_floor: 0.20,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_stay_within_valid_ranges() {
        let all = [
            StabiliseStrength::VeryLow,
            StabiliseStrength::Low,
            StabiliseStrength::Medium,
            StabiliseStrength::High,
            StabiliseStrength::VeryHigh,
        ];

        for strength in all {
            let preset = strength.preset();
            assert!(preset.th_mad.is_finite() && preset.th_mad > 0.0);
            assert!(preset.max_blend.is_finite() && (0.0..1.0).contains(&preset.max_blend));
            assert!(preset.conf_floor.is_finite() && (0.0..1.0).contains(&preset.conf_floor));
        }
    }
}
