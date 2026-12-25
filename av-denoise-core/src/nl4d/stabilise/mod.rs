#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod kernels;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod state;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
mod tests;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::state::{Stabiliser, stabilise_buffer_sizes};

/// Strength preset for post-denoising temporal stabilization.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum StabilizeStrength {
    VeryLow,
    Low,
    Medium,
    High,
    VeryHigh,
}

/// Per-preset parameters for the temporal stabilisation pass.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct StabilisePreset {
    pub th_mad: f32,
    pub max_blend: f32,
    pub conf_floor: f32,
}

/// Per-preset parameters for the IIR temporal stabilisation pass.
#[cfg_attr(not(test), expect(dead_code, reason = "wired into Stabiliser in Task 2"))]
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct StabiliseIirPreset {
    pub alpha_max: f32,
    pub detail_min_weight: f32,
    pub tau_pix: f32,
    pub conf_floor: f32,
}

impl StabilizeStrength {
    /// Returns the IIR stabilisation parameters for this preset.
    #[cfg_attr(not(test), expect(dead_code, reason = "wired into Stabiliser in Task 2"))]
    pub(crate) fn iir_preset(self) -> StabiliseIirPreset {
        match self {
            Self::VeryLow => StabiliseIirPreset {
                alpha_max: 0.30,
                detail_min_weight: 0.15 / 0.30,
                tau_pix: 1.0 / 255.0,
                conf_floor: 0.60,
            },
            Self::Low => StabiliseIirPreset {
                alpha_max: 0.45,
                detail_min_weight: 0.22 / 0.45,
                tau_pix: 1.5 / 255.0,
                conf_floor: 0.50,
            },
            Self::Medium => StabiliseIirPreset {
                alpha_max: 0.60,
                detail_min_weight: 0.28 / 0.60,
                tau_pix: 2.0 / 255.0,
                conf_floor: 0.40,
            },
            Self::High => StabiliseIirPreset {
                alpha_max: 0.72,
                detail_min_weight: 0.32 / 0.72,
                tau_pix: 2.75 / 255.0,
                conf_floor: 0.30,
            },
            Self::VeryHigh => StabiliseIirPreset {
                alpha_max: 0.82,
                detail_min_weight: 0.35 / 0.82,
                tau_pix: 3.5 / 255.0,
                conf_floor: 0.25,
            },
        }
    }

    /// Returns the MAD threshold, maximum neighbour blend, and confidence floor for this preset.
    #[cfg_attr(
        not(any(test, feature = "vulkan", feature = "metal")),
        expect(dead_code, reason = "consumed by the GPU stabiliser stage")
    )]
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
mod preset_tests {
    use super::*;

    #[test]
    fn presets_stay_within_valid_ranges() {
        let all = [
            StabilizeStrength::VeryLow,
            StabilizeStrength::Low,
            StabilizeStrength::Medium,
            StabilizeStrength::High,
            StabilizeStrength::VeryHigh,
        ];

        for strength in all {
            let preset = strength.preset();
            assert!(preset.th_mad.is_finite() && preset.th_mad > 0.0);
            assert!(preset.max_blend.is_finite() && (0.0..1.0).contains(&preset.max_blend));
            assert!(preset.conf_floor.is_finite() && (0.0..1.0).contains(&preset.conf_floor));
        }
    }

    #[test]
    fn iir_presets_match_spec_table() {
        let expected = [
            (
                StabilizeStrength::VeryLow,
                0.30_f32,
                0.15_f32 / 0.30_f32,
                1.0_f32 / 255.0_f32,
                0.60_f32,
            ),
            (
                StabilizeStrength::Low,
                0.45_f32,
                0.22_f32 / 0.45_f32,
                1.5_f32 / 255.0_f32,
                0.50_f32,
            ),
            (
                StabilizeStrength::Medium,
                0.60_f32,
                0.28_f32 / 0.60_f32,
                2.0_f32 / 255.0_f32,
                0.40_f32,
            ),
            (
                StabilizeStrength::High,
                0.72_f32,
                0.32_f32 / 0.72_f32,
                2.75_f32 / 255.0_f32,
                0.30_f32,
            ),
            (
                StabilizeStrength::VeryHigh,
                0.82_f32,
                0.35_f32 / 0.82_f32,
                3.5_f32 / 255.0_f32,
                0.25_f32,
            ),
        ];

        let mut prev_alpha = 0.0_f32;
        let mut prev_detail_cap = 0.0_f32;
        let mut prev_tau = 0.0_f32;
        let mut prev_conf = 1.0_f32;

        for (strength, alpha_max, detail_min_weight, tau_pix, conf_floor) in expected {
            let preset = strength.iir_preset();
            assert_eq!(preset.alpha_max, alpha_max, "{strength:?} alpha_max");
            assert!(
                (preset.detail_min_weight - detail_min_weight).abs() < 1e-6,
                "{strength:?} detail_min_weight"
            );
            assert_eq!(preset.tau_pix, tau_pix, "{strength:?} tau_pix");
            assert_eq!(preset.conf_floor, conf_floor, "{strength:?} conf_floor");

            let detail_cap = preset.alpha_max * preset.detail_min_weight;
            assert!(preset.alpha_max > prev_alpha, "{strength:?} alpha_max monotonic");
            assert!(detail_cap > prev_detail_cap, "{strength:?} detail_cap monotonic");
            assert!(preset.tau_pix > prev_tau, "{strength:?} tau_pix monotonic");
            assert!(
                preset.conf_floor < prev_conf,
                "{strength:?} conf_floor decreasing"
            );

            prev_alpha = preset.alpha_max;
            prev_detail_cap = detail_cap;
            prev_tau = preset.tau_pix;
            prev_conf = preset.conf_floor;
        }
    }
}
