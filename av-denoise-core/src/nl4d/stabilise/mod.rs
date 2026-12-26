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

/// Per-preset parameters for the symmetric multi-frame FIR temporal stabilisation pass.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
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
    #[cfg_attr(
        not(any(test, feature = "vulkan", feature = "metal")),
        expect(dead_code, reason = "consumed by the GPU stabiliser stage")
    )]
    pub(crate) fn resolve_th_mad(self, sigma_est: f32) -> f32 {
        let sigma = if sigma_est.is_finite() {
            sigma_est.max(0.0)
        } else {
            0.0
        };

        (self.th_mad_min + self.sigma_scale * sigma).clamp(self.th_mad_min, self.th_mad_max)
    }
}

impl StabilizeStrength {
    /// Returns the FIR stabilisation parameters for this preset.
    #[cfg_attr(
        not(any(test, feature = "vulkan", feature = "metal")),
        expect(dead_code, reason = "consumed by the GPU stabiliser stage")
    )]
    pub(crate) fn preset(self) -> StabilisePreset {
        match self {
            Self::VeryLow => StabilisePreset {
                max_blend: 0.30,
                detail_min_weight: 0.15 / 0.30,
                th_mad_min: 1.00 / 255.0,
                th_mad_max: 1.80 / 255.0,
                sigma_scale: 0.16,
                conf_floor: 0.55,
            },
            Self::Low => StabilisePreset {
                max_blend: 0.45,
                detail_min_weight: 0.22 / 0.45,
                th_mad_min: 1.40 / 255.0,
                th_mad_max: 2.50 / 255.0,
                sigma_scale: 0.24,
                conf_floor: 0.45,
            },
            Self::Medium => StabilisePreset {
                max_blend: 0.60,
                detail_min_weight: 0.28 / 0.60,
                th_mad_min: 1.85 / 255.0,
                th_mad_max: 3.25 / 255.0,
                sigma_scale: 0.32,
                conf_floor: 0.35,
            },
            Self::High => StabilisePreset {
                max_blend: 0.72,
                detail_min_weight: 0.32 / 0.72,
                th_mad_min: 2.35 / 255.0,
                th_mad_max: 4.05 / 255.0,
                sigma_scale: 0.42,
                conf_floor: 0.25,
            },
            Self::VeryHigh => StabilisePreset {
                max_blend: 0.85,
                detail_min_weight: 0.35 / 0.85,
                th_mad_min: 2.90 / 255.0,
                th_mad_max: 4.85 / 255.0,
                sigma_scale: 0.52,
                conf_floor: 0.20,
            },
        }
    }
}

#[cfg(test)]
mod preset_tests {
    use super::*;

    #[test]
    fn fir_presets_match_spec_table() {
        let expected = [
            (
                StabilizeStrength::VeryLow,
                0.30_f32,
                0.15_f32 / 0.30_f32,
                1.00_f32 / 255.0_f32,
                1.80_f32 / 255.0_f32,
                0.16_f32,
                0.55_f32,
            ),
            (
                StabilizeStrength::Low,
                0.45_f32,
                0.22_f32 / 0.45_f32,
                1.40_f32 / 255.0_f32,
                2.50_f32 / 255.0_f32,
                0.24_f32,
                0.45_f32,
            ),
            (
                StabilizeStrength::Medium,
                0.60_f32,
                0.28_f32 / 0.60_f32,
                1.85_f32 / 255.0_f32,
                3.25_f32 / 255.0_f32,
                0.32_f32,
                0.35_f32,
            ),
            (
                StabilizeStrength::High,
                0.72_f32,
                0.32_f32 / 0.72_f32,
                2.35_f32 / 255.0_f32,
                4.05_f32 / 255.0_f32,
                0.42_f32,
                0.25_f32,
            ),
            (
                StabilizeStrength::VeryHigh,
                0.85_f32,
                0.35_f32 / 0.85_f32,
                2.90_f32 / 255.0_f32,
                4.85_f32 / 255.0_f32,
                0.52_f32,
                0.20_f32,
            ),
        ];

        let mut prev_blend = 0.0_f32;
        let mut prev_detail_cap = 0.0_f32;
        let mut prev_th_min = 0.0_f32;
        let mut prev_th_max = 0.0_f32;
        let mut prev_sigma_scale = 0.0_f32;
        let mut prev_conf = 1.0_f32;

        for (strength, max_blend, detail_min_weight, th_mad_min, th_mad_max, sigma_scale, conf_floor) in
            expected
        {
            let preset = strength.preset();
            assert_eq!(preset.max_blend, max_blend, "{strength:?} max_blend");
            assert!(
                (preset.detail_min_weight - detail_min_weight).abs() < 1e-6,
                "{strength:?} detail_min_weight"
            );
            assert_eq!(preset.th_mad_min, th_mad_min, "{strength:?} th_mad_min");
            assert_eq!(preset.th_mad_max, th_mad_max, "{strength:?} th_mad_max");
            assert_eq!(preset.sigma_scale, sigma_scale, "{strength:?} sigma_scale");
            assert_eq!(preset.conf_floor, conf_floor, "{strength:?} conf_floor");

            let detail_cap = preset.max_blend * preset.detail_min_weight;
            assert!(preset.max_blend > prev_blend, "{strength:?} max_blend monotonic");
            assert!(detail_cap > prev_detail_cap, "{strength:?} detail_cap monotonic");
            assert!(
                preset.th_mad_min > prev_th_min,
                "{strength:?} th_mad_min monotonic"
            );
            assert!(
                preset.th_mad_max > prev_th_max,
                "{strength:?} th_mad_max monotonic"
            );
            assert!(
                preset.sigma_scale > prev_sigma_scale,
                "{strength:?} sigma_scale monotonic"
            );
            assert!(
                preset.conf_floor < prev_conf,
                "{strength:?} conf_floor decreasing"
            );

            prev_blend = preset.max_blend;
            prev_detail_cap = detail_cap;
            prev_th_min = preset.th_mad_min;
            prev_th_max = preset.th_mad_max;
            prev_sigma_scale = preset.sigma_scale;
            prev_conf = preset.conf_floor;
        }
    }

    #[test]
    fn resolve_th_mad_clamps_sanitizes_and_stays_monotonic() {
        let strengths = [
            StabilizeStrength::VeryLow,
            StabilizeStrength::Low,
            StabilizeStrength::Medium,
            StabilizeStrength::High,
            StabilizeStrength::VeryHigh,
        ];

        for strength in strengths {
            let preset = strength.preset();
            assert_eq!(preset.resolve_th_mad(0.0), preset.th_mad_min, "{strength:?} zero");
            assert_eq!(
                preset.resolve_th_mad(-0.05),
                preset.th_mad_min,
                "{strength:?} negative"
            );
            assert_eq!(
                preset.resolve_th_mad(f32::NAN),
                preset.th_mad_min,
                "{strength:?} NaN"
            );
            assert_eq!(
                preset.resolve_th_mad(f32::INFINITY),
                preset.th_mad_min,
                "{strength:?} +inf"
            );
            assert_eq!(
                preset.resolve_th_mad(f32::NEG_INFINITY),
                preset.th_mad_min,
                "{strength:?} -inf"
            );
            assert_eq!(
                preset.resolve_th_mad(0.5),
                preset.th_mad_max,
                "{strength:?} saturate"
            );
        }

        let checkpoints = [
            (1.0_f32, [1.16_f32, 1.64, 2.17, 2.77, 3.42]),
            (2.0_f32, [1.32_f32, 1.88, 2.49, 3.19, 3.94]),
            (3.0_f32, [1.48_f32, 2.12, 2.81, 3.61, 4.46]),
            (4.0_f32, [1.64_f32, 2.36, 3.13, 4.03, 4.85]),
            (5.0_f32, [1.80_f32, 2.50, 3.25, 4.05, 4.85]),
        ];
        for (sigma_codes, expected_codes) in checkpoints {
            for (strength, want_codes) in strengths.into_iter().zip(expected_codes) {
                let preset = strength.preset();
                let got = preset.resolve_th_mad(sigma_codes / 255.0) * 255.0;
                assert!(
                    (got - want_codes).abs() < 1e-4,
                    "{strength:?} at {sigma_codes}/255: got {got}, want {want_codes}"
                );
                if sigma_codes == 1.0 {
                    assert!(
                        got > preset.th_mad_min * 255.0,
                        "{strength:?} at 1.0/255 must lift strictly above th_mad_min"
                    );
                }
            }
        }

        for sigma_codes in [0.0_f32, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 12.0] {
            let sigma = sigma_codes / 255.0;
            let resolved: Vec<f32> = strengths
                .into_iter()
                .map(|strength| strength.preset().resolve_th_mad(sigma))
                .collect();
            for pair in resolved.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "resolve_th_mad not strictly increasing at sigma={sigma_codes}/255: {resolved:?}"
                );
            }
        }
    }
}
