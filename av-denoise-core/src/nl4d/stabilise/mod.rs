#[cfg(any(feature = "vulkan", feature = "metal"))]
mod delay;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod kernels;
mod smoothing;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod state;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
mod tests;

use std::fmt;
use std::str::FromStr;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::delay::{DenoisedDelayRing, delay_ring_buffer_sizes};
pub(crate) use self::smoothing::validate_stabilize_options_msg;
pub use self::smoothing::{StabilizeSmoothing, parse_stabilize_smoothing, validate_stabilize_options};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::state::{Stabiliser, stabilise_buffer_sizes};
use crate::error::Error;

/// Strength level (`1..=10`) for post-denoising temporal stabilization.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StabilizeStrength(u8);

impl StabilizeStrength {
    /// Minimum valid stabilization level (`1`).
    pub const MIN: u8 = 1;

    /// Maximum valid stabilization level (`10`).
    pub const MAX: u8 = 10;

    /// Named preset alias for level `2` (`verylow`).
    pub const VERY_LOW: Self = Self(2);

    /// Named preset alias for level `4` (`low`).
    pub const LOW: Self = Self(4);

    /// Named preset alias for level `6` (`medium`).
    pub const MEDIUM: Self = Self(6);

    /// Named preset alias for level `8` (`high`).
    pub const HIGH: Self = Self(8);

    /// Named preset alias for level `10` (`veryhigh`).
    pub const VERY_HIGH: Self = Self(10);

    /// All ten stabilization levels in ascending order (`1..=10`).
    pub const ALL: [Self; 10] = [
        Self(1),
        Self(2),
        Self(3),
        Self(4),
        Self(5),
        Self(6),
        Self(7),
        Self(8),
        Self(9),
        Self(10),
    ];

    /// Creates a [StabilizeStrength] from a `1..=10` level, returning `None` if out of range.
    pub const fn from_level(level: u8) -> Option<Self> {
        if level >= Self::MIN && level <= Self::MAX {
            Some(Self(level))
        } else {
            None
        }
    }

    /// Creates a [StabilizeStrength] from a `1..=10` level.
    pub fn new(level: u8) -> Result<Self, Error> {
        Self::from_level(level).ok_or_else(|| {
            Error::InvalidOptions(format!(
                "stabilize_strength must be an integer in 1..=10 (got {level})"
            ))
        })
    }

    /// Returns the numeric stabilization level in `1..=10`.
    pub const fn level(self) -> u8 {
        self.0
    }
}

impl TryFrom<u8> for StabilizeStrength {
    type Error = Error;

    fn try_from(level: u8) -> Result<Self, Self::Error> {
        Self::new(level)
    }
}

impl From<StabilizeStrength> for u8 {
    fn from(strength: StabilizeStrength) -> Self {
        strength.level()
    }
}

impl fmt::Display for StabilizeStrength {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

fn parse_strength_token(raw: &str) -> Option<StabilizeStrength> {
    match raw.to_ascii_lowercase().as_str() {
        "1" => Some(StabilizeStrength(1)),
        "2" | "verylow" => Some(StabilizeStrength::VERY_LOW),
        "3" => Some(StabilizeStrength(3)),
        "4" | "low" => Some(StabilizeStrength::LOW),
        "5" => Some(StabilizeStrength(5)),
        "6" | "medium" => Some(StabilizeStrength::MEDIUM),
        "7" => Some(StabilizeStrength(7)),
        "8" | "high" => Some(StabilizeStrength::HIGH),
        "9" => Some(StabilizeStrength(9)),
        "10" | "veryhigh" => Some(StabilizeStrength::VERY_HIGH),
        _ => None,
    }
}

impl FromStr for StabilizeStrength {
    type Err = Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        parse_strength_token(raw).ok_or_else(|| {
            Error::InvalidOptions(format!(
                "unknown stabilize_strength '{raw}', expected an integer in 1..=10 or one of verylow, low, medium, high, veryhigh"
            ))
        })
    }
}

/// Parses a stabilization strength string into `None` (`off`) or a [StabilizeStrength] in `1..=10`.
///
/// Accepts `off`, an integer `1..=10`, or one of `verylow`, `low`, `medium`, `high`, `veryhigh`
/// (case-insensitive).
pub fn parse_stabilize_strength(raw: &str) -> Result<Option<StabilizeStrength>, Error> {
    if raw.eq_ignore_ascii_case("off") {
        return Ok(None);
    }

    if let Some(strength) = parse_strength_token(raw) {
        return Ok(Some(strength));
    }

    Err(Error::InvalidOptions(format!(
        "unknown stabilize_strength '{raw}', expected off, an integer in 1..=10, or one of verylow, low, medium, high, veryhigh"
    )))
}

/// Baseline upper cutoff ratio (`1.5 * th_mad`) for `w_pixel` at smoothing 0.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
pub(crate) const BASE_W_PIXEL_HI_RATIO: f32 = 1.5;

/// Additional `w_pixel` upper cutoff ratio added at smoothing 10 (`1.5 -> 1.85`).
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
const SMOOTH_W_PIXEL_HI_DELTA: f32 = 0.35;

/// Multiplicative `th_mad` expansion added at smoothing 10 (`1.0x -> 1.35x`).
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
const SMOOTH_TH_MAD_GAIN: f32 = 0.35;

/// Baseline forward-backward confidence saturation point at smoothing 0.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
pub(crate) const BASE_CONF_FULL_WEIGHT: f32 = 0.78;

/// Reduction to confidence saturation point at smoothing 10 (`0.78 -> 0.48`).
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
const SMOOTH_CONF_FULL_DELTA: f32 = 0.30;

/// Fractional reduction applied to `conf_floor` at smoothing 10 (`1.0x -> 0.50x`).
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
const SMOOTH_CONF_FLOOR_REDUCTION: f32 = 0.50;

/// Smoothing- and noise-resolved gate parameters pushed into `nl4d_stabilise_fir`.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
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

    /// Resolves all FIR gate parameters for `smoothing` and `sigma_est`.
    #[cfg_attr(
        not(any(test, feature = "vulkan", feature = "metal")),
        expect(dead_code, reason = "consumed by the GPU stabiliser stage")
    )]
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

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "consumed by the GPU stabiliser stage")
)]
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
    #[cfg_attr(
        not(any(test, feature = "vulkan", feature = "metal")),
        expect(dead_code, reason = "consumed by the GPU stabiliser stage")
    )]
    pub(crate) fn preset(self) -> StabilisePreset {
        PRESETS[(self.0 - 1) as usize]
    }
}

#[cfg(test)]
mod preset_tests {
    use std::str::FromStr;

    use super::*;

    #[test]
    fn fir_presets_match_spec_table() {
        let expected = [
            (
                StabilizeStrength::ALL[0],
                0.26_f32,
                0.12_f32 / 0.26_f32,
                0.90_f32 / 255.0_f32,
                1.65_f32 / 255.0_f32,
                0.15_f32,
                0.56_f32,
            ),
            (
                StabilizeStrength::ALL[1],
                0.36_f32,
                0.18_f32 / 0.36_f32,
                1.20_f32 / 255.0_f32,
                2.15_f32 / 255.0_f32,
                0.20_f32,
                0.48_f32,
            ),
            (
                StabilizeStrength::ALL[2],
                0.48_f32,
                0.25_f32 / 0.48_f32,
                1.60_f32 / 255.0_f32,
                2.80_f32 / 255.0_f32,
                0.27_f32,
                0.42_f32,
            ),
            (
                StabilizeStrength::ALL[3],
                0.60_f32,
                0.32_f32 / 0.60_f32,
                2.05_f32 / 255.0_f32,
                3.50_f32 / 255.0_f32,
                0.35_f32,
                0.34_f32,
            ),
            (
                StabilizeStrength::ALL[4],
                0.70_f32,
                0.40_f32 / 0.70_f32,
                2.50_f32 / 255.0_f32,
                4.25_f32 / 255.0_f32,
                0.44_f32,
                0.28_f32,
            ),
            (
                StabilizeStrength::ALL[5],
                0.78_f32,
                0.48_f32 / 0.78_f32,
                2.95_f32 / 255.0_f32,
                5.00_f32 / 255.0_f32,
                0.52_f32,
                0.22_f32,
            ),
            (
                StabilizeStrength::ALL[6],
                0.82_f32,
                0.56_f32 / 0.82_f32,
                3.35_f32 / 255.0_f32,
                5.55_f32 / 255.0_f32,
                0.58_f32,
                0.18_f32,
            ),
            (
                StabilizeStrength::ALL[7],
                0.85_f32,
                0.64_f32 / 0.85_f32,
                3.75_f32 / 255.0_f32,
                6.00_f32 / 255.0_f32,
                0.63_f32,
                0.15_f32,
            ),
            (
                StabilizeStrength::ALL[8],
                0.88_f32,
                0.70_f32 / 0.88_f32,
                4.15_f32 / 255.0_f32,
                6.50_f32 / 255.0_f32,
                0.69_f32,
                0.12_f32,
            ),
            (
                StabilizeStrength::ALL[9],
                0.90_f32,
                0.76_f32 / 0.90_f32,
                4.55_f32 / 255.0_f32,
                7.00_f32 / 255.0_f32,
                0.75_f32,
                0.10_f32,
            ),
        ];

        let mut prev_blend = 0.0_f32;
        let mut prev_detail_cap = 0.0_f32;
        let mut prev_detail_min_weight = 0.0_f32;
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
                preset.detail_min_weight > prev_detail_min_weight,
                "{strength:?} detail_min_weight monotonic"
            );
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
            prev_detail_min_weight = preset.detail_min_weight;
            prev_th_min = preset.th_mad_min;
            prev_th_max = preset.th_mad_max;
            prev_sigma_scale = preset.sigma_scale;
            prev_conf = preset.conf_floor;
        }
    }

    #[test]
    fn resolve_th_mad_clamps_sanitizes_and_stays_monotonic() {
        for strength in StabilizeStrength::ALL {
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
            (
                1.0_f32,
                [1.05_f32, 1.40, 1.87, 2.40, 2.94, 3.47, 3.93, 4.38, 4.84, 5.30],
            ),
            (
                1.12_f32,
                [
                    1.068_f32, 1.424, 1.9024, 2.442, 2.9928, 3.5324, 3.9996, 4.4556, 4.9228, 5.39,
                ],
            ),
            (
                2.0_f32,
                [1.20_f32, 1.60, 2.14, 2.75, 3.38, 3.99, 4.51, 5.01, 5.53, 6.05],
            ),
            (
                3.0_f32,
                [1.35_f32, 1.80, 2.41, 3.10, 3.82, 4.51, 5.09, 5.64, 6.22, 6.80],
            ),
            (
                4.0_f32,
                [1.50_f32, 2.00, 2.68, 3.45, 4.25, 5.00, 5.55, 6.00, 6.50, 7.00],
            ),
            (
                5.0_f32,
                [1.65_f32, 2.15, 2.80, 3.50, 4.25, 5.00, 5.55, 6.00, 6.50, 7.00],
            ),
        ];

        for (sigma_codes, expected_codes) in checkpoints {
            for (strength, want_codes) in StabilizeStrength::ALL.into_iter().zip(expected_codes) {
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

        for sigma_codes in [0.0_f32, 1.0, 1.12, 1.5, 2.0, 3.0, 4.0, 6.0, 12.0] {
            let sigma = sigma_codes / 255.0;
            let resolved: Vec<f32> = StabilizeStrength::ALL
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

    #[test]
    fn named_aliases_match_numeric_levels() {
        assert_eq!(
            StabilizeStrength::VERY_LOW,
            StabilizeStrength::new(2).expect("level 2")
        );
        assert_eq!(
            StabilizeStrength::LOW,
            StabilizeStrength::new(4).expect("level 4")
        );
        assert_eq!(
            StabilizeStrength::MEDIUM,
            StabilizeStrength::new(6).expect("level 6")
        );
        assert_eq!(
            StabilizeStrength::HIGH,
            StabilizeStrength::new(8).expect("level 8")
        );
        assert_eq!(
            StabilizeStrength::VERY_HIGH,
            StabilizeStrength::new(10).expect("level 10")
        );
        assert_eq!(StabilizeStrength::ALL.len(), 10);

        for pair in StabilizeStrength::ALL.windows(2) {
            assert!(pair[0] < pair[1], "{:?} must be < {:?}", pair[0], pair[1]);
        }
    }

    #[test]
    fn from_level_and_new_validate_bounds() {
        for level in StabilizeStrength::MIN..=StabilizeStrength::MAX {
            let from_level = StabilizeStrength::from_level(level).expect("valid level");
            let from_new = StabilizeStrength::new(level).expect("valid level");
            let from_try = StabilizeStrength::try_from(level).expect("valid level");

            assert_eq!(from_level, from_new);
            assert_eq!(from_new, from_try);
            assert_eq!(from_new.level(), level);
            assert_eq!(u8::from(from_new), level);

            let rendered = from_new.to_string();
            assert_eq!(rendered, level.to_string());
            assert_eq!(
                StabilizeStrength::from_str(&rendered).expect("roundtrip FromStr"),
                from_new
            );
        }

        for bad in [0_u8, 11, 255] {
            assert_eq!(StabilizeStrength::from_level(bad), None, "level {bad}");

            for result in [StabilizeStrength::new(bad), StabilizeStrength::try_from(bad)] {
                let Err(Error::InvalidOptions(msg)) = result else {
                    panic!("level {bad} should return Error::InvalidOptions");
                };
                assert!(msg.contains("stabilize_strength"), "msg={msg}");
                assert!(msg.contains(&bad.to_string()), "msg={msg}");
                assert!(msg.contains("1..=10"), "msg={msg}");
                assert!(
                    !msg.to_ascii_lowercase().contains("invalid"),
                    "Error::InvalidOptions message must not duplicate 'invalid': {msg}"
                );
            }
        }
    }

    #[test]
    fn parse_stabilize_strength_handles_off_numbers_aliases_and_rejects_invalid() {
        assert_eq!(parse_stabilize_strength("off").expect("off"), None);
        assert_eq!(parse_stabilize_strength("OFF").expect("OFF"), None);

        for level in StabilizeStrength::MIN..=StabilizeStrength::MAX {
            let text = level.to_string();
            let parsed = parse_stabilize_strength(&text).expect("numeric level");
            assert_eq!(parsed, Some(StabilizeStrength::new(level).expect("valid level")));
        }

        let aliases = [
            ("verylow", StabilizeStrength::VERY_LOW, 2),
            ("VeryLow", StabilizeStrength::VERY_LOW, 2),
            ("low", StabilizeStrength::LOW, 4),
            ("LOW", StabilizeStrength::LOW, 4),
            ("medium", StabilizeStrength::MEDIUM, 6),
            ("Medium", StabilizeStrength::MEDIUM, 6),
            ("high", StabilizeStrength::HIGH, 8),
            ("HIGH", StabilizeStrength::HIGH, 8),
            ("veryhigh", StabilizeStrength::VERY_HIGH, 10),
            ("VeRyHiGh", StabilizeStrength::VERY_HIGH, 10),
        ];

        for (raw, expected, level) in aliases {
            assert_eq!(
                parse_stabilize_strength(raw).expect("alias"),
                Some(expected),
                "parse_stabilize_strength({raw:?})"
            );
            assert_eq!(
                StabilizeStrength::from_str(raw).expect("FromStr alias"),
                expected,
                "FromStr({raw:?})"
            );
            assert_eq!(expected.level(), level);
        }

        let invalid = [
            "0", "11", "999", "-1", "+5", "05", "5.0", "5.5", "", "   ", " 6 ", "extreme", "very_low",
            "very-low",
        ];

        for raw in invalid {
            let Err(Error::InvalidOptions(msg)) = parse_stabilize_strength(raw) else {
                panic!("parse_stabilize_strength({raw:?}) should return Error::InvalidOptions");
            };
            assert!(msg.contains("stabilize_strength"), "raw={raw:?} msg={msg}");
            assert!(msg.contains(raw), "raw={raw:?} msg={msg}");
            assert!(msg.contains("off"), "raw={raw:?} msg={msg}");
            assert!(msg.contains("1..=10"), "raw={raw:?} msg={msg}");
            for alias in ["verylow", "low", "medium", "high", "veryhigh"] {
                assert!(msg.contains(alias), "raw={raw:?} missing {alias} in {msg}");
            }
            assert!(
                !msg.to_ascii_lowercase().contains("invalid"),
                "raw={raw:?} must not duplicate 'invalid': {msg}"
            );
        }

        assert!(
            matches!(StabilizeStrength::from_str("off"), Err(Error::InvalidOptions(_))),
            "FromStr must reject 'off'"
        );
    }

    #[test]
    fn resolve_is_bit_exact_at_off_and_monotonic_across_smoothing() {
        for strength in StabilizeStrength::ALL {
            let preset = strength.preset();
            for sigma in [0.0_f32, 1.12 / 255.0, 5.0 / 255.0, -0.05, f32::NAN, f32::INFINITY] {
                let resolved = preset.resolve(StabilizeSmoothing::OFF, sigma);
                let expected_th_mad = preset.resolve_th_mad(sigma);

                assert_eq!(
                    resolved.max_blend.to_bits(),
                    preset.max_blend.to_bits(),
                    "{strength:?} sigma={sigma} max_blend bits"
                );
                assert_eq!(
                    resolved.detail_min_weight.to_bits(),
                    preset.detail_min_weight.to_bits(),
                    "{strength:?} sigma={sigma} detail_min_weight bits"
                );
                assert_eq!(
                    resolved.th_mad.to_bits(),
                    expected_th_mad.to_bits(),
                    "{strength:?} sigma={sigma} th_mad bits"
                );
                assert_eq!(
                    resolved.conf_floor.to_bits(),
                    preset.conf_floor.to_bits(),
                    "{strength:?} sigma={sigma} conf_floor bits"
                );
                assert_eq!(
                    resolved.w_pixel_hi_ratio.to_bits(),
                    1.5_f32.to_bits(),
                    "{strength:?} sigma={sigma} w_pixel_hi_ratio bits"
                );
                assert_eq!(
                    resolved.conf_full_weight.to_bits(),
                    0.78_f32.to_bits(),
                    "{strength:?} sigma={sigma} conf_full_weight bits"
                );
            }
        }

        for strength in StabilizeStrength::ALL {
            let preset = strength.preset();
            for sigma in [0.0_f32, 1.12 / 255.0, 5.0 / 255.0] {
                let resolved: Vec<_> = StabilizeSmoothing::ALL
                    .into_iter()
                    .map(|smoothing| preset.resolve(smoothing, sigma))
                    .collect();

                for pair in resolved.windows(2) {
                    assert!(
                        pair[0].detail_min_weight < pair[1].detail_min_weight,
                        "{strength:?} sigma={sigma} detail_min_weight not strictly increasing"
                    );
                    assert!(
                        pair[0].th_mad < pair[1].th_mad,
                        "{strength:?} sigma={sigma} th_mad not strictly increasing"
                    );
                    assert!(
                        pair[0].w_pixel_hi_ratio < pair[1].w_pixel_hi_ratio,
                        "{strength:?} sigma={sigma} w_pixel_hi_ratio not strictly increasing"
                    );
                    assert!(
                        pair[0].th_mad * pair[0].w_pixel_hi_ratio < pair[1].th_mad * pair[1].w_pixel_hi_ratio,
                        "{strength:?} sigma={sigma} w_pixel_hi not strictly increasing"
                    );
                    assert!(
                        pair[0].conf_floor > pair[1].conf_floor,
                        "{strength:?} sigma={sigma} conf_floor not strictly decreasing"
                    );
                    assert!(
                        pair[0].conf_full_weight > pair[1].conf_full_weight,
                        "{strength:?} sigma={sigma} conf_full_weight not strictly decreasing"
                    );
                }

                let max_resolved = resolved[StabilizeSmoothing::MAX as usize];
                assert!(
                    (max_resolved.detail_min_weight - 1.0).abs() < 1e-6,
                    "{strength:?} sigma={sigma} detail_min_weight at smoothing=10 should be 1.0"
                );
            }
        }

        for strength in StabilizeStrength::ALL {
            let preset = strength.preset();
            for smoothing in StabilizeSmoothing::ALL {
                for sigma in [0.0_f32, 1.12 / 255.0, 10.0 / 255.0] {
                    let resolved = preset.resolve(smoothing, sigma);
                    let w_pixel_hi = resolved.th_mad * resolved.w_pixel_hi_ratio;

                    assert!(
                        resolved.conf_floor >= 0.05,
                        "{strength:?} {smoothing:?} conf_floor={}",
                        resolved.conf_floor
                    );
                    assert!(
                        resolved.conf_full_weight - resolved.conf_floor >= 0.20 - 1e-6,
                        "{strength:?} {smoothing:?} span={}",
                        resolved.conf_full_weight - resolved.conf_floor
                    );
                    assert!(
                        w_pixel_hi < 18.0 / 255.0,
                        "{strength:?} {smoothing:?} sigma={sigma} w_pixel_hi={}",
                        w_pixel_hi * 255.0
                    );
                }
            }
        }

        let bluray_sigma = 1.12_f32 / 255.0;
        let bluray_checkpoints = [
            (
                StabilizeStrength::MEDIUM,
                0_u8,
                0.480_f32,
                3.5324_f32,
                5.2986_f32,
                0.22_f32,
                0.78_f32,
            ),
            (
                StabilizeStrength::MEDIUM,
                5_u8,
                0.630_f32,
                4.1506_f32,
                6.9522_f32,
                0.165_f32,
                0.63_f32,
            ),
            (
                StabilizeStrength::MEDIUM,
                10_u8,
                0.780_f32,
                4.7687_f32,
                8.8222_f32,
                0.11_f32,
                0.48_f32,
            ),
            (
                StabilizeStrength::HIGH,
                0_u8,
                0.640_f32,
                4.4556_f32,
                6.6834_f32,
                0.15_f32,
                0.78_f32,
            ),
            (
                StabilizeStrength::HIGH,
                5_u8,
                0.745_f32,
                5.2353_f32,
                8.7692_f32,
                0.1125_f32,
                0.63_f32,
            ),
            (
                StabilizeStrength::HIGH,
                10_u8,
                0.850_f32,
                6.0151_f32,
                11.1279_f32,
                0.075_f32,
                0.48_f32,
            ),
            (
                StabilizeStrength::VERY_HIGH,
                0_u8,
                0.760_f32,
                5.3900_f32,
                8.0850_f32,
                0.10_f32,
                0.78_f32,
            ),
            (
                StabilizeStrength::VERY_HIGH,
                5_u8,
                0.830_f32,
                6.33325_f32,
                10.6082_f32,
                0.075_f32,
                0.63_f32,
            ),
            (
                StabilizeStrength::VERY_HIGH,
                10_u8,
                0.900_f32,
                7.2765_f32,
                13.4615_f32,
                0.05_f32,
                0.48_f32,
            ),
        ];

        for (strength, level, want_cap, want_th_c, want_hi_c, want_floor, want_full) in bluray_checkpoints {
            let smoothing = StabilizeSmoothing::new(level).expect("valid smoothing");
            let resolved = strength.preset().resolve(smoothing, bluray_sigma);
            let detail_cap = resolved.max_blend * resolved.detail_min_weight;
            let th_codes = resolved.th_mad * 255.0;
            let hi_codes = resolved.th_mad * resolved.w_pixel_hi_ratio * 255.0;

            assert!(
                (detail_cap - want_cap).abs() < 1e-4,
                "{strength:?} s={level} detail_cap={detail_cap} want={want_cap}"
            );
            assert!(
                (th_codes - want_th_c).abs() < 1e-3,
                "{strength:?} s={level} th_mad={th_codes} want={want_th_c}"
            );
            assert!(
                (hi_codes - want_hi_c).abs() < 1e-3,
                "{strength:?} s={level} w_pixel_hi={hi_codes} want={want_hi_c}"
            );
            assert!(
                (resolved.conf_floor - want_floor).abs() < 1e-5,
                "{strength:?} s={level} conf_floor={} want={want_floor}",
                resolved.conf_floor
            );
            assert!(
                (resolved.conf_full_weight - want_full).abs() < 1e-5,
                "{strength:?} s={level} conf_full_weight={} want={want_full}",
                resolved.conf_full_weight
            );
        }

        let saturated = StabilizeStrength::VERY_HIGH
            .preset()
            .resolve(StabilizeSmoothing::new(10).expect("level 10"), 5.0 / 255.0);
        let saturated_hi = saturated.th_mad * saturated.w_pixel_hi_ratio;
        assert!(
            (saturated_hi - 17.4825 / 255.0).abs() < 1e-4,
            "saturated VERY_HIGH s=10 w_pixel_hi={}",
            saturated_hi * 255.0
        );
    }
}
