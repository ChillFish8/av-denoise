#[cfg(any(feature = "vulkan", feature = "metal"))]
mod delay;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod kernels;
#[cfg(any(test, feature = "vulkan", feature = "metal"))]
mod preset;
mod smoothing;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod state;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) mod tests;

use std::fmt;
use std::str::FromStr;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::delay::{DenoisedDelayRing, delay_ring_buffer_sizes};
#[cfg(any(test, feature = "vulkan", feature = "metal"))]
pub(crate) use self::preset::StabilisePreset;
pub(crate) use self::smoothing::validate_stabilize_options_msg;
pub use self::smoothing::{StabilizeSmoothing, parse_stabilize_smoothing, validate_stabilize_options};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::state::{Stabiliser, stabilise_buffer_sizes};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::state::{StabiliserCore, stabiliser_core_buffer_sizes};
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

#[cfg(test)]
mod preset_tests {
    use std::str::FromStr;

    use super::*;

    #[test]
    fn mdegrain_presets_match_spec_table() {
        let expected = [
            (StabilizeStrength::ALL[0], 60.0_f32 / 16_320.0, 0.30_f32),
            (StabilizeStrength::ALL[1], 85.0_f32 / 16_320.0, 0.40_f32),
            (StabilizeStrength::ALL[2], 110.0_f32 / 16_320.0, 0.50_f32),
            (StabilizeStrength::ALL[3], 140.0_f32 / 16_320.0, 0.60_f32),
            (StabilizeStrength::ALL[4], 170.0_f32 / 16_320.0, 0.70_f32),
            (StabilizeStrength::ALL[5], 200.0_f32 / 16_320.0, 0.78_f32),
            (StabilizeStrength::ALL[6], 245.0_f32 / 16_320.0, 0.82_f32),
            (StabilizeStrength::ALL[7], 295.0_f32 / 16_320.0, 0.85_f32),
            (StabilizeStrength::ALL[8], 355.0_f32 / 16_320.0, 0.88_f32),
            (StabilizeStrength::ALL[9], 420.0_f32 / 16_320.0, 0.90_f32),
        ];

        let mut prev_th_mad = 0.0_f32;
        let mut prev_blend = 0.0_f32;

        for (strength, th_mad, max_blend) in expected {
            let preset = strength.preset();
            assert_eq!(preset.th_mad, th_mad, "{strength:?} th_mad");
            assert_eq!(preset.max_blend, max_blend, "{strength:?} max_blend");

            assert!(preset.th_mad > prev_th_mad, "{strength:?} th_mad monotonic");
            assert!(preset.max_blend > prev_blend, "{strength:?} max_blend monotonic");

            prev_th_mad = preset.th_mad;
            prev_blend = preset.max_blend;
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
            let resolved = preset.resolve(StabilizeSmoothing::OFF);

            assert_eq!(
                resolved.th_mad.to_bits(),
                preset.th_mad.to_bits(),
                "{strength:?} th_mad bits"
            );
            assert_eq!(
                resolved.max_blend.to_bits(),
                preset.max_blend.to_bits(),
                "{strength:?} max_blend bits"
            );
        }

        for strength in StabilizeStrength::ALL {
            let preset = strength.preset();
            let resolved: Vec<_> = StabilizeSmoothing::ALL
                .into_iter()
                .map(|smoothing| preset.resolve(smoothing))
                .collect();

            for pair in resolved.windows(2) {
                assert!(
                    pair[0].th_mad < pair[1].th_mad,
                    "{strength:?} th_mad not strictly increasing"
                );
                assert_eq!(
                    pair[0].max_blend.to_bits(),
                    pair[1].max_blend.to_bits(),
                    "{strength:?} max_blend must be invariant across smoothing"
                );
            }

            let max_resolved = resolved[StabilizeSmoothing::MAX as usize];
            assert!(
                (max_resolved.th_mad - preset.th_mad * 1.80).abs() < 1e-6,
                "{strength:?} th_mad at smoothing=10: got {}, want {}",
                max_resolved.th_mad,
                preset.th_mad * 1.80
            );
            assert!(
                max_resolved.th_mad <= 756.0 / 16_320.0 + 1e-6,
                "{strength:?} th_mad at smoothing=10 must stay <= 756/16320"
            );
        }
    }

    #[test]
    fn resolve_with_sigma_is_bit_exact_at_or_below_floor_and_non_finite() {
        let floor_or_non_finite = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -1.0_f32,
            0.0_f32,
            1.0 / 255.0,
            2.0 / 255.0,
        ];

        for strength in StabilizeStrength::ALL {
            let preset = strength.preset();
            for smoothing in StabilizeSmoothing::ALL {
                let baseline = preset.resolve(smoothing);
                for scene_sigma in floor_or_non_finite {
                    let resolved = preset.resolve_with_sigma(smoothing, scene_sigma);
                    assert_eq!(
                        resolved.th_mad.to_bits(),
                        baseline.th_mad.to_bits(),
                        "{strength:?} smoothing={smoothing:?} sigma={scene_sigma} th_mad bits"
                    );
                    assert_eq!(
                        resolved.max_blend.to_bits(),
                        baseline.max_blend.to_bits(),
                        "{strength:?} smoothing={smoothing:?} sigma={scene_sigma} max_blend bits"
                    );
                }
            }
        }
    }

    #[test]
    fn resolve_with_sigma_is_strictly_monotonic_across_all_strengths_and_smoothings() {
        let sigma_codes = [0.0_f32, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 25.0, 255.0];

        for codes in sigma_codes {
            let scene_sigma = codes / 255.0;

            for smoothing in StabilizeSmoothing::ALL {
                let across_strength: Vec<_> = StabilizeStrength::ALL
                    .into_iter()
                    .map(|strength| strength.preset().resolve_with_sigma(smoothing, scene_sigma))
                    .collect();

                for pair in across_strength.windows(2) {
                    assert!(
                        pair[0].th_mad < pair[1].th_mad,
                        "sigma={codes}/255 smoothing={smoothing:?} th_mad not strictly increasing across strength: {} >= {}",
                        pair[0].th_mad,
                        pair[1].th_mad
                    );
                }
            }

            for strength in StabilizeStrength::ALL {
                let preset = strength.preset();
                let across_smoothing: Vec<_> = StabilizeSmoothing::ALL
                    .into_iter()
                    .map(|smoothing| preset.resolve_with_sigma(smoothing, scene_sigma))
                    .collect();

                for pair in across_smoothing.windows(2) {
                    assert!(
                        pair[0].th_mad < pair[1].th_mad,
                        "sigma={codes}/255 {strength:?} th_mad not strictly increasing across smoothing: {} >= {}",
                        pair[0].th_mad,
                        pair[1].th_mad
                    );
                    assert_eq!(
                        pair[0].max_blend.to_bits(),
                        pair[1].max_blend.to_bits(),
                        "sigma={codes}/255 {strength:?} max_blend must be invariant across smoothing"
                    );
                }
            }
        }

        for strength in StabilizeStrength::ALL {
            let preset = strength.preset();
            for smoothing in StabilizeSmoothing::ALL {
                let at_cap = preset.resolve_with_sigma(smoothing, 14.0 / 255.0);
                let at_max = preset.resolve_with_sigma(smoothing, 255.0 / 255.0);
                assert_eq!(
                    at_cap.th_mad.to_bits(),
                    at_max.th_mad.to_bits(),
                    "{strength:?} smoothing={smoothing:?} must saturate at 14/255"
                );
            }
        }

        let medium_sigma8 = StabilizeStrength::MEDIUM
            .preset()
            .resolve_with_sigma(StabilizeSmoothing::OFF, 8.0 / 255.0);
        let medium_sigma12 = StabilizeStrength::MEDIUM
            .preset()
            .resolve_with_sigma(StabilizeSmoothing::OFF, 12.0 / 255.0);
        assert!(
            (4.8 / 255.0..=7.2 / 255.0).contains(&medium_sigma8.th_mad),
            "MEDIUM sigma=8/255 th_mad out of range: {}",
            medium_sigma8.th_mad * 255.0
        );
        assert!(
            (4.8 / 255.0..=7.2 / 255.0).contains(&medium_sigma12.th_mad),
            "MEDIUM sigma=12/255 th_mad out of range: {}",
            medium_sigma12.th_mad * 255.0
        );

        let vh_saturated = StabilizeStrength::VERY_HIGH
            .preset()
            .resolve_with_sigma(StabilizeSmoothing::VERY_HIGH, 255.0 / 255.0);
        assert!(
            vh_saturated.th_mad <= 15.0 / 255.0,
            "VERY_HIGH + VERY_HIGH saturated th_mad must stay <= 15/255: got {}",
            vh_saturated.th_mad * 255.0
        );
    }
}
