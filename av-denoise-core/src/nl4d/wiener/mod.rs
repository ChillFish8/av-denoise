#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "wired into PostPipeline and Nl4dDenoiser in Task 2")
)]
pub(crate) mod fields;
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "wired into PostPipeline and Nl4dDenoiser in Task 2")
)]
pub(crate) mod kernels;
#[cfg(any(test, feature = "vulkan", feature = "metal"))]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "wired into PostPipeline and Nl4dDenoiser in Task 2")
)]
mod preset;
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "wired into PostPipeline and Nl4dDenoiser in Task 2")
)]
mod state;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) mod tests;

use std::fmt;
use std::str::FromStr;

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg_attr(
    not(test),
    expect(unused_imports, reason = "wired into PostPipeline and Nl4dDenoiser in Task 2")
)]
pub(crate) use self::fields::{SavedFieldRing, saved_field_ring_buffer_sizes};
#[cfg(any(test, feature = "vulkan", feature = "metal"))]
pub(crate) use self::preset::WienerPreset;
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg_attr(
    not(test),
    expect(unused_imports, reason = "wired into PostPipeline and Nl4dDenoiser in Task 2")
)]
pub(crate) use self::state::{WienerStage, wiener_buffer_sizes};
use crate::error::Error;

/// Strength level (`1..=10`) for post-denoising frequency-domain residual Wiener filtering.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WienerStrength(u8);

impl WienerStrength {
    /// Minimum valid Wiener strength level (`1`).
    pub const MIN: u8 = 1;

    /// Maximum valid Wiener strength level (`10`).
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

    /// All ten Wiener strength levels in ascending order (`1..=10`).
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

    /// Creates a [WienerStrength] from a `1..=10` level, returning `None` if out of range.
    pub const fn from_level(level: u8) -> Option<Self> {
        if level >= Self::MIN && level <= Self::MAX {
            Some(Self(level))
        } else {
            None
        }
    }

    /// Creates a [WienerStrength] from a `1..=10` level.
    pub fn new(level: u8) -> Result<Self, Error> {
        Self::from_level(level).ok_or_else(|| {
            Error::InvalidOptions(format!(
                "wiener_strength must be an integer in 1..=10 (got {level})"
            ))
        })
    }

    /// Returns the numeric Wiener strength level in `1..=10`.
    pub const fn level(self) -> u8 {
        self.0
    }
}

impl TryFrom<u8> for WienerStrength {
    type Error = Error;

    fn try_from(level: u8) -> Result<Self, Self::Error> {
        Self::new(level)
    }
}

impl From<WienerStrength> for u8 {
    fn from(strength: WienerStrength) -> Self {
        strength.level()
    }
}

impl fmt::Display for WienerStrength {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

fn parse_strength_token(raw: &str) -> Option<WienerStrength> {
    match raw.to_ascii_lowercase().as_str() {
        "1" => Some(WienerStrength(1)),
        "2" | "verylow" => Some(WienerStrength::VERY_LOW),
        "3" => Some(WienerStrength(3)),
        "4" | "low" => Some(WienerStrength::LOW),
        "5" => Some(WienerStrength(5)),
        "6" | "medium" => Some(WienerStrength::MEDIUM),
        "7" => Some(WienerStrength(7)),
        "8" | "high" => Some(WienerStrength::HIGH),
        "9" => Some(WienerStrength(9)),
        "10" | "veryhigh" => Some(WienerStrength::VERY_HIGH),
        _ => None,
    }
}

impl FromStr for WienerStrength {
    type Err = Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        parse_strength_token(raw).ok_or_else(|| {
            Error::InvalidOptions(format!(
                "unknown wiener_strength '{raw}', expected an integer in 1..=10 or one of verylow, low, medium, high, veryhigh"
            ))
        })
    }
}

/// Parses a Wiener strength string into `None` (`off`) or a [WienerStrength] in `1..=10`.
///
/// Accepts `off`, an integer `1..=10`, or one of `verylow`, `low`, `medium`, `high`, `veryhigh`
/// (case-insensitive).
pub fn parse_wiener_strength(raw: &str) -> Result<Option<WienerStrength>, Error> {
    if raw.eq_ignore_ascii_case("off") {
        return Ok(None);
    }

    if let Some(strength) = parse_strength_token(raw) {
        return Ok(Some(strength));
    }

    Err(Error::InvalidOptions(format!(
        "unknown wiener_strength '{raw}', expected off, an integer in 1..=10, or one of verylow, low, medium, high, veryhigh"
    )))
}

#[cfg(test)]
mod preset_tests {
    use std::str::FromStr;

    use super::*;

    #[test]
    fn wiener_presets_match_spec_table() {
        let expected = [
            (
                WienerStrength::ALL[0],
                75.0_f32 / 16_320.0,
                48.0_f32 / 16_320.0,
                0.30_f32,
            ),
            (
                WienerStrength::ALL[1],
                106.25_f32 / 16_320.0,
                68.0_f32 / 16_320.0,
                0.40_f32,
            ),
            (
                WienerStrength::ALL[2],
                137.5_f32 / 16_320.0,
                88.0_f32 / 16_320.0,
                0.50_f32,
            ),
            (
                WienerStrength::ALL[3],
                175.0_f32 / 16_320.0,
                112.0_f32 / 16_320.0,
                0.60_f32,
            ),
            (
                WienerStrength::ALL[4],
                212.5_f32 / 16_320.0,
                136.0_f32 / 16_320.0,
                0.70_f32,
            ),
            (
                WienerStrength::ALL[5],
                250.0_f32 / 16_320.0,
                160.0_f32 / 16_320.0,
                0.78_f32,
            ),
            (
                WienerStrength::ALL[6],
                306.25_f32 / 16_320.0,
                196.0_f32 / 16_320.0,
                0.84_f32,
            ),
            (
                WienerStrength::ALL[7],
                368.75_f32 / 16_320.0,
                236.0_f32 / 16_320.0,
                0.90_f32,
            ),
            (
                WienerStrength::ALL[8],
                443.75_f32 / 16_320.0,
                284.0_f32 / 16_320.0,
                0.95_f32,
            ),
            (
                WienerStrength::ALL[9],
                525.0_f32 / 16_320.0,
                336.0_f32 / 16_320.0,
                1.00_f32,
            ),
        ];

        let mut prev_th_gate = 0.0_f32;
        let mut prev_sigma_ac = 0.0_f32;
        let mut prev_ac_damp = 0.0_f32;

        for (strength, th_gate, sigma_ac, ac_damp) in expected {
            let preset = strength.preset();
            assert_eq!(preset.th_gate, th_gate, "{strength:?} th_gate");
            assert_eq!(preset.sigma_ac, sigma_ac, "{strength:?} sigma_ac");
            assert_eq!(preset.ac_damp, ac_damp, "{strength:?} ac_damp");

            assert!(preset.th_gate > prev_th_gate, "{strength:?} th_gate monotonic");
            assert!(preset.sigma_ac > prev_sigma_ac, "{strength:?} sigma_ac monotonic");
            assert!(preset.ac_damp > prev_ac_damp, "{strength:?} ac_damp monotonic");

            prev_th_gate = preset.th_gate;
            prev_sigma_ac = preset.sigma_ac;
            prev_ac_damp = preset.ac_damp;
        }
    }

    #[test]
    fn named_aliases_match_numeric_levels() {
        assert_eq!(WienerStrength::VERY_LOW, WienerStrength::new(2).expect("level 2"));
        assert_eq!(WienerStrength::LOW, WienerStrength::new(4).expect("level 4"));
        assert_eq!(WienerStrength::MEDIUM, WienerStrength::new(6).expect("level 6"));
        assert_eq!(WienerStrength::HIGH, WienerStrength::new(8).expect("level 8"));
        assert_eq!(
            WienerStrength::VERY_HIGH,
            WienerStrength::new(10).expect("level 10")
        );
        assert_eq!(WienerStrength::ALL.len(), 10);

        for pair in WienerStrength::ALL.windows(2) {
            assert!(pair[0] < pair[1], "{:?} must be < {:?}", pair[0], pair[1]);
        }
    }

    #[test]
    fn from_level_and_new_validate_bounds() {
        for level in WienerStrength::MIN..=WienerStrength::MAX {
            let from_level = WienerStrength::from_level(level).expect("valid level");
            let from_new = WienerStrength::new(level).expect("valid level");
            let from_try = WienerStrength::try_from(level).expect("valid level");

            assert_eq!(from_level, from_new);
            assert_eq!(from_new, from_try);
            assert_eq!(from_new.level(), level);
            assert_eq!(u8::from(from_new), level);

            let rendered = from_new.to_string();
            assert_eq!(rendered, level.to_string());
            assert_eq!(
                WienerStrength::from_str(&rendered).expect("roundtrip FromStr"),
                from_new
            );
        }

        for bad in [0_u8, 11, 255] {
            assert_eq!(WienerStrength::from_level(bad), None, "level {bad}");

            for result in [WienerStrength::new(bad), WienerStrength::try_from(bad)] {
                let Err(Error::InvalidOptions(msg)) = result else {
                    panic!("level {bad} should return Error::InvalidOptions");
                };
                assert!(msg.contains("wiener_strength"), "msg={msg}");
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
    fn parse_wiener_strength_handles_off_numbers_aliases_and_rejects_bad_inputs() {
        assert_eq!(parse_wiener_strength("off").expect("off"), None);
        assert_eq!(parse_wiener_strength("OFF").expect("OFF"), None);

        for level in WienerStrength::MIN..=WienerStrength::MAX {
            let text = level.to_string();
            let parsed = parse_wiener_strength(&text).expect("numeric level");
            assert_eq!(parsed, Some(WienerStrength::new(level).expect("valid level")));
        }

        let aliases = [
            ("verylow", WienerStrength::VERY_LOW, 2),
            ("VeryLow", WienerStrength::VERY_LOW, 2),
            ("low", WienerStrength::LOW, 4),
            ("LOW", WienerStrength::LOW, 4),
            ("medium", WienerStrength::MEDIUM, 6),
            ("Medium", WienerStrength::MEDIUM, 6),
            ("high", WienerStrength::HIGH, 8),
            ("HIGH", WienerStrength::HIGH, 8),
            ("veryhigh", WienerStrength::VERY_HIGH, 10),
            ("VeRyHiGh", WienerStrength::VERY_HIGH, 10),
        ];

        for (raw, expected, level) in aliases {
            assert_eq!(
                parse_wiener_strength(raw).expect("alias"),
                Some(expected),
                "parse_wiener_strength({raw:?})"
            );
            assert_eq!(
                WienerStrength::from_str(raw).expect("FromStr alias"),
                expected,
                "FromStr({raw:?})"
            );
            assert_eq!(expected.level(), level);
        }

        let rejected = [
            "0",
            "11",
            "999",
            "-1",
            "+5",
            "05",
            "5.0",
            "5.5",
            "",
            "   ",
            " 6 ",
            "extreme",
            "very_low",
            "very-low",
            "very-high",
            "very_high",
        ];

        for raw in rejected {
            let Err(Error::InvalidOptions(msg)) = parse_wiener_strength(raw) else {
                panic!("parse_wiener_strength({raw:?}) should return Error::InvalidOptions");
            };
            assert!(msg.contains("wiener_strength"), "raw={raw:?} msg={msg}");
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
            matches!(WienerStrength::from_str("off"), Err(Error::InvalidOptions(_))),
            "FromStr must reject 'off'"
        );
    }
}
