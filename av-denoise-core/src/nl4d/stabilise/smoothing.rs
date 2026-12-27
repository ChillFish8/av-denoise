use std::fmt;
use std::str::FromStr;

use super::StabilizeStrength;
use crate::error::Error;

/// Smoothing level (`0..=10`) relaxing Flow-FIR detail protection toward confidence-weighted
/// temporal averaging.
///
/// `0` preserves sharp Flow-FIR detail protection identically to the default. Higher values
/// progressively trade modest sub-pixel softness for deeper residual-grain cleanup on moving
/// textured regions while keeping cut, occlusion, flash, parallax, and moving-edge protection
/// intact.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StabilizeSmoothing(u8);

impl StabilizeSmoothing {
    /// Minimum valid smoothing level (`0`, disabled / sharp Flow-FIR).
    pub const MIN: u8 = 0;

    /// Maximum valid smoothing level (`10`, full confidence-weighted relaxation).
    pub const MAX: u8 = 10;

    /// Disabled smoothing (`0`, default sharp Flow-FIR).
    pub const OFF: Self = Self(0);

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

    /// All eleven smoothing levels in ascending order (`0..=10`).
    pub const ALL: [Self; 11] = [
        Self(0),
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

    /// Creates a [StabilizeSmoothing] from a `0..=10` level, returning `None` if out of range.
    pub const fn from_level(level: u8) -> Option<Self> {
        if level <= Self::MAX {
            Some(Self(level))
        } else {
            None
        }
    }

    /// Creates a [StabilizeSmoothing] from a `0..=10` level.
    pub fn new(level: u8) -> Result<Self, Error> {
        Self::from_level(level).ok_or_else(|| {
            Error::InvalidOptions(format!(
                "stabilize_smoothing must be an integer in 0..=10 (got {level})"
            ))
        })
    }

    /// Returns the numeric smoothing level in `0..=10`.
    pub const fn level(self) -> u8 {
        self.0
    }

    /// Returns `true` when smoothing is above the sharp default (`level > 0`).
    pub const fn is_enabled(self) -> bool {
        self.0 > 0
    }

    /// Returns the normalized interpolation factor in `0.0..=1.0`.
    pub fn factor(self) -> f32 {
        f32::from(self.0) / f32::from(Self::MAX)
    }
}

impl TryFrom<u8> for StabilizeSmoothing {
    type Error = Error;

    fn try_from(level: u8) -> Result<Self, Self::Error> {
        Self::new(level)
    }
}

impl TryFrom<i64> for StabilizeSmoothing {
    type Error = Error;

    fn try_from(level: i64) -> Result<Self, Self::Error> {
        u8::try_from(level)
            .ok()
            .and_then(Self::from_level)
            .ok_or_else(|| {
                Error::InvalidOptions(format!(
                    "stabilize_smoothing must be an integer in 0..=10 (got {level})"
                ))
            })
    }
}

impl From<StabilizeSmoothing> for u8 {
    fn from(smoothing: StabilizeSmoothing) -> Self {
        smoothing.level()
    }
}

impl fmt::Display for StabilizeSmoothing {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

fn parse_smoothing_token(raw: &str) -> Option<StabilizeSmoothing> {
    match raw.to_ascii_lowercase().as_str() {
        "0" | "off" => Some(StabilizeSmoothing::OFF),
        "1" => Some(StabilizeSmoothing(1)),
        "2" | "verylow" => Some(StabilizeSmoothing::VERY_LOW),
        "3" => Some(StabilizeSmoothing(3)),
        "4" | "low" => Some(StabilizeSmoothing::LOW),
        "5" => Some(StabilizeSmoothing(5)),
        "6" | "medium" => Some(StabilizeSmoothing::MEDIUM),
        "7" => Some(StabilizeSmoothing(7)),
        "8" | "high" => Some(StabilizeSmoothing::HIGH),
        "9" => Some(StabilizeSmoothing(9)),
        "10" | "veryhigh" => Some(StabilizeSmoothing::VERY_HIGH),
        _ => None,
    }
}

/// Parses a stabilization smoothing string into a [StabilizeSmoothing] in `0..=10`.
///
/// Accepts `off`, canonical integers `"0"` through `"10"`, or one of `verylow`, `low`, `medium`,
/// `high`, `veryhigh` (case-insensitive).
pub fn parse_stabilize_smoothing(raw: &str) -> Result<StabilizeSmoothing, Error> {
    parse_smoothing_token(raw).ok_or_else(|| {
        Error::InvalidOptions(format!(
            "unknown stabilize_smoothing '{raw}', expected off, an integer in 0..=10, or one of verylow, low, medium, high, veryhigh"
        ))
    })
}

impl FromStr for StabilizeSmoothing {
    type Err = Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        parse_stabilize_smoothing(raw)
    }
}

/// Validates that `stabilize_smoothing` is not enabled when stabilization is disabled, returning
/// a bare error message without the `"invalid options, "` prefix.
pub(crate) fn validate_stabilize_options_msg(
    stabilize: Option<StabilizeStrength>,
    smoothing: StabilizeSmoothing,
) -> Result<(), String> {
    if stabilize.is_none() && smoothing.is_enabled() {
        return Err("stabilize_smoothing requires stabilize_strength to be enabled".to_string());
    }

    Ok(())
}

/// Validates that `stabilize_smoothing` is not enabled when stabilization is disabled.
pub fn validate_stabilize_options(
    stabilize: Option<StabilizeStrength>,
    smoothing: StabilizeSmoothing,
) -> Result<(), Error> {
    validate_stabilize_options_msg(stabilize, smoothing).map_err(Error::InvalidOptions)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;

    #[test]
    fn default_and_constants_match_bounds() {
        assert_eq!(StabilizeSmoothing::default(), StabilizeSmoothing::OFF);
        assert_eq!(StabilizeSmoothing::OFF.level(), 0);
        assert_eq!(
            StabilizeSmoothing::VERY_LOW,
            StabilizeSmoothing::new(2).expect("level 2")
        );
        assert_eq!(
            StabilizeSmoothing::LOW,
            StabilizeSmoothing::new(4).expect("level 4")
        );
        assert_eq!(
            StabilizeSmoothing::MEDIUM,
            StabilizeSmoothing::new(6).expect("level 6")
        );
        assert_eq!(
            StabilizeSmoothing::HIGH,
            StabilizeSmoothing::new(8).expect("level 8")
        );
        assert_eq!(
            StabilizeSmoothing::VERY_HIGH,
            StabilizeSmoothing::new(10).expect("level 10")
        );
        assert!(!StabilizeSmoothing::OFF.is_enabled());
        assert_eq!(StabilizeSmoothing::OFF.factor(), 0.0);
        assert_eq!(StabilizeSmoothing::ALL.len(), 11);

        for (index, smoothing) in StabilizeSmoothing::ALL.into_iter().enumerate() {
            assert_eq!(smoothing.level(), index as u8);
            assert_eq!(smoothing.is_enabled(), index > 0);
        }

        for pair in StabilizeSmoothing::ALL.windows(2) {
            assert!(pair[0] < pair[1], "{:?} must be < {:?}", pair[0], pair[1]);
        }

        assert_eq!(StabilizeSmoothing::new(5).expect("level 5").factor(), 0.5_f32);
        assert_eq!(StabilizeSmoothing::new(10).expect("level 10").factor(), 1.0_f32);
    }

    #[test]
    fn constructors_and_conversions_validate_bounds() {
        for level in StabilizeSmoothing::MIN..=StabilizeSmoothing::MAX {
            let from_level = StabilizeSmoothing::from_level(level).expect("valid u8");
            let from_new = StabilizeSmoothing::new(level).expect("valid new");
            let from_u8 = StabilizeSmoothing::try_from(level).expect("valid try_from u8");
            let from_i64 = StabilizeSmoothing::try_from(i64::from(level)).expect("valid try_from i64");

            assert_eq!(from_level, from_new);
            assert_eq!(from_new, from_u8);
            assert_eq!(from_new, from_i64);
            assert_eq!(from_new.level(), level);
            assert_eq!(u8::from(from_new), level);

            let rendered = from_new.to_string();
            assert_eq!(rendered, level.to_string());
            assert_eq!(
                StabilizeSmoothing::from_str(&rendered).expect("FromStr roundtrip"),
                from_new
            );
            assert_eq!(
                parse_stabilize_smoothing(&rendered).expect("parse roundtrip"),
                from_new
            );
        }

        for bad in [11_u8, 255] {
            assert_eq!(StabilizeSmoothing::from_level(bad), None, "u8 level {bad}");

            for result in [StabilizeSmoothing::new(bad), StabilizeSmoothing::try_from(bad)] {
                let Err(Error::InvalidOptions(msg)) = result else {
                    panic!("u8 level {bad} should return Error::InvalidOptions");
                };
                assert!(msg.contains("stabilize_smoothing"), "msg={msg}");
                assert!(msg.contains(&bad.to_string()), "msg={msg}");
                assert!(msg.contains("0..=10"), "msg={msg}");
                assert!(
                    !msg.to_ascii_lowercase().contains("invalid"),
                    "Error::InvalidOptions message must not duplicate 'invalid': {msg}"
                );
            }
        }

        for bad in [-1_i64, 11, 999, i64::MIN, i64::MAX] {
            let Err(Error::InvalidOptions(msg)) = StabilizeSmoothing::try_from(bad) else {
                panic!("i64 level {bad} should return Error::InvalidOptions");
            };
            assert!(msg.contains("stabilize_smoothing"), "msg={msg}");
            assert!(msg.contains(&bad.to_string()), "msg={msg}");
            assert!(msg.contains("0..=10"), "msg={msg}");
            assert!(
                !msg.to_ascii_lowercase().contains("invalid"),
                "Error::InvalidOptions message must not duplicate 'invalid': {msg}"
            );
        }
    }

    #[test]
    fn parse_stabilize_smoothing_handles_aliases_case_insensitively() {
        let aliases = [
            ("off", StabilizeSmoothing::OFF, 0_u8),
            ("OFF", StabilizeSmoothing::OFF, 0),
            ("Off", StabilizeSmoothing::OFF, 0),
            ("verylow", StabilizeSmoothing::VERY_LOW, 2),
            ("VeryLow", StabilizeSmoothing::VERY_LOW, 2),
            ("low", StabilizeSmoothing::LOW, 4),
            ("LOW", StabilizeSmoothing::LOW, 4),
            ("medium", StabilizeSmoothing::MEDIUM, 6),
            ("Medium", StabilizeSmoothing::MEDIUM, 6),
            ("high", StabilizeSmoothing::HIGH, 8),
            ("HIGH", StabilizeSmoothing::HIGH, 8),
            ("veryhigh", StabilizeSmoothing::VERY_HIGH, 10),
            ("VeRyHiGh", StabilizeSmoothing::VERY_HIGH, 10),
        ];

        for (raw, expected, level) in aliases {
            assert_eq!(
                parse_stabilize_smoothing(raw).expect("alias"),
                expected,
                "parse_stabilize_smoothing({raw:?})"
            );
            assert_eq!(
                StabilizeSmoothing::from_str(raw).expect("FromStr alias"),
                expected,
                "FromStr({raw:?})"
            );
            assert_eq!(expected.level(), level);
        }
    }

    #[test]
    fn parse_stabilize_smoothing_rejects_non_canonical_and_out_of_range_tokens() {
        let invalid = [
            "-1", "+5", "05", "5.0", "5.5", "11", "999", "", "   ", " 5 ", "extreme", "very_low", "very-low",
        ];

        for raw in invalid {
            for result in [parse_stabilize_smoothing(raw), StabilizeSmoothing::from_str(raw)] {
                let Err(Error::InvalidOptions(msg)) = result else {
                    panic!("token {raw:?} should return Error::InvalidOptions");
                };
                assert!(msg.contains("stabilize_smoothing"), "raw={raw:?} msg={msg}");
                assert!(msg.contains(raw), "raw={raw:?} msg={msg}");
                assert!(msg.contains("off"), "raw={raw:?} msg={msg}");
                assert!(msg.contains("0..=10"), "raw={raw:?} msg={msg}");
                for alias in ["verylow", "low", "medium", "high", "veryhigh"] {
                    assert!(msg.contains(alias), "raw={raw:?} missing {alias} in {msg}");
                }
                assert!(
                    !msg.to_ascii_lowercase().contains("invalid"),
                    "raw={raw:?} must not duplicate 'invalid': {msg}"
                );
            }
        }
    }

    #[test]
    fn validate_stabilize_options_allows_zero_and_rejects_nonzero_without_strength() {
        assert!(validate_stabilize_options(None, StabilizeSmoothing::OFF).is_ok());

        for strength in StabilizeStrength::ALL {
            for smoothing in StabilizeSmoothing::ALL {
                assert!(
                    validate_stabilize_options(Some(strength), smoothing).is_ok(),
                    "strength={strength:?} smoothing={smoothing:?} should be valid"
                );
            }
        }

        for level in 1..=10_u8 {
            let smoothing = StabilizeSmoothing::new(level).expect("valid level");
            let Err(Error::InvalidOptions(msg)) = validate_stabilize_options(None, smoothing) else {
                panic!("level={level} without strength should return Error::InvalidOptions");
            };
            assert!(
                msg.contains("stabilize_smoothing") && msg.contains("stabilize_strength"),
                "level={level} msg={msg}"
            );
            assert!(
                !msg.to_ascii_lowercase().contains("invalid"),
                "level={level} must not duplicate 'invalid': {msg}"
            );
        }
    }
}
