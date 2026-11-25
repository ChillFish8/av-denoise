use super::colour_fit::{
    EIGHT_BIT,
    FitBlock,
    FitRun,
    PER_BRIGHTNESS,
    cell_scene,
    flat_curve,
    populated_cells,
};
use crate::noise::derived::DerivedValues;

/// The frame sigma and scales the luma gains normalise by.
#[derive(Debug, Clone, Copy)]
pub(super) struct SigmaScene {
    /// The frame sigma without its scale, on the 8-bit scale.
    pub(super) sigma_codes: f32,
    /// The user's sigma scale, which the derived sigma already includes.
    pub(super) sigma_scale: f32,
    /// The factor from a normalised residual to the 8-bit scale.
    pub(super) grain_scale: f32,
}

impl Default for SigmaScene {
    fn default() -> Self {
        Self {
            sigma_codes: 2.0,
            sigma_scale: 1.0,
            grain_scale: EIGHT_BIT,
        }
    }
}

impl SigmaScene {
    /// The luma normaliser in codes, as the fit computes it.
    pub(super) fn normaliser_codes(&self, derived: &DerivedValues) -> f32 {
        let unscaled = derived.sigma[0] / derived.sigma_scale.max(1.0e-6);

        unscaled * self.grain_scale
    }

    /// The derived values the fold writes for this sigma.
    pub(super) fn derived(&self, curve_valid: bool) -> DerivedValues {
        let normalised = self.sigma_codes / self.grain_scale;

        DerivedValues {
            sigma: [normalised * self.sigma_scale; 2],
            sigma_scale: self.sigma_scale,
            curve_valid,
            ..DerivedValues::default()
        }
    }
}

/// Neutral blocks carry 0.15 codes of grain and coloured blocks 0.55, with 0.45 codes of frame
/// sigma.
fn dark_neutral_scene() -> Vec<FitBlock> {
    cell_scene(
        220,
        83,
        2..14,
        |_, cb, cr| {
            if cb.hypot(cr) < 8.0 { 0.075 } else { 0.275 }
        },
    )
}

/// The log gains of the coloured cells that hold blocks.
fn coloured_log_gains(run: &FitRun) -> Vec<f32> {
    let window = run.window();
    let gains = run.gains();

    populated_cells(&window, 0)
        .into_iter()
        .filter(|cell| cell % PER_BRIGHTNESS != 0)
        .map(|cell| gains[cell])
        .collect()
}

#[test]
fn luma_gains_follow_grain_over_sigma_not_the_neutral_blocks() {
    let scene = dark_neutral_scene();
    let calibration = SigmaScene {
        sigma_codes: 0.45,
        ..SigmaScene::default()
    };
    let run = FitRun::calibrated(1, true, &scene, flat_curve(), true, calibration);
    let log_gains = coloured_log_gains(&run);
    assert!(
        log_gains.len() >= 100,
        "the scene populates {} coloured cells",
        log_gains.len()
    );

    let expected = 0.55 / 0.45;
    for log_gain in log_gains {
        let gain = f64::from(log_gain).exp();
        let error = (gain / expected - 1.0).abs();
        assert!(
            error <= 0.1,
            "a coloured cell has gain {gain}, expected {expected}"
        );
    }
}

#[test]
fn sigma_scale_does_not_cancel_in_the_luma_gains() {
    let scene = dark_neutral_scene();
    let unscaled = SigmaScene {
        sigma_codes: 0.45,
        ..SigmaScene::default()
    };
    let doubled = SigmaScene {
        sigma_codes: 0.45,
        sigma_scale: 2.0,
        ..SigmaScene::default()
    };
    let unscaled_run = FitRun::calibrated(1, true, &scene, flat_curve(), true, unscaled);
    let doubled_run = FitRun::calibrated(1, true, &scene, flat_curve(), true, doubled);
    let unscaled_gains = unscaled_run.gains();
    let doubled_gains = doubled_run.gains();

    for (cell, (&unscaled, &doubled)) in unscaled_gains.iter().zip(&doubled_gains).enumerate() {
        let gap = (unscaled - doubled).abs();
        assert!(
            gap <= 1.0e-4,
            "cell {cell} gains {unscaled} and {doubled} differ with the scale"
        );
    }
}

#[test]
fn ten_bit_grain_normalises_like_eight_bit() {
    let scene = dark_neutral_scene();
    let eight_bit = SigmaScene {
        sigma_codes: 0.45,
        ..SigmaScene::default()
    };
    let ten_bit = SigmaScene {
        sigma_codes: 0.45,
        grain_scale: 1023.0 / 4.0,
        ..SigmaScene::default()
    };
    let eight_bit_run = FitRun::calibrated(1, true, &scene, flat_curve(), true, eight_bit);
    let ten_bit_run = FitRun::calibrated(1, true, &scene, flat_curve(), true, ten_bit);
    let eight_bit_gains = eight_bit_run.gains();
    let ten_bit_gains = ten_bit_run.gains();

    for (cell, (&eight, &ten)) in eight_bit_gains.iter().zip(&ten_bit_gains).enumerate() {
        let gap = (eight - ten).abs();
        assert!(
            gap <= 1.0e-3,
            "cell {cell} gains {eight} and {ten} differ with the depth"
        );
    }
}

#[test]
fn a_zero_frame_sigma_leaves_the_luma_gains_at_one() {
    let scene = dark_neutral_scene();
    let no_sigma = SigmaScene {
        sigma_codes: 0.0,
        ..SigmaScene::default()
    };
    let run = FitRun::calibrated(1, true, &scene, flat_curve(), true, no_sigma);
    let gains = run.gains();

    for (cell, &log_gain) in gains.iter().enumerate() {
        assert_eq!(log_gain, 0.0, "cell {cell} has log gain {log_gain}");
    }
}
