use super::stabilise::validate_stabilize_options_msg;
use super::{StabilizeSmoothing, StabilizeStrength, WienerStrength};
use crate::collab::MAX_TEMPORAL_RADIUS;
use crate::options::{ChannelMode, HqParams};

/// The largest [Nl4dParams::kaiser_beta] worth accepting.
///
/// By 8 the end tap is under a fiftieth of the centre, so a patch's edge pixels contribute almost
/// nothing and the step-4 grid covers each pixel with a handful of centres rather than a blend.
/// Past that the window acts as a mask, and the smallest weights fall under what the fixed-point
/// accumulators resolve.
pub const MAX_KAISER_BETA: f32 = 8.0;

/// The motion field and confidence the last collaborative pass read, copied back to the host.
///
/// This exists for measurement tooling. It is not a stable interface.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
#[cfg(any(test, feature = "bench-api"))]
pub struct MotionSnapshot {
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub step: u32,
    pub blksize: u32,
    pub offsets: Vec<i32>,
    pub vectors: Vec<Vec<[i32; 2]>>,
    pub confidence: Vec<Vec<f32>>,
}

/// Tuning for the nl4d denoiser.
#[derive(Debug, Clone)]
pub struct Nl4dParams {
    /// Which channels of the frame the denoiser works on.
    pub channels: ChannelMode,
    /// Noise estimation and confidence parameters for the shared front end.
    pub hq: HqParams,
    /// How many frames on each side of the centre frame the temporal search reaches, in `1..=8`.
    pub temporal_radius: u32,
    /// Half-width of the spatial candidate window in the centre frame, in `1..=16`.
    pub spatial_radius: u32,
    /// Hard-threshold multiplier on the propagated coefficient sigma.
    ///
    /// Higher removes more noise and more fine detail. Defaults to 4.158, though luma and chroma
    /// want separately tuned values.
    pub lambda_ht: f32,
    /// The confidence floor below which a whole neighbour block is skipped, in `0.0..1.0`.
    ///
    /// A volume left short of frames by the skip makes its group filter from the centre frame
    /// alone.
    pub c_min: f32,
    /// The `beta` of the Kaiser window each filtered patch is tapered with as it is aggregated, in
    /// `0.0..=8.0`.
    ///
    /// A pixel is covered by many patches, each with its own threshold decision. Tapering each
    /// patch toward its edges blends those decisions instead of letting each reach its boundary at
    /// full strength. Defaults to 2.0, BM3D's own value, and `0.0` is uniform aggregation.
    pub kaiser_beta: f32,
    /// Raises the luma threshold per frequency band on frames whose grain is stronger than their
    /// neighbours'.
    ///
    /// It evens out grain that pulses from frame to frame. On by default.
    pub frame_spectrum: bool,
    /// Judges each transform coefficient together with its frequency neighbours instead of alone.
    ///
    /// Faint texture spreads over several neighbouring frequencies, so it survives where each
    /// coefficient alone would fall under the threshold. On by default.
    pub pooled_threshold: bool,
    /// Whether the denoiser keeps every grain measurement per frame for a grain data file.
    ///
    /// Off by default. A luma denoiser measures the grain table statistics, the strength and the
    /// persistence. A chroma denoiser measures each chroma plane's strength. Both keep each frame's
    /// noise reading and colour fit, and the report rows come from the luma denoiser. It never
    /// changes the output. Measured chunks stay on the GPU until drained, so callers drain after
    /// each flush.
    pub grain_data: bool,
    /// Whether grain data export runs temporal persistence measurement. Defaults to `true`.
    pub grain_persistence: bool,
    /// Post-denoising frequency-domain residual Wiener strength, or `None` when disabled.
    pub wiener: Option<WienerStrength>,
    /// Post-denoising temporal stabilization strength, or `None` when disabled.
    pub stabilize: Option<StabilizeStrength>,
    /// Smoothing level (`0..=10`) relaxing temporal stabilization thresholds when stabilization is enabled.
    pub stabilize_smoothing: StabilizeSmoothing,
    /// Enables optional downward-safe `32x32` Empirical-Bayes local refinement of the scene noise
    /// map to reduce denoising on verified clean CG overlays without ever raising sigma above the
    /// scene curve. Off by default.
    pub local_eb_map: bool,
}

impl Default for Nl4dParams {
    fn default() -> Self {
        Self {
            channels: ChannelMode::Luma,
            hq: HqParams::default(),
            temporal_radius: 2,
            spatial_radius: 9,
            lambda_ht: 4.158,
            c_min: 0.05,
            kaiser_beta: 2.0,
            frame_spectrum: true,
            pooled_threshold: true,
            grain_data: false,
            grain_persistence: true,
            wiener: None,
            stabilize: None,
            stabilize_smoothing: StabilizeSmoothing::OFF,
            local_eb_map: false,
        }
    }
}

impl Nl4dParams {
    /// Number of active post-NL4D temporal stages (`0`, `1`, or `2`).
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    pub(crate) fn post_stage_count(&self) -> u8 {
        u8::from(self.wiener.is_some()) + u8::from(self.stabilize.is_some())
    }

    /// Rejects a configuration that would fail to launch or fail the front end's checks on submit.
    pub fn validate(&self) -> Result<(), String> {
        let hq_valid = self.hq.validate();
        hq_valid.map_err(|error| error.to_string())?;

        if !(1..=MAX_TEMPORAL_RADIUS).contains(&self.temporal_radius) {
            let radius = self.temporal_radius;
            let message = format!("temporal_radius={radius} must be in 1..={MAX_TEMPORAL_RADIUS}");
            return Err(message);
        }

        if !(1..=16).contains(&self.spatial_radius) {
            let radius = self.spatial_radius;
            let message = format!("spatial_radius={radius} must be in 1..=16");
            return Err(message);
        }

        if !(self.lambda_ht.is_finite() && self.lambda_ht > 0.0) {
            let lambda_ht = self.lambda_ht;
            let message = format!("lambda_ht must be finite and greater than 0, got {lambda_ht}");
            return Err(message);
        }

        if !(self.c_min.is_finite() && self.c_min >= 0.0 && self.c_min < 1.0) {
            let c_min = self.c_min;
            let message = format!("c_min must be finite, at least 0 and below 1, got {c_min}");
            return Err(message);
        }

        if !(self.kaiser_beta.is_finite() && (0.0..=MAX_KAISER_BETA).contains(&self.kaiser_beta)) {
            let beta = self.kaiser_beta;
            let message = format!("kaiser_beta must be finite and in 0..={MAX_KAISER_BETA}, got {beta}");
            return Err(message);
        }

        validate_stabilize_options_msg(self.stabilize, self.stabilize_smoothing)?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_accepts_default() {
        let params = Nl4dParams::default();
        assert!(params.validate().is_ok());
    }

    #[test]
    fn the_frame_spectrum_is_on_by_default() {
        let params = Nl4dParams::default();
        assert!(params.frame_spectrum);
    }

    #[test]
    fn pooled_threshold_is_on_by_default() {
        let params = Nl4dParams::default();
        assert!(params.pooled_threshold);
    }

    #[test]
    fn validate_rejects_invalid_hq() {
        let params = Nl4dParams {
            hq: HqParams::with_sigma(0.0),
            ..Nl4dParams::default()
        };
        let error = params.validate().expect_err("expected rejection");
        assert!(
            error.contains("sigma_override"),
            "error should name sigma_override, got {error}"
        );
    }

    #[test]
    fn validate_rejects_temporal_radius_out_of_range() {
        for bad in [0u32, 9] {
            let params = Nl4dParams {
                temporal_radius: bad,
                ..Nl4dParams::default()
            };
            assert!(
                params.validate().is_err(),
                "temporal_radius={bad} should be rejected"
            );
        }
    }

    #[test]
    fn validate_rejects_spatial_radius_out_of_range() {
        for bad in [0u32, 17] {
            let params = Nl4dParams {
                spatial_radius: bad,
                ..Nl4dParams::default()
            };
            assert!(
                params.validate().is_err(),
                "spatial_radius={bad} should be rejected"
            );
        }
    }

    #[test]
    fn validate_rejects_non_positive_lambda_ht() {
        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let params = Nl4dParams {
                lambda_ht: bad,
                ..Nl4dParams::default()
            };
            assert!(params.validate().is_err(), "lambda_ht={bad} should be rejected");
        }
    }

    #[test]
    fn validate_rejects_c_min_out_of_range() {
        for bad in [-0.1f32, 1.0, f32::NAN] {
            let params = Nl4dParams {
                c_min: bad,
                ..Nl4dParams::default()
            };
            assert!(params.validate().is_err(), "c_min={bad} should be rejected");
        }
    }

    #[test]
    fn validate_accepts_smoothing_zero_without_stabilize_and_rejects_nonzero() {
        let defaults = Nl4dParams::default();
        assert_eq!(defaults.stabilize_smoothing, StabilizeSmoothing::OFF);
        assert!(defaults.validate().is_ok());

        let with_strength = Nl4dParams {
            stabilize: Some(StabilizeStrength::MEDIUM),
            stabilize_smoothing: StabilizeSmoothing::new(10).expect("level 10"),
            ..Nl4dParams::default()
        };
        assert!(with_strength.validate().is_ok());

        for level in 1..=10_u8 {
            let params = Nl4dParams {
                stabilize: None,
                stabilize_smoothing: StabilizeSmoothing::new(level).expect("valid smoothing"),
                ..Nl4dParams::default()
            };
            let error = params.validate().expect_err("expected smoothing rejection");
            assert!(
                error.contains("stabilize_smoothing") && error.contains("stabilize_strength"),
                "level={level} error={error}"
            );
            assert!(
                !error.to_ascii_lowercase().contains("invalid"),
                "level={level} validate must return bare message without 'invalid': {error}"
            );
        }
    }
}
