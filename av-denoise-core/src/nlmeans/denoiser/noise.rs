use cubecl::server::Handle;

use super::{NlmDenoiser, lookahead_frames};
use crate::collab::kernels::aggregate::weight_scale_with_g_max;
use crate::engine::EngineTiming;
use crate::engine::align::StorageAlign;
use crate::engine::timing::{DeviceTimed, DeviceTimer};
use crate::nlmeans::dispatch::pilot_h2_inv_norm;
use crate::nlmeans::params::{ChannelMode, NlmParams};
use crate::nlmeans::prefilter::PrefilterMode;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
use crate::noise::NoiseCurve;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
use crate::noise::NoiseSnapshot;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
use crate::noise::NoiseState;
use crate::noise::colour::{ColourFit, ColourGainInputs, ColourSource};
use crate::noise::scene::SceneReading;
use crate::noise::{
    DerivedCoefficients,
    DerivedValues,
    FoldSettings,
    NOISE_CHANNELS,
    NoiseConsumer,
    NoiseSettings,
    NoiseShape,
    ReadingHistory,
    ReadingSettings,
    WindowBounds,
};

/// The geometry the front's noise state measures.
///
/// `None` unless the noise is estimated automatically.
pub(super) fn measured_noise_shape(
    params: &NlmParams,
    width: u32,
    height: u32,
    align: StorageAlign,
) -> Option<NoiseShape> {
    if !measures_noise(params) {
        return None;
    }

    let shape = noise_shape(params, width, height, align);
    Some(shape)
}

/// Whether the front measures the noise, which it does unless HQ is off or the sigma is pinned.
pub(super) fn measures_noise(params: &NlmParams) -> bool {
    params.hq.is_some_and(|hq| hq.sigma_override.is_none())
}

/// Whether a front built from `params` reads its luma sigma from a scene reading.
///
/// That needs a luma front that measures the noise along a motion pass.
pub(crate) fn reads_scene(params: &NlmParams) -> bool {
    let compensates = params.motion_compensation.is_active() && params.temporal_radius > 0;
    let luma = params.channels == ChannelMode::Luma;

    measures_noise(params) && compensates && luma
}

/// The geometry of the front's noise state, whether or not it measures the noise.
pub(super) fn noise_shape(params: &NlmParams, width: u32, height: u32, align: StorageAlign) -> NoiseShape {
    NoiseShape {
        width,
        height,
        channels: params.channels.count(),
        frames: lookahead_frames(params.temporal_radius),
        ring_radius: params.temporal_radius,
        // The temporal estimator needs a neighbour frame to take a difference against.
        temporal: params.temporal_radius >= 1,
        align,
    }
}

impl DeviceTimed for NlmDenoiser {
    fn device_timer(&mut self) -> &mut DeviceTimer {
        &mut self.device_timer
    }
}

impl NlmDenoiser {
    /// Device time this denoiser has spent.
    pub(crate) fn timing(&mut self) -> EngineTiming {
        let (device_time, device_samples) = self.device_timer.settle();

        EngineTiming {
            device_time,
            device_samples,
        }
    }

    pub(crate) fn sample_device_time(&mut self, every: u32) {
        let timing_method = self.client.properties().timing_method;
        self.device_timer.set_timing_method(timing_method);
        self.device_timer.set_every(every);
    }

    /// Applies `change` to the noise settings and refreshes the fixed derived values to match.
    fn change_noise_settings(&mut self, change: impl FnOnce(&mut NoiseSettings)) {
        let mut settings = self.noise.settings();
        change(&mut settings);
        self.noise.set_settings(settings);

        self.refresh_fixed_derived();
    }

    fn change_reading_settings(&mut self, change: impl FnOnce(&mut ReadingSettings)) {
        self.change_noise_settings(|settings| change(&mut settings.reading));
    }

    /// Sets what the consuming denoiser makes of the noise, before the first push.
    pub(crate) fn set_noise_consumer(&mut self, consumer: NoiseConsumer) {
        self.change_noise_settings(|settings| settings.fold.consumer = consumer);
    }

    /// Sets whether the noise state keeps the NLM offset tables of the search window, before the
    /// first push.
    pub(crate) fn set_offset_tables(&mut self, on: bool) {
        let radius = on.then_some(self.params.search_radius);
        self.change_noise_settings(|settings| settings.fold.offset_tables = radius);
    }

    pub(crate) fn set_luma_noise_fields(&mut self, on: bool) {
        self.change_reading_settings(|settings| settings.luma_fields = on);
    }

    /// Sets whether a luma noise state reads each frame's band rms and folds it into band factors,
    /// before the first push.
    pub(crate) fn set_frame_spectrum(&mut self, on: bool) {
        self.change_noise_settings(|settings| {
            settings.reading.frame_spectrum = on;
            settings.fold.spectrum = on;
        });
    }

    /// The current noise curve, read back from the GPU state.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn current_noise_curve(&self) -> Option<NoiseCurve> {
        let snapshot = self.gpu_snapshot_for_test();
        snapshot.curve.map(|(ratios, sigma_quarter_median)| NoiseCurve {
            ratios,
            sigma_quarter_median,
        })
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    fn gpu_snapshot_for_test(&self) -> NoiseSnapshot {
        self.noise.snapshot().expect("the GPU noise state reads back")
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn noise_settings_for_test(&self) -> NoiseSettings {
        self.noise.settings()
    }

    /// The noise state, `None` unless it measures the noise.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn measured_noise(&self) -> Option<&NoiseState> {
        let measured = self.noise.is_measured();
        measured.then_some(&self.noise)
    }

    /// Folds the window around the stream's first frame as it enters the ring, for the NLM pilot.
    ///
    /// The pilot runs on each frame entering the ring and reads the derived values, and the first
    /// frame enters before any pass folds an estimate. The window reaches the frames the
    /// look-ahead has read so far.
    ///
    /// It must run before `advance_ring` moves `frames_loaded`, which the first-frame check reads.
    pub(super) fn seed_noise_estimate_if_first_frame(&mut self) -> Result<(), anyhow::Error> {
        let runs_pilot = matches!(self.params.prefilter, PrefilterMode::NlmSpatial { .. });
        if !runs_pilot || self.frames_loaded != 0 || !self.noise.is_measured() {
            return Ok(());
        }

        let recorded = self.noise.stream_frame_count();
        let newest = recorded.saturating_sub(1);
        let first_frame = WindowBounds::around(0, newest);
        self.fold_noise_window(first_frame, newest)
    }

    /// Folds the noise window around the stream frame at logical ring position `center_t`.
    ///
    /// The window reaches every recorded frame ahead, up to the window radius. The look-ahead
    /// records every frame the window reaches before the centre is cleaned, so the window is
    /// complete unless the stream ends sooner.
    pub(in crate::nlmeans) fn update_noise_estimate(&mut self, center_t: u32) -> Result<(), anyhow::Error> {
        debug_assert!(
            center_t < self.params.total_frames(),
            "center_t must be a logical ring position"
        );

        let centre_slot = self.phys_frame(center_t as i32);
        let centre = self.slot_frames[centre_slot as usize];
        let recorded = self.noise.stream_frame_count();
        let newest = recorded.saturating_sub(1);
        let bounds = WindowBounds::around(centre, newest);

        self.fold_noise_window(bounds, newest)
    }

    /// Folds the noise window `bounds`, whose frames reach stream frame `newest` at most.
    ///
    /// A front with a scene reading first fits the scene of the window's centre, whose frame sigma
    /// then stands in for the luma chains.
    fn fold_noise_window(&mut self, bounds: WindowBounds, newest: u32) -> Result<(), anyhow::Error> {
        let Some(scene) = self.scene.as_mut() else {
            return self.noise.queue_window_fold(bounds);
        };

        let centre = u64::from(bounds.centre());
        let last = u64::from(newest);
        let sigma = scene.fit_centre(&self.client, centre, last)?;

        self.noise.queue_scene_fold(bounds, sigma)
    }

    /// The noise settings a new noise state starts from, with the default reading and consumer and
    /// the offset tables of the search window.
    pub(super) fn initial_noise_settings(&self) -> NoiseSettings {
        let sigma_scale = self.params.hq.map_or(1.0, |hq| hq.sigma_scale);
        let coefficients = self.derived_coefficients();
        let fold = FoldSettings {
            sigma_scale,
            consumer: NoiseConsumer::default(),
            coefficients,
            offset_tables: Some(self.params.search_radius),
            spectrum: true,
        };

        NoiseSettings {
            reading: ReadingSettings::default(),
            fold,
        }
    }

    /// The factors the GPU fold turns folded sigmas into derived values with.
    ///
    /// Each factor is a host formula evaluated at a sigma of 1, which the fold then scales by the
    /// folded sigmas. A factor whose pass does not run is 0.
    fn derived_coefficients(&self) -> DerivedCoefficients {
        let params = &self.params;
        let auto_strength = params.hq.is_some_and(|hq| hq.auto_strength);
        let h2_per_inverse_variance = auto_strength.then(|| params.h2_inv_norm_with(Some(1.0)));
        let h2_fixed = params.h2_inv_norm_with(None);

        // One channel at a sigma of 1, which the fold scales by the sum of squared sigmas.
        let unit_sigma = [1.0f32];
        let offset_per_variance = params.noise_offset_with(Some(&unit_sigma));

        let (pilot_h2_factor, main_offset) = match params.prefilter {
            PrefilterMode::NlmSpatial { strength_scale } => {
                let factor = pilot_h2_inv_norm(1.0, strength_scale);
                (factor, false)
            },
            _ => (1.0, true),
        };

        DerivedCoefficients {
            h2_per_inverse_variance,
            h2_fixed,
            pilot_h2_factor,
            offset_per_variance,
            main_offset,
        }
    }

    /// Fills the noise state's settings and derived values from the front's parameters.
    ///
    /// With `measured` set the state starts measuring the noise, and its folds write the derived
    /// values from then on.
    pub(super) fn init_noise(&mut self, measured: bool) {
        let settings = self.initial_noise_settings();
        self.noise.set_settings(settings);

        let initial = self.fixed_derived_values();
        self.noise.set_fixed(initial);

        if measured {
            self.noise.start_measuring();
        }
    }

    /// Writes the fixed derived values into a fixed noise state.
    ///
    /// A measured state's folds write its own derived values.
    fn refresh_fixed_derived(&mut self) {
        if self.noise.is_measured() {
            return;
        }

        let values = self.fixed_derived_values();
        self.noise.set_fixed(values);
    }

    /// Pools the look-ahead's grain into colour cells with the block means `source` holds.
    ///
    /// A front that does not measure the noise pools nothing.
    pub(crate) fn measure_colour(&mut self, source: ColourSource) {
        self.noise.measure_colour(source);
    }

    /// The colour gain tables and stream frame `frame`'s block means, `None` for a front that
    /// pools no colour cells.
    ///
    /// # Errors
    ///
    /// Returns an error when the block means of `frame` are not held.
    pub(crate) fn colour_gain_inputs(&self, frame: u32) -> Result<Option<ColourGainInputs>, anyhow::Error> {
        self.noise.colour_gain_inputs(frame)
    }

    /// Makes the scene reading predict the luma map, before the first push.
    ///
    /// It does nothing on a front without a scene reading.
    pub(crate) fn set_scene_map(&mut self) {
        if let Some(scene) = self.scene.as_mut() {
            scene.write_map();
        }
    }

    /// Hands the scene reading the block means `source` holds, which give each cell its colour.
    ///
    /// It does nothing on a front without a scene reading.
    pub(crate) fn read_scene_colour(&mut self, source: ColourSource) {
        if let Some(scene) = self.scene.as_mut() {
            scene.read_colour(source);
        }
    }

    /// The scene reading, `None` unless the front reads the luma sigma from the scene.
    pub(crate) fn scene(&self) -> Option<&SceneReading> {
        self.scene.as_ref()
    }

    pub(crate) fn scene_mut(&mut self) -> Option<&mut SceneReading> {
        self.scene.as_mut()
    }

    /// The readings of the latest stream frames, `None` unless the front measures the noise.
    pub(crate) fn reading_history(&self) -> Option<&ReadingHistory> {
        self.noise.reading_history()
    }

    /// The grain model the last window fitted, `None` for a front that pools no colour cells.
    pub(crate) fn colour_fit(&self) -> Option<&ColourFit> {
        self.noise.colour_fit()
    }

    /// The derived values buffer the kernels bind, the noise state's own.
    pub(crate) fn derived_handle(&self) -> Handle {
        self.noise.derived().clone()
    }

    /// The main pass's noise-floor table, one entry per search candidate.
    ///
    /// # Panics
    ///
    /// Panics on a front whose noise state keeps no offset tables.
    pub(in crate::nlmeans) fn spatial_offsets_handle(&self) -> Handle {
        let offsets = self
            .noise
            .spatial_offsets()
            .expect("an NLM front's noise state keeps the offset tables");

        offsets.clone()
    }

    /// The NLM pilot's noise-floor table, one entry per search candidate.
    ///
    /// # Panics
    ///
    /// Panics on a front whose noise state keeps no offset tables.
    pub(in crate::nlmeans) fn pilot_offsets_handle(&self) -> Handle {
        let offsets = self
            .noise
            .pilot_offsets()
            .expect("a front with the NLM pilot keeps the offset tables");

        offsets.clone()
    }

    /// The noise curve buffer the kernels bind, zeros while the consumer applies no curve.
    pub(crate) fn noise_curve_handle(&self) -> Handle {
        self.noise.curve().clone()
    }

    /// The derived values of a front with no estimate, at the pinned sigma or at zero.
    ///
    /// A pinned or fast front keeps these values. There is no curve, and the grain reads as white
    /// noise.
    pub(super) fn fixed_derived_values(&self) -> DerivedValues {
        let params = &self.params;
        let consumer = self.noise.settings().fold.consumer;
        let pinned = params.hq.and_then(|hq| hq.sigma_override);
        let sigma_y = pinned.unwrap_or(0.0);
        let weight = weight_scale_with_g_max(sigma_y, consumer.weight_g_max);

        let h2_inv_norm = params.h2_inv_norm();
        let input_noise_offset = params.noise_offset();
        // Under `NlmSpatial` the main pass compares pilot outputs, which carry no noise floor.
        let (pilot_h2, noise_offset) = match params.prefilter {
            PrefilterMode::NlmSpatial { strength_scale } => {
                let pilot = pilot_h2_inv_norm(h2_inv_norm, strength_scale);
                (pilot, 0.0)
            },
            _ => (h2_inv_norm, input_noise_offset),
        };

        DerivedValues {
            sigma: [sigma_y; NOISE_CHANNELS as usize],
            weight_scale: weight,
            curve_valid: false,
            h2_inv_norm,
            pilot_h2_inv_norm: pilot_h2,
            noise_offset,
            input_noise_offset,
            rho: 0.0,
            sigma_scale: 1.0,
            ..DerivedValues::default()
        }
    }

    /// The GPU noise state and derived values.
    ///
    /// A front with fixed values has no chains. It waits for every queued fold.
    ///
    /// # Panics
    ///
    /// Panics if the readback fails.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn noise_snapshot(&self) -> Option<NoiseSnapshot> {
        let snapshot = self.noise.snapshot().expect("the GPU noise state reads back");

        Some(snapshot)
    }

    /// The median chain's folded per-channel sigma.
    ///
    /// A fixed `sigma_override` is returned for every channel. Before the first estimate, and
    /// on the fast path, it is zero.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn current_sigmas(&self) -> [f32; NOISE_CHANNELS as usize] {
        if let Some(sigma) = self.params.hq.and_then(|hq| hq.sigma_override) {
            return [sigma; NOISE_CHANNELS as usize];
        }

        let channels = self.params.channels.count() as usize;
        let snapshot = self.gpu_snapshot_for_test();
        let median = snapshot.median.unwrap_or_default();
        leading_channels(median, channels)
    }

    /// The low chain's folded per-channel sigma without the correlation boost.
    ///
    /// A fixed `sigma_override` is returned for every channel. Before the first estimate, and
    /// on the fast path, it is zero.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn current_sigmas_low_unboosted(&self) -> [f32; NOISE_CHANNELS as usize] {
        if let Some(sigma) = self.params.hq.and_then(|hq| hq.sigma_override) {
            return [sigma; NOISE_CHANNELS as usize];
        }

        let channels = self.params.channels.count() as usize;
        let snapshot = self.gpu_snapshot_for_test();
        let low_unboosted = snapshot.low_unboosted.unwrap_or_default();
        leading_channels(low_unboosted, channels)
    }

    /// The temporal median's folded per-channel sigma.
    ///
    /// A fixed `sigma_override` is returned for every channel. Until a trustworthy temporal
    /// reading lands, this falls back to the unboosted low chain, since zero would under-filter.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn current_sigmas_temporal_only(&self) -> [f32; NOISE_CHANNELS as usize] {
        if let Some(sigma) = self.params.hq.and_then(|hq| hq.sigma_override) {
            return [sigma; NOISE_CHANNELS as usize];
        }

        let channels = self.params.channels.count() as usize;
        let snapshot = self.gpu_snapshot_for_test();
        let low_unboosted = snapshot.low_unboosted.unwrap_or_default();
        let temporal_only = snapshot.temporal_only.unwrap_or(low_unboosted);
        leading_channels(temporal_only, channels)
    }
}

/// The first `channels` values of `sigmas`, with the rest at zero.
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
fn leading_channels(
    sigmas: [f32; NOISE_CHANNELS as usize],
    channels: usize,
) -> [f32; NOISE_CHANNELS as usize] {
    let mut leading = [0.0f32; NOISE_CHANNELS as usize];
    leading[..channels].copy_from_slice(&sigmas[..channels]);

    leading
}
