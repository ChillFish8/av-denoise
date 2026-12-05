use super::helpers::{RAMP_HEIGHT, RAMP_WIDTH, make_client, ramp_clip, ramp_params};
use crate::bench_api::HostIo;
use crate::motion::pass::ring::pass_reach;
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::nlmeans::ChannelMode;
use crate::tune::KernelSelector;

/// A clip's denoised frames, whether the front end built a noise curve during any pass, and
/// whether the filter reads the scene map.
struct ClipRun {
    outputs: Vec<Vec<f32>>,
    curve_seen: bool,
    scene_map_on: bool,
}

fn denoise_clip(params: Nl4dParams, frames: &[Vec<f32>]) -> ClipRun {
    let client = make_client();
    let mut denoiser =
        Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");
    let scene_map_on = denoiser.has_scene_map();

    let mut outputs: Vec<Vec<f32>> = Vec::new();
    let mut curve_seen = false;
    for frame in frames {
        denoiser.push_frame(frame);
        let output = denoiser.denoise().expect("denoise failed");
        curve_seen |= denoiser.front_for_test().current_noise_curve().is_some();

        if let Some(output_frame) = output {
            outputs.push(output_frame);
        }
    }

    denoiser
        .flush(|frame| {
            let output_frame = frame.to_vec();
            outputs.push(output_frame);
        })
        .expect("flush failed");

    assert_eq!(outputs.len(), frames.len(), "expected one output per input frame");

    ClipRun {
        outputs,
        curve_seen,
        scene_map_on,
    }
}

/// The standard deviation of what the denoiser removed, over every frame.
fn residual_std(inputs: &[Vec<f32>], outputs: &[Vec<f32>]) -> f64 {
    let residuals: Vec<f64> = inputs
        .iter()
        .zip(outputs)
        .flat_map(|(input, output)| input.iter().zip(output))
        .map(|(&noisy, &clean)| noisy as f64 - clean as f64)
        .collect();

    let count = residuals.len() as f64;
    let mean = residuals.iter().sum::<f64>() / count;
    let variance = residuals
        .iter()
        .map(|residual| (residual - mean).powi(2))
        .sum::<f64>()
        / count;
    variance.sqrt()
}

#[test]
fn the_noise_map_changes_the_output_on_brightness_dependent_noise() {
    let frames = ramp_clip(1);

    let map_on_params = ramp_params(ChannelMode::Luma, true, 1.0);
    let map_on = denoise_clip(map_on_params, &frames);
    assert!(map_on.curve_seen, "the ramp clip should form a noise curve");

    let map_off_params = ramp_params(ChannelMode::Luma, false, 1.0);
    let map_off = denoise_clip(map_off_params, &frames);
    assert!(
        !map_off.curve_seen,
        "a map-off denoiser should never build a curve"
    );

    assert_ne!(map_on.outputs, map_off.outputs);
}

#[test]
fn sigma_scale_still_scales_strength_with_the_noise_map_on() {
    let frames = ramp_clip(1);

    let mut removed = Vec::new();
    for noise_map in [true, false] {
        // A lower threshold keeps both arms off the point where all the noise is removed.
        let mut full_params = ramp_params(ChannelMode::Luma, noise_map, 1.0);
        full_params.lambda_ht = 2.0;
        let full = denoise_clip(full_params, &frames);
        assert_eq!(full.curve_seen, noise_map);

        let mut scaled_params = ramp_params(ChannelMode::Luma, noise_map, 0.8);
        scaled_params.lambda_ht = 2.0;
        let scaled = denoise_clip(scaled_params, &frames);

        let full_std = residual_std(&frames, &full.outputs);
        let scaled_std = residual_std(&frames, &scaled.outputs);
        assert!(
            scaled_std < full_std,
            "noise_map={noise_map}: sigma_scale 0.8 should remove less, got {scaled_std} vs {full_std}"
        );

        removed.push(full_std - scaled_std);
    }

    let ratio = removed[0] / removed[1];
    assert!(
        (0.5..=2.0).contains(&ratio),
        "sigma_scale's effect with the map on should be within 2x of it with the map off, \
         got on={} off={} ratio={ratio}",
        removed[0],
        removed[1]
    );
}

/// The ramp params with the sigma pinned at 4 code values.
fn pinned_params(noise_map: bool) -> Nl4dParams {
    let mut params = ramp_params(ChannelMode::Luma, noise_map, 1.0);
    let hq = params.nlm.hq.as_mut().expect("the ramp params run HQ");
    hq.sigma_override = Some(4.0 / 255.0);

    params
}

#[test]
fn pinned_sigma_keeps_the_map_off() {
    let frames = ramp_clip(1);

    let map_on_params = pinned_params(true);
    let map_on = denoise_clip(map_on_params, &frames);

    let map_off_params = pinned_params(false);
    let map_off = denoise_clip(map_off_params, &frames);

    assert_eq!(map_on.outputs, map_off.outputs);
    assert!(
        !map_on.scene_map_on,
        "a pinned-sigma denoiser reads the scene map"
    );
}

#[test]
fn a_chroma_denoiser_never_builds_a_curve() {
    let frames = ramp_clip(2);

    let map_on_params = ramp_params(ChannelMode::Chroma, true, 1.0);
    let map_on = denoise_clip(map_on_params, &frames);

    let map_off_params = ramp_params(ChannelMode::Chroma, false, 1.0);
    let map_off = denoise_clip(map_off_params, &frames);

    assert!(!map_on.curve_seen, "a chroma denoiser should never build a curve");
    assert_eq!(map_on.outputs, map_off.outputs);
}

/// The band words the front's history holds for each of the first `frames` stream frames.
///
/// It pushes enough frames past them for the motion pass to have read each one.
fn recorded_bands(noise_map: bool, frame_spectrum: bool, frames: usize) -> Vec<Vec<f32>> {
    let client = make_client();
    let map_params = ramp_params(ChannelMode::Luma, noise_map, 1.0);
    let params = Nl4dParams {
        frame_spectrum,
        ..map_params
    };
    let pushes = frames + pass_reach(params.nlm.temporal_radius) as usize;
    let clip = ramp_clip(1);
    let mut denoiser =
        Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");

    for frame in &clip[..pushes] {
        denoiser.push_frame(frame);
        denoiser.denoise().expect("denoise failed");
    }

    let noise = denoiser
        .front_for_test()
        .measured_noise()
        .expect("the noise is measured");

    (0..frames as u32)
        .map(|frame| noise.read_history_bands(frame))
        .collect()
}

fn assert_bands_measured(bands: &[Vec<f32>]) {
    for (frame, words) in bands.iter().enumerate() {
        let measured = words.iter().all(|&band| band > 0.0);
        assert!(measured, "frame {frame} bands read {words:?}");
    }
}

#[test]
fn the_frame_spectrum_measures_each_frames_band_rms() {
    let bands = recorded_bands(true, true, 4);
    assert_bands_measured(&bands);
}

#[test]
fn without_the_noise_map_the_frame_spectrum_still_measures_the_bands() {
    let bands = recorded_bands(false, true, 4);
    assert_bands_measured(&bands);
}

#[test]
fn without_the_frame_spectrum_the_band_words_stay_zero() {
    let bands = recorded_bands(true, false, 4);

    for (frame, words) in bands.iter().enumerate() {
        let untouched = words.iter().all(|&band| band == 0.0);
        assert!(untouched, "frame {frame} bands read {words:?}");
    }
}

#[test]
fn noise_map_off_never_reads_the_scene_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Luma, false, 1.0);
    let denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");
    let fallback = denoiser.fallback_noise_map_for_test();

    assert!(
        !denoiser.has_scene_map(),
        "a map-off denoiser reads the scene map"
    );
    assert!(
        fallback.iter().all(|value| value.is_nan()),
        "the map a map-off pass binds holds a value"
    );
}

#[test]
fn a_chroma_denoiser_never_reads_the_scene_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Chroma, true, 1.0);
    let denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");

    assert!(!denoiser.has_scene_map(), "a chroma denoiser reads the scene map");
}

#[test]
fn a_guide_denoiser_never_reads_the_scene_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Luma, true, 1.0);
    let kernels = KernelSelector::baseline(&client);
    let built = Nl4dDenoiser::with_kernels(&client, params, RAMP_WIDTH, RAMP_HEIGHT, kernels, true);
    let denoiser = built.expect("construction failed");

    assert!(!denoiser.has_scene_map(), "a guide denoiser reads the scene map");
}

#[test]
fn a_measuring_luma_denoiser_with_the_map_on_reads_the_scene_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Luma, true, 1.0);
    let denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");

    assert!(
        denoiser.has_scene_map(),
        "a map-on luma denoiser reads no scene map"
    );
}
