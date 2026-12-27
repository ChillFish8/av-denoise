use super::helpers::{RAMP_HEIGHT, RAMP_WIDTH, make_client, ramp_clip, ramp_params};
use crate::bench_api::HostIo;
use crate::motion::pass::ring::pass_reach;
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::options::ChannelMode;

/// A clip's denoised frames and whether the filter reads the scene map.
struct ClipRun {
    outputs: Vec<Vec<f32>>,
    scene_map_on: bool,
}

fn denoise_clip(params: Nl4dParams, frames: &[Vec<f32>]) -> ClipRun {
    let client = make_client();
    let mut denoiser =
        Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");
    let scene_map_on = denoiser.has_scene_map();

    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for frame in frames {
        denoiser.push_frame(frame);
        let output = denoiser.denoise().expect("denoise failed");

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
fn sigma_scale_scales_strength_with_the_scene_map() {
    let frames = ramp_clip(1);

    // A lower threshold keeps both runs off the point where all the noise is removed.
    let mut full_params = ramp_params(ChannelMode::Luma, 1.0);
    full_params.lambda_ht = 2.0;
    let full = denoise_clip(full_params, &frames);
    assert!(full.scene_map_on, "the luma denoiser reads the scene map");

    let mut scaled_params = ramp_params(ChannelMode::Luma, 0.8);
    scaled_params.lambda_ht = 2.0;
    let scaled = denoise_clip(scaled_params, &frames);

    let full_std = residual_std(&frames, &full.outputs);
    let scaled_std = residual_std(&frames, &scaled.outputs);
    assert!(
        scaled_std < full_std,
        "sigma_scale 0.8 should remove less, got {scaled_std} vs {full_std}"
    );
}

#[test]
fn a_pinned_sigma_never_reads_the_scene_map() {
    let client = make_client();
    let mut params = ramp_params(ChannelMode::Luma, 1.0);
    params.hq.sigma_override = Some(4.0 / 255.0);

    let denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");
    let fallback = denoiser.fallback_noise_map_for_test();

    assert!(
        !denoiser.has_scene_map(),
        "a pinned-sigma denoiser reads the scene map"
    );
    assert!(
        fallback.iter().all(|value| value.is_nan()),
        "the map a pinned-sigma pass binds holds a value"
    );
}

/// The band words the front's history holds for each of the first `frames` stream frames.
///
/// It pushes enough frames past them for the motion pass to have read each one.
fn recorded_bands(frame_spectrum: bool, frames: usize) -> Vec<Vec<f32>> {
    let client = make_client();
    let ramp = ramp_params(ChannelMode::Luma, 1.0);
    let params = Nl4dParams {
        frame_spectrum,
        ..ramp
    };
    let pushes = frames + pass_reach(params.temporal_radius) as usize;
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

#[test]
fn the_frame_spectrum_measures_each_frames_band_rms() {
    let bands = recorded_bands(true, 4);

    for (frame, words) in bands.iter().enumerate() {
        let measured = words.iter().all(|&band| band > 0.0);
        assert!(measured, "frame {frame} bands read {words:?}");
    }
}

#[test]
fn without_the_frame_spectrum_the_band_words_stay_zero() {
    let bands = recorded_bands(false, 4);

    for (frame, words) in bands.iter().enumerate() {
        let untouched = words.iter().all(|&band| band == 0.0);
        assert!(untouched, "frame {frame} bands read {words:?}");
    }
}

#[test]
fn a_measuring_chroma_denoiser_reads_the_scene_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Chroma, 1.0);
    let denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");

    assert!(
        denoiser.has_scene_map(),
        "a measuring chroma denoiser reads no scene map"
    );

    let mut pinned = ramp_params(ChannelMode::Chroma, 1.0);
    pinned.hq.sigma_override = Some(4.0 / 255.0);
    let pinned_denoiser =
        Nl4dDenoiser::new(&client, pinned, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");
    let fallback = pinned_denoiser.fallback_noise_map_for_test();
    assert!(
        !pinned_denoiser.has_scene_map(),
        "a pinned-sigma chroma denoiser reads the scene map"
    );
    assert_eq!(
        fallback.len(),
        2 * crate::collab::geometry::cell_map_len(RAMP_WIDTH, RAMP_HEIGHT),
        "a pinned-sigma chroma fallback map covers both Cb and Cr"
    );
    assert!(
        fallback.iter().all(|value| value.is_nan()),
        "a pinned-sigma chroma fallback map holds a value"
    );
}

#[test]
fn a_guide_denoiser_never_reads_the_scene_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Luma, 1.0);
    let kernels = crate::tune::KernelSelector::baseline(&client);
    let built = Nl4dDenoiser::with_kernels(&client, params, RAMP_WIDTH, RAMP_HEIGHT, kernels, true, false);
    let denoiser = built.expect("construction failed");

    assert!(!denoiser.has_scene_map(), "a guide denoiser reads the scene map");
}

#[test]
fn a_measuring_luma_denoiser_reads_the_scene_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Luma, 1.0);
    let denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");

    assert!(
        denoiser.has_scene_map(),
        "a measuring luma denoiser reads no scene map"
    );
}

fn run_luma_with_grain_data(grain_data: bool) -> (Vec<Vec<f32>>, Vec<f32>, bool, f32, f32) {
    let client = make_client();
    let ramp = ramp_params(ChannelMode::Luma, 1.0);
    let params = Nl4dParams { grain_data, ..ramp };
    let clip = ramp_clip(1);
    let mut denoiser =
        Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");

    let mut outputs = Vec::new();
    for frame in &clip {
        denoiser.push_frame(frame);
        let output = denoiser.denoise().expect("denoise failed");
        outputs.extend(output);
    }

    let front = denoiser.front_for_test();
    let noise = front.measured_noise().expect("the noise is measured");
    let (reading, sums) = noise.read_history_frame(2);
    let bands = noise.read_history_bands(2);
    let snapshot = denoiser.noise_snapshot().expect("the noise state reads back");
    let derived_sigma = snapshot.derived.sigma[0];

    (outputs, bands, reading.sample.is_some(), sums[0], derived_sigma)
}

#[test]
fn skipping_legacy_stats_matches_grain_data_bit_for_bit() {
    let (plain_out, plain_bands, plain_sampled, plain_sum, plain_sigma) = run_luma_with_grain_data(false);
    let (grain_out, grain_bands, grain_sampled, grain_sum, grain_sigma) = run_luma_with_grain_data(true);

    assert!(!plain_out.is_empty(), "the clip emitted frames");
    assert_eq!(plain_out.len(), grain_out.len(), "frame counts match");
    for (index, (plain, grain)) in plain_out.iter().zip(&grain_out).enumerate() {
        let plain_bits: Vec<u32> = plain.iter().copied().map(f32::to_bits).collect();
        let grain_bits: Vec<u32> = grain.iter().copied().map(f32::to_bits).collect();
        assert_eq!(plain_bits, grain_bits, "frame {index} differs");
    }

    assert_eq!(plain_bands, grain_bands, "spectrum bands stay identical");
    assert_eq!(
        plain_sigma.to_bits(),
        grain_sigma.to_bits(),
        "scene sigma stays identical"
    );
    assert!(!plain_sampled, "plain luma skips legacy temporal readings");
    assert_eq!(plain_sum, 0.0, "plain luma skips legacy immerkaer stats");
    assert!(
        !grain_sampled,
        "grain_data luma also skips legacy temporal readings"
    );
    assert_eq!(
        grain_sum, 0.0,
        "grain_data luma also skips legacy immerkaer stats"
    );
}
