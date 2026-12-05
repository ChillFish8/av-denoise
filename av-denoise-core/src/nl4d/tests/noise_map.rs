use super::helpers::{RAMP_HEIGHT, RAMP_WIDTH, make_client, ramp_clip, ramp_params};
use crate::bench_api::HostIo;
use crate::collab::kernels::transforms::dct8_basis;
use crate::motion::pass::ring::pass_reach;
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::nlmeans::ChannelMode;
use crate::nlmeans::tests::helpers::seeded_unit_gaussian;
use crate::tune::KernelSelector;

/// A clip's denoised frames, whether the front end built a noise curve during any pass, and
/// whether the denoiser built a cell map.
struct ClipRun {
    outputs: Vec<Vec<f32>>,
    curve_seen: bool,
    cell_map_built: bool,
}

fn denoise_clip(params: Nl4dParams, frames: &[Vec<f32>]) -> ClipRun {
    run_clip(params, frames, true)
}

/// Denoises `frames`, dropping the cell map first unless `keep_cell_map` is set.
fn run_clip(params: Nl4dParams, frames: &[Vec<f32>], keep_cell_map: bool) -> ClipRun {
    let client = make_client();
    let mut denoiser =
        Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");
    let cell_map_built = denoiser.has_cell_map();

    if !keep_cell_map {
        denoiser.drop_cell_map_for_test();
    }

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
        cell_map_built,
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
fn a_pinned_sigma_gives_the_same_output_with_the_noise_map_on_and_off() {
    let frames = ramp_clip(1);

    let map_on_params = pinned_params(true);
    let map_on = denoise_clip(map_on_params, &frames);

    let map_off_params = pinned_params(false);
    let map_off = denoise_clip(map_off_params, &frames);

    assert_eq!(map_on.outputs, map_off.outputs);
    assert!(!map_on.cell_map_built, "a pinned-sigma denoiser built a cell map");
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

/// The flat level of the layered clip, normalised.
const LAYERED_LUMA: f32 = 0.5;

/// The grain sigma of the layered clip's right half, normalised.
const QUIET_SIGMA: f32 = 2.0 / 255.0;

/// The amplitude of the layered clip's texture, normalised, about the quiet half's grain.
const LAYERED_AMPLITUDE: f32 = 2.0 / 255.0;

/// The frames of the layered clip.
const LAYERED_FRAMES: u32 = 16;

/// The pixels each side of an edge or of the middle column that the texture measure skips.
const LAYERED_MARGIN: u32 = 24;

/// The still texture planted over both halves of the layered clip, normalised and zero-mean.
fn layered_texture(x: u32, y: u32, amplitude: f32) -> f32 {
    let wave_x = (x as f32 * 1.1 + y as f32 * 0.3).sin();
    let wave_y = (y as f32 * 0.8).cos();

    amplitude * wave_x * wave_y
}

/// A still clip of one luma and one colour, with the left half's grain twice the right half's.
fn layered_clip(amplitude: f32) -> Vec<Vec<f32>> {
    (0..LAYERED_FRAMES)
        .map(|frame_index| {
            let mut frame = vec![0.0f32; (RAMP_WIDTH * RAMP_HEIGHT) as usize];

            for y in 0..RAMP_HEIGHT {
                for x in 0..RAMP_WIDTH {
                    let pixel = y * RAMP_WIDTH + x;
                    let left = x < RAMP_WIDTH / 2;
                    let sigma = if left { 2.0 * QUIET_SIGMA } else { QUIET_SIGMA };
                    let grain = seeded_unit_gaussian(pixel, 90 + frame_index) * sigma;
                    let texture = layered_texture(x, y, amplitude);
                    frame[pixel as usize] = LAYERED_LUMA + texture + grain;
                }
            }

            frame
        })
        .collect()
}

/// How much of the planted texture each half keeps, as the output's projection onto it.
///
/// Grain does not correlate with the texture, so it adds nothing to the projection. Returns the
/// left half's share then the right half's.
fn retained_texture(outputs: &[Vec<f32>], amplitude: f32) -> (f64, f64) {
    let middle = RAMP_WIDTH / 2;
    let mut sums = [0.0f64; 2];
    let mut energies = [0.0f64; 2];

    for output in outputs {
        for y in LAYERED_MARGIN..RAMP_HEIGHT - LAYERED_MARGIN {
            for x in LAYERED_MARGIN..RAMP_WIDTH - LAYERED_MARGIN {
                let near_middle = x.abs_diff(middle) < LAYERED_MARGIN;
                if near_middle {
                    continue;
                }

                let half = usize::from(x >= middle);
                let planted = layered_texture(x, y, amplitude);
                let texture = f64::from(planted);
                let output_sample = output[(y * RAMP_WIDTH + x) as usize];
                let sample = f64::from(output_sample - LAYERED_LUMA);
                sums[half] += sample * texture;
                energies[half] += texture * texture;
            }
        }
    }

    (sums[0] / energies[0], sums[1] / energies[1])
}

/// How far each half's output sits from the clean clip, as the root mean square of the gap.
///
/// Returns the left half's gap then the right half's.
fn clean_gap(outputs: &[Vec<f32>], amplitude: f32) -> (f64, f64) {
    let middle = RAMP_WIDTH / 2;
    let mut squares = [0.0f64; 2];
    let mut counts = [0.0f64; 2];

    for output in outputs {
        for y in LAYERED_MARGIN..RAMP_HEIGHT - LAYERED_MARGIN {
            for x in LAYERED_MARGIN..RAMP_WIDTH - LAYERED_MARGIN {
                let near_middle = x.abs_diff(middle) < LAYERED_MARGIN;
                if near_middle {
                    continue;
                }

                let half = usize::from(x >= middle);
                let clean = LAYERED_LUMA + layered_texture(x, y, amplitude);
                let output_sample = output[(y * RAMP_WIDTH + x) as usize];
                let gap = f64::from(output_sample - clean);
                squares[half] += gap * gap;
                counts[half] += 1.0;
            }
        }
    }

    let left = (squares[0] / counts[0]).sqrt();
    let right = (squares[1] / counts[1]).sqrt();

    (left, right)
}

/// The map gives each half its own level, so the quiet half keeps the texture one shared level
/// wipes, while the noisy half reads its stronger grain.
#[test]
fn the_quiet_region_of_layered_grain_keeps_its_texture() {
    let frames = layered_clip(LAYERED_AMPLITUDE);
    let params = ramp_params(ChannelMode::Luma, true, 1.0);
    let off_params = ramp_params(ChannelMode::Luma, false, 1.0);
    let map_on = run_clip(params.clone(), &frames, true);
    let curve_only = run_clip(params, &frames, false);
    let map_off = run_clip(off_params, &frames, true);
    assert!(map_on.cell_map_built, "a map-on denoiser built no cell map");

    let (on_noisy, on_quiet) = retained_texture(&map_on.outputs, LAYERED_AMPLITUDE);
    let (_, curve_quiet) = retained_texture(&curve_only.outputs, LAYERED_AMPLITUDE);
    let (_, off_quiet) = retained_texture(&map_off.outputs, LAYERED_AMPLITUDE);
    assert!(
        on_quiet > 2.0 * curve_quiet && on_quiet > 2.0 * off_quiet,
        "the quiet half keeps {on_quiet} of its texture, {curve_quiet} on the curve alone and \
         {off_quiet} with the map off"
    );
    assert!(
        on_noisy < on_quiet,
        "the noisy half keeps {on_noisy} of its texture against {on_quiet} on the quiet half"
    );

    let (_, on_error) = clean_gap(&map_on.outputs, LAYERED_AMPLITUDE);
    let (_, curve_error) = clean_gap(&curve_only.outputs, LAYERED_AMPLITUDE);
    assert!(
        on_error < curve_error,
        "the quiet half sits {on_error} from the clean clip, {curve_error} on the curve alone"
    );
}

/// The grain sigma of the weave clip, normalised.
const WEAVE_SIGMA: f32 = 1.5 / 255.0;

/// The DCT coefficient of the weave clip's still pattern in every aligned cell, normalised.
const WEAVE_COEFFICIENT: f64 = 4.0 / 255.0;

/// The weave's horizontal and vertical frequency.
const WEAVE_FREQUENCY: u32 = 3;

/// The still pattern of the weave clip, zero-mean and normalised.
fn weave_pattern(x: u32, y: u32) -> f32 {
    let horizontal = dct8_basis(WEAVE_FREQUENCY, x % 8);
    let vertical = dct8_basis(WEAVE_FREQUENCY, y % 8);
    let pattern = WEAVE_COEFFICIENT * horizontal * vertical;

    pattern as f32
}

/// A still clip of a faint weave over flat grey under fresh grain each frame.
fn weave_clip() -> Vec<Vec<f32>> {
    (0..LAYERED_FRAMES)
        .map(|frame_index| {
            let mut frame = vec![0.0f32; (RAMP_WIDTH * RAMP_HEIGHT) as usize];

            for y in 0..RAMP_HEIGHT {
                for x in 0..RAMP_WIDTH {
                    let pixel = y * RAMP_WIDTH + x;
                    let grain = seeded_unit_gaussian(pixel, 7000 + 100 * frame_index) * WEAVE_SIGMA;
                    let pattern = weave_pattern(x, y);
                    frame[pixel as usize] = LAYERED_LUMA + pattern + grain;
                }
            }

            frame
        })
        .collect()
}

/// How much of the weave the outputs keep, as their projection onto it.
fn retained_weave(outputs: &[Vec<f32>]) -> f64 {
    let mut sum = 0.0f64;
    let mut energy = 0.0f64;

    for output in outputs {
        for y in LAYERED_MARGIN..RAMP_HEIGHT - LAYERED_MARGIN {
            for x in LAYERED_MARGIN..RAMP_WIDTH - LAYERED_MARGIN {
                let planted = weave_pattern(x, y);
                let pattern = f64::from(planted);
                let output_sample = output[(y * RAMP_WIDTH + x) as usize];
                let sample = f64::from(output_sample - LAYERED_LUMA);
                sum += sample * pattern;
                energy += pattern * pattern;
            }
        }
    }

    sum / energy
}

#[test]
fn the_texture_guard_keeps_a_faint_weave_under_grain() {
    let frames = weave_clip();
    let guarded_params = ramp_params(ChannelMode::Luma, true, 1.0);
    let plain_params = Nl4dParams {
        texture_guard: false,
        ..guarded_params.clone()
    };
    let guarded = denoise_clip(guarded_params, &frames);
    let plain = denoise_clip(plain_params, &frames);

    let guarded_kept = retained_weave(&guarded.outputs);
    let plain_kept = retained_weave(&plain.outputs);
    assert!(
        guarded_kept > 1.2 * plain_kept,
        "the guard keeps {guarded_kept} of the weave, {plain_kept} without it"
    );
}

#[test]
fn noise_map_off_never_builds_the_cell_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Luma, false, 1.0);
    let denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");
    let fallback = denoiser.fallback_noise_map_for_test();

    assert!(!denoiser.has_cell_map(), "a map-off denoiser built a cell map");
    assert!(
        fallback.iter().all(|value| value.is_nan()),
        "the map a map-off pass binds holds a value"
    );
}

#[test]
fn a_chroma_denoiser_never_builds_the_cell_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Chroma, true, 1.0);
    let denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");

    assert!(!denoiser.has_cell_map(), "a chroma denoiser built a cell map");
}

#[test]
fn a_guide_denoiser_never_builds_the_cell_map() {
    let client = make_client();
    let params = ramp_params(ChannelMode::Luma, true, 1.0);
    let kernels = KernelSelector::baseline(&client);
    let built = Nl4dDenoiser::with_kernels(&client, params, RAMP_WIDTH, RAMP_HEIGHT, kernels, true);
    let denoiser = built.expect("construction failed");

    assert!(!denoiser.has_cell_map(), "a guide denoiser built a cell map");
}
