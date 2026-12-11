use super::helpers::*;
use crate::bench_api::HostIo;
use crate::nlmeans::*;
use crate::noise::NoiseSnapshot;

fn base_params() -> NlmParams {
    NlmParams {
        temporal_radius: 0,
        search_radius: 2,
        patch_radius: 2,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq: None,
    }
}

/// Pushes five frames with a moving noisy square, then flushes.
///
/// Asserts every output is finite and in range, and that each pushed frame produces one output.
fn run_temporal_smoke(params: NlmParams, width: u32, height: u32) {
    let client = make_client();
    let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");

    let frames: Vec<Vec<f32>> = (0..5)
        .map(|i| make_frame_with_noisy_region(width, height, 1, 0.5, 6 + i, 8, 2, 0.8))
        .collect();

    let mut emitted = 0usize;
    let check = |frame: &[f32]| {
        for (i, &value) in frame.iter().enumerate() {
            assert!(value.is_finite(), "pixel {i}: non-finite output {value}");
            assert!(
                (0.0..=1.0).contains(&value),
                "pixel {i}: out-of-range output {value}"
            );
        }
    };

    for frame in &frames {
        denoiser.push_frame(frame);
        if let Some(result) = denoiser.denoise().unwrap() {
            check(&result);
            emitted += 1;
        }
    }

    denoiser
        .flush(|frame| {
            check(frame);
            emitted += 1;
        })
        .unwrap();

    assert_eq!(emitted, frames.len(), "expected one output per pushed frame");
}

/// With both features off, `effective_strength` and `noise_offset` reduce to the fast path's values.
#[test]
fn hq_disabled_features_match_fast_mode() {
    let client = make_client();
    let width = 16;
    let height = 16;
    let frame = make_frame_with_noisy_region(width, height, 1, 0.5, 8, 8, 3, 0.9);

    let fast_params = base_params();
    let mut fast = NlmDenoiser::new(&client, fast_params, width, height).expect("build denoiser");
    fast.push_frame(&frame);
    let fast_out = fast.denoise().unwrap().unwrap();

    let hq_params = NlmParams {
        hq: Some(HqParams {
            auto_strength: false,
            noise_floor: false,
            sigma_override: Some(8.0 / 255.0),
            temporal_confidence: true,
            sigma_scale: 1.0,
        }),
        ..base_params()
    };
    let mut hq = NlmDenoiser::new(&client, hq_params, width, height).expect("build denoiser");
    hq.push_frame(&frame);
    let hq_out = hq.denoise().unwrap().unwrap();

    assert_eq!(
        fast_out, hq_out,
        "disabled HQ features should reproduce the fast path exactly"
    );
}

/// The sigma sits far above realistic noise because the solid block gives only a few discrete
/// patch distances.
///
/// A realistic sigma would sit below every nonzero distance and clamp nothing. This one lands the
/// offset between two of those steps.
#[test]
fn hq_noise_floor_changes_output() {
    let client = make_client();
    let width = 16;
    let height = 16;
    let frame = make_frame_with_noisy_region(width, height, 1, 0.5, 8, 8, 3, 0.9);

    let fast_params = base_params();
    let mut fast = NlmDenoiser::new(&client, fast_params, width, height).expect("build denoiser");
    fast.push_frame(&frame);
    let fast_out = fast.denoise().unwrap().unwrap();

    let hq_params = NlmParams {
        hq: Some(HqParams {
            auto_strength: false,
            noise_floor: true,
            sigma_override: Some(40.0 / 255.0),
            temporal_confidence: true,
            sigma_scale: 1.0,
        }),
        ..base_params()
    };
    let mut hq = NlmDenoiser::new(&client, hq_params, width, height).expect("build denoiser");
    hq.push_frame(&frame);
    let hq_out = hq.denoise().unwrap().unwrap();

    let mut max_diff = 0.0f32;
    for (i, (&fast_value, &hq_value)) in fast_out.iter().zip(hq_out.iter()).enumerate() {
        assert!(hq_value.is_finite(), "pixel {i}: non-finite HQ output {hq_value}");
        assert!(
            (0.0..=1.0).contains(&hq_value),
            "pixel {i}: out-of-range HQ output {hq_value}"
        );
        max_diff = max_diff.max((fast_value - hq_value).abs());
    }

    assert!(
        max_diff > 1e-3,
        "expected the noise floor to change the output somewhere, max diff was {max_diff}"
    );
}

#[test]
fn hq_uniform_input_passthrough() {
    let client = make_client();
    let width = 16;
    let height = 16;
    let frame = make_uniform_frame(width, height, 1, 0.5);

    let params = NlmParams {
        hq: Some(HqParams::with_sigma(8.0 / 255.0)),
        ..base_params()
    };

    let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    let result = denoise_alone(&mut denoiser, &frame);

    for (i, &value) in result.iter().enumerate() {
        assert!((value - 0.5).abs() < 1e-5, "pixel {i}: expected 0.5, got {value}");
    }
}

#[test]
fn hq_temporal_smoke() {
    let params = NlmParams {
        temporal_radius: 1,
        hq: Some(HqParams::with_sigma(6.0 / 255.0)),
        ..base_params()
    };

    run_temporal_smoke(params, 16, 16);
}

/// Frames in a [grain_stream], enough for a few outputs to leave the noise look-ahead.
const GRAIN_FRAMES: u32 = 12;

/// A still grey stream under fresh grain of `sigma` in every frame.
fn grain_stream(width: u32, height: u32, sigma: f32) -> Vec<Vec<f32>> {
    let clean = vec![0.5f32; (width * height) as usize];

    (0..GRAIN_FRAMES)
        .map(|index| noisy_field_over(&clean, width, height, sigma, 40 + index))
        .collect()
}

/// Pushes `frames` and returns the index and output of the last frame that leaves before the
/// stream ends, along with the noise state as that frame was cleaned.
fn last_streamed_output(denoiser: &mut NlmDenoiser, frames: &[Vec<f32>]) -> (usize, Vec<f32>, NoiseSnapshot) {
    let mut last = None;

    for frame in frames {
        denoiser.push_frame(frame);
        let Some(output) = denoiser.denoise().unwrap() else {
            continue;
        };

        let snapshot = denoiser.noise_snapshot().expect("the noise state reads back");
        let index = last.as_ref().map_or(0, |(index, _, _)| index + 1);
        last = Some((index, output, snapshot));
    }

    last.expect("a frame leaves the look-ahead before the stream ends")
}

/// Pushes `frame` as a one-frame stream and returns its output.
///
/// A front that measures the noise holds the frame in its look-ahead, so the flush releases it and
/// leaves its fold in place.
fn denoise_alone(denoiser: &mut NlmDenoiser, frame: &[f32]) -> Vec<f32> {
    denoiser.push_frame(frame);
    if let Some(output) = denoiser.denoise().unwrap() {
        return output;
    }

    let mut outputs = Vec::new();
    denoiser.flush(|output| outputs.push(output.to_vec())).unwrap();
    assert_eq!(outputs.len(), 1, "one output for the one pushed frame");

    outputs.remove(0)
}

/// Uses fresh grain in every frame because the scene reads the grain level from the frames around
/// each one.
#[test]
fn hq_auto_sigma_denoises() {
    let client = make_client();
    let width = 32;
    let height = 32;
    let frames = grain_stream(width, height, 8.0 / 255.0);

    let params = NlmParams {
        hq: Some(HqParams {
            auto_strength: true,
            noise_floor: true,
            sigma_override: None,
            temporal_confidence: true,
            sigma_scale: 1.0,
        }),
        ..base_params()
    };

    let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    let (index, result, _) = last_streamed_output(&mut denoiser, &frames);
    let frame = &frames[index];

    let mut max_diff = 0.0f32;
    for (i, (&input, &output)) in frame.iter().zip(result.iter()).enumerate() {
        assert!(output.is_finite(), "pixel {i}: non-finite output {output}");
        assert!(
            (0.0..=1.0).contains(&output),
            "pixel {i}: out-of-range output {output}"
        );
        max_diff = max_diff.max((input - output).abs());
    }

    assert!(
        max_diff > 1e-3,
        "expected the auto-estimated sigma to actually denoise the input, max diff was {max_diff}"
    );
}

#[test]
fn hq_auto_sigma_temporal_smoke() {
    let params = NlmParams {
        temporal_radius: 1,
        hq: Some(HqParams {
            auto_strength: true,
            noise_floor: true,
            sigma_override: None,
            temporal_confidence: true,
            sigma_scale: 1.0,
        }),
        ..base_params()
    };

    run_temporal_smoke(params, 16, 16);
}

#[test]
fn hq_override_skips_estimation() {
    let client = make_client();
    let width = 16;
    let height = 16;

    let params = NlmParams {
        hq: Some(HqParams::with_sigma(8.0 / 255.0)),
        ..base_params()
    };

    let denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");

    assert!(
        !denoiser.noise.is_measured(),
        "sigma_override must skip allocating the noise buffers"
    );
}

#[test]
fn hq_reset_clears_noise_state() {
    let client = make_client();
    let width = 16;
    let height = 16;
    let noisy = make_frame_with_noisy_region(width, height, 1, 0.5, 8, 8, 3, 0.9);
    let low = make_uniform_frame(width, height, 1, 0.5);

    let params = NlmParams {
        hq: Some(HqParams {
            auto_strength: true,
            noise_floor: true,
            sigma_override: None,
            temporal_confidence: true,
            sigma_scale: 1.0,
        }),
        ..base_params()
    };

    let mut denoiser = NlmDenoiser::new(&client, params.clone(), width, height).expect("build denoiser");
    denoiser.push_frame(&noisy);
    denoiser.denoise().unwrap();

    denoiser.reset_stream_state();
    denoiser.push_frame(&low);
    denoiser.denoise().unwrap();

    let mut fresh = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    fresh.push_frame(&low);
    fresh.denoise().unwrap();

    let reset = denoiser.noise_snapshot().expect("the noise state reads back");
    let started = fresh.noise_snapshot().expect("the noise state reads back");

    assert_eq!(
        reset.derived.h2_inv_norm, started.derived.h2_inv_norm,
        "reset should start a new window, not one that holds the previous stream's frames"
    );
    assert_eq!(
        reset.derived.noise_offset, started.derived.noise_offset,
        "reset should start a new window, not one that holds the previous stream's frames"
    );
}

#[test]
fn hq_pilot_temporal_end_to_end() {
    let params = NlmParams {
        temporal_radius: 1,
        prefilter: PrefilterMode::NlmSpatial { strength_scale: 1.0 },
        hq: Some(HqParams {
            auto_strength: true,
            noise_floor: true,
            sigma_override: None,
            temporal_confidence: true,
            sigma_scale: 1.0,
        }),
        ..base_params()
    };

    run_temporal_smoke(params, 16, 16);
}

/// Uses fresh per-pixel grain because a solid block only changes patch distances around its
/// boundary ring, whether or not the pilot ran.
#[test]
fn hq_pilot_differs_from_unguided() {
    let client = make_client();
    let width = 32;
    let height = 32;
    let frames = grain_stream(width, height, 10.0 / 255.0);

    let hq_params = |prefilter: PrefilterMode| NlmParams {
        prefilter,
        hq: Some(HqParams {
            auto_strength: true,
            noise_floor: true,
            sigma_override: None,
            temporal_confidence: true,
            sigma_scale: 1.0,
        }),
        ..base_params()
    };

    let unguided_params = hq_params(PrefilterMode::None);
    let mut unguided = NlmDenoiser::new(&client, unguided_params, width, height).expect("build denoiser");
    let (_, unguided_out, _) = last_streamed_output(&mut unguided, &frames);

    let piloted_params = hq_params(PrefilterMode::NlmSpatial { strength_scale: 1.0 });
    let mut piloted = NlmDenoiser::new(&client, piloted_params, width, height).expect("build denoiser");
    let (_, piloted_out, _) = last_streamed_output(&mut piloted, &frames);

    let mut max_diff = 0.0f32;
    let pairs = unguided_out.iter().zip(piloted_out.iter()).enumerate();
    for (i, (&unguided_value, &piloted_value)) in pairs {
        assert!(
            piloted_value.is_finite(),
            "pixel {i}: non-finite piloted output {piloted_value}"
        );
        assert!(
            (0.0..=1.0).contains(&piloted_value),
            "pixel {i}: out-of-range piloted output {piloted_value}"
        );
        max_diff = max_diff.max((unguided_value - piloted_value).abs());
    }

    assert!(
        max_diff > 1e-4,
        "expected the pilot to change HQ output somewhere, max diff was {max_diff}"
    );
}

/// HQ temporal params on the motion pass where a mismatched neighbour keeps a significant plain NLM
/// weight.
fn temporal_conf_params(temporal_confidence: bool) -> NlmParams {
    NlmParams {
        temporal_radius: 1,
        search_radius: 1,
        patch_radius: 1,
        strength: 20.0,
        self_weight: 0.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq: Some(HqParams {
            auto_strength: false,
            noise_floor: false,
            sigma_override: Some(2.0 / 255.0),
            temporal_confidence,
            sigma_scale: 1.0,
        }),
    }
}

/// The side of the square [mismatched_previous] brightens.
const MISMATCH_SIDE: u32 = 320;
/// Where that square starts on both axes.
const MISMATCH_ORIGIN: u32 = 32;
/// Pixels [square_deviation] skips inside each edge of the square, past the motion pass's reach.
const MISMATCH_INSET: u32 = 128;

/// `frame` with a [MISMATCH_SIDE] square brightened by 0.05, whose middle no vector of the motion
/// pass reaches out of.
fn mismatched_previous(frame: &[f32], width: u32) -> Vec<f32> {
    let mut previous = frame.to_vec();
    let end = MISMATCH_ORIGIN + MISMATCH_SIDE;
    for y in MISMATCH_ORIGIN..end {
        for x in MISMATCH_ORIGIN..end {
            let index = (y * width + x) as usize;
            previous[index] += 0.05;
        }
    }

    previous
}

/// The mean absolute difference of two planes over the brightened square, less [MISMATCH_INSET]
/// pixels a side.
fn square_deviation(plane: &[f32], reference: &[f32], width: u32) -> f32 {
    let start = MISMATCH_ORIGIN + MISMATCH_INSET;
    let end = MISMATCH_ORIGIN + MISMATCH_SIDE - MISMATCH_INSET;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in start..end {
        for x in start..end {
            let index = (y * width + x) as usize;
            let difference = f64::from(plane[index] - reference[index]);
            sum += difference.abs();
            count += 1;
        }
    }

    let mean = sum / count as f64;
    mean as f32
}

/// The previous neighbour is brightened by 0.05 over one large square, so the motion pass's match in
/// its middle costs far past the grain level.
///
/// Without confidence, plain NLM still gives it a noticeable weight at this strength and the output
/// drifts from the output of a matching neighbour.
#[test]
fn hq_temporal_confidence_suppresses_mismatched_neighbour() {
    let client = make_client();
    let width = 384;
    let height = 384;

    let centre = make_uniform_frame(width, height, 1, 0.5);
    let mismatched = mismatched_previous(&centre, width);

    let run = |temporal_confidence: bool, previous: &[f32]| {
        let params = temporal_conf_params(temporal_confidence);
        let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
        denoiser.push_frame(previous);
        denoiser.push_frame(&centre);
        denoiser.push_frame(&centre);
        denoiser.denoise().unwrap().unwrap()
    };

    let matched_off = run(false, &centre);
    let matched_on = run(true, &centre);
    let off = run(false, &mismatched);
    let on = run(true, &mismatched);

    let off_deviation = square_deviation(&off, &matched_off, width);
    let on_deviation = square_deviation(&on, &matched_on, width);

    assert!(
        off_deviation > 5e-3,
        "without confidence weighting the mismatched neighbour should pull the \
         output measurably away, got deviation {off_deviation}"
    );
    assert!(
        on_deviation < off_deviation * 0.5,
        "confidence weighting should suppress the mismatched neighbour's \
         contribution: off deviation {off_deviation}, on deviation {on_deviation}"
    );
}

#[test]
fn hq_temporal_mc_confidence_smoke() {
    let params = NlmParams {
        temporal_radius: 1,
        hq: Some(HqParams::with_sigma(6.0 / 255.0)),
        ..base_params()
    };

    run_temporal_smoke(params, 64, 64);
}

/// The fold scales every reading and the scene sigma, so doubling `sigma_scale` exactly doubles the
/// folded estimate and quadruples `noise_offset`.
///
/// Checking both consumers from one fold shows the multiply sits before the median feeds either.
#[test]
fn hq_sigma_scale_multiplies_the_folded_estimate() {
    let client = make_client();
    let width = 32;
    let height = 32;
    let frames = grain_stream(width, height, 8.0 / 255.0);

    let run = |sigma_scale: f32| {
        let params = NlmParams {
            hq: Some(HqParams {
                auto_strength: true,
                noise_floor: true,
                sigma_override: None,
                temporal_confidence: true,
                sigma_scale,
            }),
            ..base_params()
        };

        let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
        let (_, _, snapshot) = last_streamed_output(&mut denoiser, &frames);

        let median = snapshot
            .median
            .expect("estimator should hold a value after one frame");
        (median[0], snapshot.derived.noise_offset)
    };

    let (folded_1x, offset_1x) = run(1.0);
    let (folded_2x, offset_2x) = run(2.0);

    assert!(
        (folded_2x - folded_1x * 2.0).abs() < folded_1x * 1e-4,
        "expected the folded estimate to scale exactly 2x: 1x={folded_1x}, 2x={folded_2x}"
    );
    assert!(
        (offset_2x - offset_1x * 4.0).abs() < offset_1x * 1e-4,
        "expected noise_offset to scale 4x (quadratic in sigma): 1x={offset_1x}, 2x={offset_2x}"
    );
}
