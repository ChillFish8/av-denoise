use av_denoise_core::{Nl4dOptions, NlmeansHqOptions};

use super::reseed::{
    clipped_output_count,
    layout,
    ramp_clip,
    render_sequence,
    reseed_clipped,
    stream_all,
    test_plane_options,
    window_of_span,
};
use crate::planar::{ChannelIntent, PlanarDenoiser, PlaneOptions};
use crate::{Algorithm, DenoisingMode};

/// Temporal nl4d at `radius`, measuring the noise.
fn nl4d_measured_options(radius: u32) -> PlaneOptions {
    let nl4d_options = Nl4dOptions::default();

    PlaneOptions {
        algorithm: Algorithm::Nl4d(nl4d_options),
        ..test_plane_options(radius)
    }
}

/// Temporal nlmeans HQ at `radius`, measuring the noise.
fn nlmeans_hq_measured_options(radius: u32) -> PlaneOptions {
    let hq_options = NlmeansHqOptions::default();

    PlaneOptions {
        algorithm: Algorithm::NlmeansHq(hq_options),
        ..test_plane_options(radius)
    }
}

/// `options` for each intent, so the passthrough planes are checked as well as the denoised ones.
fn every_intent(options: PlaneOptions) -> [PlaneOptions; 3] {
    let intents = [
        ChannelIntent::LumaChroma,
        ChannelIntent::Luma,
        ChannelIntent::Chroma,
    ];

    intents.map(|intent| PlaneOptions {
        intent,
        ..options.clone()
    })
}

#[test]
fn a_measured_nl4d_reseed_matches_streaming_at_every_frame() {
    let frame_layout = layout();

    let base_options = nl4d_measured_options(2);
    for options in every_intent(base_options) {
        for clip_len in [7usize, 30] {
            let frames = ramp_clip(&frame_layout, clip_len);
            let streamed = stream_all(&options, &frames);
            assert_eq!(streamed.len(), clip_len);

            for target_frame in 0..clip_len {
                let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
                let got = reseed_clipped(&mut denoiser, &frames, target_frame);

                let intent = options.intent;
                let expected_len = clipped_output_count(&denoiser, clip_len, target_frame);
                assert_eq!(
                    got.len(),
                    expected_len,
                    "{intent:?} len={clip_len} k={target_frame}"
                );

                for (offset, planes) in got.iter().enumerate() {
                    let index = target_frame + offset;
                    let label = format!("{intent:?} len={clip_len} k={target_frame} frame {index}");
                    assert_eq!(planes.y, streamed[index].y, "{label} luma");
                    assert_eq!(planes.u, streamed[index].u, "{label} u");
                    assert_eq!(planes.v, streamed[index].v, "{label} v");
                }
            }
        }
    }
}

#[test]
fn a_measured_nl4d_sequential_run_after_a_seek_matches_a_linear_run() {
    let frame_layout = layout();
    let options = nl4d_measured_options(2);
    let frames = ramp_clip(&frame_layout, 14);

    let mut linear = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let span = linear.window_span();
    let linear_order: Vec<usize> = (0..frames.len()).collect();
    let linear_out = render_sequence(&mut linear, &frames, span, &linear_order);

    let mut seeked = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let seeked_order = [11usize, 12, 13];
    let seeked_out = render_sequence(&mut seeked, &frames, span, &seeked_order);

    for (got, &frame_index) in seeked_out.iter().zip(&seeked_order) {
        let expected = &linear_out[frame_index];

        assert_eq!(got.y, expected.y, "luma mismatch at n = {frame_index}");
        assert_eq!(got.u, expected.u, "u mismatch at n = {frame_index}");
        assert_eq!(got.v, expected.v, "v mismatch at n = {frame_index}");
    }
}

#[test]
fn a_measured_nl4d_shuffled_run_matches_a_linear_run() {
    let frame_layout = layout();
    let options = nl4d_measured_options(2);
    let frames = ramp_clip(&frame_layout, 14);

    let mut linear = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let span = linear.window_span();
    let linear_order: Vec<usize> = (0..frames.len()).collect();
    let linear_out = render_sequence(&mut linear, &frames, span, &linear_order);

    // The VapourSynth plugin harness's exact shuffled order.
    let shuffled_order = [9usize, 0, 13, 4, 5, 6, 1, 12, 2, 11, 3, 10, 7, 8];
    let mut shuffled = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let shuffled_out = render_sequence(&mut shuffled, &frames, span, &shuffled_order);

    for (got, &frame_index) in shuffled_out.iter().zip(&shuffled_order) {
        let expected = &linear_out[frame_index];

        assert_eq!(got.y, expected.y, "luma mismatch at n = {frame_index}");
        assert_eq!(got.u, expected.u, "u mismatch at n = {frame_index}");
        assert_eq!(got.v, expected.v, "v mismatch at n = {frame_index}");
    }
}

#[test]
fn a_measured_nlmeans_hq_reseed_matches_the_streaming_output_mid_clip() {
    let frame_layout = layout();

    let base_options = nlmeans_hq_measured_options(2);
    for options in every_intent(base_options) {
        let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
        let span = denoiser.window_span();
        let target_frame = span.behind + 2;
        let frames = ramp_clip(&frame_layout, target_frame + span.ahead + 3);
        let streamed = stream_all(&options, &frames);

        let window = window_of_span(&frames, target_frame, span);
        let got = denoiser.reseed(&window).unwrap();

        let intent = options.intent;
        assert_eq!(got.y, streamed[target_frame].y, "{intent:?} luma");
        assert_eq!(got.u, streamed[target_frame].u, "{intent:?} u");
        assert_eq!(got.v, streamed[target_frame].v, "{intent:?} v");
    }
}

#[test]
fn a_measured_nlmeans_hq_reseed_matches_the_streaming_output_at_both_clip_edges() {
    let frame_layout = layout();
    let options = nlmeans_hq_measured_options(2);
    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let span_frames = denoiser.window_span().frame_count();
    let frames = ramp_clip(&frame_layout, span_frames + 4);
    let streamed = stream_all(&options, &frames);
    let last = frames.len() - 1;

    let outputs = reseed_clipped(&mut denoiser, &frames, last);
    let got = &outputs[0];

    assert_eq!(got.y, streamed[last].y, "luma mismatch at the ahead edge");
    assert_eq!(got.u, streamed[last].u, "u mismatch at the ahead edge");
    assert_eq!(got.v, streamed[last].v, "v mismatch at the ahead edge");

    let outputs = reseed_clipped(&mut denoiser, &frames, 0);
    let got = &outputs[0];

    assert_eq!(got.y, streamed[0].y, "luma mismatch at the behind edge");
    assert_eq!(got.u, streamed[0].u, "u mismatch at the behind edge");
    assert_eq!(got.v, streamed[0].v, "v mismatch at the behind edge");
}

#[test]
fn held_frames_from_the_options_match_the_built_denoiser() {
    let frame_layout = layout();
    let nl4d_pinned = Nl4dOptions {
        sigma: Some(0.03),
        ..Nl4dOptions::default()
    };
    let option_sets = [
        test_plane_options(2),
        nlmeans_hq_measured_options(2),
        nl4d_measured_options(2),
        PlaneOptions {
            algorithm: Algorithm::Nl4d(nl4d_pinned),
            ..test_plane_options(3)
        },
        PlaneOptions {
            intent: ChannelIntent::Chroma,
            ..nl4d_measured_options(1)
        },
        PlaneOptions {
            mode: DenoisingMode::Spacial,
            ..nlmeans_hq_measured_options(0)
        },
    ];

    for options in option_sets {
        let denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
        let span = denoiser.window_span();
        let held = options.max_held_frames(frame_layout);

        assert_eq!(held, span.ahead, "{:?} at {:?}", options.algorithm, options.mode);
    }
}
