use super::reseed::*;
use super::*;

#[test]
fn reseed_matches_the_streaming_output_mid_clip() {
    let frame_layout = layout();
    let options = test_plane_options(2);
    let frames = ramp_clip(&frame_layout, 12);
    let streamed = stream_all(&options, &frames);

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let target_frame = 6;
    let window = window_of(&frames, target_frame, 2);
    let got = denoiser.reseed(&window).unwrap();

    assert_eq!(got.y, streamed[target_frame].y);
    assert_eq!(got.u, streamed[target_frame].u);
    assert_eq!(got.v, streamed[target_frame].v);
}

#[test]
fn reseed_matches_the_streaming_output_at_both_clip_edges() {
    let frame_layout = layout();
    let options = test_plane_options(2);
    let frames = ramp_clip(&frame_layout, 12);
    let streamed = stream_all(&options, &frames);
    let last = frames.len() - 1;

    for target_frame in [0usize, last] {
        let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
        let window = window_of(&frames, target_frame, 2);
        let got = denoiser.reseed(&window).unwrap();

        assert_eq!(
            got.y, streamed[target_frame].y,
            "luma mismatch at k = {target_frame}"
        );
        assert_eq!(
            got.u, streamed[target_frame].u,
            "u mismatch at k = {target_frame}"
        );
        assert_eq!(
            got.v, streamed[target_frame].v,
            "v mismatch at k = {target_frame}"
        );
    }
}

#[test]
fn reseed_recovers_a_host_poisoned_by_an_earlier_failure() {
    let frame_layout = layout();
    let options = test_plane_options(2);
    let frames = ramp_clip(&frame_layout, 12);

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    denoiser.host_mut().unwrap().poison_for_test();

    let window = window_of(&frames, 6, 2);
    let got = denoiser.reseed(&window).unwrap();

    assert!(!got.y.is_empty());
    assert!(!got.u.is_empty());
    assert!(!got.v.is_empty());
}

/// Plain nlmeans carries no noise state between frames, so repeated out-of-order reseeds on one
/// denoiser must match streaming.
///
/// The radius is wider and the clip longer and more shuffled than in any other reseed test here,
/// so a history-dependent regression has room to show.
#[test]
fn nlmeans_repeated_out_of_order_reseeds_match_streaming() {
    let frame_layout = layout();
    let options = test_plane_options(4);
    let frames = ramp_clip(&frame_layout, 24);
    let streamed = stream_all(&options, &frames);

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();

    // Skews late, like the VapourSynth plugin harness's shuffled order.
    let order = [
        18, 4, 23, 9, 12, 2, 20, 6, 15, 1, 22, 7, 17, 3, 11, 19, 0, 21, 8, 16, 5, 14, 10, 13,
    ];

    for &target_frame in &order {
        let window = window_of(&frames, target_frame, 4);
        let got = denoiser.reseed(&window).unwrap();

        assert_eq!(
            got.y, streamed[target_frame].y,
            "luma mismatch at k = {target_frame}"
        );
        assert_eq!(
            got.u, streamed[target_frame].u,
            "u mismatch at k = {target_frame}"
        );
        assert_eq!(
            got.v, streamed[target_frame].v,
            "v mismatch at k = {target_frame}"
        );
    }
}

#[test]
fn a_reseed_leaves_the_stream_positioned_for_the_next_frame() {
    let frame_layout = layout();
    let options = test_plane_options(2);
    let frames = ramp_clip(&frame_layout, 12);
    let streamed = stream_all(&options, &frames);
    let (target_frame, radius) = (6usize, 2usize);

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let window = window_of(&frames, target_frame, radius);
    denoiser.reseed(&window).unwrap();
    denoiser.push(&frames[target_frame + 1 + radius]).unwrap();
    let got = denoiser.recv().unwrap().expect("frame k + 1");

    assert_eq!(got.y, streamed[target_frame + 1].y);
}

#[test]
fn reseed_rejects_a_window_of_the_wrong_length() {
    let frame_layout = layout();
    let options = test_plane_options(2);
    let frames = ramp_clip(&frame_layout, 12);
    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();

    let error = denoiser.reseed(&frames[..3]).unwrap_err().to_string();

    assert!(
        error.contains("5"),
        "error should name the expected length, got {error}"
    );
}

/// Reseeds to `good_target`, tries a reseed whose window has one short U plane, then pushes the
/// next frame and returns its output.
///
#[test]
fn a_rejected_reseed_leaves_the_running_stream_untouched() {
    let frame_layout = layout();
    let options = test_plane_options(2);
    let frames = ramp_clip(&frame_layout, 12);

    let (expected, got) = next_frame_after_a_rejected_reseed(&options, &frames, 6, 3);

    assert_eq!(got.y, expected.y);
    assert_eq!(got.u, expected.u);
    assert_eq!(got.v, expected.v);
}

/// `ChannelIntent::Luma` passes chroma through, and a reseed primes every window frame.
///
/// The chroma paired with the denoised centre must be the centre frame's own, not a neighbour's.
#[test]
fn reseed_pairs_the_passthrough_plane_with_the_centre_frame() {
    let frame_layout = layout();
    let options = test_plane_options_with_intent(2, ChannelIntent::Luma);
    let frames = ramp_clip(&frame_layout, 12);
    let (target_frame, radius) = (6usize, 2usize);

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let window = window_of(&frames, target_frame, radius);
    let got = denoiser.reseed(&window).unwrap();

    assert_eq!(
        got.u, frames[target_frame].u,
        "u should pass through from the centre frame"
    );
    assert_eq!(
        got.v, frames[target_frame].v,
        "v should pass through from the centre frame"
    );
}

#[test]
fn reseed_pairs_the_passthrough_luma_plane_with_the_centre_frame() {
    let frame_layout = layout();
    let options = test_plane_options_with_intent(2, ChannelIntent::Chroma);
    let frames = ramp_clip(&frame_layout, 12);
    let (target_frame, radius) = (6usize, 2usize);

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let window = window_of(&frames, target_frame, radius);
    let got = denoiser.reseed(&window).unwrap();

    assert_eq!(
        got.y, frames[target_frame].y,
        "y should pass through from the centre frame"
    );
}

/// A single reseed only checks the plane paired with the target.
///
/// A pairing that drifts by a frame only shows on the next frame, once streaming resumes.
#[test]
fn reseed_then_streaming_keeps_the_passthrough_plane_aligned_on_the_next_frame() {
    let frame_layout = layout();
    let options = test_plane_options_with_intent(2, ChannelIntent::Luma);
    let frames = ramp_clip(&frame_layout, 12);
    let (target_frame, radius) = (6usize, 2usize);

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let window = window_of(&frames, target_frame, radius);
    denoiser.reseed(&window).unwrap();
    denoiser.push(&frames[target_frame + 1 + radius]).unwrap();
    let got = denoiser.recv().unwrap().expect("frame k + 1");

    assert_eq!(
        got.u,
        frames[target_frame + 1].u,
        "u should pass through from frame k + 1"
    );
    assert_eq!(
        got.v,
        frames[target_frame + 1].v,
        "v should pass through from frame k + 1"
    );
}

/// Temporal nl4d at `radius` with a pinned `sigma`.
///
/// HQ must return the same pixels for a frame whether it is reseeded or streamed.
#[test]
fn nlmeans_hq_pinned_reseed_matches_the_streaming_output_mid_clip() {
    let frame_layout = layout();
    let options = nlmeans_hq_pinned_plane_options(2);
    let frames = ramp_clip(&frame_layout, 16);
    let streamed = stream_all(&options, &frames);

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let target_frame = 8;
    let span = denoiser.window_span();
    let window = window_of_span(&frames, target_frame, span);
    let got = denoiser.reseed(&window).unwrap();

    assert_eq!(got.y, streamed[target_frame].y);
    assert_eq!(got.u, streamed[target_frame].u);
    assert_eq!(got.v, streamed[target_frame].v);
}

#[test]
fn nlmeans_hq_pinned_reseed_matches_the_streaming_output_at_both_clip_edges() {
    let frame_layout = layout();
    let options = nlmeans_hq_pinned_plane_options(2);
    let frames = ramp_clip(&frame_layout, 16);
    let streamed = stream_all(&options, &frames);
    let last = frames.len() - 1;

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let outputs = reseed_clipped(&mut denoiser, &frames, last);
    let got = &outputs[0];

    assert_eq!(got.y, streamed[last].y, "luma mismatch at the ahead edge");
    assert_eq!(got.u, streamed[last].u, "u mismatch at the ahead edge");
    assert_eq!(got.v, streamed[last].v, "v mismatch at the ahead edge");

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let outputs = reseed_clipped(&mut denoiser, &frames, 0);
    let got = &outputs[0];

    assert_eq!(got.y, streamed[0].y, "luma mismatch at the behind edge");
    assert_eq!(got.u, streamed[0].u, "u mismatch at the behind edge");
    assert_eq!(got.v, streamed[0].v, "v mismatch at the behind edge");
}

/// Drives one denoiser through a shuffled order with a mix of `push` and `reseed`, comparing every
/// frame with a true stream.
///
/// A single reseed, or a reseed then one push, passes without exercising this. It takes a longer,
/// repeatedly reseeded run to expose state that a reseed fails to clear.
#[test]
fn nlmeans_hq_pinned_repeated_out_of_order_access_matches_streaming() {
    let frame_layout = layout();
    let options = nlmeans_hq_pinned_plane_options(2);
    let frames = ramp_clip(&frame_layout, 14);
    let streamed = stream_all(&options, &frames);

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let span = denoiser.window_span();

    // The VapourSynth plugin harness's exact shuffled order.
    let order = [9usize, 0, 13, 4, 5, 6, 1, 12, 2, 11, 3, 10, 7, 8];
    let outputs = render_sequence(&mut denoiser, &frames, span, &order);

    for (got, &frame_index) in outputs.iter().zip(&order) {
        let expected = &streamed[frame_index];

        assert_eq!(got.y, expected.y, "luma mismatch at n = {frame_index}");
        assert_eq!(got.u, expected.u, "u mismatch at n = {frame_index}");
        assert_eq!(got.v, expected.v, "v mismatch at n = {frame_index}");
    }
}

#[test]
fn nlmeans_hq_pinned_fast_path_agrees_with_reseed_at_the_next_frame() {
    let frame_layout = layout();
    let options = nlmeans_hq_pinned_plane_options(2);
    let frames = ramp_clip(&frame_layout, 16);
    let target_frame = 8usize;

    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let span = denoiser.window_span();
    let window = window_of_span(&frames, target_frame, span);
    denoiser.reseed(&window).unwrap();
    denoiser.push(&frames[target_frame + 1 + span.ahead]).unwrap();
    let via_fast_path = denoiser.recv().unwrap().expect("frame k + 1");

    let mut fresh = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let next_window = window_of_span(&frames, target_frame + 1, span);
    let via_reseed = fresh.reseed(&next_window).unwrap();

    assert_eq!(via_fast_path.y, via_reseed.y);
    assert_eq!(via_fast_path.u, via_reseed.u);
    assert_eq!(via_fast_path.v, via_reseed.v);
}

/// After a reseed at frame 11 of a 14-frame clip, the two pushed frames that follow are compared
/// with the same policy run from frame 0.
#[test]
fn nlmeans_hq_pinned_sequential_run_after_a_seek_stays_correct() {
    let frame_layout = layout();
    let options = nlmeans_hq_pinned_plane_options(2);
    let frames = ramp_clip(&frame_layout, 14);

    let mut linear = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let span = linear.window_span();
    let linear_order: Vec<usize> = (0..frames.len()).collect();
    let linear_out = render_sequence(&mut linear, &frames, span, &linear_order);

    let mut seeked = PlanarDenoiser::create(&options, frame_layout).unwrap();
    let seeked_out = render_sequence(&mut seeked, &frames, span, &[11, 12, 13]);

    for (i, frame_index) in [12usize, 13].into_iter().enumerate() {
        let got = &seeked_out[i + 1];
        let expected = &linear_out[frame_index];

        assert_eq!(got.y, expected.y, "luma mismatch at n = {frame_index}");
        assert_eq!(got.u, expected.u, "u mismatch at n = {frame_index}");
        assert_eq!(got.v, expected.v, "v mismatch at n = {frame_index}");
    }
}

/// The same check at 160x120.
#[test]
fn nlmeans_hq_pinned_sequential_run_after_a_seek_stays_correct_at_harness_size() {
    let harness_layout = FrameLayout {
        width: 160,
        height: 120,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    };
    let options = nlmeans_hq_pinned_plane_options(2);
    let frames = ramp_clip(&harness_layout, 14);

    let mut linear = PlanarDenoiser::create(&options, harness_layout).unwrap();
    let span = linear.window_span();
    let linear_order: Vec<usize> = (0..frames.len()).collect();
    let linear_out = render_sequence(&mut linear, &frames, span, &linear_order);

    let mut seeked = PlanarDenoiser::create(&options, harness_layout).unwrap();
    let seeked_out = render_sequence(&mut seeked, &frames, span, &[11, 12, 13]);

    for (i, frame_index) in [12usize, 13].into_iter().enumerate() {
        let got = &seeked_out[i + 1];
        let expected = &linear_out[frame_index];

        assert_eq!(got.y, expected.y, "luma mismatch at n = {frame_index}");
        assert_eq!(got.u, expected.u, "u mismatch at n = {frame_index}");
        assert_eq!(got.v, expected.v, "v mismatch at n = {frame_index}");
    }
}
