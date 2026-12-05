use cubecl::prelude::*;
use cubecl::server::Handle;

use super::helpers::{
    centre,
    make_client,
    make_noisy_gaussian_frame,
    normalise_with_ingest,
    read_interleaved,
    uncentre,
    upload_planes,
};
use crate::bench_api::HostIo;
use crate::engine::{DevicePlane, PassEngine, PassGeometry, SampleFormat};
use crate::error::Error;
use crate::nlmeans::denoiser::lookahead_frames;
use crate::nlmeans::{
    ChannelMode,
    DenoisingMode,
    HqParams,
    MotionCompensationMode,
    NlmDenoiser,
    Nlmeans,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    resolve_params,
};

const WIDTH: u32 = 48;
const HEIGHT: u32 = 40;
/// The frames the noise look-ahead of a measuring engine at `radius` holds.
fn lookahead(radius: u32) -> usize {
    lookahead_frames(radius) as usize
}

fn geometry(channels: ChannelMode) -> PassGeometry {
    PassGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
    }
}

fn hq(radius: u32) -> NlmeansAlgorithm {
    let mode = match radius {
        0 => DenoisingMode::Spacial,
        radius => DenoisingMode::Temporal { radius },
    };
    let nlm_options = NlmeansOptions {
        mode,
        ..NlmeansOptions::default()
    };

    NlmeansAlgorithm::Hq(NlmeansHqOptions {
        nlm: nlm_options,
        ..NlmeansHqOptions::default()
    })
}

/// [hq] with the sigma pinned, so the front measures nothing and has no look-ahead.
fn pinned_hq(radius: u32) -> NlmeansAlgorithm {
    let NlmeansAlgorithm::Hq(options) = hq(radius) else {
        unreachable!("hq builds the HQ algorithm");
    };

    let hq_params = HqParams {
        sigma_override: Some(0.03),
        ..options.hq
    };

    NlmeansAlgorithm::Hq(NlmeansHqOptions {
        hq: hq_params,
        ..options
    })
}

fn frames(count: usize, channels: u32) -> Vec<Vec<f32>> {
    (0..count)
        .map(|index| {
            let base = 0.3 + index as f32 * 0.01;
            make_noisy_gaussian_frame(WIDTH, HEIGHT, channels, base, &[0.03])
        })
        .collect()
}

/// Emits one frame and moves it back to between 0 and 1.
fn emit(engine: &mut Nlmeans, client: &Client, channel_count: usize) -> Vec<f32> {
    let pixels = (WIDTH * HEIGHT) as usize;
    let outputs: Vec<Handle> = (0..channel_count).map(|_| client.empty(pixels * 4)).collect();
    let planes: Vec<_> = outputs
        .iter()
        .map(|handle| DevicePlane::new(handle, WIDTH, HEIGHT))
        .collect();

    engine.emit_into(&planes).expect("emit");

    let mut output = read_interleaved(client, &outputs);
    uncentre(&mut output, channel_count);

    output
}

/// Pushes `frames` in order until one is ready, leaving it unemitted, and returns the pushes made.
fn push_until_ready(engine: &mut Nlmeans, client: &Client, frames: &[Vec<f32>]) -> usize {
    for (index, frame) in frames.iter().enumerate() {
        let ready = push_frame(engine, client, frame, 1);
        if ready == 1 {
            return index + 1;
        }
    }

    panic!("no frame was ready after {} pushes", frames.len());
}

/// Centres and pushes one frame, returning how many frames the engine reports ready.
fn push_frame(engine: &mut Nlmeans, client: &Client, frame: &[f32], channel_count: usize) -> usize {
    let centred = centre(frame, channel_count);
    let handles = upload_planes(client, &centred, channel_count);
    let planes: Vec<_> = handles
        .iter()
        .map(|handle| DevicePlane::new(handle, WIDTH, HEIGHT))
        .collect();

    engine.push(&planes).expect("push")
}

fn try_push_context(engine: &mut Nlmeans, client: &Client, frame: &[f32]) -> Result<(), Error> {
    let handles = upload_planes(client, frame, 1);
    let planes = [DevicePlane::new(&handles[0], WIDTH, HEIGHT)];

    engine.push_context(&planes)
}

fn push_and_emit(
    engine: &mut Nlmeans,
    client: &Client,
    frame: &[f32],
    channel_count: usize,
    outputs: &mut Vec<Vec<f32>>,
) {
    let ready = push_frame(engine, client, frame, channel_count);
    for _ in 0..ready {
        let output = emit(engine, client, channel_count);
        outputs.push(output);
    }
}

fn finish_and_emit(engine: &mut Nlmeans, client: &Client, channel_count: usize, outputs: &mut Vec<Vec<f32>>) {
    let tail = engine.finish().expect("finish");
    for _ in 0..tail {
        let output = emit(engine, client, channel_count);
        outputs.push(output);
    }
}

/// Pushes every frame through `engine`, then the tail, returning each emitted frame.
fn drive(engine: &mut Nlmeans, client: &Client, frames: &[Vec<f32>], channel_count: usize) -> Vec<Vec<f32>> {
    let mut outputs = Vec::new();

    for frame in frames {
        push_and_emit(engine, client, frame, channel_count, &mut outputs);
    }

    finish_and_emit(engine, client, channel_count, &mut outputs);

    outputs
}

fn build_engine(client: &Client, radius: u32, channels: ChannelMode) -> Nlmeans {
    let algorithm = hq(radius);
    let geometry = geometry(channels);

    Nlmeans::new(client, algorithm, geometry).expect("build")
}

fn run_engine(radius: u32, channels: ChannelMode, frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let client = make_client();
    let channel_count = channels.count() as usize;
    let mut engine = build_engine(&client, radius, channels);

    drive(&mut engine, &client, frames, channel_count)
}

fn run_oracle(radius: u32, channels: ChannelMode, frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let client = make_client();
    let algorithm = hq(radius);
    let params = resolve_params(&algorithm, channels);
    let mut denoiser = NlmDenoiser::new(&client, params, WIDTH, HEIGHT);
    let channel_count = channels.count() as usize;
    let mut outputs = Vec::new();

    for frame in frames {
        let centred = centre(frame, channel_count);
        denoiser.push_frame(&centred);

        let output = denoiser.denoise().expect("denoise");
        if let Some(mut samples) = output {
            uncentre(&mut samples, channel_count);
            outputs.push(samples);
        }
    }

    let collect = |output: &[f32]| {
        let mut samples = output.to_vec();
        uncentre(&mut samples, channel_count);
        outputs.push(samples);
    };
    denoiser.flush(collect).expect("flush");

    outputs
}

#[test]
fn spatial_luma_matches_the_oracle() {
    let frames = frames(4, 1);
    let actual = run_engine(0, ChannelMode::Luma, &frames);
    let expected = run_oracle(0, ChannelMode::Luma, &frames);
    assert_eq!(actual, expected);
}

#[test]
fn temporal_chroma_matches_the_oracle_including_the_tail() {
    let frames = frames(8, 2);
    let actual = run_engine(2, ChannelMode::Chroma, &frames);
    let expected = run_oracle(2, ChannelMode::Chroma, &frames);
    assert_eq!(actual.len(), 8);
    assert_eq!(actual, expected);
}

#[test]
fn a_stream_shorter_than_the_window_matches_the_oracle() {
    let frames = frames(2, 1);
    let actual = run_engine(2, ChannelMode::Luma, &frames);
    let expected = run_oracle(2, ChannelMode::Luma, &frames);
    assert_eq!(actual.len(), 2);
    assert_eq!(actual, expected);
}

#[test]
fn a_second_stream_after_finish_matches_a_fresh_engine() {
    let frames = frames(6, 1);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);

    drive(&mut engine, &client, &frames, 1);
    let second = drive(&mut engine, &client, &frames, 1);

    let fresh = run_engine(2, ChannelMode::Luma, &frames);
    assert_eq!(second, fresh);
}

/// Pushes `frames` with `push_context`.
fn push_context_frames(engine: &mut Nlmeans, client: &Client, frames: &[Vec<f32>]) {
    for frame in frames {
        let pushed = try_push_context(engine, client, frame);
        pushed.expect("push context");
    }
}

#[test]
fn push_context_then_one_push_matches_the_streaming_centre() {
    let radius = 2u32;
    let client = make_client();
    let mut engine = build_engine(&client, radius, ChannelMode::Luma);
    let span = engine.window_span();
    let context = span.behind + span.ahead;
    let frame_count = span.frame_count();
    let frames = frames(frame_count, 1);

    push_context_frames(&mut engine, &client, &frames[..context]);

    let ready = push_frame(&mut engine, &client, &frames[context], 1);
    assert_eq!(ready, 1);

    let actual = emit(&mut engine, &client, 1);
    let expected = run_oracle(radius, ChannelMode::Luma, &frames);
    assert_eq!(actual, expected[span.behind]);
}

#[test]
fn a_span_of_context_emits_no_frame_before_the_target() {
    let radius = 2u32;
    let client = make_client();
    let mut engine = build_engine(&client, radius, ChannelMode::Luma);
    let span = engine.window_span();
    let context = span.behind + span.ahead;
    let frames = frames(context + 5, 1);

    push_context_frames(&mut engine, &client, &frames[..context]);

    let mut outputs = Vec::new();
    for frame in &frames[context..] {
        push_and_emit(&mut engine, &client, frame, 1, &mut outputs);
    }

    finish_and_emit(&mut engine, &client, 1, &mut outputs);

    let expected = run_oracle(radius, ChannelMode::Luma, &frames);
    assert_eq!(outputs.len(), frames.len() - span.behind);
    assert_eq!(outputs, expected[span.behind..]);
}

#[test]
fn push_context_after_a_push_is_refused_and_changes_no_state() {
    let frames = frames(6, 1);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);
    let mut outputs = Vec::new();

    for (index, frame) in frames.iter().enumerate() {
        push_and_emit(&mut engine, &client, frame, 1, &mut outputs);

        if index == 2 {
            let refused = try_push_context(&mut engine, &client, &frames[5]);
            assert!(matches!(refused, Err(Error::ContextAfterPush)));
        }
    }

    finish_and_emit(&mut engine, &client, 1, &mut outputs);

    let expected = run_oracle(2, ChannelMode::Luma, &frames);
    assert_eq!(outputs, expected);
}

#[test]
fn push_context_is_allowed_again_after_reset() {
    let frames = frames(2, 1);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);

    push_frame(&mut engine, &client, &frames[0], 1);
    engine.reset();

    let context = try_push_context(&mut engine, &client, &frames[1]);
    assert!(context.is_ok());
}

#[test]
fn push_context_is_allowed_again_after_the_tail_is_emitted() {
    let frames = frames(4, 1);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);

    drive(&mut engine, &client, &frames, 1);

    let context = try_push_context(&mut engine, &client, &frames[0]);
    assert!(context.is_ok());
}

#[test]
fn push_context_is_allowed_again_after_a_finish_with_no_tail() {
    let frames = frames(2, 1);
    let client = make_client();
    let mut engine = build_engine(&client, 0, ChannelMode::Luma);

    drive(&mut engine, &client, &frames, 1);

    let context = try_push_context(&mut engine, &client, &frames[0]);
    assert!(context.is_ok());
}

#[test]
fn push_before_emitting_returns_outputs_pending_and_keeps_the_frame() {
    let frame_count = lookahead(0) + 1;
    let frames = frames(frame_count, 1);
    let client = make_client();
    let mut engine = build_engine(&client, 0, ChannelMode::Luma);

    let ready = push_until_ready(&mut engine, &client, &frames);
    assert_eq!(ready, frame_count);

    let handles = upload_planes(&client, &frames[0], 1);
    let planes = [DevicePlane::new(&handles[0], WIDTH, HEIGHT)];
    let second = engine.push(&planes);
    assert!(matches!(second, Err(Error::OutputsPending)));

    let output = emit(&mut engine, &client, 1);
    let expected = run_oracle(0, ChannelMode::Luma, &frames);
    assert_eq!(output, expected[0]);
}

#[test]
fn finish_while_a_frame_is_ready_returns_outputs_pending() {
    let frame_count = lookahead(0) + 1;
    let frames = frames(frame_count, 1);
    let client = make_client();
    let mut engine = build_engine(&client, 0, ChannelMode::Luma);

    let ready = push_until_ready(&mut engine, &client, &frames);
    assert_eq!(ready, frame_count);

    let finished = engine.finish();
    assert!(matches!(finished, Err(Error::OutputsPending)));
}

fn engine_owing_a_tail(client: &Client) -> (Nlmeans, usize) {
    let frames = frames(4, 1);
    let mut engine = build_engine(client, 1, ChannelMode::Luma);
    let mut outputs = Vec::new();

    for frame in &frames {
        push_and_emit(&mut engine, client, frame, 1, &mut outputs);
    }

    let tail = engine.finish().expect("finish");
    assert!(tail > 0);

    (engine, tail)
}

#[test]
fn push_while_a_tail_is_owed_returns_outputs_pending() {
    let client = make_client();
    let (mut engine, _tail) = engine_owing_a_tail(&client);
    let frame = frames(1, 1);
    let handles = upload_planes(&client, &frame[0], 1);
    let planes = [DevicePlane::new(&handles[0], WIDTH, HEIGHT)];

    let pushed = engine.push(&planes);
    assert!(matches!(pushed, Err(Error::OutputsPending)));
}

#[test]
fn emit_after_the_last_tail_frame_returns_nothing_to_emit() {
    let client = make_client();
    let (mut engine, tail) = engine_owing_a_tail(&client);

    for _ in 0..tail {
        emit(&mut engine, &client, 1);
    }

    let output = client.empty((WIDTH * HEIGHT * 4) as usize);
    let planes = [DevicePlane::new(&output, WIDTH, HEIGHT)];
    let emitted = engine.emit_into(&planes);
    assert!(matches!(emitted, Err(Error::NothingToEmit)));
}

#[test]
fn misuse_errors_do_not_poison() {
    let client = make_client();
    let mut engine = build_engine(&client, 0, ChannelMode::Luma);
    let output = client.empty((WIDTH * HEIGHT * 4) as usize);
    let planes = [DevicePlane::new(&output, WIDTH, HEIGHT)];

    let nothing = engine.emit_into(&planes);
    assert!(matches!(nothing, Err(Error::NothingToEmit)));

    let wrong_count = engine.push(&[]);
    assert!(matches!(wrong_count, Err(Error::PlaneMismatch(_))));

    let frame_count = lookahead(0) + 1;
    let frames = frames(frame_count, 1);
    let ready = push_until_ready(&mut engine, &client, &frames);
    assert_eq!(ready, frame_count);
}

#[test]
fn a_plane_mismatch_mid_stream_changes_no_state() {
    let frames = frames(6, 1);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);
    let mut outputs = Vec::new();

    for (index, frame) in frames.iter().enumerate() {
        push_and_emit(&mut engine, &client, frame, 1, &mut outputs);

        if index == 3 {
            let wrong_count = engine.push(&[]);
            assert!(matches!(wrong_count, Err(Error::PlaneMismatch(_))));
        }
    }

    finish_and_emit(&mut engine, &client, 1, &mut outputs);

    let expected = run_oracle(2, ChannelMode::Luma, &frames);
    assert_eq!(outputs, expected);
}

#[test]
fn a_gpu_failure_poisons_until_reset() {
    let client = make_client();
    let mut engine = build_engine(&client, 0, ChannelMode::Luma);

    let failure = engine.fail_through_guard_for_test();
    assert!(matches!(failure, Err(Error::Gpu(_))));

    let frame_count = lookahead(0) + 1;
    let frames = frames(frame_count, 1);
    let handles = upload_planes(&client, &frames[0], 1);
    let input = [DevicePlane::new(&handles[0], WIDTH, HEIGHT)];
    let pushed = engine.push(&input);
    assert!(matches!(pushed, Err(Error::NeedsReset)));

    engine.reset();
    let ready = push_until_ready(&mut engine, &client, &frames);
    assert_eq!(ready, frame_count);
}

#[test]
fn reset_mid_stream_with_a_ready_frame_matches_a_fresh_engine() {
    let frames = frames(6 + lookahead(2), 1);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);

    let ready = push_until_ready(&mut engine, &client, &frames);
    assert_eq!(ready, 3 + lookahead(2));

    engine.reset();
    let second = drive(&mut engine, &client, &frames, 1);

    let fresh = run_engine(2, ChannelMode::Luma, &frames);
    assert_eq!(second, fresh);
}

/// Pushes each input, then the tail, emitting every frame as `u8` planes.
fn drive_u8(engine: &mut Nlmeans, client: &Client, inputs: &[Handle]) -> Vec<Vec<u8>> {
    let pixels = (WIDTH * HEIGHT) as usize;
    let mut outputs = Vec::new();

    for input in inputs {
        let planes = [DevicePlane::new(input, WIDTH, HEIGHT)];
        let ready = engine.push(&planes).expect("push");
        emit_u8(engine, client, ready, pixels, &mut outputs);
    }

    let tail = engine.finish().expect("finish");
    emit_u8(engine, client, tail, pixels, &mut outputs);

    outputs
}

fn emit_u8(
    engine: &mut Nlmeans,
    client: &Client,
    frame_count: usize,
    pixels: usize,
    outputs: &mut Vec<Vec<u8>>,
) {
    for _ in 0..frame_count {
        let output = client.empty(pixels);
        let planes = [DevicePlane::new(&output, WIDTH, HEIGHT)];
        engine.emit_into(&planes).expect("emit");

        let bytes = client.read_one(output).expect("read");
        outputs.push(bytes.to_vec());
    }
}

#[test]
fn u8_input_matches_f32_input_from_the_ingest_kernel() {
    let client = make_client();
    let codes: Vec<Vec<u8>> = (0..6)
        .map(|frame_index| {
            (0..WIDTH * HEIGHT)
                .map(|index| ((index + frame_index * 7) % 251) as u8)
                .collect()
        })
        .collect();
    let u8_inputs: Vec<Handle> = codes
        .iter()
        .map(|frame| client.create_from_slice(frame))
        .collect();
    let f32_inputs: Vec<Handle> = codes
        .iter()
        .map(|frame| {
            let normalised = normalise_with_ingest(&client, frame, WIDTH, HEIGHT);
            let bytes = f32::as_bytes(&normalised);
            client.create_from_slice(bytes)
        })
        .collect();

    let u8_geometry = PassGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels: ChannelMode::Luma,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
    };
    let f32_geometry = PassGeometry {
        input: SampleFormat::F32,
        ..u8_geometry
    };
    let u8_algorithm = hq(2);
    let f32_algorithm = hq(2);
    let mut u8_engine = Nlmeans::new(&client, u8_algorithm, u8_geometry).expect("build u8");
    let mut f32_engine = Nlmeans::new(&client, f32_algorithm, f32_geometry).expect("build f32");

    let u8_frames = drive_u8(&mut u8_engine, &client, &u8_inputs);
    let f32_frames = drive_u8(&mut f32_engine, &client, &f32_inputs);
    assert_eq!(u8_frames.len(), 6);
    assert_eq!(u8_frames, f32_frames);
}

#[test]
fn a_plane_past_u32_pixels_is_invalid_geometry() {
    let client = make_client();
    let oversized = PassGeometry {
        width: 65_536,
        height: 65_536,
        ..geometry(ChannelMode::Luma)
    };

    let algorithm = hq(0);
    let built = Nlmeans::new(&client, algorithm, oversized);
    assert!(matches!(built, Err(Error::InvalidGeometry(_))));
}

/// Each 32768x16384 chroma frame stores 2^30 elements, so a five-frame ring passes `u32::MAX`.
#[test]
fn a_ring_past_u32_elements_is_invalid_geometry() {
    let client = make_client();
    let oversized = PassGeometry {
        width: 32_768,
        height: 16_384,
        ..geometry(ChannelMode::Chroma)
    };

    let algorithm = hq(2);
    let built = Nlmeans::new(&client, algorithm, oversized);
    assert!(matches!(built, Err(Error::InvalidGeometry(_))));
}

/// A 32768x24576 luma frame ring of five frames fits in `u32`, but its two-level pyramid ring holds
/// 1.25 times as many elements and does not.
///
/// The sigma is pinned, so no noise look-ahead ring is sized first.
#[test]
fn a_motion_pyramid_past_u32_elements_is_invalid_geometry() {
    let client = make_client();
    let oversized = PassGeometry {
        width: 32_768,
        height: 24_576,
        ..geometry(ChannelMode::Luma)
    };
    let nlm_options = NlmeansOptions {
        mode: DenoisingMode::Temporal { radius: 2 },
        motion_compensation: MotionCompensationMode::mvtools_default(),
        ..NlmeansOptions::default()
    };
    let hq = HqParams {
        sigma_override: Some(4.0 / 255.0),
        ..HqParams::default()
    };
    let algorithm = NlmeansAlgorithm::Hq(NlmeansHqOptions { nlm: nlm_options, hq });

    let built = Nlmeans::new(&client, algorithm, oversized);
    let Err(Error::InvalidGeometry(message)) = built else {
        panic!("expected InvalidGeometry");
    };
    assert!(message.contains("pyramid"), "{message}");
}

#[test]
fn hd_and_4k_geometries_construct() {
    let client = make_client();

    for (width, height) in [(1920, 1080), (3840, 2160)] {
        let sized = PassGeometry {
            width,
            height,
            ..geometry(ChannelMode::Luma)
        };

        let algorithm = hq(2);
        let built = Nlmeans::new(&client, algorithm, sized);
        assert!(built.is_ok(), "{width}x{height} failed to construct");
    }
}

#[test]
fn window_span_and_held_frames_add_the_lookahead_to_the_radius() {
    let client = make_client();
    let engine = build_engine(&client, 3, ChannelMode::Luma);
    let span = engine.window_span();
    let expected = 3 + lookahead(3);
    assert_eq!((span.behind, span.ahead), (expected, expected));

    let held = engine.max_held_frames();
    assert_eq!(held, expected);

    let hq_options = hq(3);
    let computed = Nlmeans::held_frames_for(&hq_options, ChannelMode::Luma);
    assert_eq!(computed, expected);
}

#[test]
fn window_span_and_held_frames_follow_the_radius_without_a_lookahead() {
    let client = make_client();
    let pinned = pinned_hq(3);
    let geometry = geometry(ChannelMode::Luma);
    let engine = Nlmeans::new(&client, pinned, geometry).expect("build");
    let span = engine.window_span();
    assert_eq!((span.behind, span.ahead), (3, 3));

    let held = engine.max_held_frames();
    assert_eq!(held, 3);

    let pinned_options = pinned_hq(3);
    let computed = Nlmeans::held_frames_for(&pinned_options, ChannelMode::Luma);
    assert_eq!(computed, 3);
}
