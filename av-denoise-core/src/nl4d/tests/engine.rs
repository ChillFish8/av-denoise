use std::ops::RangeInclusive;

use super::helpers::{make_client, noisy_frames, upload_gpu_planes};
use crate::bench_api::HostIo;
use crate::engine::io::{IngestTarget, ingest};
use crate::engine::{EdgePadding, PassGeometry, SampleFormat};
use crate::error::Error;
use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
use crate::nl4d::grain::GrainChunk;
use crate::nl4d::{Nl4d, Nl4dDenoiser, Nl4dOptions, StabiliseStrength, resolve_params};
use crate::nlmeans::ChannelMode;
use crate::nlmeans::denoiser::lookahead_frames;
use crate::nlmeans::tests::helpers::{centre, uncentre};
use crate::tune::EngineKernels;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
/// Enough frames for a radius 1 engine to report a frame ready through the noise look-ahead.
const READY_FRAMES: usize = 4 + lookahead_frames(1) as usize;

fn geometry(channels: ChannelMode) -> PassGeometry {
    PassGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        full_range: false,
    }
}

fn options(radius: u32, grain_data: bool) -> Nl4dOptions {
    Nl4dOptions {
        temporal_radius: radius,
        grain_data,
        ..Nl4dOptions::default()
    }
}

fn build_engine(client: &GpuClient, radius: u32, channels: ChannelMode) -> Nl4d {
    let options = options(radius, false);
    let geometry = geometry(channels);

    Nl4d::new(client, options, geometry).expect("build")
}

fn read_gpu_interleaved(client: &GpuClient, buffers: &[GpuBuffer]) -> Vec<f32> {
    let channels = buffers.len();
    let planes: Vec<Vec<f32>> = buffers
        .iter()
        .map(|buffer| client.read(buffer).expect("read plane"))
        .collect();
    let pixels = planes[0].len();
    let mut interleaved = Vec::with_capacity(pixels * channels);

    for pixel in 0..pixels {
        for plane in &planes {
            interleaved.push(plane[pixel]);
        }
    }

    interleaved
}

fn emit(engine: &mut Nl4d, client: &GpuClient, channel_count: usize) -> Vec<f32> {
    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let outputs: Vec<GpuBuffer> = (0..channel_count)
        .map(|_| client.alloc(pixels * WORD_BYTES).expect("alloc"))
        .collect();

    engine.emit_into(&outputs).expect("emit");

    let mut output = read_gpu_interleaved(client, &outputs);
    uncentre(&mut output, channel_count);

    output
}

/// Centres and pushes one frame, returning how many frames the engine reports ready.
fn push_frame(engine: &mut Nl4d, client: &GpuClient, frame: &[f32], channel_count: usize) -> usize {
    let centred = centre(frame, channel_count);
    let buffers = upload_gpu_planes(client, &centred, channel_count);

    engine.push(&buffers).expect("push")
}

fn push_context_frame(engine: &mut Nl4d, client: &GpuClient, frame: &[f32], channel_count: usize) {
    let centred = centre(frame, channel_count);
    let buffers = upload_gpu_planes(client, &centred, channel_count);

    engine.push_context(&buffers).expect("push_context");
}

fn try_push_context(engine: &mut Nl4d, client: &GpuClient, frame: &[f32]) -> Result<(), Error> {
    let buffers = upload_gpu_planes(client, frame, 1);

    engine.push_context(&buffers)
}

fn push_and_emit(
    engine: &mut Nl4d,
    client: &GpuClient,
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

fn finish_and_emit(engine: &mut Nl4d, client: &GpuClient, channel_count: usize, outputs: &mut Vec<Vec<f32>>) {
    let tail = engine.finish().expect("finish");
    for _ in 0..tail {
        let output = emit(engine, client, channel_count);
        outputs.push(output);
    }
}

/// Pushes every frame through `engine`, then the tail, returning each emitted frame.
fn drive(engine: &mut Nl4d, client: &GpuClient, frames: &[Vec<f32>], channel_count: usize) -> Vec<Vec<f32>> {
    let mut outputs = Vec::new();

    for frame in frames {
        push_and_emit(engine, client, frame, channel_count, &mut outputs);
    }

    finish_and_emit(engine, client, channel_count, &mut outputs);

    outputs
}

/// Pushes each input, then the tail, emitting every frame as `u8` planes.
fn drive_u8(engine: &mut Nl4d, client: &GpuClient, inputs: &[GpuBuffer]) -> Vec<Vec<u8>> {
    let pixels = (WIDTH * HEIGHT) as usize;
    let mut outputs = Vec::new();

    for input in inputs {
        let planes = std::slice::from_ref(input);
        let ready = engine.push(planes).expect("push");
        emit_u8(engine, client, ready, pixels, &mut outputs);
    }

    let tail = engine.finish().expect("finish");
    emit_u8(engine, client, tail, pixels, &mut outputs);

    outputs
}

/// Emits `frame_count` frames as `u8` planes into `outputs`.
fn emit_u8(
    engine: &mut Nl4d,
    client: &GpuClient,
    frame_count: usize,
    pixels: usize,
    outputs: &mut Vec<Vec<u8>>,
) {
    for _ in 0..frame_count {
        let output = client.alloc(pixels as u64).expect("alloc u8");
        engine.emit_into(std::slice::from_ref(&output)).expect("emit");

        let bytes: Vec<u8> = client.read(&output).expect("read");
        outputs.push(bytes);
    }
}

struct Run {
    frames: Vec<Vec<f32>>,
    grain: Vec<GrainChunk>,
}

/// Runs the engine, pushing the first `context` frames with `push_context`.
fn run_engine(options: Nl4dOptions, channels: ChannelMode, frames: &[Vec<f32>], context: usize) -> Run {
    let client = make_client();
    let channel_count = channels.count() as usize;
    let geometry = geometry(channels);
    let mut engine = Nl4d::new(&client, options, geometry).expect("build");
    let mut outputs = Vec::new();

    for (index, frame) in frames.iter().enumerate() {
        if index < context {
            push_context_frame(&mut engine, &client, frame, channel_count);
            continue;
        }

        push_and_emit(&mut engine, &client, frame, channel_count, &mut outputs);
    }

    finish_and_emit(&mut engine, &client, channel_count, &mut outputs);

    let grain = engine.drain_grain_chunks().expect("grain");

    Run {
        frames: outputs,
        grain,
    }
}

/// Runs the `Nl4dDenoiser` oracle, marking a continuation and skipping submits for the first
/// `context` frames.
fn run_oracle(options: Nl4dOptions, channels: ChannelMode, frames: &[Vec<f32>], context: usize) -> Run {
    let client = make_client();
    let params = resolve_params(&options, channels).expect("resolve");
    let mut denoiser = Nl4dDenoiser::new(&client, params, WIDTH, HEIGHT).expect("build");
    let channel_count = channels.count() as usize;
    let mut outputs = Vec::new();

    if context > 0 {
        denoiser.mark_continuation();
    }

    for (index, frame) in frames.iter().enumerate() {
        let centred = centre(frame, channel_count);
        denoiser.push_frame(&centred);

        if index < context {
            continue;
        }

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

    let grain = denoiser.drain_grain_chunks().expect("grain");

    Run {
        frames: outputs,
        grain,
    }
}

#[test]
fn luma_stream_matches_the_oracle_including_the_tail() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 10);
    let actual_options = options(2, false);
    let actual = run_engine(actual_options, ChannelMode::Luma, &frames, 0);
    let expected_options = options(2, false);
    let expected = run_oracle(expected_options, ChannelMode::Luma, &frames, 0);
    assert_eq!(actual.frames.len(), 10);
    assert_eq!(actual.frames, expected.frames);
}

#[test]
fn chroma_stream_matches_the_oracle() {
    let frames = noisy_frames(WIDTH, HEIGHT, 2, 8);
    let actual_options = options(1, false);
    let actual = run_engine(actual_options, ChannelMode::Chroma, &frames, 0);
    let expected_options = options(1, false);
    let expected = run_oracle(expected_options, ChannelMode::Chroma, &frames, 0);
    assert_eq!(actual.frames.len(), 8);
    assert_eq!(actual.frames, expected.frames);
}

#[test]
fn a_short_stream_matches_the_oracle() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 3);
    let actual_options = options(2, false);
    let actual = run_engine(actual_options, ChannelMode::Luma, &frames, 0);
    let expected_options = options(2, false);
    let expected = run_oracle(expected_options, ChannelMode::Luma, &frames, 0);
    assert_eq!(actual.frames.len(), 3);
    assert_eq!(actual.frames, expected.frames);
}

#[test]
fn a_context_led_stream_matches_the_oracle_continuation() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 12);
    let actual_options = options(2, false);
    let actual = run_engine(actual_options, ChannelMode::Luma, &frames, 4);
    let expected_options = options(2, false);
    let expected = run_oracle(expected_options, ChannelMode::Luma, &frames, 4);
    assert_eq!(actual.frames, expected.frames);
}

#[test]
fn grain_chunks_match_the_oracle() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 10);
    let actual_options = options(2, true);
    let actual = run_engine(actual_options, ChannelMode::Luma, &frames, 0);
    let expected_options = options(2, true);
    let expected = run_oracle(expected_options, ChannelMode::Luma, &frames, 0);
    let has_records = actual.grain.iter().any(|chunk| !chunk.frame_records.is_empty());
    assert!(!actual.grain.is_empty());
    assert!(has_records);
    assert_eq!(actual.grain, expected.grain);
}

#[test]
fn a_second_stream_after_finish_matches_a_fresh_engine() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 10);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);

    drive(&mut engine, &client, &frames, 1);
    let second = drive(&mut engine, &client, &frames, 1);

    let fresh_options = options(2, false);
    let fresh = run_engine(fresh_options, ChannelMode::Luma, &frames, 0);
    assert_eq!(second, fresh.frames);
}

#[test]
fn a_context_led_second_stream_matches_a_fresh_engine() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 12);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);

    drive(&mut engine, &client, &frames, 1);

    let mut second = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        if index < 4 {
            push_context_frame(&mut engine, &client, frame, 1);
            continue;
        }

        push_and_emit(&mut engine, &client, frame, 1, &mut second);
    }

    finish_and_emit(&mut engine, &client, 1, &mut second);

    let fresh_options = options(2, false);
    let fresh = run_engine(fresh_options, ChannelMode::Luma, &frames, 4);
    assert_eq!(second, fresh.frames);
}

#[test]
fn push_context_after_a_push_is_refused_and_changes_no_state() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 10);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);
    let mut outputs = Vec::new();

    for (index, frame) in frames.iter().enumerate() {
        push_and_emit(&mut engine, &client, frame, 1, &mut outputs);

        if index == 5 {
            let refused = try_push_context(&mut engine, &client, &frames[9]);
            assert!(matches!(refused, Err(Error::ContextAfterPush)));
        }
    }

    finish_and_emit(&mut engine, &client, 1, &mut outputs);

    let expected_options = options(2, false);
    let expected = run_oracle(expected_options, ChannelMode::Luma, &frames, 0);
    assert_eq!(outputs, expected.frames);
}

#[test]
fn push_context_is_allowed_again_after_reset() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 2);
    let client = make_client();
    let mut engine = build_engine(&client, 1, ChannelMode::Luma);

    push_frame(&mut engine, &client, &frames[0], 1);
    engine.reset();

    let context = try_push_context(&mut engine, &client, &frames[1]);
    assert!(context.is_ok());
}

#[test]
fn push_context_is_allowed_again_after_the_tail_is_emitted() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 6);
    let client = make_client();
    let mut engine = build_engine(&client, 1, ChannelMode::Luma);

    drive(&mut engine, &client, &frames, 1);

    let context = try_push_context(&mut engine, &client, &frames[0]);
    assert!(context.is_ok());
}

/// Pushes frames until one is ready, leaving it unemitted, and returns the ready count and frames pushed.
fn engine_with_a_ready_frame(client: &GpuClient, frames: &[Vec<f32>]) -> (Nl4d, usize, usize) {
    let mut engine = build_engine(client, 1, ChannelMode::Luma);
    let mut pushed = 0;

    loop {
        let ready = push_frame(&mut engine, client, &frames[pushed], 1);
        pushed += 1;

        if ready == 1 {
            return (engine, ready, pushed);
        }
    }
}

#[test]
fn push_before_emitting_returns_outputs_pending_and_keeps_the_frame() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, READY_FRAMES);
    let client = make_client();
    let (mut engine, _ready, pushed) = engine_with_a_ready_frame(&client, &frames);

    let buffers = upload_gpu_planes(&client, &frames[pushed], 1);
    let refused = engine.push(&buffers);
    assert!(matches!(refused, Err(Error::OutputsPending)));

    let output = emit(&mut engine, &client, 1);
    let expected_options = options(1, false);
    let expected = run_oracle(expected_options, ChannelMode::Luma, &frames, 0);
    assert_eq!(output, expected.frames[0]);
}

#[test]
fn finish_while_a_frame_is_ready_returns_outputs_pending() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, READY_FRAMES);
    let client = make_client();
    let (mut engine, _ready, _pushed) = engine_with_a_ready_frame(&client, &frames);

    let finished = engine.finish();
    assert!(matches!(finished, Err(Error::OutputsPending)));
}

fn engine_owing_a_tail(client: &GpuClient) -> (Nl4d, usize) {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 6);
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
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 1);
    let buffers = upload_gpu_planes(&client, &frames[0], 1);

    let pushed = engine.push(&buffers);
    assert!(matches!(pushed, Err(Error::OutputsPending)));
}

#[test]
fn finish_while_a_tail_is_owed_returns_outputs_pending() {
    let client = make_client();
    let (mut engine, _tail) = engine_owing_a_tail(&client);

    let finished = engine.finish();
    assert!(matches!(finished, Err(Error::OutputsPending)));
}

#[test]
fn emit_after_the_last_tail_frame_returns_nothing_to_emit() {
    let client = make_client();
    let (mut engine, tail) = engine_owing_a_tail(&client);

    for _ in 0..tail {
        emit(&mut engine, &client, 1);
    }

    let output = client
        .alloc(u64::from(WIDTH) * u64::from(HEIGHT) * WORD_BYTES)
        .expect("alloc");
    let emitted = engine.emit_into(std::slice::from_ref(&output));
    assert!(matches!(emitted, Err(Error::NothingToEmit)));
}

#[test]
fn misuse_errors_do_not_poison() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, READY_FRAMES);
    let client = make_client();
    let mut engine = build_engine(&client, 1, ChannelMode::Luma);
    let output = client
        .alloc(u64::from(WIDTH) * u64::from(HEIGHT) * WORD_BYTES)
        .expect("alloc");

    let nothing = engine.emit_into(std::slice::from_ref(&output));
    assert!(matches!(nothing, Err(Error::NothingToEmit)));

    let wrong_count = engine.push(&[]);
    assert!(matches!(wrong_count, Err(Error::PlaneMismatch(_))));

    let mut ready = 0;
    for frame in &frames {
        ready = push_frame(&mut engine, &client, frame, 1);
        if ready == 1 {
            break;
        }
    }

    assert_eq!(ready, 1);
}

#[test]
fn a_plane_mismatch_mid_stream_changes_no_state() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 10);
    let client = make_client();
    let mut engine = build_engine(&client, 2, ChannelMode::Luma);
    let mut outputs = Vec::new();

    for (index, frame) in frames.iter().enumerate() {
        push_and_emit(&mut engine, &client, frame, 1, &mut outputs);

        if index == 5 {
            let wrong_count = engine.push(&[]);
            assert!(matches!(wrong_count, Err(Error::PlaneMismatch(_))));

            let wrong_context = engine.push_context(&[]);
            assert!(matches!(wrong_context, Err(Error::PlaneMismatch(_))));
        }
    }

    finish_and_emit(&mut engine, &client, 1, &mut outputs);

    let expected_options = options(2, false);
    let expected = run_oracle(expected_options, ChannelMode::Luma, &frames, 0);
    assert_eq!(outputs, expected.frames);
}

#[test]
fn a_gpu_failure_poisons_until_reset() {
    let client = make_client();
    let mut engine = build_engine(&client, 1, ChannelMode::Luma);

    let failure = engine.fail_through_guard_for_test();
    assert!(matches!(failure, Err(Error::Gpu(_))));

    let frames = noisy_frames(WIDTH, HEIGHT, 1, 1);
    let buffers = upload_gpu_planes(&client, &frames[0], 1);
    let pushed = engine.push(&buffers);
    assert!(matches!(pushed, Err(Error::NeedsReset)));

    engine.reset();
    let pushed_after_reset = engine.push(&buffers);
    assert!(pushed_after_reset.is_ok());
}

#[test]
fn reset_mid_stream_with_a_ready_frame_matches_a_fresh_engine() {
    let frames = noisy_frames(WIDTH, HEIGHT, 1, READY_FRAMES);
    let client = make_client();
    let (mut engine, ready, _pushed) = engine_with_a_ready_frame(&client, &frames);
    assert_eq!(ready, 1);

    engine.reset();
    let second = drive(&mut engine, &client, &frames, 1);

    let fresh_options = options(1, false);
    let fresh = run_engine(fresh_options, ChannelMode::Luma, &frames, 0);
    assert_eq!(second, fresh.frames);
}

#[test]
fn u8_input_matches_f32_input_from_the_ingest_kernel() {
    let client = make_client();
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 4);
    let codes: Vec<Vec<u8>> = frames
        .iter()
        .map(|frame| {
            frame
                .iter()
                .map(|&value| (value.clamp(0.0, 1.0) * 255.0) as u8)
                .collect()
        })
        .collect();
    let u8_inputs: Vec<GpuBuffer> = codes
        .iter()
        .map(|frame| client.upload(frame).expect("upload u8"))
        .collect();
    let placeholder = client.upload(&[0u32]).expect("placeholder");
    let pixels = WIDTH * HEIGHT;
    let f32_inputs: Vec<GpuBuffer> = u8_inputs
        .iter()
        .map(|u8_buf| {
            let out = client.alloc(u64::from(pixels) * WORD_BYTES).expect("alloc f32");
            let target = IngestTarget {
                ring: &out,
                offset: 0,
                pixels,
                channels: 1,
                bias: 0.0,
            };
            ingest(
                &client,
                std::slice::from_ref(u8_buf),
                SampleFormat::U8,
                &placeholder,
                target,
            )
            .expect("ingest");
            out
        })
        .collect();

    let u8_geometry = PassGeometry {
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        width: WIDTH,
        height: HEIGHT,
        channels: ChannelMode::Luma,
        full_range: false,
    };
    let f32_geometry = PassGeometry {
        input: SampleFormat::F32,
        ..u8_geometry
    };
    let u8_options = options(1, false);
    let f32_options = options(1, false);
    let mut u8_engine = Nl4d::new(&client, u8_options, u8_geometry).expect("build u8");
    let mut f32_engine = Nl4d::new(&client, f32_options, f32_geometry).expect("build f32");

    let u8_frames = drive_u8(&mut u8_engine, &client, &u8_inputs);
    let f32_frames = drive_u8(&mut f32_engine, &client, &f32_inputs);
    assert_eq!(u8_frames.len(), 4);
    assert_eq!(u8_frames, f32_frames);
}

/// Pushes each frame of planes, then the tail, emitting every frame as interleaved f32 samples.
fn drive_planes(
    engine: &mut Nl4d,
    client: &GpuClient,
    inputs: &[Vec<GpuBuffer>],
    format: SampleFormat,
) -> Vec<Vec<f32>> {
    let mut outputs = Vec::new();

    for buffers in inputs {
        let ready = engine.push(buffers).expect("push");
        emit_planes(engine, client, ready, format, &mut outputs);
    }

    let tail = engine.finish().expect("finish");
    emit_planes(engine, client, tail, format, &mut outputs);

    outputs
}

/// Emits `frame_count` two-channel frames into `outputs`, widening `u8` codes to f32 code values.
fn emit_planes(
    engine: &mut Nl4d,
    client: &GpuClient,
    frame_count: usize,
    format: SampleFormat,
    outputs: &mut Vec<Vec<f32>>,
) {
    let pixels = (WIDTH * HEIGHT) as usize;
    let plane_bytes = format.plane_bytes(pixels as u64);

    for _ in 0..frame_count {
        let buffers: Vec<GpuBuffer> = (0..2)
            .map(|_| client.alloc(plane_bytes).expect("alloc"))
            .collect();
        engine.emit_into(&buffers).expect("emit");

        let channels: Vec<Vec<f32>> = buffers
            .into_iter()
            .map(|buffer| match format {
                SampleFormat::F32 => client.read(&buffer).expect("read f32"),
                _ => {
                    let bytes: Vec<u8> = client.read(&buffer).expect("read u8");
                    bytes[..pixels].iter().map(|&code| code as f32).collect()
                },
            })
            .collect();

        let interleaved = channels[0]
            .iter()
            .zip(&channels[1])
            .flat_map(|(&cb_sample, &cr_sample)| [cb_sample, cr_sample])
            .collect();
        outputs.push(interleaved);
    }
}

#[test]
fn f32_chroma_matches_u8_chroma_after_centring() {
    let client = make_client();
    let frames = noisy_frames(WIDTH, HEIGHT, 2, 6);
    let pixels = (WIDTH * HEIGHT) as usize;
    let bias = ChannelMode::Chroma.float_bias();

    let mut u8_inputs = Vec::new();
    let mut f32_inputs = Vec::new();
    for frame in &frames {
        let mut u8_planes = Vec::new();
        let mut f32_planes = Vec::new();

        for channel in 0..2 {
            let codes: Vec<u8> = (0..pixels)
                .map(|pixel| (frame[pixel * 2 + channel].clamp(0.0, 1.0) * 255.0) as u8)
                .collect();
            let centred: Vec<f32> = codes.iter().map(|&code| code as f32 / 255.0 - bias).collect();

            let u8_buf = client.upload(&codes).expect("upload u8");
            u8_planes.push(u8_buf);

            let f32_buf = client.upload(&centred).expect("upload f32");
            f32_planes.push(f32_buf);
        }

        u8_inputs.push(u8_planes);
        f32_inputs.push(f32_planes);
    }

    let u8_geometry = PassGeometry {
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        width: WIDTH,
        height: HEIGHT,
        channels: ChannelMode::Chroma,
        full_range: false,
    };
    let f32_geometry = PassGeometry {
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        ..u8_geometry
    };
    let u8_options = options(1, false);
    let f32_options = options(1, false);
    let mut u8_engine = Nl4d::new(&client, u8_options, u8_geometry).expect("build u8");
    let mut f32_engine = Nl4d::new(&client, f32_options, f32_geometry).expect("build f32");

    let u8_frames = drive_planes(&mut u8_engine, &client, &u8_inputs, SampleFormat::U8);
    let f32_frames = drive_planes(&mut f32_engine, &client, &f32_inputs, SampleFormat::F32);
    assert_eq!(u8_frames.len(), 6);
    assert_eq!(f32_frames.len(), 6);

    for (u8_frame, f32_frame) in u8_frames.iter().zip(&f32_frames) {
        for (&code, &sample) in u8_frame.iter().zip(f32_frame) {
            let expected = code / 255.0 - bias;
            let difference = (sample - expected).abs();
            assert!(difference <= 1.0 / 255.0, "got {sample}, expected {expected}");
        }
    }
}

#[test]
fn window_span_doubles_the_radius_and_adds_the_lookahead() {
    let client = make_client();
    let engine = build_engine(&client, 2, ChannelMode::Luma);
    let span = engine.window_span();
    let expected = 4 + lookahead_frames(2) as usize;
    assert_eq!((span.behind, span.ahead), (expected, expected));
    assert_eq!(span.edges, EdgePadding::Shifted);

    let held = engine.max_held_frames();
    assert_eq!(held, expected);

    let engine_options = options(2, false);
    let computed = Nl4d::held_frames_for(&engine_options, ChannelMode::Luma);
    assert_eq!(computed, expected);
}

#[test]
fn window_span_doubles_the_radius_with_a_pinned_sigma() {
    let client = make_client();
    let pinned = Nl4dOptions {
        sigma: Some(0.03),
        ..options(2, false)
    };
    let geometry = geometry(ChannelMode::Luma);
    let engine = Nl4d::new(&client, pinned, geometry).expect("build");
    let span = engine.window_span();
    assert_eq!((span.behind, span.ahead), (4, 4));

    let held = engine.max_held_frames();
    assert_eq!(held, 4);

    let computed = Nl4d::held_frames_for(&pinned, ChannelMode::Luma);
    assert_eq!(computed, 4);
}

/// Pushes `frames` through `engine` and returns the derived luma sigma after each push in `sampled`.
fn push_and_sample(
    engine: &mut Nl4d,
    client: &GpuClient,
    frames: &[(usize, &Vec<f32>)],
    sampled: &RangeInclusive<usize>,
    outputs: &mut Vec<Vec<f32>>,
) -> Vec<f32> {
    let mut sigmas = Vec::new();

    for &(index, frame) in frames {
        push_and_emit(engine, client, frame, 1, outputs);

        if sampled.contains(&index) {
            let snapshot = engine.noise_snapshot_for_test();
            let snapshot = snapshot.expect("the noise state reads back");
            sigmas.push(snapshot.derived.sigma[0]);
        }
    }

    sigmas
}

#[test]
fn a_seeked_frame_reads_as_sequential() {
    let radius = 2u32;
    let client = make_client();
    let mut sequential = build_engine(&client, radius, ChannelMode::Luma);
    let span = sequential.window_span();
    let target = span.behind + 6;
    let last = target + span.ahead;
    let start = target - span.behind;
    let frames = noisy_frames(WIDTH, HEIGHT, 1, last + 1);
    let indexed: Vec<_> = frames.iter().enumerate().collect();

    // The pushes whose passes are centred within `radius` of the target, the passes that scatter
    // into its region.
    let first_scatter = last - 2 * radius as usize;
    let scattering = first_scatter..=last;

    let mut streamed = Vec::new();
    let sequential_sigmas = push_and_sample(&mut sequential, &client, &indexed, &scattering, &mut streamed);

    // The seek mirrors a planar reseed, pushing the frames behind the target as context.
    let mut seeked = build_engine(&client, radius, ChannelMode::Luma);
    for frame in &frames[start..target] {
        push_context_frame(&mut seeked, &client, frame, 1);
    }

    let mut seeked_outputs = Vec::new();
    let seeked_sigmas = push_and_sample(
        &mut seeked,
        &client,
        &indexed[target..],
        &scattering,
        &mut seeked_outputs,
    );

    assert_eq!(seeked_sigmas.len(), 2 * radius as usize + 1);
    for sequential_sigma in &sequential_sigmas {
        assert!(*sequential_sigma > 0.0, "a scattering pass has read the noise");
    }

    assert_eq!(seeked_sigmas, sequential_sigmas);

    let target_output = seeked_outputs.last().expect("the seek emits its target");
    assert_eq!(target_output, &streamed[target]);
}

#[test]
fn frames_smaller_than_a_patch_are_invalid_geometry() {
    let client = make_client();
    let geometry = PassGeometry {
        width: 4,
        height: HEIGHT,
        ..geometry(ChannelMode::Luma)
    };

    let engine_options = options(1, false);
    let built = Nl4d::new(&client, engine_options, geometry);
    assert!(matches!(built, Err(Error::InvalidGeometry(_))));
}

#[test]
fn a_plane_past_u32_pixels_is_invalid_geometry() {
    let client = make_client();
    let oversized = PassGeometry {
        width: 65_536,
        height: 65_536,
        ..geometry(ChannelMode::Luma)
    };

    let engine_options = options(1, false);
    let built = Nl4d::new(&client, engine_options, oversized);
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

    let engine_options = options(2, false);
    let built = Nl4d::new(&client, engine_options, oversized);
    assert!(matches!(built, Err(Error::InvalidGeometry(_))));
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

        let engine_options = options(2, false);
        let built = Nl4d::new(&client, engine_options, sized);
        assert!(built.is_ok(), "{width}x{height} failed to construct");
    }
}

fn stabilised_options(radius: u32, strength: StabiliseStrength) -> Nl4dOptions {
    Nl4dOptions {
        stabilise: Some(strength),
        ..options(radius, false)
    }
}

#[test]
fn held_frames_for_adds_temporal_radius_when_stabilised() {
    let client = make_client();
    let radius = 2u32;

    let measured_off = options(radius, false);
    let measured_on = stabilised_options(radius, StabiliseStrength::Medium);
    let expected_measured = 2 * radius as usize + lookahead_frames(radius) as usize;

    assert_eq!(
        Nl4d::held_frames_for(&measured_off, ChannelMode::Luma),
        expected_measured
    );
    assert_eq!(
        Nl4d::held_frames_for(&measured_on, ChannelMode::Luma),
        expected_measured + radius as usize
    );

    let pinned_off = Nl4dOptions {
        sigma: Some(0.02),
        ..measured_off
    };
    let pinned_on = Nl4dOptions {
        sigma: Some(0.02),
        ..measured_on
    };
    let expected_pinned = 2 * radius as usize;

    assert_eq!(
        Nl4d::held_frames_for(&pinned_off, ChannelMode::Luma),
        expected_pinned
    );
    assert_eq!(
        Nl4d::held_frames_for(&pinned_on, ChannelMode::Luma),
        expected_pinned + radius as usize
    );

    let geom = geometry(ChannelMode::Luma);
    let engine = Nl4d::new(&client, pinned_on, geom).expect("build stabilised");
    assert_eq!(engine.max_held_frames(), expected_pinned + radius as usize);
    let span = engine.window_span();
    assert_eq!(
        (span.behind, span.ahead),
        (
            expected_pinned + radius as usize,
            expected_pinned + radius as usize
        )
    );
}

#[test]
fn stabilised_short_streams_emit_exact_frame_counts() {
    let client = make_client();
    let radius = 2u32;
    let lengths = [
        1usize,
        2,
        3,
        2 * radius as usize,
        2 * radius as usize + 1,
        2 * radius as usize + 5,
    ];
    let max_len = *lengths.last().unwrap();
    let all_frames = noisy_frames(WIDTH, HEIGHT, 1, max_len);

    for &count in &lengths {
        let geom = geometry(ChannelMode::Luma);
        let opts = stabilised_options(radius, StabiliseStrength::Medium);
        let mut engine = Nl4d::new(&client, opts, geom).expect("build stabilised");

        let mut outputs = Vec::new();
        let mut emitted_ids = Vec::new();

        for frame in &all_frames[..count] {
            let ready = push_frame(&mut engine, &client, frame, 1);
            for _ in 0..ready {
                outputs.push(emit(&mut engine, &client, 1));
                emitted_ids.push(engine.emitted_frame().expect("emitted frame id"));
            }
        }

        let tail = engine.finish().expect("finish");
        for _ in 0..tail {
            outputs.push(emit(&mut engine, &client, 1));
            emitted_ids.push(engine.emitted_frame().expect("emitted frame id"));
        }

        assert_eq!(outputs.len(), count, "stream length {count}");
        let expected_ids: Vec<u32> = (0..count as u32).collect();
        assert_eq!(
            emitted_ids, expected_ids,
            "emitted_frame sequence for length {count}"
        );

        if count == 1 {
            let mut plain = build_engine(&client, radius, ChannelMode::Luma);
            let plain_outputs = drive(&mut plain, &client, &all_frames[..1], 1);
            assert_eq!(outputs[0], plain_outputs[0], "single frame must be bit-identical");
        }
    }
}

#[test]
fn stabilised_reset_and_reuse_matches_fresh_engine() {
    let client = make_client();
    let radius = 2u32;
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 10);
    let opts = stabilised_options(radius, StabiliseStrength::Medium);
    let geom = geometry(ChannelMode::Luma);

    let mut reused = Nl4d::new(&client, opts, geom).expect("build reused");
    for frame in &frames[..6] {
        let ready = push_frame(&mut reused, &client, frame, 1);
        for _ in 0..ready {
            let _ = emit(&mut reused, &client, 1);
        }
    }
    reused.reset();

    let reused_outputs = drive(&mut reused, &client, &frames, 1);

    let mut fresh = Nl4d::new(&client, opts, geom).expect("build fresh");
    let fresh_outputs = drive(&mut fresh, &client, &frames, 1);

    assert_eq!(reused_outputs, fresh_outputs);
}

#[test]
fn push_context_seek_matches_streaming_with_stabilise() {
    let client = make_client();
    let radius = 2u32;
    let geom = geometry(ChannelMode::Luma);

    let configs = [
        ("measured", stabilised_options(radius, StabiliseStrength::Medium)),
        (
            "pinned",
            Nl4dOptions {
                sigma: Some(0.02),
                ..stabilised_options(radius, StabiliseStrength::Medium)
            },
        ),
    ];

    for (label, opts) in configs {
        let mut sequential = Nl4d::new(&client, opts, geom).expect("build sequential");
        let span = sequential.window_span();
        let target = span.behind + 4;
        let last = target + span.ahead;
        let start = target - span.behind;
        let frames = noisy_frames(WIDTH, HEIGHT, 1, last + 1);

        let mut streamed = Vec::new();
        for frame in &frames {
            push_and_emit(&mut sequential, &client, frame, 1, &mut streamed);
        }

        let mut seeked = Nl4d::new(&client, opts, geom).expect("build seeked");
        for frame in &frames[start..target] {
            push_context_frame(&mut seeked, &client, frame, 1);
        }

        let mut seeked_outputs = Vec::new();
        for frame in &frames[target..=last] {
            push_and_emit(&mut seeked, &client, frame, 1, &mut seeked_outputs);
        }

        let target_output = seeked_outputs.last().expect("seek emits target");
        assert_eq!(target_output, &streamed[target], "seek parity failed for {label}");
    }
}

#[test]
fn stabilised_coexists_with_grain_data() {
    let client = make_client();
    let radius = 2u32;
    let count = 10usize;
    let frames = noisy_frames(WIDTH, HEIGHT, 1, count);
    let opts = Nl4dOptions {
        stabilise: Some(StabiliseStrength::Medium),
        ..options(radius, true)
    };
    let geom = geometry(ChannelMode::Luma);
    let mut engine = Nl4d::new(&client, opts, geom).expect("build");

    let mut outputs = Vec::new();
    let mut grain_frames = 0usize;

    for frame in &frames {
        push_and_emit(&mut engine, &client, frame, 1, &mut outputs);
        let chunks = engine.drain_grain_chunks().expect("drain grain");
        grain_frames += chunks.iter().map(|chunk| chunk.frames as usize).sum::<usize>();
    }

    finish_and_emit(&mut engine, &client, 1, &mut outputs);
    let chunks = engine.drain_grain_chunks().expect("drain tail grain");
    grain_frames += chunks.iter().map(|chunk| chunk.frames as usize).sum::<usize>();

    assert_eq!(outputs.len(), count);
    assert_eq!(grain_frames, count);
}

#[test]
fn guides_only_stabilise_paces_emits_and_finish_count() {
    let client = make_client();
    let radius = 2u32;
    let count = 11usize;
    let frames = noisy_frames(WIDTH, HEIGHT, 1, count);
    let opts = stabilised_options(radius, StabiliseStrength::Medium);
    let geom = geometry(ChannelMode::Luma);

    let mut real =
        Nl4d::with_kernels(&client, opts, geom, EngineKernels::default(), None, false).expect("build real");
    let mut guides = Nl4d::with_kernels(&client, opts, geom, EngineKernels::default(), None, true)
        .expect("build guides_only");

    assert_eq!(guides.window_span(), real.window_span());
    assert_eq!(guides.max_held_frames(), real.max_held_frames());

    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let dummy_out = client.alloc(pixels * WORD_BYTES).expect("alloc dummy");
    let mut real_emitted = Vec::new();
    let mut guides_emitted = Vec::new();

    for frame in &frames {
        let real_ready = push_frame(&mut real, &client, frame, 1);
        let guides_ready = push_frame(&mut guides, &client, frame, 1);
        assert_eq!(guides_ready, real_ready);

        for _ in 0..real_ready {
            let _ = emit(&mut real, &client, 1);
            real_emitted.push(real.emitted_frame().expect("real emitted"));

            guides
                .emit_into(std::slice::from_ref(&dummy_out))
                .expect("guides emit");
            guides_emitted.push(guides.emitted_frame().expect("guides emitted"));
        }
    }

    let real_tail = real.finish().expect("real finish");
    let guides_tail = guides.finish().expect("guides finish");
    assert_eq!(guides_tail, real_tail);

    for _ in 0..real_tail {
        let _ = emit(&mut real, &client, 1);
        real_emitted.push(real.emitted_frame().expect("real tail emitted"));

        guides
            .emit_into(std::slice::from_ref(&dummy_out))
            .expect("guides tail emit");
        guides_emitted.push(guides.emitted_frame().expect("guides tail emitted"));
    }

    let expected_ids: Vec<u32> = (0..count as u32).collect();
    assert_eq!(real_emitted, expected_ids);
    assert_eq!(guides_emitted, expected_ids);
}
