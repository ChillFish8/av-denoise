use super::helpers::{make_client, upload_gpu_planes};
use crate::engine::{ChromaLayout, ChromaSiting, EngineSpec, Geometry, PassGeometry, SampleFormat};
use crate::front::lookahead_frames;
use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
use crate::nl4d::engine::IIR_WARMUP_FRAMES;
use crate::nl4d::{Nl4d, Nl4dOptions, StabilizeStrength};
use crate::options::ChannelMode;
use crate::testing::signals::{centre, noisy_frames, uncentre};
use crate::tune::EngineKernels;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;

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

fn stabilised_options(radius: u32, strength: StabilizeStrength) -> Nl4dOptions {
    Nl4dOptions {
        stabilize: Some(strength),
        ..options(radius, false)
    }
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

fn drive(engine: &mut Nl4d, client: &GpuClient, frames: &[Vec<f32>], channel_count: usize) -> Vec<Vec<f32>> {
    let mut outputs = Vec::with_capacity(frames.len());

    for frame in frames {
        push_and_emit(engine, client, frame, channel_count, &mut outputs);
    }

    finish_and_emit(engine, client, channel_count, &mut outputs);

    outputs
}

fn mean_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    let sum: f32 = lhs
        .iter()
        .zip(rhs.iter())
        .map(|(left, right)| (left - right).abs())
        .sum();
    sum / lhs.len() as f32
}

#[test]
fn held_frames_and_window_span_for_iir_stabilise() {
    let client = make_client();
    let radius = 2_u32;
    let lookahead = lookahead_frames(radius) as usize;

    let measured_off = options(radius, false);
    let measured_on = stabilised_options(radius, StabilizeStrength::Medium);
    let expected_measured = 2 * radius as usize + lookahead;

    assert_eq!(
        Nl4d::held_frames_for(&measured_off, ChannelMode::Luma),
        expected_measured
    );
    assert_eq!(
        Nl4d::held_frames_for(&measured_on, ChannelMode::Luma),
        expected_measured,
        "causal IIR must not add emission latency"
    );

    let measured_extra = IIR_WARMUP_FRAMES.saturating_sub(radius as usize + lookahead);
    assert_eq!(measured_extra, 0);
    let measured_engine = Nl4d::new(&client, measured_on, geometry(ChannelMode::Luma)).expect("build");
    let measured_span = measured_engine.window_span();
    assert_eq!(
        (measured_span.behind, measured_span.ahead),
        (expected_measured, expected_measured)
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
    let pinned_extra = IIR_WARMUP_FRAMES.saturating_sub(radius as usize);

    assert_eq!(
        Nl4d::held_frames_for(&pinned_off, ChannelMode::Luma),
        expected_pinned
    );
    assert_eq!(
        Nl4d::held_frames_for(&pinned_on, ChannelMode::Luma),
        expected_pinned
    );

    let pinned_engine = Nl4d::new(&client, pinned_on, geometry(ChannelMode::Luma)).expect("build pinned");
    assert_eq!(pinned_engine.max_held_frames(), expected_pinned);
    let pinned_span = pinned_engine.window_span();
    assert_eq!(
        (pinned_span.behind, pinned_span.ahead),
        (expected_pinned + pinned_extra, expected_pinned)
    );

    let spec = EngineSpec::Nl4d {
        luma: Some(pinned_on),
        chroma: None,
        geometry: Geometry {
            width: WIDTH,
            height: HEIGHT,
            chroma: ChromaLayout::Gray,
            chroma_siting: ChromaSiting::default(),
            input: SampleFormat::F32,
            output: SampleFormat::F32,
            full_range: false,
        },
    };
    assert_eq!(spec.window_span(), pinned_span);
}

#[test]
fn stabilised_short_streams_emit_exact_frame_counts() {
    let client = make_client();
    let radius = 2_u32;
    let lengths = [
        1_usize,
        2,
        3,
        2 * radius as usize,
        2 * radius as usize + 1,
        2 * radius as usize + 5,
    ];
    let max_len = *lengths.last().expect("lengths non-empty");
    let all_frames = noisy_frames(WIDTH, HEIGHT, 1, max_len);

    for &count in &lengths {
        let geom = geometry(ChannelMode::Luma);
        let opts = stabilised_options(radius, StabilizeStrength::Medium);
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
            let mut plain = Nl4d::new(&client, options(radius, false), geom).expect("build plain");
            let plain_outputs = drive(&mut plain, &client, &all_frames[..1], 1);
            assert_eq!(outputs[0], plain_outputs[0], "single frame must be bit-identical");
        }
    }
}

#[test]
fn stabilised_reset_and_reuse_matches_fresh_engine() {
    let client = make_client();
    let radius = 2_u32;
    let frames = noisy_frames(WIDTH, HEIGHT, 1, 10);
    let opts = stabilised_options(radius, StabilizeStrength::Medium);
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
fn stabilise_cut_resets_history_bit_identically() {
    let client = make_client();
    let radius = 2_u32;
    let geom = geometry(ChannelMode::Luma);
    let opts = Nl4dOptions {
        sigma: Some(0.02),
        ..stabilised_options(radius, StabilizeStrength::High)
    };
    let plain_opts = Nl4dOptions {
        sigma: Some(0.02),
        ..options(radius, false)
    };

    let cut_frame = 8_usize;
    let target = 10_usize;
    let total_frames = 16_usize;
    let pixels = (WIDTH * HEIGHT) as usize;
    let mut frames = Vec::with_capacity(total_frames);
    for frame_idx in 0..total_frames {
        let mut frame = vec![0.0_f32; pixels];
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                let idx = (row * WIDTH + col) as usize;
                let jitter = (((col * 17 + row * 31 + frame_idx as u32 * 13) % 7) as f32 - 3.0) * 0.002;
                let base = if frame_idx < cut_frame {
                    0.15 + 0.04 * ((col % 8) as f32 / 7.0)
                } else {
                    0.85 - 0.04 * ((row % 8) as f32 / 7.0)
                };
                frame[idx] = (base + jitter).clamp(0.0, 1.0);
            }
        }
        frames.push(frame);
    }

    let mut sequential = Nl4d::new(&client, opts, geom).expect("build sequential");
    let streamed = drive(&mut sequential, &client, &frames, 1);

    let mut plain = Nl4d::new(&client, plain_opts, geom).expect("build plain");
    let plain_streamed = drive(&mut plain, &client, &frames, 1);

    // Frame 8 (scene cut) must reset IIR history and match unstabilised output bit-identically.
    assert_eq!(
        streamed[cut_frame], plain_streamed[cut_frame],
        "hard cut at frame {cut_frame} must reset IIR history with zero bleed"
    );

    // Seeking via push_context to frame 10 (with cut inside warmup window) must be bit-identical.
    let span = sequential.window_span();
    let start = target - span.behind;
    let last = target + span.ahead;

    let mut seeked = Nl4d::new(&client, opts, geom).expect("build seeked");
    for frame in &frames[start..target] {
        push_context_frame(&mut seeked, &client, frame, 1);
    }

    let mut seeked_outputs = Vec::new();
    for frame in &frames[target..=last] {
        push_and_emit(&mut seeked, &client, frame, 1, &mut seeked_outputs);
    }

    let target_output = seeked_outputs.last().expect("seek emits target");
    assert_eq!(
        target_output, &streamed[target],
        "seek with cut inside warmup window must be bit-identical to linear streaming"
    );
}

#[test]
fn push_context_seek_converges_with_iir_warmup() {
    let client = make_client();
    let radius = 2_u32;
    let geom = geometry(ChannelMode::Luma);

    let configs = [
        ("measured", stabilised_options(radius, StabilizeStrength::Medium)),
        (
            "pinned",
            Nl4dOptions {
                sigma: Some(0.02),
                ..stabilised_options(radius, StabilizeStrength::Medium)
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
        let warmed_mad = mean_abs_diff(target_output, &streamed[target]);

        assert!(
            warmed_mad < 0.5 / 255.0,
            "{label} seek warmup mean_abs_diff={warmed_mad} exceeds 0.5/255"
        );
    }
}

#[test]
fn stabilised_coexists_with_grain_data() {
    let client = make_client();
    let radius = 2_u32;
    let count = 10_usize;
    let frames = noisy_frames(WIDTH, HEIGHT, 1, count);
    let geom = geometry(ChannelMode::Luma);

    let stab_opts = Nl4dOptions {
        stabilize: Some(StabilizeStrength::Medium),
        ..options(radius, true)
    };
    let plain_opts = options(radius, true);

    let mut stab_engine = Nl4d::new(&client, stab_opts, geom).expect("build stabilised");
    let mut plain_engine = Nl4d::new(&client, plain_opts, geom).expect("build plain");

    let mut stab_outputs = Vec::new();
    let mut stab_chunks = Vec::new();
    let mut plain_outputs = Vec::new();
    let mut plain_chunks = Vec::new();

    for frame in &frames {
        push_and_emit(&mut stab_engine, &client, frame, 1, &mut stab_outputs);
        stab_chunks.extend(stab_engine.drain_grain_chunks().expect("drain stab grain"));

        push_and_emit(&mut plain_engine, &client, frame, 1, &mut plain_outputs);
        plain_chunks.extend(plain_engine.drain_grain_chunks().expect("drain plain grain"));
    }

    finish_and_emit(&mut stab_engine, &client, 1, &mut stab_outputs);
    stab_chunks.extend(stab_engine.drain_grain_chunks().expect("drain tail stab grain"));

    finish_and_emit(&mut plain_engine, &client, 1, &mut plain_outputs);
    plain_chunks.extend(plain_engine.drain_grain_chunks().expect("drain tail plain grain"));

    let stab_grain_frames: usize = stab_chunks.iter().map(|chunk| chunk.frames as usize).sum();
    assert_eq!(stab_outputs.len(), count);
    assert_eq!(stab_grain_frames, count);
    assert_eq!(
        stab_chunks, plain_chunks,
        "grain measurements must run on denoised_t before IIR stabilisation"
    );
}

#[test]
fn guides_only_stabilise_lockstep_streaming_and_seek() {
    let client = make_client();
    let radius = 2_u32;
    let opts = stabilised_options(radius, StabilizeStrength::Medium);
    let geom = geometry(ChannelMode::Luma);

    let mut real = Nl4d::with_kernels(&client, opts, geom, EngineKernels::default(), None, false, false)
        .expect("build real");
    let mut guides = Nl4d::with_kernels(&client, opts, geom, EngineKernels::default(), None, true, false)
        .expect("build guides_only");

    assert_eq!(guides.window_span(), real.window_span());
    assert_eq!(guides.max_held_frames(), real.max_held_frames());

    let span = real.window_span();
    let count = span.behind + span.ahead + 4;
    let frames = noisy_frames(WIDTH, HEIGHT, 1, count);
    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let dummy_out = client.alloc(pixels * WORD_BYTES).expect("alloc dummy");

    // Linear streaming lockstep.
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

    // Seek lockstep via push_context.
    real.reset();
    guides.reset();
    let target = span.behind;
    let last = target + span.ahead;

    for frame in &frames[..target] {
        push_context_frame(&mut real, &client, frame, 1);
        push_context_frame(&mut guides, &client, frame, 1);
    }

    let mut real_seek_ids = Vec::new();
    let mut guides_seek_ids = Vec::new();
    for frame in &frames[target..=last] {
        let real_ready = push_frame(&mut real, &client, frame, 1);
        let guides_ready = push_frame(&mut guides, &client, frame, 1);
        assert_eq!(guides_ready, real_ready);

        for _ in 0..real_ready {
            let _ = emit(&mut real, &client, 1);
            real_seek_ids.push(real.emitted_frame().expect("real seek emitted"));

            guides
                .emit_into(std::slice::from_ref(&dummy_out))
                .expect("guides seek emit");
            guides_seek_ids.push(guides.emitted_frame().expect("guides seek emitted"));
        }
    }

    assert_eq!(guides_seek_ids, real_seek_ids);
}

#[test]
fn stabilise_measured_sigma_cut_and_slot_isolation_reseed_parity() {
    let client = make_client();
    let radius = 2_u32;
    let geom = geometry(ChannelMode::Luma);
    let opts = Nl4dOptions {
        sigma: None,
        ..stabilised_options(radius, StabilizeStrength::High)
    };
    let plain_opts = Nl4dOptions {
        sigma: None,
        ..options(radius, false)
    };

    let mut sequential = Nl4d::new(&client, opts, geom).expect("build sequential");
    let span = sequential.window_span();
    let cut_frame = span.behind + 2;
    let target = cut_frame + 2;
    let start = target - span.behind;
    let last = target + span.ahead;
    let total_frames = last + 1;
    let pixels = (WIDTH * HEIGHT) as usize;

    let hash_u01 = |col: u32, row: u32, seed: u32| -> f32 {
        let mut h = col.wrapping_mul(0x8DA6_B343) ^ row.wrapping_mul(0xD816_3841);
        h ^= seed.wrapping_mul(0x9E37_79B9);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        h as f32 / u32::MAX as f32
    };

    let mut frames = Vec::with_capacity(total_frames);
    for frame_idx in 0..total_frames {
        let mut frame = vec![0.0_f32; pixels];
        let seed_base = (frame_idx as u32 + 1).wrapping_mul(97);
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                let idx = (row * WIDTH + col) as usize;
                let value = if frame_idx < cut_frame {
                    // Clean low-brightness scene (zero noise).
                    0.18 + 0.03 * (col as f32 / WIDTH as f32)
                } else {
                    // Bright scene with deterministic zero-mean synthetic grain (sigma ~ 8/255).
                    let base = 0.80 - 0.03 * (row as f32 / HEIGHT as f32);
                    let u0 = hash_u01(col, row, seed_base);
                    let u1 = hash_u01(col, row, seed_base + 1);
                    let u2 = hash_u01(col, row, seed_base + 2);
                    let grain = 2.0 * (u0 + u1 + u2 - 1.5) * (8.0 / 255.0);
                    base + grain
                };
                frame[idx] = value.clamp(0.0, 1.0);
            }
        }
        frames.push(frame);
    }

    let streamed = drive(&mut sequential, &client, &frames, 1);

    let mut plain = Nl4d::new(&client, plain_opts, geom).expect("build plain");
    let plain_streamed = drive(&mut plain, &client, &frames, 1);

    assert_eq!(
        streamed[cut_frame], plain_streamed[cut_frame],
        "hard cut at frame {cut_frame} must reset IIR history bit-identically under measured mode"
    );

    let mut seeked = Nl4d::new(&client, opts, geom).expect("build seeked");
    for frame in &frames[start..target] {
        push_context_frame(&mut seeked, &client, frame, 1);
    }

    let mut seeked_outputs = Vec::new();
    for frame in &frames[target..=last] {
        push_and_emit(&mut seeked, &client, frame, 1, &mut seeked_outputs);
    }

    let target_output = seeked_outputs.last().expect("seek emits target");
    assert_eq!(
        target_output, &streamed[target],
        "measured seek with clean-to-grainy cut inside warmup must match streaming bit-identically"
    );
}
