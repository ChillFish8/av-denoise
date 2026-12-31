use crate::engine::align::StorageAlign;
use crate::engine::{EdgePadding, PassGeometry, SampleFormat, WindowSpan};
use crate::front::{FrontParams, lookahead_depth_for};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::options::hq_params;
use crate::nl4d::post_stage::{ActivePostPipeline, FirstStage, SecondStage};
use crate::nl4d::stabilise::kernels::StabiliseGeometry;
use crate::nl4d::stabilise::tests::reference::cpu_stabilise;
use crate::nl4d::stabilise::{StabiliserCore, StabilizeSmoothing, StabilizeStrength};
use crate::nl4d::wiener::kernels::WienerGeometry;
use crate::nl4d::wiener::tests::reference::cpu_wiener;
use crate::nl4d::wiener::{SavedFieldRing, WienerStage, WienerStrength};
use crate::nl4d::{Nl4d, Nl4dOptions};
use crate::options::ChannelMode;
use crate::testing::signals::noisy_frames;
use crate::testing::test_gpu_client;
use crate::tune::EngineKernels;

const WIDTH: u32 = 48;
const HEIGHT: u32 = 32;

fn geometry(channels: ChannelMode) -> PassGeometry {
    PassGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        full_range: true,
    }
}

fn upload_frame(client: &GpuClient, frame: &[f32], channels: ChannelMode) -> Vec<GpuBuffer> {
    let count = channels.count() as usize;
    if count == 1 {
        return vec![client.upload(frame).expect("upload plane")];
    }

    let pixels = frame.len() / count;
    let mut planes = Vec::with_capacity(count);
    for ch in 0..count {
        let mut plane = Vec::with_capacity(pixels);
        for px in 0..pixels {
            plane.push(frame[px * count + ch]);
        }
        planes.push(client.upload(&plane).expect("upload chroma plane"));
    }

    planes
}

fn alloc_outputs(client: &GpuClient, channels: ChannelMode) -> Vec<GpuBuffer> {
    let bytes = u64::from(WIDTH) * u64::from(HEIGHT) * 4;
    (0..channels.count())
        .map(|_| client.alloc(bytes).expect("alloc output"))
        .collect()
}

fn read_outputs(client: &GpuClient, outputs: &[GpuBuffer]) -> Vec<Vec<f32>> {
    outputs
        .iter()
        .map(|buf| client.read(buf).expect("read output"))
        .collect()
}

type EmittedFrames = Vec<(u32, Vec<Vec<f32>>)>;

fn run_stream(
    client: &GpuClient,
    options: Nl4dOptions,
    channels: ChannelMode,
    frames: &[Vec<f32>],
) -> (EmittedFrames, Vec<crate::grain::GrainChunk>) {
    let geom = geometry(channels);
    let mut engine = Nl4d::new(client, options, geom).expect("build nl4d");
    let mut emitted = Vec::new();

    for frame in frames {
        let inputs = upload_frame(client, frame, channels);
        let ready = engine.push(&inputs).expect("push");
        for _ in 0..ready {
            let outs = alloc_outputs(client, channels);
            engine.emit_into(&outs).expect("emit");
            let id = engine.emitted_frame().expect("emitted_frame");
            emitted.push((id, read_outputs(client, &outs)));
        }
    }

    let tail = engine.finish().expect("finish");
    for _ in 0..tail {
        let outs = alloc_outputs(client, channels);
        engine.emit_into(&outs).expect("tail emit");
        let id = engine.emitted_frame().expect("tail emitted_frame");
        emitted.push((id, read_outputs(client, &outs)));
    }

    let grain = engine.drain_grain_chunks().expect("drain grain");
    (emitted, grain)
}

#[test]
fn held_frames_and_window_span_for_post_stages_0_1_2() {
    for radius in [1_u32, 2, 4] {
        for sigma in [Some(0.03_f32), None] {
            let combos = [
                (None, None, 0_usize),
                (Some(WienerStrength::MEDIUM), None, 1),
                (None, Some(StabilizeStrength::LOW), 1),
                (Some(WienerStrength::MEDIUM), Some(StabilizeStrength::LOW), 2),
            ];

            for (wiener, stabilize, stages) in combos {
                let opts = Nl4dOptions {
                    temporal_radius: radius,
                    sigma,
                    wiener,
                    stabilize,
                    ..Nl4dOptions::default()
                };
                let front_params = FrontParams::new(ChannelMode::Luma, radius, Some(hq_params(&opts)));
                let lookahead = lookahead_depth_for(&front_params);
                let expected = (2 + stages) * radius as usize + lookahead;

                assert_eq!(
                    Nl4d::held_frames_for(&opts, ChannelMode::Luma),
                    expected,
                    "R={radius} sigma={sigma:?} stages={stages}"
                );
                assert_eq!(
                    Nl4d::window_span_for(&opts, ChannelMode::Luma),
                    WindowSpan {
                        behind: expected,
                        ahead: expected,
                        edges: EdgePadding::Shifted,
                    }
                );
                let base_expected = 2 * radius as usize + lookahead;
                assert_eq!(
                    Nl4d::base_window_span_for(&opts, ChannelMode::Luma).behind,
                    base_expected
                );
            }
        }
    }
}

#[test]
fn all_four_modes_emit_exact_frame_counts_for_empty_short_and_long_streams() {
    let client = test_gpu_client();
    let combos = [
        (None, None),
        (Some(WienerStrength::MEDIUM), None),
        (None, Some(StabilizeStrength::LOW)),
        (Some(WienerStrength::MEDIUM), Some(StabilizeStrength::LOW)),
    ];

    let single_frame = noisy_frames(WIDTH, HEIGHT, 1, 1);
    let base_single_opts = Nl4dOptions {
        temporal_radius: 2,
        spatial_radius: 4,
        sigma: Some(0.03),
        ..Nl4dOptions::default()
    };
    let (base_single_emitted, _) = run_stream(&client, base_single_opts, ChannelMode::Luma, &single_frame);
    assert_eq!(base_single_emitted.len(), 1);

    for (wiener, stabilize) in combos {
        let opts = Nl4dOptions {
            temporal_radius: 2,
            spatial_radius: 4,
            sigma: Some(0.03),
            wiener,
            stabilize,
            ..Nl4dOptions::default()
        };

        // Empty stream emits 0 frames.
        let (emitted_empty, _) = run_stream(&client, opts, ChannelMode::Luma, &[]);
        assert!(emitted_empty.is_empty(), "empty stream must emit 0 frames");

        // N=1 pixel output must be bit-identical to (off, off) passthrough.
        let (emitted_one, _) = run_stream(&client, opts, ChannelMode::Luma, &single_frame);
        assert_eq!(emitted_one.len(), 1);
        for (px, (&got, &want)) in emitted_one[0].1[0]
            .iter()
            .zip(base_single_emitted[0].1[0].iter())
            .enumerate()
        {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "mode=({wiener:?},{stabilize:?}) N=1 pixel {px} must be bit-identical to (off, off)"
            );
        }

        for count in [1_usize, 2, 3, 4, 5, 6, 8, 12, 20] {
            let frames = noisy_frames(WIDTH, HEIGHT, 1, count);
            let (emitted, _) = run_stream(&client, opts, ChannelMode::Luma, &frames);
            assert_eq!(
                emitted.len(),
                count,
                "mode=({wiener:?},{stabilize:?}) N={count} emitted count"
            );

            let ids: Vec<u32> = emitted.iter().map(|&(id, _)| id).collect();
            let expected_ids: Vec<u32> = (0..count as u32).collect();
            assert_eq!(ids, expected_ids, "mode=({wiener:?},{stabilize:?}) N={count} ids");
        }
    }

    // Verify R=1 and R=4 at N=20 for both Wiener-only and Wiener+Stabilise.
    for radius in [1_u32, 4] {
        let frames = noisy_frames(WIDTH, HEIGHT, 1, 20);
        for stabilize in [None, Some(StabilizeStrength::LOW)] {
            let opts = Nl4dOptions {
                temporal_radius: radius,
                spatial_radius: 4,
                sigma: Some(0.03),
                wiener: Some(WienerStrength::HIGH),
                stabilize,
                ..Nl4dOptions::default()
            };
            let (emitted, _) = run_stream(&client, opts, ChannelMode::Luma, &frames);
            assert_eq!(emitted.len(), 20, "R={radius} stabilize={stabilize:?}");
            let ids: Vec<u32> = emitted.iter().map(|&(id, _)| id).collect();
            assert_eq!(ids, (0..20_u32).collect::<Vec<_>>());
        }
    }
}

#[test]
fn three_stage_ring_wrap_preserves_saved_fields_over_4r_frames() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);

    // Direct ActivePostPipeline GPU-vs-CPU 2-stage parity test across > 4 * (3R + 1) frames
    // with distinct per-frame MVs proving slot T % (3R + 1) is never overwritten before S(T) runs.
    for radius in [2_u32, 4] {
        let width = 20_u32;
        let height = 16_u32;
        let ring_frames = 2 * radius + 1;
        let field_ring_frames = 3 * radius + 1;
        let neighbours = 2 * radius;
        let grid = fine_motion_ctx(width, height, radius, align);
        let frame_elems = (width * height) as usize;
        let blocks = (grid.blocks_x * grid.blocks_y) as usize;
        let total_frames = 4 * field_ring_frames + 3;

        let wiener_geom = WienerGeometry {
            width,
            height,
            channels: 1,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            neighbours,
            mv_stride: grid.mv_stride(),
            conf_stride: grid.conf_stride(),
            ring_frames,
        };
        let stab_geom = StabiliseGeometry {
            width,
            height,
            channels: 1,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            neighbours,
            mv_stride: grid.mv_stride(),
            conf_stride: grid.conf_stride(),
            ring_frames,
        };

        let mut all_frames = Vec::with_capacity(total_frames as usize);
        let mut all_mvs = Vec::with_capacity(total_frames as usize);
        let mut all_confs = Vec::with_capacity(total_frames as usize);
        let mut all_nb_ids = Vec::with_capacity(total_frames as usize);

        for frame_idx in 0..total_frames {
            let mut frame = vec![0.0_f32; frame_elems];
            for py in 0..height as usize {
                for px in 0..width as usize {
                    let base = 0.35 + 0.01 * px as f32 + 0.008 * py as f32;
                    let ripple = 0.005 * ((frame_idx as f32 * 1.1 + px as f32 * 0.4).sin());
                    frame[py * width as usize + px] = (base + ripple).clamp(0.0, 1.0);
                }
            }
            all_frames.push(frame);

            let mut mv = vec![0.0_f32; (neighbours * grid.mv_stride()) as usize];
            let mut conf = vec![0.9_f32; (neighbours * grid.conf_stride()) as usize];
            for nb_k in 0..neighbours as usize {
                let vx = 0.25 * (((frame_idx as usize * 7 + nb_k) % 5) as f32 - 2.0);
                let vy = 0.20 * (((frame_idx as usize * 5 + nb_k) % 3) as f32 - 1.0);
                for blk in 0..blocks {
                    mv[nb_k * grid.mv_stride() as usize + blk * 2] = vx;
                    mv[nb_k * grid.mv_stride() as usize + blk * 2 + 1] = vy;
                    conf[nb_k * grid.conf_stride() as usize + blk] = 0.9;
                }
            }
            all_mvs.push(mv);
            all_confs.push(conf);

            let mut nb_ids = Vec::with_capacity(neighbours as usize);
            for offset in -(radius as i32)..=(radius as i32) {
                if offset == 0 {
                    continue;
                }
                let target = (frame_idx as i32 + offset).clamp(0, total_frames as i32 - 1) as u32;
                nb_ids.push(target);
            }
            all_nb_ids.push(nb_ids);
        }

        let fields = SavedFieldRing::new(&client, radius, field_ring_frames, &grid).expect("fields");
        let wiener =
            WienerStage::new(&client, WienerStrength::HIGH, width, height, 1, radius, &grid).expect("wiener");
        let stabiliser = StabiliserCore::new(
            &client,
            StabilizeStrength::MEDIUM,
            StabilizeSmoothing::OFF,
            width,
            height,
            1,
            radius,
            &grid,
        )
        .expect("stabiliser");
        let mut pipeline = ActivePostPipeline::new(
            fields,
            FirstStage::Wiener(Box::new(wiener)),
            Some(SecondStage::Stabilise(Box::new(stabiliser))),
        );

        let mut gpu_outputs: Vec<(u32, Vec<f32>)> = Vec::with_capacity(total_frames as usize);

        // Simulate steady-state NL4D cadence where save_fields(pass) runs R frames ahead of
        // push_denoised_stage1(pass - R) (matching Nl4d::push_with_chroma).
        for pass_frame in 0..(total_frames + radius) {
            if pass_frame < total_frames {
                let mv_gpu = client.upload(&all_mvs[pass_frame as usize]).expect("mv");
                let conf_gpu = client.upload(&all_confs[pass_frame as usize]).expect("conf");
                pipeline
                    .save_fields(
                        &client,
                        pass_frame,
                        &mv_gpu,
                        &conf_gpu,
                        &all_nb_ids[pass_frame as usize],
                        0.0,
                    )
                    .expect("save_fields");
            }

            if pass_frame >= radius {
                let denoised_frame = pass_frame - radius;
                let frame_gpu = client
                    .upload(&all_frames[denoised_frame as usize])
                    .expect("frame");
                pipeline
                    .push_denoised_stage1(&client, denoised_frame, &frame_gpu)
                    .expect("push stage1");

                if pipeline.needs_stage1_to_stage2_pump() {
                    pipeline.pump_stage1_to_stage2(&client).expect("pump");
                }

                if pipeline.can_emit() {
                    let (id, out_gpu) = pipeline.emit_next(&client).expect("emit").expect("some");
                    let out: Vec<f32> = client.read(&out_gpu).expect("read");
                    gpu_outputs.push((id, out));
                }
            }
        }

        // Tail pump + drain.
        while pipeline.has_stage1_tail_for_stage2() || pipeline.pending_len() > 0 {
            if !pipeline.can_emit() && pipeline.has_stage1_tail_for_stage2() {
                pipeline.pump_stage1_to_stage2(&client).expect("tail pump");
            }
            if (pipeline.can_emit() || !pipeline.has_stage1_tail_for_stage2())
                && let Some((id, out_gpu)) = pipeline.emit_next(&client).expect("tail emit")
            {
                let out: Vec<f32> = client.read(&out_gpu).expect("read tail");
                gpu_outputs.push((id, out));
            }
        }

        assert_eq!(gpu_outputs.len(), total_frames as usize);

        // Compute CPU 2-stage reference: Stage 1 (Wiener) over all_frames, then Stage 2 (Stabilise).
        let mut wiener_cpu_frames = Vec::with_capacity(total_frames as usize);
        for frame_id in 0..total_frames {
            let max_pushed = (frame_id + radius).min(total_frames - 1);
            let min_res = max_pushed.saturating_sub(ring_frames - 1);
            let mut cpu_ring = vec![0.0_f32; ring_frames as usize * frame_elems];
            for res_id in min_res..=max_pushed {
                let slot = (res_id % ring_frames) as usize;
                cpu_ring[slot * frame_elems..(slot + 1) * frame_elems]
                    .copy_from_slice(&all_frames[res_id as usize]);
            }

            let nb_slots = resolve_cpu_slots(
                &all_nb_ids[frame_id as usize],
                frame_id,
                radius,
                min_res,
                max_pushed,
                ring_frames,
            );
            let w_out = cpu_wiener(
                &wiener_geom,
                WienerStrength::HIGH.preset(),
                frame_id % ring_frames,
                &cpu_ring,
                &all_mvs[frame_id as usize],
                &all_confs[frame_id as usize],
                &nb_slots,
            );
            wiener_cpu_frames.push(w_out);
        }

        for (expected_id, (got_id, got_out)) in gpu_outputs.into_iter().enumerate() {
            let frame_id = expected_id as u32;
            assert_eq!(got_id, frame_id, "R={radius} frame order");

            let max_pushed = (frame_id + radius).min(total_frames - 1);
            let min_res = max_pushed.saturating_sub(ring_frames - 1);
            let mut stab_ring = vec![0.0_f32; ring_frames as usize * frame_elems];
            for res_id in min_res..=max_pushed {
                let slot = (res_id % ring_frames) as usize;
                stab_ring[slot * frame_elems..(slot + 1) * frame_elems]
                    .copy_from_slice(&wiener_cpu_frames[res_id as usize]);
            }

            let nb_slots = resolve_cpu_slots(
                &all_nb_ids[frame_id as usize],
                frame_id,
                radius,
                min_res,
                max_pushed,
                ring_frames,
            );
            let (_, stab_out) = cpu_stabilise(
                &stab_geom,
                StabilizeStrength::MEDIUM.preset(),
                StabilizeSmoothing::OFF,
                frame_id % ring_frames,
                &stab_ring,
                &all_mvs[frame_id as usize],
                &all_confs[frame_id as usize],
                &nb_slots,
            );

            for (px_idx, (&got, &want)) in got_out.iter().zip(stab_out.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 2.0e-5,
                    "R={radius} 2-stage frame={frame_id} px={px_idx}: got={got}, want={want}"
                );
            }
        }
    }
}

fn resolve_cpu_slots(
    raw_nb_ids: &[u32],
    frame_id: u32,
    radius: u32,
    min_res: u32,
    max_res: u32,
    ring_frames: u32,
) -> Vec<u32> {
    let mut deduped: Vec<Option<u32>> = vec![None; raw_nb_ids.len()];
    for (nb_idx, &nb_f) in raw_nb_ids.iter().enumerate() {
        let in_radius = nb_f != frame_id && nb_f.abs_diff(frame_id) <= radius;
        let unique = !deduped[..nb_idx].contains(&Some(nb_f));
        if in_radius && unique {
            deduped[nb_idx] = Some(nb_f);
        }
    }

    deduped
        .into_iter()
        .map(|entry| match entry {
            Some(nb_f) if nb_f >= min_res && nb_f <= max_res => nb_f % ring_frames,
            _ => u32::MAX,
        })
        .collect()
}

#[test]
fn avds_grain_chunks_are_bit_identical_across_all_four_modes() {
    let client = test_gpu_client();

    for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
        let frames = noisy_frames(WIDTH, HEIGHT, channels.count(), 16);
        let base_opts = Nl4dOptions {
            temporal_radius: 2,
            spatial_radius: 4,
            sigma: Some(0.03),
            grain_data: true,
            ..Nl4dOptions::default()
        };
        let (_, base_grain) = run_stream(&client, base_opts, channels, &frames);
        assert!(
            !base_grain.is_empty(),
            "{channels:?} baseline grain must be non-empty"
        );

        let modes = [
            (Some(WienerStrength::HIGH), None),
            (None, Some(StabilizeStrength::HIGH)),
            (Some(WienerStrength::HIGH), Some(StabilizeStrength::HIGH)),
        ];

        for (wiener, stabilize) in modes {
            let opts = Nl4dOptions {
                wiener,
                stabilize,
                ..base_opts
            };
            let (_, grain) = run_stream(&client, opts, channels, &frames);
            assert_eq!(
                grain, base_grain,
                "{channels:?} grain chunks must be bit-identical for wiener={wiener:?} stabilize={stabilize:?}"
            );
        }
    }
}

#[test]
fn wiener_and_three_stage_reseed_reset_and_guides_lockstep_match_streaming() {
    let client = test_gpu_client();
    let radius = 2_u32;

    for (wiener, stabilize) in [
        (Some(WienerStrength::HIGH), None),
        (Some(WienerStrength::HIGH), Some(StabilizeStrength::MEDIUM)),
    ] {
        for sigma in [Some(0.03_f32), None] {
            let opts = Nl4dOptions {
                temporal_radius: radius,
                spatial_radius: 4,
                sigma,
                wiener,
                stabilize,
                ..Nl4dOptions::default()
            };
            let span = Nl4d::window_span_for(&opts, ChannelMode::Luma);
            let target = span.behind + 4;
            let resume = 3_usize;
            let start_frame = target - span.behind;
            let last_input = target + resume + span.ahead;
            let total = last_input + 2;
            let frames = noisy_frames(WIDTH, HEIGHT, 1, total);

            let (streaming, _) = run_stream(&client, opts, ChannelMode::Luma, &frames);
            assert_eq!(streaming.len(), total);

            let geom = geometry(ChannelMode::Luma);
            let mut engine = Nl4d::new(&client, opts, geom).expect("build");

            // Also verify mid-stream reset produces bit-identical results.
            for frame in &frames[..4] {
                let inputs = upload_frame(&client, frame, ChannelMode::Luma);
                let _ = engine.push(&inputs).expect("pre-reset push");
            }
            engine.reset();

            let mut reseed_out = Vec::new();
            for (offset, frame) in frames[start_frame..=last_input].iter().enumerate() {
                let inputs = upload_frame(&client, frame, ChannelMode::Luma);
                if offset < span.behind {
                    engine.push_context(&inputs).expect("push_context");
                    continue;
                }

                let ready = engine.push(&inputs).expect("push");
                for _ in 0..ready {
                    let outs = alloc_outputs(&client, ChannelMode::Luma);
                    engine.emit_into(&outs).expect("emit");
                    reseed_out.push((engine.emitted_frame().expect("id"), read_outputs(&client, &outs)));
                }
            }

            assert!(reseed_out.len() > resume);
            let out_start = reseed_out.len() - (resume + 1);
            for offset in 0..=resume {
                let (_, ref got) = reseed_out[out_start + offset];
                let (_, ref want) = streaming[target + offset];
                for (px, (&got_v, &want_v)) in got[0].iter().zip(want[0].iter()).enumerate() {
                    assert_eq!(
                        got_v.to_bits(),
                        want_v.to_bits(),
                        "reseed mismatch mode=({wiener:?},{stabilize:?}) sigma={sigma:?} frame={} px={px}",
                        target + offset
                    );
                }
            }
            // Verify mid-tail reset (after finish() and partial tail drain) matches fresh stream bit-identically.
            let short_frames = &frames[..10];
            let (short_expected, _) = run_stream(&client, opts, ChannelMode::Luma, short_frames);
            let mut tail_engine = Nl4d::new(&client, opts, geom).expect("build tail_engine");
            for frame in short_frames {
                let inputs = upload_frame(&client, frame, ChannelMode::Luma);
                let ready = tail_engine.push(&inputs).expect("tail pre-reset push");
                for _ in 0..ready {
                    let outs = alloc_outputs(&client, ChannelMode::Luma);
                    tail_engine.emit_into(&outs).expect("tail pre-reset emit");
                }
            }
            let tail_count = tail_engine.finish().expect("mid-tail finish");
            assert!(tail_count >= 2, "expected at least 2 tail frames");
            let outs = alloc_outputs(&client, ChannelMode::Luma);
            tail_engine
                .emit_into(&outs)
                .expect("emit one tail frame before reset");
            tail_engine.reset();

            let mut after_tail_reset = Vec::new();
            for frame in short_frames {
                let inputs = upload_frame(&client, frame, ChannelMode::Luma);
                let ready = tail_engine.push(&inputs).expect("post-reset push");
                for _ in 0..ready {
                    let outs = alloc_outputs(&client, ChannelMode::Luma);
                    tail_engine.emit_into(&outs).expect("post-reset emit");
                    after_tail_reset.push((
                        tail_engine.emitted_frame().expect("id"),
                        read_outputs(&client, &outs),
                    ));
                }
            }
            let post_tail = tail_engine.finish().expect("post-reset finish");
            for _ in 0..post_tail {
                let outs = alloc_outputs(&client, ChannelMode::Luma);
                tail_engine.emit_into(&outs).expect("post-reset tail emit");
                after_tail_reset.push((
                    tail_engine.emitted_frame().expect("id"),
                    read_outputs(&client, &outs),
                ));
            }
            assert_eq!(after_tail_reset.len(), short_expected.len());
            for (idx, ((got_id, got), (want_id, want))) in
                after_tail_reset.iter().zip(short_expected.iter()).enumerate()
            {
                assert_eq!(got_id, want_id, "mid-tail reset frame {idx} id");
                assert_eq!(
                    got[0], want[0],
                    "mid-tail reset mode=({wiener:?},{stabilize:?}) sigma={sigma:?} frame {idx} bit-exact"
                );
            }
        }
    }

    // Cut inside warmup during reseed matches streaming bit-identically for 2-stage pipeline.
    let cut_opts = Nl4dOptions {
        temporal_radius: radius,
        spatial_radius: 4,
        sigma: Some(0.03),
        wiener: Some(WienerStrength::HIGH),
        stabilize: Some(StabilizeStrength::MEDIUM),
        ..Nl4dOptions::default()
    };
    let cut_span = Nl4d::window_span_for(&cut_opts, ChannelMode::Luma);
    let cut_target = cut_span.behind + 4;
    let cut_start = cut_target - cut_span.behind;
    let cut_last = cut_target + cut_span.ahead;
    let mut cut_frames = noisy_frames(WIDTH, HEIGHT, 1, cut_last + 2);
    // Inject a hard scene cut inside the warmup window (at cut_start + 3).
    let cut_idx = cut_start + 3;
    for frame in &mut cut_frames[cut_idx..] {
        for sample in frame.iter_mut() {
            *sample = (1.0 - *sample).clamp(0.0, 1.0);
        }
    }
    let (cut_streamed, _) = run_stream(&client, cut_opts, ChannelMode::Luma, &cut_frames);
    let mut cut_engine = Nl4d::new(&client, cut_opts, geometry(ChannelMode::Luma)).expect("cut engine");
    let mut cut_reseed = Vec::new();
    for (offset, frame) in cut_frames[cut_start..=cut_last].iter().enumerate() {
        let inputs = upload_frame(&client, frame, ChannelMode::Luma);
        if offset < cut_span.behind {
            cut_engine.push_context(&inputs).expect("cut push_context");
            continue;
        }
        let ready = cut_engine.push(&inputs).expect("cut push");
        for _ in 0..ready {
            let outs = alloc_outputs(&client, ChannelMode::Luma);
            cut_engine.emit_into(&outs).expect("cut emit");
            cut_reseed.push(read_outputs(&client, &outs));
        }
    }
    let cut_got = cut_reseed.last().expect("cut reseed emitted target");
    assert_eq!(
        cut_got[0], cut_streamed[cut_target].1[0],
        "cut-inside-warmup reseed must match streaming bit-identically"
    );

    // guides_only lockstep at lockstep_post_stages = 2.
    let opts = Nl4dOptions {
        temporal_radius: radius,
        spatial_radius: 4,
        sigma: Some(0.03),
        wiener: Some(WienerStrength::MEDIUM),
        stabilize: Some(StabilizeStrength::LOW),
        ..Nl4dOptions::default()
    };
    let geom = geometry(ChannelMode::Luma);
    let mut real = Nl4d::with_kernels(
        &client,
        opts,
        geom,
        EngineKernels::default(),
        None,
        false,
        false,
        2,
    )
    .expect("real");
    let mut guides = Nl4d::with_kernels(
        &client,
        opts,
        geom,
        EngineKernels::default(),
        None,
        true,
        false,
        2,
    )
    .expect("guides");
    assert_eq!(guides.window_span(), real.window_span());
    assert_eq!(guides.max_held_frames(), real.max_held_frames());

    let frames = noisy_frames(WIDTH, HEIGHT, 1, 14);
    for frame in &frames {
        let inputs = upload_frame(&client, frame, ChannelMode::Luma);
        let ready_real = real.push(&inputs).expect("real push");
        let ready_guides = guides.push(&inputs).expect("guides push");
        assert_eq!(ready_guides, ready_real);

        for _ in 0..ready_real {
            let outs_r = alloc_outputs(&client, ChannelMode::Luma);
            let outs_g = alloc_outputs(&client, ChannelMode::Luma);
            real.emit_into(&outs_r).expect("real emit");
            guides.emit_into(&outs_g).expect("guides emit");
            assert_eq!(guides.emitted_frame(), real.emitted_frame());
        }
    }

    let tail_real = real.finish().expect("real finish");
    let tail_guides = guides.finish().expect("guides finish");
    assert_eq!(tail_guides, tail_real);
    for _ in 0..tail_real {
        let outs_r = alloc_outputs(&client, ChannelMode::Luma);
        let outs_g = alloc_outputs(&client, ChannelMode::Luma);
        real.emit_into(&outs_r).expect("real tail");
        guides.emit_into(&outs_g).expect("guides tail");
        assert_eq!(guides.emitted_frame(), real.emitted_frame());
    }
}
