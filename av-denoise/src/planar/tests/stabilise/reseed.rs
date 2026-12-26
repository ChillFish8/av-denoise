use super::{nl4d_measured_stabilise_options, synthetic_grain_sample, value_noise, yuv420_layout};
use crate::planar::PlanarDenoiser;
use crate::planar::tests::pan_reseed::stream;
use crate::planar::tests::reseed::{
    clipped_output_count,
    render_sequence,
    reseed_clipped,
    test_plane_options,
    window_of_span,
};
use crate::{Algorithm, ChannelIntent, FrameLayout, Nl4dOptions, PlaneOptions, Planes, StabilizeStrength};

fn panning_grain_clip(layout: &FrameLayout, frame_count: usize) -> Vec<Planes> {
    let (chroma_width, chroma_height) = layout.chroma_dims();

    (0..frame_count)
        .map(|frame_index| {
            let shift_x = frame_index as f32 * 0.75;
            let shift_y = frame_index as f32 * 0.5;
            let mut y_plane = Vec::with_capacity((layout.width * layout.height) as usize);
            for row in 0..layout.height {
                for col in 0..layout.width {
                    let base =
                        70.0 + value_noise(col as f32 + shift_x, row as f32 + shift_y, 6.0, 811) * 90.0;
                    let grain = synthetic_grain_sample(col, row, frame_index, 812, 4.5);
                    y_plane.push((base + grain).clamp(16.0, 235.0).round() as u8);
                }
            }

            let mut u_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
            let mut v_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
            for row in 0..chroma_height {
                for col in 0..chroma_width {
                    let u_base = 112.0
                        + value_noise(col as f32 + shift_x * 0.5, row as f32 + shift_y * 0.5, 6.0, 813)
                            * 32.0;
                    let v_base = 116.0
                        + value_noise(col as f32 + shift_x * 0.5, row as f32 + shift_y * 0.5, 6.0, 814)
                            * 32.0;
                    let u_grain = synthetic_grain_sample(col, row, frame_index, 815, 3.0);
                    let v_grain = synthetic_grain_sample(col, row, frame_index, 816, 3.0);
                    u_plane.push((u_base + u_grain).clamp(16.0, 240.0).round() as u8);
                    v_plane.push((v_base + v_grain).clamp(16.0, 240.0).round() as u8);
                }
            }

            Planes {
                y: y_plane,
                u: u_plane,
                v: v_plane,
            }
        })
        .collect()
}

fn nl4d_pinned_stabilise_options(stabilize: StabilizeStrength, intent: ChannelIntent) -> PlaneOptions {
    let nl4d = Nl4dOptions {
        sigma: Some(3.0 / 255.0),
        stabilize: Some(stabilize),
        ..Nl4dOptions::default()
    };

    PlaneOptions {
        intent,
        algorithm: Algorithm::Nl4d(nl4d),
        deterministic: true,
        ..test_plane_options(2)
    }
}

#[test]
fn stabilise_measured_reseed_after_cut_matches_streaming_bit_exact() {
    let width = 96_u32;
    let height = 96_u32;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    for intent in [
        ChannelIntent::LumaChroma,
        ChannelIntent::Luma,
        ChannelIntent::Chroma,
    ] {
        let options = nl4d_measured_stabilise_options(Some(StabilizeStrength::High), intent);
        let mut denoiser = PlanarDenoiser::create(&options, layout).expect("create denoiser");
        let span = denoiser.window_span();
        let cut_frame = span.behind + 2;
        let target_frame = cut_frame + 2;
        let total_frames = target_frame + span.ahead + 1;

        let frames: Vec<Planes> = (0..total_frames)
            .map(|frame_index| {
                let mut y_plane = Vec::with_capacity((width * height) as usize);
                for row in 0..height {
                    for col in 0..width {
                        let value = if frame_index < cut_frame {
                            45.0 + 25.0 * (col as f32 / width as f32)
                        } else {
                            let base = 165.0 + 30.0 * (row as f32 / height as f32);
                            base + synthetic_grain_sample(col, row, frame_index, 801, 8.0)
                        };
                        y_plane.push(value.clamp(16.0, 235.0).round() as u8);
                    }
                }

                let mut u_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
                let mut v_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
                for row in 0..chroma_height {
                    for col in 0..chroma_width {
                        let (u_val, v_val) = if frame_index < cut_frame {
                            (115.0_f32, 115.0_f32)
                        } else {
                            let u_grain = synthetic_grain_sample(col, row, frame_index, 802, 5.0);
                            let v_grain = synthetic_grain_sample(col, row, frame_index, 803, 5.0);
                            (145.0 + u_grain, 145.0 + v_grain)
                        };
                        u_plane.push(u_val.clamp(16.0, 240.0).round() as u8);
                        v_plane.push(v_val.clamp(16.0, 240.0).round() as u8);
                    }
                }

                Planes {
                    y: y_plane,
                    u: u_plane,
                    v: v_plane,
                }
            })
            .collect();

        let streamed = stream(&mut denoiser, &frames);
        let window = &frames[(target_frame - span.behind)..=(target_frame + span.ahead)];
        let reseeded = denoiser.reseed(window).expect("reseed after cut");

        assert_eq!(
            reseeded.y, streamed[target_frame].y,
            "{intent:?}: Y diverged between reseed and streaming"
        );
        assert_eq!(
            reseeded.u, streamed[target_frame].u,
            "{intent:?}: U diverged between reseed and streaming"
        );
        assert_eq!(
            reseeded.v, streamed[target_frame].v,
            "{intent:?}: V diverged between reseed and streaming"
        );
    }
}

#[test]
fn stabilise_reseed_matches_streaming_bit_exact_at_every_frame() {
    let layout = yuv420_layout(64, 64);

    for clip_len in [7_usize, 30] {
        let frames = panning_grain_clip(&layout, clip_len);

        for intent in [
            ChannelIntent::LumaChroma,
            ChannelIntent::Luma,
            ChannelIntent::Chroma,
        ] {
            let option_sets = [
                (
                    "pinned",
                    nl4d_pinned_stabilise_options(StabilizeStrength::Medium, intent),
                ),
                (
                    "measured",
                    nl4d_measured_stabilise_options(Some(StabilizeStrength::Medium), intent),
                ),
            ];

            for (mode_label, options) in option_sets {
                let mut stream_denoiser = PlanarDenoiser::create(&options, layout).expect("create stream");
                let streamed = stream(&mut stream_denoiser, &frames);
                assert_eq!(streamed.len(), clip_len);

                let mut reseed_denoiser = PlanarDenoiser::create(&options, layout).expect("create reseed");
                for target_frame in 0..clip_len {
                    let got = reseed_clipped(&mut reseed_denoiser, &frames, target_frame);
                    let expected_len = clipped_output_count(&reseed_denoiser, clip_len, target_frame);
                    assert_eq!(
                        got.len(),
                        expected_len,
                        "len={clip_len} {intent:?} {mode_label} target={target_frame}"
                    );

                    for (offset, planes) in got.iter().enumerate() {
                        let index = target_frame + offset;
                        assert_eq!(
                            planes.y, streamed[index].y,
                            "len={clip_len} {intent:?} {mode_label} target={target_frame} frame={index} Y"
                        );
                        assert_eq!(
                            planes.u, streamed[index].u,
                            "len={clip_len} {intent:?} {mode_label} target={target_frame} frame={index} U"
                        );
                        assert_eq!(
                            planes.v, streamed[index].v,
                            "len={clip_len} {intent:?} {mode_label} target={target_frame} frame={index} V"
                        );

                        match intent {
                            ChannelIntent::Luma => {
                                assert_eq!(planes.u, frames[index].u, "passthrough U frame={index}");
                                assert_eq!(planes.v, frames[index].v, "passthrough V frame={index}");
                            },
                            ChannelIntent::Chroma => {
                                assert_eq!(planes.y, frames[index].y, "passthrough Y frame={index}");
                            },
                            ChannelIntent::LumaChroma => {},
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn stabilise_reseed_then_resume_streaming_matches_bit_exact() {
    let layout = yuv420_layout(64, 64);

    for intent in [
        ChannelIntent::LumaChroma,
        ChannelIntent::Luma,
        ChannelIntent::Chroma,
    ] {
        let option_sets = [
            (
                "pinned",
                nl4d_pinned_stabilise_options(StabilizeStrength::Medium, intent),
            ),
            (
                "measured",
                nl4d_measured_stabilise_options(Some(StabilizeStrength::Medium), intent),
            ),
        ];

        for (mode_label, options) in option_sets {
            let mut denoiser = PlanarDenoiser::create(&options, layout).expect("create denoiser");
            let span = denoiser.window_span();
            let target_frame = span.behind + 2;
            let resume_count = 3_usize;
            let total_frames = target_frame + resume_count + span.ahead + 1;
            let frames = panning_grain_clip(&layout, total_frames);

            let mut linear = PlanarDenoiser::create(&options, layout).expect("create linear");
            let streamed = stream(&mut linear, &frames);

            let window = window_of_span(&frames, target_frame, span);
            let target_out = denoiser.reseed(&window).expect("reseed");
            assert_eq!(
                target_out.y, streamed[target_frame].y,
                "{intent:?} {mode_label} target Y"
            );
            assert_eq!(
                target_out.u, streamed[target_frame].u,
                "{intent:?} {mode_label} target U"
            );
            assert_eq!(
                target_out.v, streamed[target_frame].v,
                "{intent:?} {mode_label} target V"
            );

            for step in 1..=resume_count {
                let next_idx = target_frame + step;
                denoiser
                    .push(&frames[next_idx + span.ahead])
                    .expect("resume push");
                let got = denoiser.recv().expect("resume recv").expect("emitted frame");
                assert_eq!(
                    got.y, streamed[next_idx].y,
                    "{intent:?} {mode_label} step={step} Y"
                );
                assert_eq!(
                    got.u, streamed[next_idx].u,
                    "{intent:?} {mode_label} step={step} U"
                );
                assert_eq!(
                    got.v, streamed[next_idx].v,
                    "{intent:?} {mode_label} step={step} V"
                );
            }
        }
    }
}

#[test]
fn stabilise_shuffled_render_sequence_matches_linear_streaming_bit_exact() {
    let layout = yuv420_layout(64, 64);
    let frames = panning_grain_clip(&layout, 14);
    let order = [9_usize, 0, 13, 4, 5, 6, 1, 12, 2, 11, 3, 10, 7, 8];

    for strength in [StabilizeStrength::Medium, StabilizeStrength::High] {
        let options = nl4d_measured_stabilise_options(Some(strength), ChannelIntent::LumaChroma);
        let mut linear = PlanarDenoiser::create(&options, layout).expect("create linear");
        let streamed = stream(&mut linear, &frames);

        let mut shuffled = PlanarDenoiser::create(&options, layout).expect("create shuffled");
        let span = shuffled.window_span();
        let outputs = render_sequence(&mut shuffled, &frames, span, &order);

        for (got, &frame_index) in outputs.iter().zip(&order) {
            let expected = &streamed[frame_index];
            assert_eq!(
                got.y, expected.y,
                "{strength:?} shuffled Y mismatch at frame {frame_index}"
            );
            assert_eq!(
                got.u, expected.u,
                "{strength:?} shuffled U mismatch at frame {frame_index}"
            );
            assert_eq!(
                got.v, expected.v,
                "{strength:?} shuffled V mismatch at frame {frame_index}"
            );
        }
    }
}
