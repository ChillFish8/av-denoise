use super::{synthetic_grain_sample, value_noise, yuv420_layout};
use crate::planar::PlanarDenoiser;
use crate::planar::tests::pan_reseed::stream;
use crate::planar::tests::reseed::{reseed_clipped, test_plane_options};
use crate::{
    Algorithm,
    ChannelIntent,
    FrameLayout,
    Nl4dOptions,
    PlaneOptions,
    Planes,
    StabilizeSmoothing,
    StabilizeStrength,
};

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
                        70.0 + value_noise(col as f32 + shift_x, row as f32 + shift_y, 6.0, 911) * 90.0;
                    let grain = synthetic_grain_sample(col, row, frame_index, 912, 4.5);
                    y_plane.push((base + grain).clamp(16.0, 235.0).round() as u8);
                }
            }

            let mut u_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
            let mut v_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
            for row in 0..chroma_height {
                for col in 0..chroma_width {
                    let u_base = 112.0
                        + value_noise(col as f32 + shift_x * 0.5, row as f32 + shift_y * 0.5, 6.0, 913)
                            * 32.0;
                    let v_base = 116.0
                        + value_noise(col as f32 + shift_x * 0.5, row as f32 + shift_y * 0.5, 6.0, 914)
                            * 32.0;
                    let u_grain = synthetic_grain_sample(col, row, frame_index, 915, 3.0);
                    let v_grain = synthetic_grain_sample(col, row, frame_index, 916, 3.0);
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

fn per_plane_options(
    luma_stabilize: Option<Option<StabilizeStrength>>,
    chroma_stabilize: Option<Option<StabilizeStrength>>,
    luma_stabilize_smoothing: Option<StabilizeSmoothing>,
    chroma_stabilize_smoothing: Option<StabilizeSmoothing>,
) -> PlaneOptions {
    let nl4d = Nl4dOptions {
        sigma: Some(3.0 / 255.0),
        ..Nl4dOptions::default()
    };

    PlaneOptions {
        intent: ChannelIntent::LumaChroma,
        algorithm: Algorithm::Nl4d(nl4d),
        luma_stabilize,
        chroma_stabilize,
        luma_stabilize_smoothing,
        chroma_stabilize_smoothing,
        deterministic: true,
        ..test_plane_options(2)
    }
}

fn assert_plane_close(actual: &[u8], expected: &[u8], max_diff: u8, label: &str) {
    let worst = actual
        .iter()
        .zip(expected)
        .map(|(&act, &exp)| act.abs_diff(exp))
        .max()
        .unwrap_or(0);
    assert!(
        worst <= max_diff,
        "{label}: max_abs_diff={worst} exceeds {max_diff}"
    );
}

#[test]
fn per_plane_stabilize_streaming_and_reseed_match_single_plane_baselines() {
    let layout = yuv420_layout(64, 48);
    let frames = panning_grain_clip(&layout, 18);
    let smooth_zero = StabilizeSmoothing::OFF;
    let smooth_six = StabilizeSmoothing::new(6).expect("level 6");

    let off_opts = per_plane_options(None, None, None, None);
    let high_opts = per_plane_options(
        Some(Some(StabilizeStrength::HIGH)),
        Some(Some(StabilizeStrength::HIGH)),
        None,
        None,
    );
    let vlow_opts = per_plane_options(
        Some(Some(StabilizeStrength::VERY_LOW)),
        Some(Some(StabilizeStrength::VERY_LOW)),
        Some(smooth_zero),
        Some(smooth_zero),
    );
    let hsmooth_opts = per_plane_options(
        Some(Some(StabilizeStrength::HIGH)),
        Some(Some(StabilizeStrength::HIGH)),
        Some(smooth_six),
        Some(smooth_six),
    );

    let luma_only_opts = per_plane_options(Some(Some(StabilizeStrength::HIGH)), None, None, None);
    let chroma_only_opts = per_plane_options(None, Some(Some(StabilizeStrength::HIGH)), None, None);
    let mixed_opts = per_plane_options(
        Some(Some(StabilizeStrength::VERY_LOW)),
        Some(Some(StabilizeStrength::HIGH)),
        Some(smooth_zero),
        Some(smooth_six),
    );

    let mut off_denoiser = PlanarDenoiser::create(&off_opts, layout).expect("create off");
    let mut high_denoiser = PlanarDenoiser::create(&high_opts, layout).expect("create high");
    let mut vlow_denoiser = PlanarDenoiser::create(&vlow_opts, layout).expect("create vlow");
    let mut hsmooth_denoiser = PlanarDenoiser::create(&hsmooth_opts, layout).expect("create hsmooth");
    let mut luma_only_denoiser = PlanarDenoiser::create(&luma_only_opts, layout).expect("create luma_only");
    let mut chroma_only_denoiser =
        PlanarDenoiser::create(&chroma_only_opts, layout).expect("create chroma_only");
    let mut mixed_denoiser = PlanarDenoiser::create(&mixed_opts, layout).expect("create mixed");

    let expected_span = high_denoiser.window_span();
    assert_eq!(expected_span.behind, off_denoiser.window_span().behind + 2);
    assert_eq!(luma_only_denoiser.window_span(), expected_span);
    assert_eq!(chroma_only_denoiser.window_span(), expected_span);
    assert_eq!(mixed_denoiser.window_span(), expected_span);

    let baseline_off = stream(&mut off_denoiser, &frames);
    let baseline_high = stream(&mut high_denoiser, &frames);
    let baseline_vlow = stream(&mut vlow_denoiser, &frames);
    let baseline_hsmooth = stream(&mut hsmooth_denoiser, &frames);
    let luma_only = stream(&mut luma_only_denoiser, &frames);
    let chroma_only = stream(&mut chroma_only_denoiser, &frames);
    let mixed = stream(&mut mixed_denoiser, &frames);

    // At R = 2, incremental tail stepping normalises tail frame `len - 2R` before edge pass `len - 1`.
    let tail_edge = frames.len() - 4;
    for index in 0..frames.len() {
        assert_eq!(
            luma_only[index].y, baseline_high[index].y,
            "luma_only y frame {index}"
        );
        assert_eq!(
            chroma_only[index].u, baseline_high[index].u,
            "chroma_only u frame {index}"
        );
        assert_eq!(
            chroma_only[index].v, baseline_high[index].v,
            "chroma_only v frame {index}"
        );
        assert_eq!(mixed[index].y, baseline_vlow[index].y, "mixed y frame {index}");
        assert_eq!(mixed[index].u, baseline_hsmooth[index].u, "mixed u frame {index}");
        assert_eq!(mixed[index].v, baseline_hsmooth[index].v, "mixed v frame {index}");

        if index == tail_edge {
            assert_plane_close(
                &luma_only[index].u,
                &baseline_off[index].u,
                2,
                "luma_only u tail-edge",
            );
            assert_plane_close(
                &luma_only[index].v,
                &baseline_off[index].v,
                2,
                "luma_only v tail-edge",
            );
            assert_plane_close(
                &chroma_only[index].y,
                &baseline_off[index].y,
                2,
                "chroma_only y tail-edge",
            );
        } else {
            assert_eq!(
                luma_only[index].u, baseline_off[index].u,
                "luma_only u frame {index}"
            );
            assert_eq!(
                luma_only[index].v, baseline_off[index].v,
                "luma_only v frame {index}"
            );
            assert_eq!(
                chroma_only[index].y, baseline_off[index].y,
                "chroma_only y frame {index}"
            );
        }
    }

    // Reseed mid-clip must match linear streaming bit-for-bit on all three planes.
    let target = frames.len() / 2;
    for (label, denoiser, expected) in [
        ("luma_only", &mut luma_only_denoiser, &luma_only[target]),
        ("chroma_only", &mut chroma_only_denoiser, &chroma_only[target]),
        ("mixed", &mut mixed_denoiser, &mixed[target]),
    ] {
        let reseeded = reseed_clipped(denoiser, &frames, target);
        let reseeded_target = reseeded.last().expect("reseed emits target frame");
        assert_eq!(reseeded_target, expected, "{label} reseed at frame {target}");
    }
}
