use super::{
    PAN_FRAMES,
    PAN_HEIGHT,
    PAN_WIDTH,
    nl4d_measured_stabilise_smoothing_options,
    nl4d_stabilise_smoothing_options,
    pan_flicker_clip,
    synthetic_grain_sample,
    trajectory_temporal_variance,
    value_noise,
    yuv420_layout,
};
use crate::planar::PlanarDenoiser;
use crate::planar::tests::pan_reseed::stream;
use crate::planar::tests::reseed::test_plane_options;
use crate::{
    Algorithm,
    ChannelIntent,
    Nl4dOptions,
    PlaneOptions,
    Planes,
    StabilizeSmoothing,
    StabilizeStrength,
};

fn grain_smoothing_options(smoothing: StabilizeSmoothing) -> PlaneOptions {
    PlaneOptions {
        intent: ChannelIntent::LumaChroma,
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            grain_data: true,
            stabilize: Some(StabilizeStrength::HIGH),
            stabilize_smoothing: smoothing,
            ..Nl4dOptions::default()
        }),
        deterministic: true,
        ..test_plane_options(2)
    }
}

#[test]
fn smoothing_off_matches_unset_bit_identically() {
    let layout = yuv420_layout(PAN_WIDTH, PAN_HEIGHT);
    let frames = pan_flicker_clip(&layout, PAN_FRAMES);

    let unset_opts = PlaneOptions {
        intent: ChannelIntent::LumaChroma,
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            sigma: Some(1.0 / 255.0),
            stabilize: Some(StabilizeStrength::HIGH),
            ..Nl4dOptions::default()
        }),
        deterministic: true,
        ..test_plane_options(2)
    };
    let explicit_off_opts = nl4d_stabilise_smoothing_options(
        Some(StabilizeStrength::HIGH),
        StabilizeSmoothing::OFF,
        ChannelIntent::LumaChroma,
        true,
    );

    let mut unset_denoiser = PlanarDenoiser::create(&unset_opts, layout).expect("create unset denoiser");
    let mut off_denoiser = PlanarDenoiser::create(&explicit_off_opts, layout).expect("create off denoiser");
    let unset_out = stream(&mut unset_denoiser, &frames);
    let off_out = stream(&mut off_denoiser, &frames);

    assert_eq!(unset_out.len(), off_out.len());

    for (frame_index, (lhs, rhs)) in unset_out.iter().zip(off_out.iter()).enumerate() {
        assert_eq!(
            lhs.y, rhs.y,
            "frame {frame_index}: Y diverged between unset and OFF"
        );
        assert_eq!(
            lhs.u, rhs.u,
            "frame {frame_index}: U diverged between unset and OFF"
        );
        assert_eq!(
            lhs.v, rhs.v,
            "frame {frame_index}: V diverged between unset and OFF"
        );
    }
}

#[test]
fn smoothing_reduces_moving_texture_grain_monotonically_and_stays_deterministic() {
    let width = 160_u32;
    let height = 128_u32;
    let frame_count = 24_usize;
    let step_x = 0.5_f32;
    let step_y = 0.25_f32;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let shift_x = frame_index as f32 * step_x;
            let shift_y = frame_index as f32 * step_y;
            let swim = if frame_index.is_multiple_of(2) { 1.6 } else { -1.6 };
            let mut y_plane = Vec::with_capacity((width * height) as usize);

            for row in 0..height {
                for col in 0..width {
                    let world_x = col as f32 + shift_x;
                    let world_y = row as f32 + shift_y;
                    let high_freq = (world_x * std::f32::consts::TAU / 6.0).sin() * 24.0
                        + (world_y * std::f32::consts::TAU / 6.0).cos() * 24.0;
                    let mid_texture = value_noise(world_x, world_y, 7.0, 811) * 45.0;
                    let clean = 100.0 + high_freq + mid_texture;
                    let grain = synthetic_grain_sample(col, row, frame_index, 812, 6.0);
                    y_plane.push((clean + grain + swim).clamp(16.0, 235.0).round() as u8);
                }
            }

            let neutral_chroma = vec![128_u8; (chroma_width * chroma_height) as usize];
            Planes {
                y: y_plane,
                u: neutral_chroma.clone(),
                v: neutral_chroma,
            }
        })
        .collect();

    let smoothing_levels = [0_u8, 3, 6, 10];
    let mut high_max_output = Vec::new();

    for strength in [StabilizeStrength::MEDIUM, StabilizeStrength::HIGH] {
        let mut variances = Vec::with_capacity(smoothing_levels.len());

        for level in smoothing_levels {
            let smoothing = StabilizeSmoothing::new(level).expect("valid smoothing");
            let opts =
                nl4d_measured_stabilise_smoothing_options(Some(strength), smoothing, ChannelIntent::Luma);
            let mut denoiser = PlanarDenoiser::create(&opts, layout).expect("create denoiser");
            let output = stream(&mut denoiser, &frames);
            let y_slices: Vec<&[u8]> = output.iter().map(|plane| plane.y.as_slice()).collect();
            let variance = trajectory_temporal_variance(
                &y_slices,
                width as usize,
                height as usize,
                step_x,
                step_y,
                6,
                21,
            );
            variances.push((level, variance));

            if strength == StabilizeStrength::HIGH && level == 10 {
                high_max_output = output;
            }
        }

        for pair in variances.windows(2) {
            let (prev_level, prev_var) = pair[0];
            let (next_level, next_var) = pair[1];
            assert!(
                prev_var > next_var,
                "{strength:?}: moving-texture trajectory variance not strictly decreasing: s={prev_level} ({prev_var:.6}) <= s={next_level} ({next_var:.6}), all={variances:?}"
            );
        }
    }

    let repeat_opts = nl4d_measured_stabilise_smoothing_options(
        Some(StabilizeStrength::HIGH),
        StabilizeSmoothing::new(10).expect("level 10"),
        ChannelIntent::Luma,
    );
    let mut repeat_denoiser = PlanarDenoiser::create(&repeat_opts, layout).expect("create repeat denoiser");
    let repeat_output = stream(&mut repeat_denoiser, &frames);

    for (frame_index, (first, second)) in high_max_output.iter().zip(repeat_output.iter()).enumerate() {
        assert_eq!(
            first.y, second.y,
            "frame {frame_index}: HIGH smoothing=10 must be bit-identical across repeated runs"
        );
    }
}

#[test]
fn max_smoothing_preserves_zero_ghosting_on_disocclusion_cuts_and_hair() {
    let width = 160_u32;
    let height = 112_u32;
    let frame_count = 16_usize;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let box_w = 24_i32;
    let box_top = 28_u32;
    let box_bottom = 76_u32;

    // Dual-layer parallax with 1-px moving hair strands (40+ code contrast).
    let parallax_frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let step = frame_index as i32;
            let flicker = if frame_index.is_multiple_of(2) { 2.0 } else { -2.0 };
            let fg_left = 104 - 2 * step;
            let fg_right = fg_left + box_w;
            let hair_col = 28 + 3 * step;

            let mut y_plane = Vec::with_capacity((width * height) as usize);
            for row in 0..height {
                for col in 0..width {
                    let bg_x = col as f32 + step as f32;
                    let bg = 55.0 + value_noise(bg_x, row as f32, 8.0, 901) * 24.0;
                    let col_i32 = col as i32;
                    let in_fg =
                        (fg_left..fg_right).contains(&col_i32) && (box_top..box_bottom).contains(&row);
                    let in_hair =
                        (82..104).contains(&row) && (col_i32 == hair_col || col_i32 == hair_col + 14);
                    let val = if in_fg {
                        175.0 + value_noise((col_i32 - fg_left) as f32, row as f32, 6.0, 902) * 16.0
                    } else if in_hair {
                        165.0
                    } else {
                        bg + flicker
                    };
                    y_plane.push(val.clamp(16.0, 235.0).round() as u8);
                }
            }

            let neutral_chroma = vec![128_u8; (chroma_width * chroma_height) as usize];
            Planes {
                y: y_plane,
                u: neutral_chroma.clone(),
                v: neutral_chroma,
            }
        })
        .collect();

    let base_opts =
        nl4d_stabilise_smoothing_options(None, StabilizeSmoothing::OFF, ChannelIntent::Luma, true);
    let max_opts = nl4d_stabilise_smoothing_options(
        Some(StabilizeStrength::VERY_HIGH),
        StabilizeSmoothing::new(10).expect("level 10"),
        ChannelIntent::Luma,
        true,
    );

    let mut base_denoiser = PlanarDenoiser::create(&base_opts, layout).expect("create baseline");
    let mut max_denoiser = PlanarDenoiser::create(&max_opts, layout).expect("create max smoothing");
    let baseline = stream(&mut base_denoiser, &parallax_frames);
    let stabilised = stream(&mut max_denoiser, &parallax_frames);

    let mut max_wake_err = 0_i32;
    let mut max_hair_err = 0_i32;

    for frame_index in 4..(frame_count - 3) {
        let step = frame_index as i32;
        let fg_right = 104 - 2 * step + box_w;

        for row in (box_top + 2)..(box_bottom - 2) {
            for col in fg_right..(fg_right + 3) {
                let idx = (row as usize) * width as usize + col as usize;
                let err = (i32::from(stabilised[frame_index].y[idx])
                    - i32::from(baseline[frame_index].y[idx]))
                .abs();
                max_wake_err = max_wake_err.max(err);
            }
        }

        let hair_col = 28 + 3 * step;
        for row in 84..102_usize {
            for check_col in [hair_col - 3, hair_col, hair_col + 11, hair_col + 14] {
                let idx = row * width as usize + check_col as usize;
                let err = (i32::from(stabilised[frame_index].y[idx])
                    - i32::from(baseline[frame_index].y[idx]))
                .abs();
                max_hair_err = max_hair_err.max(err);
            }
        }
    }

    assert!(
        max_wake_err <= 6,
        "VERY_HIGH + smoothing=10 parallax wake residual {max_wake_err} > 6"
    );
    // At VERY_HIGH + smoothing=10 (`th_mad = 11.81c`), an 8x8 block partially overlapping the
    // 1-px hair can fall just below the L1 MAD ceiling while still keeping residual <= 12 codes
    // (~11% of the 110-code hair contrast).
    assert!(
        max_hair_err <= 12,
        "VERY_HIGH + smoothing=10 1-px hair residual {max_hair_err} > 12"
    );

    // Hard scene cut (55 dark scene -> 205 bright scene): zero cross-cut bleed at cut boundary.
    let cut_frame = 8_usize;
    let cut_frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let level = if frame_index < cut_frame { 55_u8 } else { 205_u8 };
            let y_plane = vec![level; (width * height) as usize];
            let neutral_chroma = vec![128_u8; (chroma_width * chroma_height) as usize];
            Planes {
                y: y_plane,
                u: neutral_chroma.clone(),
                v: neutral_chroma,
            }
        })
        .collect();

    let mut cut_denoiser = PlanarDenoiser::create(&max_opts, layout).expect("create cut denoiser");
    let cut_out = stream(&mut cut_denoiser, &cut_frames);

    let max_dark_after = cut_out[cut_frame - 1].y.iter().copied().max().unwrap_or(0);
    let min_bright_after = cut_out[cut_frame].y.iter().copied().min().unwrap_or(255);
    assert!(
        max_dark_after <= 60,
        "frame before cut bled bright scene: max={max_dark_after}"
    );
    assert!(
        min_bright_after >= 200,
        "cut frame bled dark scene: min={min_bright_after}"
    );
}

#[test]
fn smoothing_preserves_grain_export_measurements_bit_identically() {
    let width = 96_u32;
    let height = 96_u32;
    let frame_count = 12_usize;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let shift = frame_index as f32 * 0.5;
            let mut y_plane = Vec::with_capacity((width * height) as usize);

            for row in 0..height {
                for col in 0..width {
                    let base = 80.0 + value_noise(col as f32 + shift, row as f32, 8.0, 951) * 50.0;
                    let grain = synthetic_grain_sample(col, row, frame_index, 952, 5.0);
                    y_plane.push((base + grain).clamp(16.0, 235.0).round() as u8);
                }
            }

            let neutral_chroma = vec![128_u8; (chroma_width * chroma_height) as usize];
            Planes {
                y: y_plane,
                u: neutral_chroma.clone(),
                v: neutral_chroma,
            }
        })
        .collect();

    let opts_s0 = grain_smoothing_options(StabilizeSmoothing::OFF);
    let opts_s10 = grain_smoothing_options(StabilizeSmoothing::new(10).expect("level 10"));

    let mut denoiser_s0 = PlanarDenoiser::create(&opts_s0, layout).expect("create s0 denoiser");
    let mut denoiser_s10 = PlanarDenoiser::create(&opts_s10, layout).expect("create s10 denoiser");

    let _ = stream(&mut denoiser_s0, &frames);
    let _ = stream(&mut denoiser_s10, &frames);

    let chunks_s0 = denoiser_s0.drain_grain_chunks().expect("drain s0 chunks");
    let chunks_s10 = denoiser_s10.drain_grain_chunks().expect("drain s10 chunks");

    assert!(!chunks_s0.luma.is_empty(), "expected luma grain chunks");
    assert_eq!(
        chunks_s0, chunks_s10,
        "stabilize_smoothing=10 must preserve grain export chunks bit-identically to smoothing=0"
    );
}
