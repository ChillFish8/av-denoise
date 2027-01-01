use super::{
    PAN_DX,
    PAN_DY,
    PAN_FRAMES,
    PAN_HEIGHT,
    PAN_WIDTH,
    STATIC_FRAMES,
    STATIC_HEIGHT,
    STATIC_WIDTH,
    interior_edge_sharpness,
    nl4d_measured_stabilise_options,
    nl4d_stabilise_options,
    pan_flicker_clip,
    plane_temporal_mse,
    sample_bilinear,
    static_dither_clip,
    synthetic_grain_sample,
    trajectory_temporal_variance,
    value_noise,
    yuv420_layout,
};
use crate::planar::PlanarDenoiser;
use crate::planar::tests::pan_reseed::stream;
use crate::{ChannelIntent, Planes, StabilizeStrength};

#[test]
fn stabilise_reduces_static_dither_monotonically() {
    let layout = yuv420_layout(STATIC_WIDTH, STATIC_HEIGHT);
    let frames = static_dither_clip(&layout, STATIC_FRAMES);
    let levels: Vec<Option<StabilizeStrength>> = std::iter::once(None)
        .chain(StabilizeStrength::ALL.into_iter().map(Some))
        .collect();

    let mut luma_mses = Vec::with_capacity(levels.len());
    for strength in levels {
        let options = nl4d_stabilise_options(strength, ChannelIntent::LumaChroma, true);
        let mut denoiser = PlanarDenoiser::create(&options, layout).unwrap();
        let output = stream(&mut denoiser, &frames);
        assert_eq!(output.len(), STATIC_FRAMES);

        let y_planes: Vec<&[u8]> = output.iter().map(|planes| planes.y.as_slice()).collect();
        let mse = plane_temporal_mse(&y_planes, 4, STATIC_FRAMES - 3);
        luma_mses.push((strength, mse));
    }

    for pair in luma_mses.windows(2) {
        let (prev_strength, prev_mse) = pair[0];
        let (next_strength, next_mse) = pair[1];
        assert!(
            prev_mse > next_mse,
            "expected monotonic temporal MSE drop: {prev_strength:?} ({prev_mse:.6}) > {next_strength:?} ({next_mse:.6}), all={luma_mses:?}"
        );
    }
}

#[test]
fn stabilise_tracks_subpixel_camera_pan_luma_and_chroma() {
    let layout = yuv420_layout(PAN_WIDTH, PAN_HEIGHT);
    let frames = pan_flicker_clip(&layout, PAN_FRAMES);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let baseline_options = nl4d_stabilise_options(None, ChannelIntent::LumaChroma, true);
    let mut baseline_denoiser = PlanarDenoiser::create(&baseline_options, layout).unwrap();
    let baseline = stream(&mut baseline_denoiser, &frames);

    let stabilised_options =
        nl4d_stabilise_options(Some(StabilizeStrength::MEDIUM), ChannelIntent::LumaChroma, true);
    let mut stabilised_denoiser = PlanarDenoiser::create(&stabilised_options, layout).unwrap();
    let stabilised = stream(&mut stabilised_denoiser, &frames);
    assert_eq!(baseline.len(), PAN_FRAMES);
    assert_eq!(stabilised.len(), PAN_FRAMES);

    let start_frame = 4;
    let end_frame = PAN_FRAMES - 3;

    let base_y: Vec<&[u8]> = baseline.iter().map(|planes| planes.y.as_slice()).collect();
    let stab_y: Vec<&[u8]> = stabilised.iter().map(|planes| planes.y.as_slice()).collect();
    let base_u: Vec<&[u8]> = baseline.iter().map(|planes| planes.u.as_slice()).collect();
    let stab_u: Vec<&[u8]> = stabilised.iter().map(|planes| planes.u.as_slice()).collect();
    let base_v: Vec<&[u8]> = baseline.iter().map(|planes| planes.v.as_slice()).collect();
    let stab_v: Vec<&[u8]> = stabilised.iter().map(|planes| planes.v.as_slice()).collect();

    let base_y_var = trajectory_temporal_variance(
        &base_y,
        PAN_WIDTH as usize,
        PAN_HEIGHT as usize,
        PAN_DX,
        PAN_DY,
        start_frame,
        end_frame,
    );
    let stab_y_var = trajectory_temporal_variance(
        &stab_y,
        PAN_WIDTH as usize,
        PAN_HEIGHT as usize,
        PAN_DX,
        PAN_DY,
        start_frame,
        end_frame,
    );
    let base_u_var = trajectory_temporal_variance(
        &base_u,
        chroma_width as usize,
        chroma_height as usize,
        PAN_DX * 0.5,
        PAN_DY * 0.5,
        start_frame,
        end_frame,
    );
    let stab_u_var = trajectory_temporal_variance(
        &stab_u,
        chroma_width as usize,
        chroma_height as usize,
        PAN_DX * 0.5,
        PAN_DY * 0.5,
        start_frame,
        end_frame,
    );
    let base_v_var = trajectory_temporal_variance(
        &base_v,
        chroma_width as usize,
        chroma_height as usize,
        PAN_DX * 0.5,
        PAN_DY * 0.5,
        start_frame,
        end_frame,
    );
    let stab_v_var = trajectory_temporal_variance(
        &stab_v,
        chroma_width as usize,
        chroma_height as usize,
        PAN_DX * 0.5,
        PAN_DY * 0.5,
        start_frame,
        end_frame,
    );

    assert!(
        stab_y_var < base_y_var,
        "expected luma trajectory variance to drop: stabilised={stab_y_var:.6}, baseline={base_y_var:.6}"
    );
    assert!(
        stab_u_var < base_u_var,
        "expected U trajectory variance to drop: stabilised={stab_u_var:.6}, baseline={base_u_var:.6}"
    );
    assert!(
        stab_v_var < base_v_var,
        "expected V trajectory variance to drop: stabilised={stab_v_var:.6}, baseline={base_v_var:.6}"
    );

    let mid = PAN_FRAMES / 2;
    let base_sharpness =
        interior_edge_sharpness(&baseline[mid].y, PAN_WIDTH as usize, PAN_HEIGHT as usize, 24);
    let stab_sharpness =
        interior_edge_sharpness(&stabilised[mid].y, PAN_WIDTH as usize, PAN_HEIGHT as usize, 24);

    assert!(
        stab_sharpness >= base_sharpness * 0.90,
        "expected edge sharpness to be preserved on pan: stabilised={stab_sharpness:.4}, baseline={base_sharpness:.4}"
    );
}

#[test]
fn stabilise_chroma_only_channel_mode_succeeds() {
    let layout = yuv420_layout(STATIC_WIDTH, STATIC_HEIGHT);
    let frames = static_dither_clip(&layout, STATIC_FRAMES);

    let chroma_options = nl4d_stabilise_options(Some(StabilizeStrength::MEDIUM), ChannelIntent::Chroma, true);
    let mut chroma_denoiser = PlanarDenoiser::create(&chroma_options, layout).unwrap();
    let chroma_output = stream(&mut chroma_denoiser, &frames);
    assert_eq!(chroma_output.len(), STATIC_FRAMES);

    let both_options =
        nl4d_stabilise_options(Some(StabilizeStrength::MEDIUM), ChannelIntent::LumaChroma, true);
    let mut both_denoiser = PlanarDenoiser::create(&both_options, layout).unwrap();
    let both_output = stream(&mut both_denoiser, &frames);
    assert_eq!(both_output.len(), STATIC_FRAMES);

    for (index, planes) in chroma_output.iter().enumerate() {
        assert_eq!(
            planes.y, frames[index].y,
            "frame {index}: luma passthrough must stay bit-identical"
        );
        assert_eq!(
            planes.u, both_output[index].u,
            "frame {index}: U must match LumaChroma output"
        );
        assert_eq!(
            planes.v, both_output[index].v,
            "frame {index}: V must match LumaChroma output"
        );
    }
}

#[test]
fn stabilise_is_deterministic_bit_exact() {
    let layout = yuv420_layout(PAN_WIDTH, PAN_HEIGHT);
    let frames = pan_flicker_clip(&layout, 12);
    let options = nl4d_stabilise_options(Some(StabilizeStrength::MEDIUM), ChannelIntent::LumaChroma, true);

    let mut first_denoiser = PlanarDenoiser::create(&options, layout).unwrap();
    let first = stream(&mut first_denoiser, &frames);

    let mut second_denoiser = PlanarDenoiser::create(&options, layout).unwrap();
    let second = stream(&mut second_denoiser, &frames);
    assert_eq!(first.len(), second.len());

    for (index, (left, right)) in first.iter().zip(second.iter()).enumerate() {
        assert_eq!(
            left.y, right.y,
            "frame {index}: Y diverged between deterministic runs"
        );
        assert_eq!(
            left.u, right.u,
            "frame {index}: U diverged between deterministic runs"
        );
        assert_eq!(
            left.v, right.v,
            "frame {index}: V diverged between deterministic runs"
        );
    }
}

#[test]
fn stabilise_preserves_moving_fine_detail_at_medium_and_high() {
    let width = 160_u32;
    let height = 128_u32;
    let frame_count = 16_usize;
    let step_x = 0.5_f32;
    let step_y = 0.25_f32;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let shift_x = frame_index as f32 * step_x;
            let shift_y = frame_index as f32 * step_y;
            let flicker = if frame_index.is_multiple_of(2) { 1.0 } else { -1.0 };

            let mut y_plane = Vec::with_capacity((width * height) as usize);
            for row in 0..height {
                for col in 0..width {
                    let world_x = col as f32 + shift_x;
                    let world_y = row as f32 + shift_y;
                    let clean = if col < width / 2 {
                        90.0 + value_noise(world_x, world_y, 16.0, 401) * 8.0
                    } else {
                        let line_x = (world_x.rem_euclid(6.0) - 3.0).abs();
                        let line_y = (world_y.rem_euclid(6.0) - 3.0).abs();
                        let strand = if line_x < 0.75 || line_y < 0.75 {
                            170.0
                        } else {
                            60.0
                        };

                        strand + value_noise(world_x, world_y, 4.0, 402) * 20.0
                    };
                    y_plane.push((clean + flicker).clamp(16.0, 235.0).round() as u8);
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

    let base_options = nl4d_stabilise_options(None, ChannelIntent::Luma, true);
    let mut base_denoiser = PlanarDenoiser::create(&base_options, layout).expect("create baseline");
    let baseline = stream(&mut base_denoiser, &frames);

    let mid = frame_count / 2;
    let base_sharpness = interior_edge_sharpness(&baseline[mid].y, width as usize, height as usize, 24);
    let flat_mse = |clip: &[Planes]| -> f64 {
        let mut sum_sq = 0.0_f64;
        let mut count = 0_usize;
        for idx in 4..(frame_count - 3) {
            for row in 24..(height as usize - 24) {
                for col in 24..(width as usize / 2 - 8) {
                    let prev = i32::from(clip[idx - 1].y[row * width as usize + col]);
                    let curr = i32::from(clip[idx].y[row * width as usize + col]);
                    let diff = f64::from(curr - prev);
                    sum_sq += diff * diff;
                    count += 1;
                }
            }
        }

        sum_sq / count as f64
    };
    let base_flat_mse = flat_mse(&baseline);

    for (strength, min_sharpness_ratio) in [
        (StabilizeStrength::VERY_LOW, 0.92_f64),
        (StabilizeStrength::MEDIUM, 0.92_f64),
        (StabilizeStrength::HIGH, 0.90_f64),
    ] {
        let stab_options = nl4d_stabilise_options(Some(strength), ChannelIntent::Luma, true);
        let mut stab_denoiser = PlanarDenoiser::create(&stab_options, layout).expect("create stabilised");
        let stabilised = stream(&mut stab_denoiser, &frames);

        let stab_sharpness = interior_edge_sharpness(&stabilised[mid].y, width as usize, height as usize, 24);
        let stab_flat_mse = flat_mse(&stabilised);

        assert!(
            stab_sharpness >= base_sharpness * min_sharpness_ratio,
            "{strength:?}: moving detail sharpness {stab_sharpness:.4} < {:.0}% of baseline {base_sharpness:.4}",
            min_sharpness_ratio * 100.0
        );

        // `VERY_LOW` (`thSAD = 85`, `1.33/255`) intentionally rejects `±1.0` alternating flicker
        // (`2.0/255` step on `t±1`), so only `MEDIUM` and `HIGH` strictly lower flat-region MSE.
        if strength == StabilizeStrength::VERY_LOW {
            assert!(
                stab_flat_mse <= base_flat_mse,
                "{strength:?}: expected flat-region temporal MSE not to rise: stabilised={stab_flat_mse:.6}, baseline={base_flat_mse:.6}"
            );
        } else {
            assert!(
                stab_flat_mse < base_flat_mse,
                "{strength:?}: expected flat-region temporal MSE to drop: stabilised={stab_flat_mse:.6}, baseline={base_flat_mse:.6}"
            );
        }
    }
}

#[test]
fn stabilise_prevents_disocclusion_ghosting() {
    let width = 160_u32;
    let height = 96_u32;
    let frame_count = 14_usize;
    let step_x = 6_u32;
    let box_w = 28_u32;
    let box_top = 24_u32;
    let box_bottom = 72_u32;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let box_left = 16 + frame_index as u32 * step_x;
            let box_right = box_left + box_w;
            let mut y_plane = Vec::with_capacity((width * height) as usize);

            for row in 0..height {
                for col in 0..width {
                    let bg = 50.0 + value_noise(col as f32, row as f32, 6.0, 501) * 18.0;
                    let inside = (box_left..box_right).contains(&col) && (box_top..box_bottom).contains(&row);
                    let value = if inside { bg + 120.0 } else { bg };
                    y_plane.push(value.clamp(16.0, 235.0).round() as u8);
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

    let base_options = nl4d_stabilise_options(None, ChannelIntent::Luma, true);
    let mut base_denoiser = PlanarDenoiser::create(&base_options, layout).expect("create baseline");
    let baseline = stream(&mut base_denoiser, &frames);

    // Background texture has ~18-code spatial variation, so near the disoccluded wake border a
    // slightly imperfect block MV can still match background within the fixed `th_mad` (`4.61c` at
    // HIGH, `6.56c` at VERY_HIGH), while L1 MAD rejects the +120-code foreground box.
    for (strength, max_err) in [
        (StabilizeStrength::HIGH, 4_i32),
        (StabilizeStrength::VERY_HIGH, 5_i32),
    ] {
        let stab_options = nl4d_stabilise_options(Some(strength), ChannelIntent::Luma, true);
        let mut stab_denoiser = PlanarDenoiser::create(&stab_options, layout).expect("create stabilised");
        let stabilised = stream(&mut stab_denoiser, &frames);

        let mut max_disoccluded_err = 0_i32;
        for frame_index in 4..(frame_count - 2) {
            let box_left = 16 + frame_index as u32 * step_x;
            let strip_start = box_left - step_x;
            let strip_end = box_left;

            for row in (box_top + 2)..(box_bottom - 2) {
                for col in strip_start..strip_end {
                    let idx = (row * width + col) as usize;
                    let err = (i32::from(stabilised[frame_index].y[idx])
                        - i32::from(baseline[frame_index].y[idx]))
                    .abs();
                    max_disoccluded_err = max_disoccluded_err.max(err);
                }
            }
        }

        assert!(
            max_disoccluded_err <= max_err,
            "{strength:?}: disoccluded strip behind fast foreground had ghosting residual {max_disoccluded_err} > {max_err}"
        );
    }
}

#[test]
fn stabilise_tracks_brightness_fade_without_lag() {
    let width = 96_u32;
    let height = 96_u32;
    let frame_count = 16_usize;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let fade_offset = frame_index as f32 * 2.5;
            let mut y_plane = Vec::with_capacity((width * height) as usize);

            for row in 0..height {
                for col in 0..width {
                    let texture = value_noise(col as f32, row as f32, 8.0, 601) * 30.0;
                    let value = (50.0 + texture + fade_offset).clamp(16.0, 235.0);
                    y_plane.push(value.round() as u8);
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

    let base_options = nl4d_stabilise_options(None, ChannelIntent::Luma, true);
    let mut base_denoiser = PlanarDenoiser::create(&base_options, layout).expect("create baseline");
    let baseline = stream(&mut base_denoiser, &frames);

    for strength in [StabilizeStrength::HIGH, StabilizeStrength::VERY_HIGH] {
        let stab_options = nl4d_stabilise_options(Some(strength), ChannelIntent::Luma, true);
        let mut stab_denoiser = PlanarDenoiser::create(&stab_options, layout).expect("create stabilised");
        let stabilised = stream(&mut stab_denoiser, &frames);

        for frame_index in 6..14 {
            let base_mean = baseline[frame_index]
                .y
                .iter()
                .map(|&sample| f64::from(sample))
                .sum::<f64>()
                / baseline[frame_index].y.len() as f64;
            let stab_mean = stabilised[frame_index]
                .y
                .iter()
                .map(|&sample| f64::from(sample))
                .sum::<f64>()
                / stabilised[frame_index].y.len() as f64;
            let lag = (base_mean - stab_mean).abs();

            assert!(
                lag <= 1.0,
                "{strength:?} frame {frame_index}: fade tracking lag {lag:.4} > 1.0 code (base={base_mean:.2}, stab={stab_mean:.2})"
            );
        }
    }
}

#[test]
fn stabilise_hardens_live_action_grain_monotonically_under_measured_sigma() {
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
                    let clean = if col < width / 2 {
                        let wave_x = (world_x * std::f32::consts::TAU / 48.0).sin();
                        let wave_y = (world_y * std::f32::consts::TAU / 48.0).cos();
                        120.0 + 35.0 * wave_x + 35.0 * wave_y
                    } else {
                        let line_x = (world_x.rem_euclid(8.0) - 4.0).abs();
                        let line_y = (world_y.rem_euclid(8.0) - 4.0).abs();
                        let strand = if line_x < 0.75 || line_y < 0.75 {
                            175.0
                        } else {
                            65.0
                        };

                        strand + value_noise(world_x, world_y, 8.0, 702) * 35.0
                    };
                    let fine_grain = synthetic_grain_sample(col, row, frame_index, 701, 6.0);
                    y_plane.push((clean + fine_grain + swim).clamp(16.0, 235.0).round() as u8);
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

    let levels = [
        None,
        Some(StabilizeStrength::VERY_LOW),
        Some(StabilizeStrength::LOW),
        Some(StabilizeStrength::MEDIUM),
        Some(StabilizeStrength::HIGH),
        Some(StabilizeStrength::VERY_HIGH),
    ];

    let smooth_trajectory_variance = |clip: &[Planes]| -> f64 {
        let start_frame = 6_usize;
        let end_frame = 21_usize;
        let span_frames = (end_frame - start_frame) as f64;
        let mut total_var = 0.0_f64;
        let mut count = 0_usize;

        for base_y in 24..104_usize {
            for base_x in 24..72_usize {
                let mut sum = 0.0_f64;
                let mut sum_sq = 0.0_f64;
                for (offset, planes) in clip[start_frame..end_frame].iter().enumerate() {
                    let frame_index = start_frame + offset;
                    let sample_x = base_x as f32 - (frame_index - start_frame) as f32 * step_x;
                    let sample_y = base_y as f32 - (frame_index - start_frame) as f32 * step_y;
                    let sample =
                        sample_bilinear(&planes.y, width as usize, height as usize, sample_x, sample_y);
                    sum += sample;
                    sum_sq += sample * sample;
                }
                let mean = sum / span_frames;
                total_var += (sum_sq / span_frames - mean * mean).max(0.0);
                count += 1;
            }
        }

        total_var / count as f64
    };

    let right_half_sharpness = |plane: &[u8]| -> f64 {
        let mut grad_sum = 0.0_f64;
        let mut count = 0_usize;
        for row in 24..104_usize {
            for col in 88..136_usize {
                let center = i32::from(plane[row * width as usize + col]);
                let right = i32::from(plane[row * width as usize + col + 1]);
                let down = i32::from(plane[(row + 1) * width as usize + col]);
                grad_sum += f64::from((right - center).abs() + (down - center).abs());
                count += 1;
            }
        }

        grad_sum / count as f64
    };

    let mut variances = Vec::with_capacity(levels.len());
    let mut baseline_sharpness = 0.0_f64;
    let mut very_high_output = Vec::new();

    for strength in levels {
        let options = nl4d_measured_stabilise_options(strength, ChannelIntent::Luma);
        let mut denoiser = PlanarDenoiser::create(&options, layout).expect("create denoiser");
        let output = stream(&mut denoiser, &frames);
        assert_eq!(output.len(), frame_count);

        let var = smooth_trajectory_variance(&output);
        variances.push((strength, var));

        if strength.is_none() {
            baseline_sharpness = right_half_sharpness(&output[12].y);
        } else if strength == Some(StabilizeStrength::MEDIUM) {
            let medium_sharpness = right_half_sharpness(&output[12].y);
            assert!(
                medium_sharpness >= baseline_sharpness * 0.92,
                "MEDIUM moving edge sharpness ({medium_sharpness:.4}) < 92% of baseline ({baseline_sharpness:.4})"
            );
        } else if strength == Some(StabilizeStrength::VERY_HIGH) {
            let vh_sharpness = right_half_sharpness(&output[12].y);
            assert!(
                vh_sharpness >= baseline_sharpness * 0.88,
                "VERY_HIGH moving edge sharpness ({vh_sharpness:.4}) < 88% of baseline ({baseline_sharpness:.4})"
            );
            very_high_output = output;
        }
    }

    for pair in variances.windows(2) {
        let (prev_strength, prev_var) = pair[0];
        let (next_strength, next_var) = pair[1];
        assert!(
            prev_var > next_var,
            "expected monotonic smooth-region temporal variance drop: {prev_strength:?} ({prev_var:.6}) > {next_strength:?} ({next_var:.6}), all={variances:?}"
        );
    }

    let (_, base_var) = variances[0];
    let (_, vh_var) = *variances.last().expect("variances non-empty");
    assert!(
        vh_var <= base_var * 0.70,
        "expected >= 30% smooth-region temporal variance reduction at VeryHigh: vh={vh_var:.6}, base={base_var:.6}"
    );

    let repeat_options =
        nl4d_measured_stabilise_options(Some(StabilizeStrength::VERY_HIGH), ChannelIntent::Luma);
    let mut repeat_denoiser = PlanarDenoiser::create(&repeat_options, layout).expect("create repeat");
    let repeat_output = stream(&mut repeat_denoiser, &frames);
    for (idx, (first, second)) in very_high_output.iter().zip(repeat_output.iter()).enumerate() {
        assert_eq!(first.y, second.y, "frame {idx}: VeryHigh Y diverged");
    }
}

#[test]
fn stabilise_zero_ghosting_on_parallax_and_1px_hair_pan() {
    let width = 160_u32;
    let height = 112_u32;
    let frame_count = 16_usize;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let box_w = 24_i32;
    let box_top = 28_u32;
    let box_bottom = 76_u32;

    // Dual-layer parallax: background pans (+1.0, 0.0) px/frame with subtle flicker; foreground
    // rectangle pans (-2.0, 0.0) px/frame; 1-px bright hair strands move at (+3, 0) px/frame across
    // the lower dark band.
    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let t = frame_index as i32;
            let flicker = if frame_index.is_multiple_of(2) { 2.0 } else { -2.0 };
            let fg_left = 104 - 2 * t;
            let fg_right = fg_left + box_w;
            let hair_col = 28 + 3 * t;

            let mut y_plane = Vec::with_capacity((width * height) as usize);
            for row in 0..height {
                for col in 0..width {
                    let bg_x = col as f32 + t as f32;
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

    let base_options = nl4d_stabilise_options(None, ChannelIntent::Luma, true);
    let mut base_denoiser = PlanarDenoiser::create(&base_options, layout).expect("create baseline");
    let baseline = stream(&mut base_denoiser, &frames);

    // Measure background temporal variance on the upper static-depth panning band (rows 6..22).
    let bg_var = |clip: &[Planes]| -> f64 {
        let start = 4_usize;
        let end = frame_count - 3;
        let span_frames = (end - start) as f64;
        let mut total = 0.0_f64;
        let mut count = 0_usize;
        for row in 6..22_usize {
            for base_x in 24..(width as usize - 24) {
                let mut sum = 0.0_f64;
                let mut sum_sq = 0.0_f64;
                for (offset, planes) in clip[start..end].iter().enumerate() {
                    let sample_x = base_x as f32 - offset as f32;
                    let sample =
                        sample_bilinear(&planes.y, width as usize, height as usize, sample_x, row as f32);
                    sum += sample;
                    sum_sq += sample * sample;
                }
                let mean = sum / span_frames;
                total += (sum_sq / span_frames - mean * mean).max(0.0);
                count += 1;
            }
        }

        total / count as f64
    };
    let base_bg_var = bg_var(&baseline);

    for (strength, max_err) in [
        (StabilizeStrength::MEDIUM, 4_i32),
        (StabilizeStrength::HIGH, 5_i32),
        (StabilizeStrength::VERY_HIGH, 6_i32),
    ] {
        let stab_options = nl4d_stabilise_options(Some(strength), ChannelIntent::Luma, true);
        let mut stab_denoiser = PlanarDenoiser::create(&stab_options, layout).expect("create stabilised");
        let stabilised = stream(&mut stab_denoiser, &frames);

        let stab_bg_var = bg_var(&stabilised);
        assert!(
            stab_bg_var < base_bg_var,
            "{strength:?}: background variance must drop on parallax pan: stab={stab_bg_var:.6}, base={base_bg_var:.6}"
        );

        let mut max_ghost_err = 0_i32;
        for frame_index in 4..(frame_count - 3) {
            let t = frame_index as i32;
            let fg_right = 104 - 2 * t + box_w;
            // Disoccluded wake just right of the leftward-moving foreground silhouette.
            for row in (box_top + 2)..(box_bottom - 2) {
                for col in fg_right..(fg_right + 3) {
                    let idx = (row as usize) * width as usize + col as usize;
                    let err = (i32::from(stabilised[frame_index].y[idx])
                        - i32::from(baseline[frame_index].y[idx]))
                    .abs();
                    max_ghost_err = max_ghost_err.max(err);
                }
            }

            // 1-px moving hair strand positions and their 1-frame-earlier ghost trails.
            let hair_col = 28 + 3 * t;
            for row in 84..102_usize {
                for check_col in [hair_col - 3, hair_col, hair_col + 11, hair_col + 14] {
                    let idx = row * width as usize + check_col as usize;
                    let err = (i32::from(stabilised[frame_index].y[idx])
                        - i32::from(baseline[frame_index].y[idx]))
                    .abs();
                    max_ghost_err = max_ghost_err.max(err);
                }
            }
        }

        assert!(
            max_ghost_err <= max_err,
            "{strength:?}: parallax silhouette / 1-px hair ghosting residual {max_ghost_err} > {max_err}"
        );
    }
}

#[test]
fn stabilise_heavy_grain_scales_th_mad_monotonically_without_hair_ghosting() {
    let width = 160_u32;
    let height = 112_u32;
    let frame_count = 24_usize;
    let step_x = 0.5_f32;
    let step_y = 0.25_f32;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let t = frame_index as i32;
            let shift_x = frame_index as f32 * step_x;
            let shift_y = frame_index as f32 * step_y;
            let shimmer = if frame_index.is_multiple_of(2) { 2.0 } else { -2.0 };
            let hair_col = 20 + 3 * t;
            let mut y_plane = Vec::with_capacity((width * height) as usize);

            for row in 0..height {
                for col in 0..width {
                    let col_i32 = col as i32;
                    let grain = synthetic_grain_sample(col, row, frame_index, 1001, 10.0);
                    let in_hair =
                        (80..104).contains(&row) && (col_i32 == hair_col || col_i32 == hair_col + 14);
                    let base = if (8..72).contains(&row) {
                        let world_x = col as f32 + shift_x;
                        let world_y = row as f32 + shift_y;
                        let wave_x = (world_x * std::f32::consts::TAU / 48.0).sin();
                        let wave_y = (world_y * std::f32::consts::TAU / 48.0).cos();
                        120.0 + 32.0 * wave_x + 32.0 * wave_y + shimmer
                    } else if in_hair {
                        165.0
                    } else {
                        55.0
                    };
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

    let levels = [
        None,
        Some(StabilizeStrength::VERY_LOW),
        Some(StabilizeStrength::LOW),
        Some(StabilizeStrength::MEDIUM),
        Some(StabilizeStrength::HIGH),
        Some(StabilizeStrength::VERY_HIGH),
    ];

    let pan_band_variance = |clip: &[Planes]| -> f64 {
        let start_frame = 6_usize;
        let end_frame = 21_usize;
        let span_frames = (end_frame - start_frame) as f64;
        let mut total_var = 0.0_f64;
        let mut count = 0_usize;

        for base_y in 20..60_usize {
            for base_x in 24..(width as usize - 24) {
                let mut sum = 0.0_f64;
                let mut sum_sq = 0.0_f64;
                for (offset, planes) in clip[start_frame..end_frame].iter().enumerate() {
                    let sample_x = base_x as f32 - offset as f32 * step_x;
                    let sample_y = base_y as f32 - offset as f32 * step_y;
                    let sample =
                        sample_bilinear(&planes.y, width as usize, height as usize, sample_x, sample_y);
                    sum += sample;
                    sum_sq += sample * sample;
                }

                let mean = sum / span_frames;
                total_var += (sum_sq / span_frames - mean * mean).max(0.0);
                count += 1;
            }
        }

        total_var / count as f64
    };

    let mut variances = Vec::with_capacity(levels.len());
    let mut baseline = Vec::new();
    let mut outputs = Vec::with_capacity(levels.len());

    for strength in levels {
        let options = nl4d_measured_stabilise_options(strength, ChannelIntent::Luma);
        let mut denoiser = PlanarDenoiser::create(&options, layout).expect("create denoiser");
        let output = stream(&mut denoiser, &frames);
        assert_eq!(output.len(), frame_count);

        let var = pan_band_variance(&output);
        variances.push((strength, var));

        if let Some(level) = strength {
            outputs.push((level, output));
        } else {
            baseline = output;
        }
    }

    for pair in variances.windows(2) {
        let (prev_strength, prev_var) = pair[0];
        let (next_strength, next_var) = pair[1];
        assert!(
            prev_var > next_var,
            "expected monotonic heavy-grain variance drop: {prev_strength:?} ({prev_var:.6}) > {next_strength:?} ({next_var:.6}), all={variances:?}"
        );
    }

    let (_, base_var) = variances[0];
    let (_, medium_var) = variances[3];
    let (_, vh_var) = variances[5];
    assert!(
        medium_var <= base_var * 0.80,
        "expected >= 20% heavy-grain variance reduction at MEDIUM: medium={medium_var:.6}, base={base_var:.6}"
    );
    assert!(
        vh_var <= base_var * 0.65,
        "expected >= 35% heavy-grain variance reduction at VERY_HIGH: vh={vh_var:.6}, base={base_var:.6}"
    );

    for (strength, stabilised) in outputs {
        if strength < StabilizeStrength::MEDIUM {
            continue;
        }

        let mut diff_sum = 0_u64;
        let mut diff_count = 0_u64;
        let mut max_diff = 0_i32;

        for frame_index in 6..21_usize {
            let hair_col = 20 + 3 * frame_index as i32;
            for row in 84..100_usize {
                for check_col in [hair_col - 3, hair_col + 11] {
                    let idx = row * width as usize + check_col as usize;
                    let diff = (i32::from(stabilised[frame_index].y[idx])
                        - i32::from(baseline[frame_index].y[idx]))
                    .abs();
                    diff_sum += diff as u64;
                    diff_count += 1;
                    max_diff = max_diff.max(diff);
                }
            }
        }

        let mean_diff = diff_sum as f64 / diff_count as f64;
        assert!(
            mean_diff < 3.0,
            "{strength:?}: 1-px hair ghost trail mean_diff {mean_diff:.3} >= 3.0"
        );
        assert!(
            max_diff <= 12,
            "{strength:?}: 1-px hair ghost trail max_diff {max_diff} > 12"
        );
    }
}
