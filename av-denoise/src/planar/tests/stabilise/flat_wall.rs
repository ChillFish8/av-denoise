use super::{nl4d_measured_stabilise_options, synthetic_grain_sample, yuv420_layout};
use crate::planar::PlanarDenoiser;
use crate::planar::tests::pan_reseed::stream;
use crate::planar::tests::reseed::test_plane_options;
use crate::{
    Algorithm,
    ChannelIntent,
    FrameLayout,
    Nl4dOptions,
    PlaneOptions,
    Planes,
    StabilizeStrength,
    WienerStrength,
};

fn moderate_grain_wall_clip(layout: &FrameLayout, frame_count: usize) -> Vec<Planes> {
    let (width, height) = (layout.width, layout.height);
    let (chroma_width, chroma_height) = layout.chroma_dims();
    let neutral_chroma = vec![128_u8; (chroma_width * chroma_height) as usize];
    let inv_w = 1.0 / (width - 1) as f32;

    (0..frame_count)
        .map(|frame_index| {
            let shimmer = if frame_index.is_multiple_of(2) { 1.5 } else { -1.5 };
            let mut luma = Vec::with_capacity((width * height) as usize);
            for row in 0..height {
                for col in 0..width {
                    let base = 90.0
                        + 40.0 * (col as f32 * inv_w)
                        + 6.0 * (col as f32 / 24.0).sin() * (row as f32 / 24.0).cos();
                    let grain = synthetic_grain_sample(col, row, frame_index, 401, 3.5);
                    let sample = (base + shimmer + grain).clamp(16.0, 235.0).round() as u8;
                    luma.push(sample);
                }
            }

            Planes {
                y: luma,
                u: neutral_chroma.clone(),
                v: neutral_chroma.clone(),
            }
        })
        .collect()
}

fn interior_temporal_mad_and_mse(
    frames: &[Planes],
    width: usize,
    height: usize,
    start_frame: usize,
    end_frame: usize,
) -> (f64, f64) {
    let mut abs_sum = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut count = 0_usize;

    for frame_idx in start_frame..end_frame {
        let prev = &frames[frame_idx - 1].y;
        let curr = &frames[frame_idx].y;
        for row in 16..(height - 16) {
            for col in 16..(width - 16) {
                let idx = row * width + col;
                let diff = f64::from(i32::from(curr[idx]) - i32::from(prev[idx]));
                abs_sum += diff.abs();
                sq_sum += diff * diff;
                count += 1;
            }
        }
    }

    (abs_sum / count as f64, sq_sum / count as f64)
}

#[test]
fn stabilise_suppresses_moderate_grain_static_wall_shimmer() {
    let (width, height) = (160_u32, 128_u32);
    let frame_count = 16_usize;
    let layout = yuv420_layout(width, height);
    let clip = moderate_grain_wall_clip(&layout, frame_count);

    let run_with = |strength: Option<StabilizeStrength>| -> Vec<Planes> {
        let options = nl4d_measured_stabilise_options(strength, ChannelIntent::Luma);
        let mut denoiser = PlanarDenoiser::create(&options, layout).expect("create denoiser");
        let output = stream(&mut denoiser, &clip);
        assert_eq!(output.len(), frame_count, "output frame count mismatch");

        output
    };

    let base = run_with(None);
    let medium_a = run_with(Some(StabilizeStrength::MEDIUM));
    let medium_b = run_with(Some(StabilizeStrength::MEDIUM));
    let high = run_with(Some(StabilizeStrength::HIGH));

    assert_eq!(
        medium_a, medium_b,
        "MEDIUM stabilise on moderate-grain static wall must be bit-exact deterministic"
    );

    let (base_mad, base_mse) = interior_temporal_mad_and_mse(&base, width as usize, height as usize, 4, 13);
    let (medium_mad, medium_mse) =
        interior_temporal_mad_and_mse(&medium_a, width as usize, height as usize, 4, 13);
    let (high_mad, high_mse) = interior_temporal_mad_and_mse(&high, width as usize, height as usize, 4, 13);

    assert!(
        high_mad < medium_mad && medium_mad < base_mad,
        "expected monotonic temporal MAD drop: high ({high_mad:.4}) < medium ({medium_mad:.4}) < base ({base_mad:.4})"
    );
    assert!(
        high_mse < medium_mse && medium_mse < base_mse,
        "expected monotonic temporal MSE drop: high ({high_mse:.4}) < medium ({medium_mse:.4}) < base ({base_mse:.4})"
    );
    assert!(
        medium_mad <= base_mad * 0.85,
        "MEDIUM temporal MAD {medium_mad:.4} must drop >= 15% from base {base_mad:.4}"
    );
    assert!(
        high_mad <= base_mad * 0.75,
        "HIGH temporal MAD {high_mad:.4} must drop >= 25% from base {base_mad:.4}"
    );
}

fn subtle_gradient_yuv420_wall_clip(layout: &FrameLayout, frame_count: usize) -> Vec<Planes> {
    let (width, height) = (layout.width, layout.height);
    let (chroma_width, chroma_height) = layout.chroma_dims();
    let inv_w = 1.0 / (width - 1) as f32;
    let inv_h = 1.0 / (height - 1) as f32;
    let inv_cw = 1.0 / (chroma_width - 1) as f32;
    let inv_ch = 1.0 / (chroma_height - 1) as f32;

    (0..frame_count)
        .map(|frame_index| {
            let shimmer = if frame_index.is_multiple_of(2) { 1.0 } else { -1.0 };
            let mut luma = Vec::with_capacity((width * height) as usize);
            for row in 0..height {
                for col in 0..width {
                    let base = 88.0 + 28.0 * (col as f32 * inv_w) + 14.0 * (row as f32 * inv_h);
                    let grain = synthetic_grain_sample(col, row, frame_index, 613, 4.5);
                    let sample = (base + shimmer + grain).clamp(16.0, 235.0).round() as u8;
                    luma.push(sample);
                }
            }

            let chroma_shimmer = if frame_index.is_multiple_of(2) { 0.5 } else { -0.5 };
            let mut u_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
            let mut v_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
            for row in 0..chroma_height {
                for col in 0..chroma_width {
                    let u_base = 122.0 + 10.0 * (col as f32 * inv_cw) + 4.0 * (row as f32 * inv_ch);
                    let v_base = 132.0 - 8.0 * (col as f32 * inv_cw) + 4.0 * (row as f32 * inv_ch);
                    let u_grain = synthetic_grain_sample(col, row, frame_index, 719, 2.0);
                    let v_grain = synthetic_grain_sample(col, row, frame_index, 821, 2.0);
                    u_plane.push((u_base + chroma_shimmer + u_grain).clamp(16.0, 240.0).round() as u8);
                    v_plane.push((v_base - chroma_shimmer + v_grain).clamp(16.0, 240.0).round() as u8);
                }
            }

            Planes {
                y: luma,
                u: u_plane,
                v: v_plane,
            }
        })
        .collect()
}

#[test]
fn stabilise_suppresses_yuv420_subtle_gradient_wall_shimmer_with_wiener() {
    let (width, height) = (160_u32, 128_u32);
    let frame_count = 20_usize;
    let layout = yuv420_layout(width, height);
    let clip = subtle_gradient_yuv420_wall_clip(&layout, frame_count);

    let run_with = |stabilize: Option<StabilizeStrength>| -> Vec<Planes> {
        let options = PlaneOptions {
            intent: ChannelIntent::LumaChroma,
            algorithm: Algorithm::Nl4d(Nl4dOptions {
                sigma: None,
                wiener: Some(WienerStrength::MEDIUM),
                stabilize,
                ..Nl4dOptions::default()
            }),
            deterministic: true,
            ..test_plane_options(2)
        };
        let mut denoiser = PlanarDenoiser::create(&options, layout).expect("create denoiser");
        let output = stream(&mut denoiser, &clip);
        assert_eq!(output.len(), frame_count, "output frame count mismatch");

        output
    };

    let wiener_only = run_with(None);
    let wiener_and_stab = run_with(Some(StabilizeStrength::MEDIUM));

    let (wiener_mad, _) = interior_temporal_mad_and_mse(&wiener_only, width as usize, height as usize, 6, 15);
    let (stab_mad, _) =
        interior_temporal_mad_and_mse(&wiener_and_stab, width as usize, height as usize, 6, 15);

    assert!(
        wiener_mad > 0.0,
        "test premise: residual wall shimmer must survive wiener-only (wiener_mad={wiener_mad:.4})"
    );
    assert!(
        stab_mad <= wiener_mad * 0.70,
        "wiener=medium + stabilize=medium must cut YUV420 wall temporal MAD by >= 30%: stab={stab_mad:.4} vs wiener={wiener_mad:.4}"
    );
}
