use super::{nl4d_measured_stabilise_options, synthetic_grain_sample, yuv420_layout};
use crate::planar::PlanarDenoiser;
use crate::planar::tests::pan_reseed::stream;
use crate::{ChannelIntent, FrameLayout, Planes, StabilizeStrength};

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
