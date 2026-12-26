use crate::motion::neighbour_idx_for_k;
use crate::nl4d::harness::synth::{MotionClass, Still, synthesise};

fn ramp_still() -> Still {
    // Distinct values everywhere, so a shift is visible in any pixel.
    let (width, height) = (64u32, 48u32);
    let luma = (0..width * height)
        .map(|i| {
            let ramp_x = (i % width) as f32 * 0.9 / width as f32;
            let ramp_y = (i / width) as f32 * 0.1 / height as f32;
            (ramp_x + ramp_y).clamp(0.0, 1.0)
        })
        .collect();

    Still { width, height, luma }
}

#[test]
fn integer_pan_frames_are_exact_shifts_and_truth_is_the_velocity() {
    let still = ramp_still();
    let clip = synthesise(&still, MotionClass::IntegerPan, 1, 0.0, 1);
    assert_eq!(clip.frames.len(), 3);

    let (width, height) = (clip.width, clip.height);
    let velocity = MotionClass::IntegerPan.velocity();
    // Frame k = +1 holds the still moved by +velocity. Check an interior pixel.
    let (x, y) = (20u32, 20u32);
    let moved = clip.frames[2][(y * width + x) as usize];
    let source_y = (y as i32 - velocity[1] as i32) as u32;
    let source_x = (x as i32 - velocity[0] as i32) as u32;
    let source = still.luma[(source_y * width + source_x) as usize];
    assert!(
        (moved - source).abs() < 1e-6,
        "an integer pan must copy pixels exactly"
    );

    // Truth toward k = +1 (t = 1 at radius 1) is +velocity everywhere.
    for idx in 0..(width * height) as usize {
        assert_eq!(clip.truth[1][idx], velocity);
        assert_eq!(clip.truth[0][idx], [-velocity[0], -velocity[1]]);
        assert!(!clip.occluded[1][idx]);
    }
}

#[test]
fn half_pel_pan_truth_has_a_half_pixel_component() {
    let still = ramp_still();
    let clip = synthesise(&still, MotionClass::HalfPelPan, 1, 0.0, 1);
    let velocity = MotionClass::HalfPelPan.velocity();
    let half_x = (velocity[0].fract().abs() - 0.5).abs() < 1e-6;
    let half_y = (velocity[1].fract().abs() - 0.5).abs() < 1e-6;
    assert!(half_x || half_y);
    assert_eq!(clip.truth[1][100], velocity);
}

#[test]
fn zoom_truth_grows_with_distance_from_the_centre() {
    let still = ramp_still();
    let clip = synthesise(&still, MotionClass::Zoom, 1, 0.0, 1);
    let (width, height) = (clip.width, clip.height);
    let centre = ((height / 2) * width + width / 2) as usize;
    let corner = 0usize;
    let centre_shift = clip.truth[1][centre];
    let corner_shift = clip.truth[1][corner];
    assert!(
        centre_shift[0].abs() < 0.01 && centre_shift[1].abs() < 0.01,
        "the centre does not move under a zoom"
    );
    assert!(
        corner_shift[0] < -0.1 && corner_shift[1] < -0.1,
        "the top-left corner moves outward, got {corner_shift:?}"
    );
}

#[test]
fn cut_out_marks_background_hidden_under_the_moved_rectangle() {
    let still = ramp_still();
    let clip = synthesise(&still, MotionClass::CutOut, 1, 0.0, 1);
    let width = clip.width;
    let (rect_x, rect_y, side) = MotionClass::cut_out_rect(clip.width, clip.height);
    let velocity = MotionClass::CutOut.velocity();

    // A pixel inside the rectangle in the centre frame moves with it.
    let inside = ((rect_y + side / 2) * width + rect_x + side / 2) as usize;
    assert_eq!(clip.truth[1][inside], velocity);
    assert!(!clip.occluded[1][inside]);

    // A background pixel just right of the rectangle is covered once the rectangle moves
    // right, so it is occluded toward k = +1 and not toward k = -1.
    let just_right = ((rect_y + side / 2) * width + rect_x + side + 1) as usize;
    assert_eq!(clip.truth[1][just_right], [0.0, 0.0]);
    assert!(clip.occluded[1][just_right]);
    assert!(!clip.occluded[0][just_right]);
}

#[test]
fn grain_has_the_requested_sigma_and_differs_between_frames() {
    let still = Still::synthetic(128, 128);
    let clip = synthesise(&still, MotionClass::IntegerPan, 1, 0.0, 1);
    let noisy = synthesise(&still, MotionClass::IntegerPan, 1, 6.0 / 255.0, 1);
    let pixels = clip.frames[1].len() as f32;
    let variance: f32 = clip.frames[1]
        .iter()
        .zip(&noisy.frames[1])
        .map(|(clean, grainy)| (clean - grainy) * (clean - grainy))
        .sum::<f32>()
        / pixels;
    let sigma = variance.sqrt();
    assert!(
        (sigma - 6.0 / 255.0).abs() < 0.1 * 6.0 / 255.0,
        "measured sigma {sigma}"
    );
    assert_ne!(
        noisy.frames[0], noisy.frames[1],
        "each frame carries its own grain"
    );
}

#[test]
fn pgm_parses_8_and_16_bit_planes() {
    let mut pgm_8bit = b"P5\n# comment\n2 2\n255\n".to_vec();
    pgm_8bit.extend_from_slice(&[0, 128, 255, 64]);
    let parsed = Still::from_pgm(&pgm_8bit).expect("8-bit parse");
    assert_eq!((parsed.width, parsed.height), (2, 2));
    assert!((parsed.luma[1] - 128.0 / 255.0).abs() < 1e-6);

    let mut pgm_16bit = b"P5 2 1 65535\n".to_vec();
    pgm_16bit.extend_from_slice(&[0xFF, 0xFF, 0x00, 0x00]);
    let parsed = Still::from_pgm(&pgm_16bit).expect("16-bit parse");
    assert_eq!(parsed.luma, vec![1.0, 0.0]);
}

#[test]
fn a_header_claiming_more_data_than_is_present_is_rejected() {
    let mut pgm = b"P5\n100 100\n255\n".to_vec();
    pgm.extend_from_slice(&[0, 128, 255, 64]);
    let error = Still::from_pgm(&pgm).expect_err("truncated data must be rejected");
    assert!(error.contains("truncated"), "got {error}");
}

#[test]
fn a_header_with_dimensions_that_overflow_u32_is_rejected_not_wrapped() {
    let pgm = b"P5\n70000 70000\n255\n".to_vec();
    let error = Still::from_pgm(&pgm).expect_err("an overflowing header must be rejected");
    assert!(error.contains("truncated"), "got {error}");
}

#[test]
fn dark_low_contrast_stays_in_8bit_luma_18_to_35_band() {
    let still = Still::synthetic(64, 48);
    let clip = synthesise(&still, MotionClass::DarkLowContrast, 1, 0.0, 1);
    let low = 18.0 / 255.0;
    let high = 35.0 / 255.0;
    for frame in &clip.frames {
        for &sample in frame {
            assert!(
                sample >= low - 1e-6 && sample <= high + 1e-6,
                "dark low-contrast sample {sample} outside 18..=35 / 255"
            );
            let code = (sample * 255.0).round();
            assert!(
                (sample - code / 255.0).abs() < 1e-6,
                "sample {sample} must be 8-bit quantized"
            );
        }
    }

    assert_eq!(clip.truth[1][0], [3.0, 1.0]);
    assert_eq!(clip.expected_cuts, vec![false, false]);
}

#[test]
fn anime_on_2s_and_3s_hold_identical_frames_with_large_cel_jumps() {
    let cel = Still::anime_cel(128, 96);
    let clip_2s = synthesise(&cel, MotionClass::AnimeOn2s, 2, 0.0, 1);
    assert_eq!(clip_2s.frames.len(), 5);
    assert_eq!(clip_2s.expected_cuts, vec![false; 4]);
    // At radius 2, frame indices 0..5 correspond to offsets -2, -1, 0, +1, +2.
    // Cadence on 2s holds pairs: indices (0, 1) and (2, 3) are identical, jump occurs at 1->2 and 3->4.
    assert_eq!(clip_2s.frames[0], clip_2s.frames[1]);
    assert_eq!(clip_2s.frames[2], clip_2s.frames[3]);
    assert_ne!(clip_2s.frames[1], clip_2s.frames[2]);
    assert_ne!(clip_2s.frames[3], clip_2s.frames[4]);
    // Centre (idx 2) -> +1 (idx 3) is held (0 shift), centre -> +2 (idx 4) is one [24, -8] jump.
    let idx_pos1 = neighbour_idx_for_k(2, 1) as usize;
    let idx_pos2 = neighbour_idx_for_k(2, 2) as usize;
    assert_eq!(clip_2s.truth[idx_pos1][0], [0.0, 0.0]);
    assert_eq!(clip_2s.truth[idx_pos2][0], [24.0, -8.0]);

    let clip_3s = synthesise(&cel, MotionClass::AnimeOn3s, 2, 0.0, 1);
    assert_eq!(clip_3s.expected_cuts, vec![false; 4]);
    // Cadence on 3s holds triples: indices (0, 1, 2) are identical, jump at 2->3, then (3, 4) identical.
    assert_eq!(clip_3s.frames[0], clip_3s.frames[1]);
    assert_eq!(clip_3s.frames[1], clip_3s.frames[2]);
    assert_ne!(clip_3s.frames[2], clip_3s.frames[3]);
    assert_eq!(clip_3s.frames[3], clip_3s.frames[4]);
    assert_eq!(clip_3s.truth[idx_pos1][0], [40.0, 0.0]);
    assert_eq!(clip_3s.truth[idx_pos2][0], [40.0, 0.0]);
}

#[test]
fn anime_parallax_has_distinct_foreground_and_background_velocities_and_1px_ink() {
    let cel = Still::anime_cel(160, 120);
    let clip = synthesise(&cel, MotionClass::AnimeParallax, 1, 0.0, 1);
    let width = clip.width;
    let (rect_x, rect_y, side) = MotionClass::cut_out_rect(clip.width, clip.height);

    // Foreground interior moves at [24, -6] and has flat cel value 0.75.
    let inside = ((rect_y + side / 2) * width + rect_x + side / 2) as usize;
    assert_eq!(clip.truth[1][inside], [24.0, -6.0]);
    assert!((clip.frames[1][inside] - 0.75).abs() < 1e-5);

    // 1-px ink border on the foreground rectangle perimeter is 0.08.
    let border = (rect_y * width + rect_x + side / 2) as usize;
    assert!((clip.frames[1][border] - 0.08).abs() < 1e-5);

    // Background moves at [4, 0].
    let bg_pixel = (4 * width + 4) as usize;
    assert_eq!(clip.truth[1][bg_pixel], [4.0, 0.0]);

    // Background pixel covered by the moving foreground at k = +1 is occluded.
    let covered_x = rect_x + side + 4;
    let covered_y = rect_y + side / 2;
    let covered = (covered_y * width + covered_x) as usize;
    assert!(clip.occluded[1][covered]);
}

#[test]
fn dark_scene_cut_flags_cut_across_boundary_and_dark_fade_scales_brightness() {
    let still = Still::synthetic(64, 48);
    let cut_clip = synthesise(&still, MotionClass::DarkSceneCut, 2, 0.0, 1);
    let neg2 = neighbour_idx_for_k(2, -2) as usize;
    let neg1 = neighbour_idx_for_k(2, -1) as usize;
    let pos1 = neighbour_idx_for_k(2, 1) as usize;
    let pos2 = neighbour_idx_for_k(2, 2) as usize;
    assert!(!cut_clip.expected_cuts[neg2]);
    assert!(!cut_clip.expected_cuts[neg1]);
    assert!(cut_clip.expected_cuts[pos1]);
    assert!(cut_clip.expected_cuts[pos2]);
    for frame in &cut_clip.frames {
        for &sample in frame {
            assert!((18.0 / 255.0 - 1e-6..=35.0 / 255.0 + 1e-6).contains(&sample));
        }
    }

    let fade_clip = synthesise(&still, MotionClass::DarkFade, 1, 0.0, 1);
    assert_eq!(fade_clip.expected_cuts, vec![false, false]);
    let centre_mean: f32 = fade_clip.frames[1].iter().sum::<f32>() / fade_clip.frames[1].len() as f32;
    let next_mean: f32 = fade_clip.frames[2].iter().sum::<f32>() / fade_clip.frames[2].len() as f32;
    let ratio = next_mean / centre_mean;
    assert!(
        (ratio - 0.85).abs() < 0.05,
        "expected ~0.85 fade ratio, got {ratio}"
    );
}

#[test]
fn high_grain_flat_has_zero_truth_and_supports_heavy_shot_noise() {
    let still = Still::synthetic(64, 48);
    let clean = synthesise(&still, MotionClass::HighGrainFlat, 1, 0.0, 1);
    assert!(clean.frames[1].iter().all(|&sample| (sample - 0.5).abs() < 1e-6));
    assert!(clean.truth[0].iter().all(|&mv| mv == [0.0, 0.0]));
    assert!(clean.truth[1].iter().all(|&mv| mv == [0.0, 0.0]));
    assert_eq!(clean.expected_cuts, vec![false, false]);

    let noisy = synthesise(&still, MotionClass::HighGrainFlat, 1, 20.0 / 255.0, 1);
    let variance: f32 = noisy.frames[1]
        .iter()
        .map(|&sample| (sample - 0.5) * (sample - 0.5))
        .sum::<f32>()
        / noisy.frames[1].len() as f32;
    assert!((variance.sqrt() - 20.0 / 255.0).abs() < 3.0 / 255.0);
}
