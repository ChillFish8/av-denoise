use crate::motion::neighbour_idx_for_k;

/// A clean luma plane with values between 0 and 1.
#[derive(Debug, Clone)]
pub struct Still {
    pub width: u32,
    pub height: u32,
    pub luma: Vec<f32>,
}

impl Still {
    /// Parses a binary PGM (`P5`) at 8 or 16 bits per sample.
    pub fn from_pgm(bytes: &[u8]) -> Result<Still, String> {
        let mut pos = 0usize;
        let mut fields: Vec<u32> = Vec::new();
        if bytes.len() < 2 || &bytes[..2] != b"P5" {
            return Err("not a P5 pgm".to_string());
        }

        pos += 2;
        while fields.len() < 3 {
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }

            if pos < bytes.len() && bytes[pos] == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }

            let start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }

            if start == pos {
                return Err("malformed pgm header".to_string());
            }

            let text = std::str::from_utf8(&bytes[start..pos]).map_err(|error| error.to_string())?;
            let field = text.parse::<u32>().map_err(|error| error.to_string())?;
            fields.push(field);
        }

        // Exactly one whitespace byte separates maxval from the data.
        pos += 1;
        let (width, height, maxval) = (fields[0], fields[1], fields[2]);
        // Widened to 64 bits so huge header dimensions cannot wrap into a small `usize` on a 32-bit
        // target and slip past the bounds check.
        let sample_count_u64 = width as u64 * height as u64;
        let bytes_per_sample: u64 = if maxval > 255 { 2 } else { 1 };
        let available = (bytes.len() - pos.min(bytes.len())) as u64;
        if sample_count_u64 * bytes_per_sample > available {
            let message = format!(
                "pgm data truncated: header claims {width}x{height} at {bytes_per_sample} bytes/sample, \
                 only {available} bytes remain"
            );
            return Err(message);
        }

        let sample_count = sample_count_u64 as usize;
        let luma = if maxval > 255 {
            let data = bytes
                .get(pos..pos + 2 * sample_count)
                .ok_or("pgm data truncated")?;
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| u16::from_be_bytes(*chunk) as f32 / maxval as f32)
                .collect()
        } else {
            let data = bytes.get(pos..pos + sample_count).ok_or("pgm data truncated")?;
            data.iter().map(|&value| value as f32 / maxval as f32).collect()
        };

        Ok(Still { width, height, luma })
    }

    /// A textured plane for runs with no real still to hand.
    pub fn synthetic(width: u32, height: u32) -> Still {
        let mut luma = vec![0.0f32; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                let phase_x = x as f32 * 0.31;
                let phase_y = y as f32 * 0.23;
                let value = 0.5
                    + 0.2 * (phase_x.sin() * phase_y.cos())
                    + 0.1 * ((phase_x * 2.7).cos() + (phase_y * 3.1).sin());
                luma[(y * width + x) as usize] = value.clamp(0.0, 1.0);
            }
        }

        Still { width, height, luma }
    }

    /// A procedural layered cel plane with flat regions and crisp 1-px dark ink outlines.
    pub fn anime_cel(width: u32, height: u32) -> Still {
        let mut luma = vec![0.35f32; (width * height) as usize];
        // Non-periodic architectural cel panels with crisp 1-px dark ink outlines (`0.08`).
        let v_lines = [19u32, 47, 83, 127, 163, 211, 241];
        let h_lines = [17u32, 43, 79, 113, 151, 181, 223];
        for y in 0..height {
            let mut row_id = 0u32;
            let mut on_h = false;
            for &line in &h_lines {
                if y == line {
                    on_h = true;
                }
                if y > line {
                    row_id += 1;
                }
            }

            for x in 0..width {
                let mut col_id = 0u32;
                let mut on_v = false;
                for &line in &v_lines {
                    if x == line {
                        on_v = true;
                    }
                    if x > line {
                        col_id += 1;
                    }
                }

                let idx = (y * width + x) as usize;
                if on_h || on_v {
                    luma[idx] = 0.08;
                } else {
                    let hash = (col_id.wrapping_mul(7) ^ row_id.wrapping_mul(13)) % 5;
                    luma[idx] = match hash {
                        0 => 0.22,
                        1 => 0.35,
                        2 => 0.48,
                        3 => 0.62,
                        _ => 0.29,
                    };
                }
            }
        }

        Still { width, height, luma }
    }

    /// Samples the still at a fractional position with a Lanczos-3 kernel, clamping to the edge.
    fn sample(&self, sample_x: f32, sample_y: f32) -> f32 {
        const A: i32 = 3;

        let lanczos = |t: f32| -> f32 {
            if t == 0.0 {
                1.0
            } else if t.abs() >= A as f32 {
                0.0
            } else {
                let pi_t = std::f32::consts::PI * t;
                (A as f32 * pi_t.sin() * (pi_t / A as f32).sin()) / (pi_t * pi_t)
            }
        };

        let x0 = sample_x.floor() as i32;
        let y0 = sample_y.floor() as i32;
        let mut weighted_sum = 0.0f32;
        let mut weight_sum = 0.0f32;
        for j in (y0 - A + 1)..=(y0 + A) {
            let weight_y = lanczos(sample_y - j as f32);
            let clamped_y = j.clamp(0, self.height as i32 - 1) as u32;
            for i in (x0 - A + 1)..=(x0 + A) {
                let weight_x = lanczos(sample_x - i as f32);
                let weight = weight_y * weight_x;
                let clamped_x = i.clamp(0, self.width as i32 - 1) as u32;
                weighted_sum += weight * self.luma[(clamped_y * self.width + clamped_x) as usize];
                weight_sum += weight;
            }
        }

        (weighted_sum / weight_sum).clamp(0.0, 1.0)
    }
}

/// The motion each synthetic clip carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionClass {
    IntegerPan,
    HalfPelPan,
    Zoom,
    CutOut,
    DarkLowContrast,
    AnimeOn2s,
    AnimeOn3s,
    AnimeParallax,
    DarkSceneCut,
    DarkFade,
    HighGrainFlat,
}

/// Scale per frame of the zoom class.
const ZOOM_PER_FRAME: f32 = 1.01;

/// Brightness factor per frame for the dark fade class.
const DARK_FADE_PER_FRAME: f32 = 0.85;

impl MotionClass {
    pub const ALL: [MotionClass; 11] = [
        MotionClass::IntegerPan,
        MotionClass::HalfPelPan,
        MotionClass::Zoom,
        MotionClass::CutOut,
        MotionClass::DarkLowContrast,
        MotionClass::AnimeOn2s,
        MotionClass::AnimeOn3s,
        MotionClass::AnimeParallax,
        MotionClass::DarkSceneCut,
        MotionClass::DarkFade,
        MotionClass::HighGrainFlat,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MotionClass::IntegerPan => "pan_int",
            MotionClass::HalfPelPan => "pan_half",
            MotionClass::Zoom => "zoom",
            MotionClass::CutOut => "cutout",
            MotionClass::DarkLowContrast => "dark_low",
            MotionClass::AnimeOn2s => "anime_2s",
            MotionClass::AnimeOn3s => "anime_3s",
            MotionClass::AnimeParallax => "parallax",
            MotionClass::DarkSceneCut => "dark_cut",
            MotionClass::DarkFade => "dark_fade",
            MotionClass::HighGrainFlat => "hi_grain",
        }
    }

    /// Per-frame velocity of the moving content, in pixels.
    pub fn velocity(self) -> [f32; 2] {
        match self {
            MotionClass::IntegerPan | MotionClass::DarkLowContrast => [3.0, 1.0],
            MotionClass::HalfPelPan => [2.5, 0.5],
            MotionClass::Zoom | MotionClass::HighGrainFlat => [0.0, 0.0],
            MotionClass::CutOut => [4.0, 2.0],
            MotionClass::AnimeOn2s => [24.0, -8.0],
            MotionClass::AnimeOn3s => [40.0, 0.0],
            MotionClass::AnimeParallax => [24.0, -6.0],
            MotionClass::DarkSceneCut => [2.0, 0.0],
            MotionClass::DarkFade => [2.0, 1.0],
        }
    }

    /// Top-left corner and side of the cut-out square in the centre frame.
    ///
    /// The square is a third of the shorter side, left of centre so its rightward motion stays
    /// inside the frame.
    pub fn cut_out_rect(width: u32, height: u32) -> (u32, u32, u32) {
        let side = (width.min(height) / 3).max(8);
        let rect_x = width / 4;
        let rect_y = (height - side) / 2;

        (rect_x, rect_y, side)
    }
}

/// A synthetic window of frames with its per-pixel ground truth.
#[derive(Debug, Clone)]
pub struct Clip {
    pub width: u32,
    pub height: u32,
    pub radius: u32,
    /// `frames[i]` is the frame at offset `k = i - radius`.
    pub frames: Vec<Vec<f32>>,
    /// `truth[t][pixel]` is where the centre frame's pixel lies in neighbour `t`, as a
    /// displacement in pixels.
    pub truth: Vec<Vec<[f32; 2]>>,
    /// `occluded[t][pixel]` is true when that pixel has no true match in neighbour `t`.
    pub occluded: Vec<Vec<bool>>,
    /// `expected_cuts[t]` is true when neighbour `t` lies across a scene cut from the centre.
    pub expected_cuts: Vec<bool>,
}

/// Quantizes a normalized luma sample into the 8-bit dark band `18..=35 / 255`.
fn dark_low_contrast_quantize(sample: f32) -> f32 {
    let scaled = 18.0 + sample.clamp(0.0, 1.0) * 17.0;
    scaled.round().clamp(18.0, 35.0) / 255.0
}

/// Independent dark still for the post-cut side of `DarkSceneCut`.
fn dark_cut_partner(width: u32, height: u32) -> Still {
    let mut luma = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let phase_x = (width - 1 - x) as f32 * 0.47 + 1.3;
            let phase_y = (height - 1 - y) as f32 * 0.39 + 0.7;
            let value = 0.5 + 0.35 * (phase_x.cos() * phase_y.sin()) + 0.15 * ((phase_x + phase_y).sin());
            luma[(y * width + x) as usize] = value.clamp(0.0, 1.0);
        }
    }

    Still { width, height, luma }
}

/// Returns the stepped cel jump index relative to the centre frame for held-frame cadences.
fn cadence_step_delta(radius: u32, k: i32, cadence: i32) -> i32 {
    let frame_index = k + radius as i32;
    let centre_slot = radius as i32 / cadence;
    let frame_slot = frame_index / cadence;

    frame_slot - centre_slot
}

/// Where the centre frame's background pixel `(x, y)` sits in the frame at offset `k`.
fn background_displacement(
    class: MotionClass,
    radius: u32,
    k: i32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> [f32; 2] {
    match class {
        MotionClass::IntegerPan
        | MotionClass::HalfPelPan
        | MotionClass::DarkLowContrast
        | MotionClass::DarkSceneCut
        | MotionClass::DarkFade => {
            let velocity = class.velocity();
            [velocity[0] * k as f32, velocity[1] * k as f32]
        },
        MotionClass::AnimeOn2s => {
            let velocity = class.velocity();
            let steps = cadence_step_delta(radius, k, 2) as f32;
            [velocity[0] * steps, velocity[1] * steps]
        },
        MotionClass::AnimeOn3s => {
            let velocity = class.velocity();
            let steps = cadence_step_delta(radius, k, 3) as f32;
            [velocity[0] * steps, velocity[1] * steps]
        },
        MotionClass::AnimeParallax => [4.0 * k as f32, 0.0],
        MotionClass::Zoom => {
            let scale = ZOOM_PER_FRAME.powi(k);
            let centre_x = width as f32 / 2.0;
            let centre_y = height as f32 / 2.0;
            [
                (x as f32 - centre_x) * (scale - 1.0),
                (y as f32 - centre_y) * (scale - 1.0),
            ]
        },
        MotionClass::CutOut | MotionClass::HighGrainFlat => [0.0, 0.0],
    }
}

/// Deterministic Gaussian grain from a hashed uniform pair.
fn grain(idx: u32, seed: u32) -> f32 {
    let hash = |i: u32| -> f32 {
        let mut state = i
            .wrapping_mul(2654435761)
            .wrapping_add(seed.wrapping_mul(0x9E37_79B9));
        state ^= state >> 15;
        state = state.wrapping_mul(0x85EB_CA6B);
        state ^= state >> 13;
        (state as f32 + 1.0) / (u32::MAX as f32 + 2.0)
    };

    let u1 = hash(idx * 2);
    let u2 = hash(idx * 2 + 1);

    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Builds the window of `2 * radius + 1` frames for `class` and the ground truth toward every
/// neighbour.
///
/// Every frame carries its own Gaussian grain of `sigma`.
pub fn synthesise(still: &Still, class: MotionClass, radius: u32, sigma: f32, seed: u32) -> Clip {
    let (width, height) = (still.width, still.height);
    let pixels = (width * height) as usize;
    let (rect_x, rect_y, side) = MotionClass::cut_out_rect(width, height);
    let velocity = class.velocity();
    let has_foreground_rect = matches!(class, MotionClass::CutOut | MotionClass::AnimeParallax);
    let cut_partner = (class == MotionClass::DarkSceneCut).then(|| dark_cut_partner(width, height));

    let in_rect_at = |x: f32, y: f32, k: i32| -> bool {
        let origin_x = rect_x as f32 + velocity[0] * k as f32;
        let origin_y = rect_y as f32 + velocity[1] * k as f32;
        x >= origin_x && x < origin_x + side as f32 && y >= origin_y && y < origin_y + side as f32
    };

    let mut frames = Vec::with_capacity((2 * radius + 1) as usize);
    for i in 0..(2 * radius + 1) as i32 {
        let k = i - radius as i32;
        let mut frame = vec![0.0f32; pixels];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let value = if class == MotionClass::HighGrainFlat {
                    0.5
                } else if class == MotionClass::DarkSceneCut && k > 0 {
                    let partner = cut_partner
                        .as_ref()
                        .expect("dark cut partner exists for DarkSceneCut");
                    let sampled = partner.sample(x as f32, y as f32);
                    dark_low_contrast_quantize(sampled)
                } else if has_foreground_rect && in_rect_at(x as f32, y as f32, k) {
                    if class == MotionClass::AnimeParallax {
                        let local_x = (x as f32 - (rect_x as f32 + velocity[0] * k as f32)).floor() as i32;
                        let local_y = (y as f32 - (rect_y as f32 + velocity[1] * k as f32)).floor() as i32;
                        let on_border = local_x == 0
                            || local_y == 0
                            || local_x == side as i32 - 1
                            || local_y == side as i32 - 1;
                        if on_border {
                            0.08
                        } else {
                            0.75
                        }
                    } else {
                        still.sample(
                            x as f32 - velocity[0] * k as f32,
                            y as f32 - velocity[1] * k as f32,
                        )
                    }
                } else {
                    let displacement = background_displacement(class, radius, k, x, y, width, height);
                    // The frame at k shows the centre's pixel p at p + d, so pixel (x, y) here
                    // comes from the centre's (x, y) - d. For a pan and a zoom the inverse is exact.
                    let base = match class {
                        MotionClass::Zoom => {
                            let scale = ZOOM_PER_FRAME.powi(k);
                            let source_x = width as f32 / 2.0 + (x as f32 - width as f32 / 2.0) / scale;
                            let source_y = height as f32 / 2.0 + (y as f32 - height as f32 / 2.0) / scale;
                            still.sample(source_x, source_y)
                        },
                        _ => still.sample(x as f32 - displacement[0], y as f32 - displacement[1]),
                    };
                    match class {
                        MotionClass::DarkLowContrast | MotionClass::DarkSceneCut => {
                            dark_low_contrast_quantize(base)
                        },
                        MotionClass::DarkFade => {
                            let dark_base = 0.08 + base * 0.14;
                            (dark_base * DARK_FADE_PER_FRAME.powi(k)).clamp(0.0, 1.0)
                        },
                        _ => base,
                    }
                };
                let noise = if sigma > 0.0 {
                    let frame_seed = seed.wrapping_add(1000 * (i as u32 + 1));
                    sigma * grain(idx as u32, frame_seed)
                } else {
                    0.0
                };
                frame[idx] = (value + noise).clamp(0.0, 1.0);
            }
        }

        frames.push(frame);
    }

    let neighbours = (2 * radius) as usize;
    let mut truth = vec![vec![[0.0f32; 2]; pixels]; neighbours];
    let mut occluded = vec![vec![false; pixels]; neighbours];
    let mut expected_cuts = vec![false; neighbours];
    for k in -(radius as i32)..=(radius as i32) {
        if k == 0 {
            continue;
        }

        let t = neighbour_idx_for_k(radius, k) as usize;
        if class == MotionClass::DarkSceneCut && k > 0 {
            expected_cuts[t] = true;
            continue;
        }

        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let foreground = has_foreground_rect && in_rect_at(x as f32, y as f32, 0);
                let displacement = if foreground {
                    [velocity[0] * k as f32, velocity[1] * k as f32]
                } else {
                    background_displacement(class, radius, k, x, y, width, height)
                };
                truth[t][idx] = displacement;

                if has_foreground_rect && !foreground {
                    let moved_x = x as f32 + displacement[0];
                    let moved_y = y as f32 + displacement[1];
                    occluded[t][idx] = in_rect_at(moved_x, moved_y, k);
                }
            }
        }
    }

    Clip {
        width,
        height,
        radius,
        frames,
        truth,
        occluded,
        expected_cuts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                assert!(sample >= 18.0 / 255.0 - 1e-6 && sample <= 35.0 / 255.0 + 1e-6);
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
}
