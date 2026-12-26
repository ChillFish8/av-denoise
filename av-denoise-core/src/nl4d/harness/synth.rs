use crate::motion::neighbour_idx_for_k;

/// Radius of the Lanczos-3 resampling kernel.
const LANCZOS_RADIUS: i32 = 3;

/// Evaluates the Lanczos-3 kernel at `offset`.
fn lanczos3(offset: f32) -> f32 {
    if offset == 0.0 {
        return 1.0;
    }

    if offset.abs() >= LANCZOS_RADIUS as f32 {
        return 0.0;
    }

    let pi_offset = std::f32::consts::PI * offset;
    let radius = LANCZOS_RADIUS as f32;
    (radius * pi_offset.sin() * (pi_offset / radius).sin()) / (pi_offset * pi_offset)
}

/// Returns `(panel_index, on_ink_line)` for coordinate `pos` against sorted panel `lines`.
fn cel_axis_info(pos: u32, lines: &[u32]) -> (u32, bool) {
    let mut panel_id = 0u32;
    let mut on_line = false;
    for &line in lines {
        if pos == line {
            on_line = true;
        }

        if pos > line {
            panel_id += 1;
        }
    }

    (panel_id, on_line)
}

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
        let col_info: Vec<(u32, bool)> = (0..width).map(|x| cel_axis_info(x, &v_lines)).collect();

        for y in 0..height {
            let (row_id, on_h) = cel_axis_info(y, &h_lines);
            let row_base = (y * width) as usize;
            for (x, &(col_id, on_v)) in col_info.iter().enumerate() {
                let idx = row_base + x;
                luma[idx] = if on_h || on_v {
                    0.08
                } else {
                    let hash = (col_id.wrapping_mul(7) ^ row_id.wrapping_mul(13)) % 5;
                    match hash {
                        0 => 0.22,
                        1 => 0.35,
                        2 => 0.48,
                        3 => 0.62,
                        _ => 0.29,
                    }
                };
            }
        }

        Still { width, height, luma }
    }

    /// Samples the still at a fractional position with a Lanczos-3 kernel, clamping to the edge.
    fn sample(&self, sample_x: f32, sample_y: f32) -> f32 {
        let x0 = sample_x.floor() as i32;
        let y0 = sample_y.floor() as i32;
        let mut weighted_sum = 0.0f32;
        let mut weight_sum = 0.0f32;
        for j in (y0 - LANCZOS_RADIUS + 1)..=(y0 + LANCZOS_RADIUS) {
            let weight_y = lanczos3(sample_y - j as f32);
            let clamped_y = j.clamp(0, self.height as i32 - 1) as u32;
            for i in (x0 - LANCZOS_RADIUS + 1)..=(x0 + LANCZOS_RADIUS) {
                let weight_x = lanczos3(sample_x - i as f32);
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

fn hash_unit(sample_idx: u32, seed: u32) -> f32 {
    let mut state = sample_idx
        .wrapping_mul(2654435761)
        .wrapping_add(seed.wrapping_mul(0x9E37_79B9));
    state ^= state >> 15;
    state = state.wrapping_mul(0x85EB_CA6B);
    state ^= state >> 13;
    (state as f32 + 1.0) / (u32::MAX as f32 + 2.0)
}

/// Deterministic Gaussian grain from a hashed uniform pair.
fn grain(idx: u32, seed: u32) -> f32 {
    let u1 = hash_unit(idx * 2, seed);
    let u2 = hash_unit(idx * 2 + 1, seed);

    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn rect_contains(origin: (f32, f32), side: u32, x: f32, y: f32) -> bool {
    let side_f = side as f32;
    x >= origin.0 && x < origin.0 + side_f && y >= origin.1 && y < origin.1 + side_f
}

struct FrameSynthContext<'a> {
    still: &'a Still,
    cut_partner: Option<&'a Still>,
    class: MotionClass,
    radius: u32,
    k: i32,
    width: u32,
    height: u32,
    half_width: f32,
    half_height: f32,
    velocity: [f32; 2],
    has_foreground_rect: bool,
    rect_origin: (f32, f32),
    side: u32,
    zoom_scale: f32,
    fade_scale: f32,
    sigma: f32,
    frame_seed: u32,
}

fn sample_frame_pixel(ctx: &FrameSynthContext<'_>, x: u32, y: u32) -> f32 {
    if ctx.class == MotionClass::HighGrainFlat {
        return 0.5;
    }

    if ctx.class == MotionClass::DarkSceneCut && ctx.k > 0 {
        let partner = ctx.cut_partner.expect("dark cut partner exists for DarkSceneCut");
        let sampled = partner.sample(x as f32, y as f32);
        return dark_low_contrast_quantize(sampled);
    }

    if ctx.has_foreground_rect && rect_contains(ctx.rect_origin, ctx.side, x as f32, y as f32) {
        if ctx.class == MotionClass::AnimeParallax {
            let local_x = (x as f32 - ctx.rect_origin.0).floor() as i32;
            let local_y = (y as f32 - ctx.rect_origin.1).floor() as i32;
            let on_border = local_x == 0
                || local_y == 0
                || local_x == ctx.side as i32 - 1
                || local_y == ctx.side as i32 - 1;
            return if on_border { 0.08 } else { 0.75 };
        }

        return ctx.still.sample(
            x as f32 - ctx.velocity[0] * ctx.k as f32,
            y as f32 - ctx.velocity[1] * ctx.k as f32,
        );
    }

    // The frame at k shows the centre's pixel p at p + d, so pixel (x, y) here
    // comes from the centre's (x, y) - d. For a pan and a zoom the inverse is exact.
    let base = if ctx.class == MotionClass::Zoom {
        let source_x = ctx.half_width + (x as f32 - ctx.half_width) / ctx.zoom_scale;
        let source_y = ctx.half_height + (y as f32 - ctx.half_height) / ctx.zoom_scale;
        ctx.still.sample(source_x, source_y)
    } else {
        let displacement = background_displacement(ctx.class, ctx.radius, ctx.k, x, y, ctx.width, ctx.height);
        ctx.still
            .sample(x as f32 - displacement[0], y as f32 - displacement[1])
    };

    match ctx.class {
        MotionClass::DarkLowContrast | MotionClass::DarkSceneCut => dark_low_contrast_quantize(base),
        MotionClass::DarkFade => {
            let dark_base = 0.08 + base * 0.14;
            (dark_base * ctx.fade_scale).clamp(0.0, 1.0)
        },
        _ => base,
    }
}

fn synthesise_frame(ctx: &FrameSynthContext<'_>) -> Vec<f32> {
    let mut frame = vec![0.0f32; (ctx.width * ctx.height) as usize];
    for y in 0..ctx.height {
        for x in 0..ctx.width {
            let idx = (y * ctx.width + x) as usize;
            let value = sample_frame_pixel(ctx, x, y);
            let noise = if ctx.sigma > 0.0 {
                ctx.sigma * grain(idx as u32, ctx.frame_seed)
            } else {
                0.0
            };
            frame[idx] = (value + noise).clamp(0.0, 1.0);
        }
    }

    frame
}

struct TruthGeometry {
    class: MotionClass,
    radius: u32,
    width: u32,
    height: u32,
    velocity: [f32; 2],
    has_foreground_rect: bool,
    rect_x: u32,
    rect_y: u32,
    side: u32,
}

fn populate_neighbour_truth(
    geom: &TruthGeometry,
    k: i32,
    truth_slice: &mut [[f32; 2]],
    occluded_slice: &mut [bool],
) {
    let centre_rect = (geom.rect_x as f32, geom.rect_y as f32);
    let moved_rect = (
        geom.rect_x as f32 + geom.velocity[0] * k as f32,
        geom.rect_y as f32 + geom.velocity[1] * k as f32,
    );

    for y in 0..geom.height {
        for x in 0..geom.width {
            let idx = (y * geom.width + x) as usize;
            let foreground =
                geom.has_foreground_rect && rect_contains(centre_rect, geom.side, x as f32, y as f32);
            let displacement = if foreground {
                [geom.velocity[0] * k as f32, geom.velocity[1] * k as f32]
            } else {
                background_displacement(geom.class, geom.radius, k, x, y, geom.width, geom.height)
            };
            truth_slice[idx] = displacement;

            if geom.has_foreground_rect && !foreground {
                let moved_x = x as f32 + displacement[0];
                let moved_y = y as f32 + displacement[1];
                occluded_slice[idx] = rect_contains(moved_rect, geom.side, moved_x, moved_y);
            }
        }
    }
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
    let half_width = width as f32 / 2.0;
    let half_height = height as f32 / 2.0;

    let mut frames = Vec::with_capacity((2 * radius + 1) as usize);
    for i in 0..(2 * radius + 1) as i32 {
        let k = i - radius as i32;
        let ctx = FrameSynthContext {
            still,
            cut_partner: cut_partner.as_ref(),
            class,
            radius,
            k,
            width,
            height,
            half_width,
            half_height,
            velocity,
            has_foreground_rect,
            rect_origin: (
                rect_x as f32 + velocity[0] * k as f32,
                rect_y as f32 + velocity[1] * k as f32,
            ),
            side,
            zoom_scale: ZOOM_PER_FRAME.powi(k),
            fade_scale: DARK_FADE_PER_FRAME.powi(k),
            sigma,
            frame_seed: seed.wrapping_add(1000 * (i as u32 + 1)),
        };
        frames.push(synthesise_frame(&ctx));
    }

    let geom = TruthGeometry {
        class,
        radius,
        width,
        height,
        velocity,
        has_foreground_rect,
        rect_x,
        rect_y,
        side,
    };
    let neighbours = (2 * radius) as usize;
    let mut truth = vec![vec![[0.0f32; 2]; pixels]; neighbours];
    let mut occluded = vec![vec![false; pixels]; neighbours];
    let mut expected_cuts = vec![false; neighbours];
    for k in -(radius as i32)..=(radius as i32) {
        if k == 0 {
            continue;
        }

        let neighbour_index = neighbour_idx_for_k(radius, k) as usize;
        if class == MotionClass::DarkSceneCut && k > 0 {
            expected_cuts[neighbour_index] = true;
            continue;
        }

        populate_neighbour_truth(
            &geom,
            k,
            &mut truth[neighbour_index],
            &mut occluded[neighbour_index],
        );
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
