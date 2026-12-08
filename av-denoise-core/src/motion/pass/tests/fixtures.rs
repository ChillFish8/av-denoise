use super::reference::{Plane, host_blur};
use crate::motion::pass::ring::pass_reach;
use crate::tune::tests::fixtures::{hashed_unit, seeded_unit_gaussian};

/// The grain level of the fixtures, 4 code values in 8 bits.
pub(crate) const GRAIN_SIGMA: f32 = 4.0 / 255.0;

/// The blur of the guide the pass measures grain on.
const STATS_BLUR: f32 = 1.0;

/// Lattice spacings of the [fbm_frames] octaves in pixels, each weighted by its spacing.
const FBM_CELLS: [f64; 6] = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0];

/// The spread of the plate around mid grey, 35 code values in 8 bits.
const PLATE_STD: f64 = 35.0 / 255.0;

/// What the pass measures for one centre frame and lag, its stats words in order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PairStats {
    pub quick_v: f32,
    pub quick_area: f32,
    pub v: f32,
    pub area: f32,
    pub cut: u32,
}

/// The lags of a centred window, `-r..=r` without 0, with `r` the
/// [pass_reach](crate::motion::pass::ring::pass_reach).
pub(crate) fn pass_lags(temporal_radius: u32) -> Vec<i32> {
    let reach = pass_reach(temporal_radius) as i32;

    (-reach..=reach).filter(|lag| *lag != 0).collect()
}

fn smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

fn lattice_value(cell_x: i64, cell_y: i64, seed: u32) -> f64 {
    let column = (cell_x as u32).wrapping_mul(0x8DA6_B343);
    let row = (cell_y as u32).wrapping_mul(0xD816_3841);
    let value = hashed_unit(column ^ row, seed);

    value as f64
}

/// Value noise at spacing `cell`, smoothly interpolated between hashed lattice points.
fn value_noise(x: f64, y: f64, cell: f64, seed: u32) -> f64 {
    let scaled_x = x / cell;
    let scaled_y = y / cell;
    let cell_x = scaled_x.floor();
    let cell_y = scaled_y.floor();
    let blend_x = smoothstep(scaled_x - cell_x);
    let blend_y = smoothstep(scaled_y - cell_y);
    let left = cell_x as i64;
    let top = cell_y as i64;

    let top_left = lattice_value(left, top, seed);
    let top_right = lattice_value(left + 1, top, seed);
    let bottom_left = lattice_value(left, top + 1, seed);
    let bottom_right = lattice_value(left + 1, top + 1, seed);
    let upper = top_left + (top_right - top_left) * blend_x;
    let lower = bottom_left + (bottom_right - bottom_left) * blend_x;

    upper + (lower - upper) * blend_y
}

/// A fractal plate whose octaves fall off as one over frequency.
fn fbm_value(x: f64, y: f64) -> f64 {
    let mut total = 0.0;
    for (octave, cell) in FBM_CELLS.iter().enumerate() {
        let noise = value_noise(x, y, *cell, 7 + octave as u32);
        total += cell * noise;
    }

    total
}

/// One frame of the fractal plate per shift, each frame showing the plate moved by its shift.
///
/// Every frame shares the first frame's normalisation to mid grey with a 35 code value spread, so
/// whole-pixel shifts give exact copies.
pub(crate) fn fbm_frames(width: u32, height: u32, shifts: &[(i32, i32)]) -> Vec<Plane> {
    let fractional: Vec<(f64, f64)> = shifts
        .iter()
        .map(|(shift_x, shift_y)| (f64::from(*shift_x), f64::from(*shift_y)))
        .collect();

    fbm_frames_at(width, height, &fractional)
}

/// [fbm_frames] with shifts of any fraction of a pixel.
pub(crate) fn fbm_frames_at(width: u32, height: u32, shifts: &[(f64, f64)]) -> Vec<Plane> {
    let raw: Vec<Vec<f64>> = shifts
        .iter()
        .map(|(shift_x, shift_y)| {
            let mut samples = Vec::with_capacity((width * height) as usize);
            for y in 0..height {
                for x in 0..width {
                    let source_x = f64::from(x) - shift_x;
                    let source_y = f64::from(y) - shift_y;
                    samples.push(fbm_value(source_x, source_y));
                }
            }

            samples
        })
        .collect();

    normalise_like_first(width, height, raw)
}

/// One frame per angle of a fractal subject turning about its centre in front of a still
/// fractal background.
///
/// The subject covers `rect`, given as left, top, right and bottom edges, and is turned by each
/// frame's angle in radians. Every frame shares the first frame's normalisation, as in
/// [fbm_frames_at].
pub(crate) fn turning_frames(width: u32, height: u32, rect: [i32; 4], angles: &[f64]) -> Vec<Plane> {
    let centre_x = f64::from(rect[0] + rect[2]) / 2.0;
    let centre_y = f64::from(rect[1] + rect[3]) / 2.0;

    let raw: Vec<Vec<f64>> = angles
        .iter()
        .map(|angle| {
            let (sine, cosine) = angle.sin_cos();
            let mut samples = Vec::with_capacity((width * height) as usize);
            for y in 0..height as i32 {
                for x in 0..width as i32 {
                    let inside_x = rect[0] <= x && x < rect[2];
                    let inside_y = rect[1] <= y && y < rect[3];
                    if !(inside_x && inside_y) {
                        let background_x = f64::from(x) + 500.0;
                        let background_y = f64::from(y) + 300.0;
                        let background = fbm_value(background_x, background_y);
                        samples.push(background);
                        continue;
                    }

                    let offset_x = f64::from(x) - centre_x;
                    let offset_y = f64::from(y) - centre_y;
                    let source_x = cosine * offset_x + sine * offset_y;
                    let source_y = cosine * offset_y - sine * offset_x;
                    samples.push(fbm_value(source_x, source_y));
                }
            }

            samples
        })
        .collect();

    normalise_like_first(width, height, raw)
}

/// Normalises every frame by the first frame's mean and spread to mid grey with [PLATE_STD].
fn normalise_like_first(width: u32, height: u32, raw: Vec<Vec<f64>>) -> Vec<Plane> {
    let first = &raw[0];
    let count = first.len() as f64;
    let mean = first.iter().sum::<f64>() / count;
    let variance = first.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / count;
    let scale = PLATE_STD / variance.sqrt();

    raw.into_iter()
        .map(|samples| {
            let normalised = samples
                .iter()
                .map(|value| (0.5 + (value - mean) * scale) as f32)
                .collect();

            Plane::new(width, height, normalised)
        })
        .collect()
}

pub(crate) fn flat_plate(width: u32, height: u32) -> Plane {
    let samples = vec![0.5f32; (width * height) as usize];

    Plane::new(width, height, samples)
}

/// Independent Gaussian grain of `sigma`, blurred by `clump` first when it is above 0.
///
/// Clumped grain is rescaled after the blur so it keeps `sigma`.
pub(crate) fn grain(width: u32, height: u32, sigma: f32, clump: f32, seed: u32) -> Plane {
    let pixels = width * height;
    let white: Vec<f32> = (0..pixels)
        .map(|index| seeded_unit_gaussian(index, seed))
        .collect();
    let white = Plane::new(width, height, white);

    let shaped = if clump > 0.0 {
        host_blur(&white, clump)
    } else {
        white
    };

    let energy: f64 = shaped.samples.iter().map(|value| f64::from(*value).powi(2)).sum();
    let spread = (energy / f64::from(pixels)).sqrt() as f32;
    let scale = sigma / spread;
    let samples = shaped.samples.iter().map(|value| value * scale).collect();

    Plane::new(width, height, samples)
}

pub(crate) fn add(plate: &Plane, grain: &Plane) -> Plane {
    let samples = plate
        .samples
        .iter()
        .zip(&grain.samples)
        .map(|(plate_value, grain_value)| plate_value + grain_value)
        .collect();

    Plane::new(plate.width, plate.height, samples)
}

/// The variance and effective area of `grain` on the blur 1.0 guide.
///
/// The area is `((1 + rho) / (1 - rho))^2` with `rho` the mean lag-1 autocorrelation along x and
/// y, held between 0 and 0.95.
pub(crate) fn grain_stats(grain: &Plane) -> (f32, f32) {
    let guide = host_blur(grain, STATS_BLUR);
    let width = guide.width as usize;
    let count = guide.samples.len() as f64;
    let mean = guide.samples.iter().map(|value| f64::from(*value)).sum::<f64>() / count;
    let centred: Vec<f64> = guide
        .samples
        .iter()
        .map(|value| f64::from(*value) - mean)
        .collect();
    let variance = centred.iter().map(|value| value * value).sum::<f64>() / count;

    let mut along_x = 0.0;
    let mut along_y = 0.0;
    for (index, value) in centred.iter().enumerate() {
        if index % width + 1 < width {
            along_x += value * centred[index + 1];
        }

        if index + width < centred.len() {
            along_y += value * centred[index + width];
        }
    }

    let rho_x = along_x / count / variance;
    let rho_y = along_y / count / variance;
    let rho = ((rho_x + rho_y) / 2.0).clamp(0.0, 0.95);
    let area = ((1.0 + rho) / (1.0 - rho)).powi(2);

    (variance as f32, area as f32)
}
