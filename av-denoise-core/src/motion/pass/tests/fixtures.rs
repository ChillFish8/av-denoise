use crate::tune::tests::fixtures::{hashed_unit, seeded_unit_gaussian};

/// A plane of samples in row order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Plane {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<f32>,
}

impl Plane {
    pub(crate) fn new(width: u32, height: u32, samples: Vec<f32>) -> Self {
        assert_eq!(samples.len(), (width * height) as usize);

        Self {
            width,
            height,
            samples,
        }
    }
}

/// The grain level of the fixtures, 4 code values in 8 bits.
pub(crate) const GRAIN_SIGMA: f32 = 4.0 / 255.0;

/// Lattice spacings of the [fbm_frames] octaves in pixels, each weighted by its spacing.
const FBM_CELLS: [f64; 6] = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0];

/// The spread of the plate around mid grey, 35 code values in 8 bits.
const PLATE_STD: f64 = 35.0 / 255.0;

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

/// Independent Gaussian grain of `sigma`.
pub(crate) fn grain(width: u32, height: u32, sigma: f32, _clump: f32, seed: u32) -> Plane {
    let pixels = width * height;
    let white: Vec<f32> = (0..pixels)
        .map(|index| seeded_unit_gaussian(index, seed))
        .collect();
    let energy: f64 = white.iter().map(|value| f64::from(*value).powi(2)).sum();
    let spread = (energy / f64::from(pixels)).sqrt() as f32;
    let scale = sigma / spread;
    let samples = white.iter().map(|value| value * scale).collect();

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
