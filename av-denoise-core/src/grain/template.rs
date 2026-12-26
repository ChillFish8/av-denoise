use super::consts::{AR_COEFFS, AR_OFFSETS};
use super::gaussian::GAUSSIAN_SEQUENCE;

/// The size of a grain template and the interior its statistics read.
#[derive(Copy, Clone)]
struct TemplateLayout {
    rows: usize,
    cols: usize,
    /// The first row and column of the interior, past the samples the AR filter never reaches.
    interior_start: usize,
    /// The side length of the square interior, a whole number of 8x8 cells.
    interior_size: usize,
}

/// The number of columns in a luma grain template.
pub(crate) const LUMA_TEMPLATE_COLS: usize = 82;

const LUMA_LAYOUT: TemplateLayout = TemplateLayout {
    rows: 73,
    cols: LUMA_TEMPLATE_COLS,
    interior_start: 9,
    interior_size: 64,
};

/// The 4:2:0 chroma template, whose 8x8 cells match the one-frame chroma cells.
const CHROMA_LAYOUT: TemplateLayout = TemplateLayout {
    rows: 38,
    cols: 44,
    interior_start: 6,
    interior_size: 32,
};

/// A chroma plane of an AV1 film grain template.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) enum ChromaPlane {
    Cb,
    Cr,
}

/// A plane of an AV1 film grain template.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) enum TemplatePlane {
    Luma,
    Chroma(ChromaPlane),
}

impl TemplatePlane {
    fn layout(self) -> TemplateLayout {
        match self {
            TemplatePlane::Luma => LUMA_LAYOUT,
            TemplatePlane::Chroma(_) => CHROMA_LAYOUT,
        }
    }

    fn template(
        self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        seed: u16,
    ) -> Vec<i32> {
        match self {
            TemplatePlane::Luma => luma_template(coeffs, ar_shift, grain_scale_shift, seed),
            TemplatePlane::Chroma(plane) => chroma_template(coeffs, ar_shift, grain_scale_shift, seed, plane),
        }
    }
}

impl ChromaPlane {
    /// The mask AV1 applies to the grain seed before drawing this plane's samples.
    pub(crate) fn seed_mask(self) -> u16 {
        match self {
            ChromaPlane::Cb => 0xb524,
            ChromaPlane::Cr => 0x49d8,
        }
    }

    /// The plane's position in a chroma record, 0 for Cb and 1 for Cr.
    pub(crate) fn index(self) -> usize {
        match self {
            ChromaPlane::Cb => 0,
            ChromaPlane::Cr => 1,
        }
    }
}

/// AV1's 16-bit linear feedback shift register for grain samples.
pub(crate) struct Av1Random {
    register: u16,
}

impl Av1Random {
    pub(crate) fn new(seed: u16) -> Self {
        Self { register: seed }
    }

    /// The next `bits`-bit random number.
    pub(crate) fn next(&mut self, bits: u32) -> u32 {
        let register = self.register as u32;
        let bit = (register ^ (register >> 1) ^ (register >> 3) ^ (register >> 12)) & 1;
        let shifted = (register >> 1) | (bit << 15);
        self.register = shifted as u16;
        (shifted >> (16 - bits)) & ((1 << bits) - 1)
    }
}

fn round2(value: i32, shift: u32) -> i32 {
    (value + (1 << (shift - 1))) >> shift
}

/// Builds the 73x82 luma grain template an 8-bit AV1 decoder makes for these weights and seed.
pub(crate) fn luma_template(
    coeffs: &[i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    seed: u16,
) -> Vec<i32> {
    filtered_template(coeffs, ar_shift, grain_scale_shift, seed, LUMA_LAYOUT)
}

/// Builds the 38x44 4:2:0 chroma grain template an 8-bit AV1 decoder makes for these weights.
///
/// The luma weight is taken as zero, so the template depends on the chroma samples alone.
pub(crate) fn chroma_template(
    coeffs: &[i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    seed: u16,
    plane: ChromaPlane,
) -> Vec<i32> {
    let plane_seed = seed ^ plane.seed_mask();
    filtered_template(coeffs, ar_shift, grain_scale_shift, plane_seed, CHROMA_LAYOUT)
}

/// Draws a template of rounded Gaussian samples and runs the AR filter over it in raster order.
fn filtered_template(
    coeffs: &[i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    seed: u16,
    layout: TemplateLayout,
) -> Vec<i32> {
    debug_assert!(grain_scale_shift <= 3, "grain_scale_shift must be in 0..=3");
    let cols = layout.cols;
    let gaussian_shift = 4 + grain_scale_shift;
    let mut random = Av1Random::new(seed);
    let mut grain = vec![0i32; layout.rows * cols];
    for sample in grain.iter_mut() {
        let index = random.next(11) as usize;
        let gaussian = GAUSSIAN_SEQUENCE[index] as i32;
        *sample = round2(gaussian, gaussian_shift);
    }

    for y in 3..layout.rows {
        for x in 3..cols - 3 {
            let mut total = 0i32;
            for (&(dy, dx), &coeff) in AR_OFFSETS.iter().zip(coeffs.iter()) {
                let neighbour_y = (y as i32 + dy) as usize;
                let neighbour_x = (x as i32 + dx) as usize;
                total += coeff * grain[neighbour_y * cols + neighbour_x];
            }

            let filtered = grain[y * cols + x] + round2(total, ar_shift);
            grain[y * cols + x] = filtered.clamp(-128, 127);
        }
    }

    grain
}

/// The grain std of the one template these weights and `seed` make on `plane`.
pub(crate) fn seed_sigma(
    coeffs: &[i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    plane: TemplatePlane,
    seed: u16,
) -> f64 {
    let layout = plane.layout();
    let template = plane.template(coeffs, ar_shift, grain_scale_shift, seed);
    let interior = interior_of(&template, layout);

    population_std(&interior)
}

fn interior_of(template: &[i32], layout: TemplateLayout) -> Vec<f64> {
    let start = layout.interior_start;
    let size = layout.interior_size;
    let mut interior = Vec::with_capacity(size * size);
    for y in start..start + size {
        let row_start = y * layout.cols + start;
        let row = &template[row_start..row_start + size];
        let row_values = row.iter().map(|&value| value as f64);
        interior.extend(row_values);
    }

    interior
}

fn population_std(values: &[f64]) -> f64 {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let squares: f64 = values.iter().map(|value| (value - mean) * (value - mean)).sum();
    (squares / count).sqrt()
}

/// The median, averaging the two middle values of an even count.
pub(crate) fn median_of(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        return 0.5 * (values[middle - 1] + values[middle]);
    }

    values[middle]
}
