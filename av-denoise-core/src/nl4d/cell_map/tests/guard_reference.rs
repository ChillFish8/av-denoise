use crate::collab::kernels::transforms::dct8_basis;

const CELL: usize = 8;
const PIXELS: usize = CELL * CELL;

/// One 8x8 block of samples in codes, row-major.
type Block = [f64; PIXELS];

/// Whether `other` joins the persistent mean of a cell whose centre is `centre`.
///
/// The residual's mean must stay under 1 code and half its variance under `3 * level^2 + 0.05`.
fn joins_mean(centre: &Block, other: &Block, level: f64) -> bool {
    let residual: Block = std::array::from_fn(|index| centre[index] - other[index]);
    let mean = residual.iter().sum::<f64>() / PIXELS as f64;
    let spread = residual.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / PIXELS as f64;

    mean.abs() < 1.0 && spread / 2.0 < 3.0 * level * level + 0.05
}

/// The orthonormal 8x8 DCT of `block`, with the vertical frequency in the row.
fn forward_dct(block: &Block) -> Block {
    std::array::from_fn(|index| {
        let vertical = (index / CELL) as u32;
        let horizontal = (index % CELL) as u32;
        let mut total = 0.0;

        for y in 0..CELL {
            let vertical_tap = dct8_basis(vertical, y as u32);
            for x in 0..CELL {
                let horizontal_tap = dct8_basis(horizontal, x as u32);
                total += vertical_tap * horizontal_tap * block[y * CELL + x];
            }
        }

        total
    })
}

/// The luma lambda times the sigma scale, or the lambda alone when the scale is not above 0 or
/// not finite.
pub(super) fn guard_threshold_scale(lambda: f32, sigma_scale: f32) -> f64 {
    let usable = sigma_scale > 0.0 && sigma_scale.is_finite();
    let scale = if usable { sigma_scale } else { 1.0 };

    f64::from(lambda) * f64::from(scale)
}

/// The host's texture cap of a cell, or NaN when no coefficient counts.
///
/// `others` holds each lag frame's cell along the path its reading took. `level` is the noise
/// level the gates and the significance test read, and `threshold_scale` the luma lambda times
/// the sigma scale.
pub(super) fn host_cap(centre: &Block, others: &[Block], level: f64, threshold_scale: f64) -> f32 {
    let joined: Vec<&Block> = others
        .iter()
        .filter(|other| joins_mean(centre, other, level))
        .collect();
    let count = (joined.len() + 1) as f64;
    let mean: Block = std::array::from_fn(|index| {
        let others_total: f64 = joined.iter().map(|other| other[index]).sum();
        (centre[index] + others_total) / count
    });

    let coefficients = forward_dct(&mean);
    let noise_floor = 3.5 * level / count.sqrt();
    let mut counted: Vec<f64> = coefficients[1..]
        .iter()
        .map(|coefficient| coefficient.abs())
        .filter(|&magnitude| magnitude >= 1.0 && magnitude > noise_floor && magnitude <= 8.0)
        .collect();
    counted.sort_by(f64::total_cmp);

    let total: f64 = counted.iter().map(|magnitude| magnitude * magnitude).sum();
    let mut cumulative = 0.0;
    for magnitude in counted {
        cumulative += magnitude * magnitude;

        if cumulative > 0.05 * total {
            let cap = magnitude * 1.7f64.sqrt() / threshold_scale * 0.999;
            return cap as f32;
        }
    }

    f32::NAN
}
