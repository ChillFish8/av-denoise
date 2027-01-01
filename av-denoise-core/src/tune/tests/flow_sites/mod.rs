mod guide_prefilter;
mod ic_subpixel;
mod l0_refine;
mod pm_l1;
mod pm_refine;

use crate::tune::DeviceLimits;

pub(super) fn limits_with(plane_min: u32, plane_max: u32, max_shared_bytes: usize) -> DeviceLimits {
    DeviceLimits {
        max_shared_bytes,
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 64),
        plane_size_min: plane_min,
        plane_size_max: plane_max,
        compute_units: Some(64),
        f16_buffer: true,
        f16_arithmetic: true,
    }
}

pub(super) fn bilinear_shift(plane: &[f32], width: u32, height: u32, dx: f32, dy: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; (width * height) as usize];

    for row in 0..height {
        for col in 0..width {
            let src_x = (col as f32 - dx).clamp(0.0, (width - 1) as f32);
            let src_y = (row as f32 - dy).clamp(0.0, (height - 1) as f32);
            let x0 = src_x.floor() as u32;
            let y0 = src_y.floor() as u32;
            let x1 = (x0 + 1).min(width - 1);
            let y1 = (y0 + 1).min(height - 1);
            let frac_x = src_x - x0 as f32;
            let frac_y = src_y - y0 as f32;
            let v00 = plane[(y0 * width + x0) as usize];
            let v10 = plane[(y0 * width + x1) as usize];
            let v01 = plane[(y1 * width + x0) as usize];
            let v11 = plane[(y1 * width + x1) as usize];
            let top = v00 + (v10 - v00) * frac_x;
            let bot = v01 + (v11 - v01) * frac_x;
            out[(row * width + col) as usize] = top + (bot - top) * frac_y;
        }
    }

    out
}

pub(super) fn textured_frame(width: u32, height: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((width * height) as usize);

    for row in 0..height {
        let row_f = row as f32;
        let checker_y = (row / 16) & 1;

        for col in 0..width {
            let col_f = col as f32;
            let waves = 0.20 * (col_f * 0.25).sin() * (row_f * 0.21).cos()
                + 0.14 * (col_f * 0.41 + row_f * 0.31).cos();
            let checker = if ((col / 16) & 1) ^ checker_y == 0 {
                0.10
            } else {
                -0.10
            };
            let sample = (0.5 + waves + checker).clamp(0.0, 1.0);
            data.push(sample);
        }
    }

    data
}

pub(super) fn flat_grain_frame(width: u32, height: u32, seed_offset: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((width * height) as usize);

    for idx in 0..(width * height) {
        let seed = idx.wrapping_add(seed_offset);
        let hash = seed
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(340_573_321));
        let noise = (hash as f32 / u32::MAX as f32 - 0.5) * (8.0 / 255.0);
        data.push((0.5 + noise).clamp(0.0, 1.0));
    }

    data
}

pub(super) fn anime_line_frame(width: u32, height: u32) -> Vec<f32> {
    let mut data = vec![0.75_f32; (width * height) as usize];

    for row in 0..height {
        for col in (12..width).step_by(24) {
            data[(row * width + col) as usize] = 0.08;
        }
    }

    data
}
