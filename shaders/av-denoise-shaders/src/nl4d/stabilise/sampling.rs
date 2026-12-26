use crate::helpers::{clamp_fast, ffloor, ffma, fmax, fmin, read_unchecked, to_u32_fast};

#[inline(always)]
pub(super) fn fabs(value: f32) -> f32 {
    if value < 0.0 { -value } else { value }
}

#[inline(always)]
pub(super) fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = clamp_fast((value - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * ffma(-2.0, t, 3.0)
}

#[inline(always)]
fn catmull_rom_axis(frac: f32) -> (f32, f32, f32, f32) {
    let frac_sq = frac * frac;
    let frac_cu = frac_sq * frac;
    let w0 = -0.5 * frac_cu + frac_sq - 0.5 * frac;
    let w1 = 1.5 * frac_cu - 2.5 * frac_sq + 1.0;
    let w2 = -1.5 * frac_cu + 2.0 * frac_sq + 0.5 * frac;
    let w3 = 0.5 * frac_cu - 0.5 * frac_sq;
    let w12 = w1 + w2;
    let off12 = w2 / w12;
    (w0, w12, w3, off12)
}

#[expect(
    clippy::too_many_arguments,
    reason = "samples one plane inside a ring buffer with explicit base offset and geometry"
)]
#[inline(always)]
pub(super) fn sample_bilinear_plane(
    plane: &[f32],
    plane_base: u32,
    width: u32,
    height: u32,
    channels: u32,
    lane: u32,
    coord_x: f32,
    coord_y: f32,
) -> f32 {
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let clamped_x = clamp_fast(coord_x, 0.0, max_x);
    let clamped_y = clamp_fast(coord_y, 0.0, max_y);
    let floor_x = ffloor(clamped_x);
    let floor_y = ffloor(clamped_y);
    let frac_x = clamped_x - floor_x;
    let frac_y = clamped_y - floor_y;
    let x0 = to_u32_fast(floor_x);
    let y0 = to_u32_fast(floor_y);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let row0 = y0 * width;
    let row1 = y1 * width;
    let p00 = read_unchecked(plane, plane_base + (row0 + x0) * channels + lane);
    let p10 = read_unchecked(plane, plane_base + (row0 + x1) * channels + lane);
    let p01 = read_unchecked(plane, plane_base + (row1 + x0) * channels + lane);
    let p11 = read_unchecked(plane, plane_base + (row1 + x1) * channels + lane);

    let top = ffma(p10 - p00, frac_x, p00);
    let bottom = ffma(p11 - p01, frac_x, p01);
    ffma(bottom - top, frac_y, top)
}

#[expect(
    clippy::too_many_arguments,
    reason = "samples one plane inside a ring buffer with explicit base offset and geometry"
)]
#[inline(always)]
pub(super) fn sample_catmull_rom_plane(
    plane: &[f32],
    plane_base: u32,
    width: u32,
    height: u32,
    channels: u32,
    lane: u32,
    coord_x: f32,
    coord_y: f32,
) -> f32 {
    let base_x = ffloor(coord_x);
    let base_y = ffloor(coord_y);
    let frac_x = coord_x - base_x;
    let frac_y = coord_y - base_y;

    let (w0_x, w12_x, w3_x, off12_x) = catmull_rom_axis(frac_x);
    let (w0_y, w12_y, w3_y, off12_y) = catmull_rom_axis(frac_y);

    let wt0 = w12_x * w0_y;
    let wt1 = w0_x * w12_y;
    let wt2 = w12_x * w12_y;
    let wt3 = w3_x * w12_y;
    let wt4 = w12_x * w3_y;

    let tap0 = sample_bilinear_plane(
        plane,
        plane_base,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y - 1.0,
    );
    let tap1 = sample_bilinear_plane(
        plane,
        plane_base,
        width,
        height,
        channels,
        lane,
        base_x - 1.0,
        base_y + off12_y,
    );
    let tap2 = sample_bilinear_plane(
        plane,
        plane_base,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y + off12_y,
    );
    let tap3 = sample_bilinear_plane(
        plane,
        plane_base,
        width,
        height,
        channels,
        lane,
        base_x + 2.0,
        base_y + off12_y,
    );
    let tap4 = sample_bilinear_plane(
        plane,
        plane_base,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y + 2.0,
    );

    let weight_sum = wt0 + wt1 + wt2 + wt3 + wt4;
    let weighted = ffma(
        wt4,
        tap4,
        ffma(wt3, tap3, ffma(wt2, tap2, ffma(wt1, tap1, wt0 * tap0))),
    );
    let bicubic = weighted / weight_sum;

    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let x0 = to_u32_fast(clamp_fast(base_x, 0.0, max_x));
    let x1 = to_u32_fast(clamp_fast(base_x + 1.0, 0.0, max_x));
    let y0 = to_u32_fast(clamp_fast(base_y, 0.0, max_y));
    let y1 = to_u32_fast(clamp_fast(base_y + 1.0, 0.0, max_y));

    let row0 = y0 * width;
    let row1 = y1 * width;
    let p00 = read_unchecked(plane, plane_base + (row0 + x0) * channels + lane);
    let p10 = read_unchecked(plane, plane_base + (row0 + x1) * channels + lane);
    let p01 = read_unchecked(plane, plane_base + (row1 + x0) * channels + lane);
    let p11 = read_unchecked(plane, plane_base + (row1 + x1) * channels + lane);

    let lo = fmin(fmin(p00, p10), fmin(p01, p11));
    let hi = fmax(fmax(p00, p10), fmax(p01, p11));
    let anti_ring = clamp_fast(bicubic, lo, hi);
    clamp_fast(anti_ring, 0.0, 1.0)
}
