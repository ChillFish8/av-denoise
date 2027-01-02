#![expect(dead_code, reason = "shared flow helpers used across FlowPass stages")]

pub mod compose;
pub mod consistency;
pub mod guide;
pub mod pm_init;
pub mod pm_l0;
pub mod pm_patch;
pub mod pm_step;
pub mod prefilter;
pub mod repeat;
pub mod smooth;
pub mod subpixel;

pub use super::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};
use crate::helpers::bit_count;
#[cfg(target_arch = "spirv")]
use crate::helpers::{
    clamp_fast,
    ffloor,
    flog,
    fmax,
    fmin,
    read_unchecked,
    sclamp,
    to_i32_fast,
    to_u32_fast,
};

/// Shadow-expansion gain in the perceptual log-luma transfer `ln(1 + alpha * I) / ln(1 + alpha)`.
pub(crate) const PERC_ALPHA: f32 = 16.0;

/// Precomputed reciprocal of `ln(1 + PERC_ALPHA) = ln(17)`.
pub(crate) const INV_LN_17: f32 = 0.352_956_12;

/// Minimum Ternary Census deadzone in perceptual luma units.
pub(crate) const CENSUS_TAU_MIN: f32 = 1.5 / 255.0;

/// Multiplier converting local `L1` noise sigma to Ternary Census deadzone.
pub(crate) const CENSUS_TAU_SCALE: f32 = 3.6;

/// Pair stats word index holding accumulated pair flags.
pub(crate) const STATS_PAIR_FLAGS: u32 = 0;

/// Pair stats word index holding the scene-cut flag (`0` or `1`).
pub(crate) const STATS_CUT: u32 = 4;

/// Transforms linear luma in `0.0..=1.0` into perceptual shadow-expanded luma.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn luma_perceptual(value: f32) -> f32 {
    flog(1.0 + PERC_ALPHA * fmax(value, 0.0)) * INV_LN_17
}

/// Upper bound of perceptual `L0` luma encoded into `unorm16x2`, covering raw inputs up to `18.0`
/// without clipping super-white or biased chroma planes.
const L0_UNORM16_MAX: f32 = 2.0;

/// Packs two perceptual luma samples in `0.0..=2.0` into one `unorm16x2` word (`even` in low 16
/// bits, `odd` in high 16 bits).
#[inline(always)]
pub(crate) fn pack_l0_unorm16x2(even: f32, odd: f32) -> u32 {
    let scale = 65_535.0 / L0_UNORM16_MAX;
    let lo = (crate::helpers::clamp_fast(even, 0.0, L0_UNORM16_MAX) * scale + 0.5) as u32;
    let hi = (crate::helpers::clamp_fast(odd, 0.0, L0_UNORM16_MAX) * scale + 0.5) as u32;
    lo | (hi << 16)
}

/// Unpacks one raw `unorm16` integer sample in `0..=65_535` at `(sx, sy)` from a
/// `unorm16x2`-packed `L0` buffer with row stride `row_words = width.div_ceil(2)`.
#[inline(always)]
pub(crate) fn read_l0_unorm16_raw(buf: &[u32], row_words: u32, sx: u32, sy: u32) -> u32 {
    let word = crate::helpers::read_unchecked(buf, sy * row_words + (sx >> 1));
    (word >> ((sx & 1) * 16)) & 0xFFFF
}

/// Unpacks one `unorm16` perceptual luma sample at `(sx, sy)` from a `unorm16x2`-packed `L0`
/// buffer with row stride `row_words = width.div_ceil(2)`.
#[inline(always)]
pub(crate) fn read_l0_unorm16(buf: &[u32], row_words: u32, sx: u32, sy: u32) -> f32 {
    read_l0_unorm16_raw(buf, row_words, sx, sy) as f32 * (L0_UNORM16_MAX / 65_535.0)
}

/// Weighted Ternary Census distance between two packed 16-trit `u32` descriptors.
///
/// Sign flips (`+1` vs `-1`) count as `2`, zero vs non-zero counts as `1`, and matches count as `0`.
#[inline(always)]
pub(crate) fn ternary_census_dist(descriptor_a: u32, descriptor_b: u32) -> u32 {
    let diff = descriptor_a ^ descriptor_b;
    let low_bits = diff & 0x5555_5555;
    let high_bits = (diff >> 1) & 0x5555_5555;

    bit_count(low_bits) + bit_count(high_bits)
}

/// Counts how many of the 16 ternary trits in `descriptor` are non-zero.
#[inline(always)]
pub(crate) fn active_trit_count(descriptor: u32) -> u32 {
    let active_mask = (descriptor | (descriptor >> 1)) & 0x5555_5555;

    bit_count(active_mask)
}

/// Deterministic integer hash used for PatchMatch random perturbations.
#[inline(always)]
pub(crate) fn hash_u32(mut state: u32) -> u32 {
    state ^= state >> 16;
    state = state.wrapping_mul(0x7FEB_352D);
    state ^= state >> 15;
    state = state.wrapping_mul(0x846C_A68B);
    state ^= state >> 16;

    state
}

/// Bilinearly samples a scalar `f32` plane with edge clamping.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn bilinear_sample_f32(
    plane: &[f32],
    base: u32,
    width: u32,
    height: u32,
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

    let x0 = sclamp(to_i32_fast(floor_x), 0, width as i32 - 1) as u32;
    let y0 = sclamp(to_i32_fast(floor_y), 0, height as i32 - 1) as u32;
    let x1 = if x0 + 1 < width { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < height { y0 + 1 } else { y0 };

    let row0 = base + y0 * width;
    let row1 = base + y1 * width;
    let top_left = read_unchecked(plane, row0 + x0);
    let top_right = read_unchecked(plane, row0 + x1);
    let bottom_left = read_unchecked(plane, row1 + x0);
    let bottom_right = read_unchecked(plane, row1 + x1);

    let top = top_left + (top_right - top_left) * frac_x;
    let bottom = bottom_left + (bottom_right - bottom_left) * frac_x;

    top + (bottom - top) * frac_y
}

/// Bilinearly samples a 2-component interleaved `f32` flow field with edge clamping.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn bilinear_sample_vec2(
    field: &[f32],
    base_words: u32,
    width: u32,
    height: u32,
    coord_x: f32,
    coord_y: f32,
) -> (f32, f32) {
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let clamped_x = clamp_fast(coord_x, 0.0, max_x);
    let clamped_y = clamp_fast(coord_y, 0.0, max_y);

    let floor_x = ffloor(clamped_x);
    let floor_y = ffloor(clamped_y);
    let frac_x = clamped_x - floor_x;
    let frac_y = clamped_y - floor_y;

    let x0 = sclamp(to_i32_fast(floor_x), 0, width as i32 - 1) as u32;
    let y0 = sclamp(to_i32_fast(floor_y), 0, height as i32 - 1) as u32;
    let x1 = if x0 + 1 < width { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < height { y0 + 1 } else { y0 };

    let idx00 = base_words + (y0 * width + x0) * 2;
    let idx10 = base_words + (y0 * width + x1) * 2;
    let idx01 = base_words + (y1 * width + x0) * 2;
    let idx11 = base_words + (y1 * width + x1) * 2;

    let vx00 = read_unchecked(field, idx00);
    let vy00 = read_unchecked(field, idx00 + 1);
    let vx10 = read_unchecked(field, idx10);
    let vy10 = read_unchecked(field, idx10 + 1);
    let vx01 = read_unchecked(field, idx01);
    let vy01 = read_unchecked(field, idx01 + 1);
    let vx11 = read_unchecked(field, idx11);
    let vy11 = read_unchecked(field, idx11 + 1);

    let top_x = vx00 + (vx10 - vx00) * frac_x;
    let bot_x = vx01 + (vx11 - vx01) * frac_x;
    let top_y = vy00 + (vy10 - vy00) * frac_x;
    let bot_y = vy01 + (vy11 - vy01) * frac_x;

    (top_x + (bot_x - top_x) * frac_y, top_y + (bot_y - top_y) * frac_y)
}

/// Exact branchless median of five `f32` values.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn median5(a: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    let lo1 = fmin(a, b);
    let hi1 = fmax(a, b);
    let lo2 = fmin(c, d);
    let hi2 = fmax(c, d);
    let mid1 = fmax(lo1, lo2);
    let mid2 = fmin(hi1, hi2);
    let m_lo = fmin(mid1, mid2);
    let m_hi = fmax(mid1, mid2);

    fmax(m_lo, fmin(m_hi, e))
}

/// Edge-preserving 5-tap cross median of `pyramid_sigma` at `stride` pixels.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn sample_sigma_median5(
    sigma_buf: &[f32],
    level_offset: u32,
    width: u32,
    height: u32,
    px: u32,
    py: u32,
    stride: i32,
) -> f32 {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let ix = px as i32;
    let iy = py as i32;
    let lx = sclamp(ix - stride, 0, max_x) as u32;
    let rx = sclamp(ix + stride, 0, max_x) as u32;
    let uy = sclamp(iy - stride, 0, max_y) as u32;
    let dy = sclamp(iy + stride, 0, max_y) as u32;

    let center = read_unchecked(sigma_buf, level_offset + py * width + px);
    let left = read_unchecked(sigma_buf, level_offset + py * width + lx);
    let right = read_unchecked(sigma_buf, level_offset + py * width + rx);
    let up = read_unchecked(sigma_buf, level_offset + uy * width + px);
    let down = read_unchecked(sigma_buf, level_offset + dy * width + px);

    median5(center, left, right, up, down)
}

/// Packs normalized `(cb, cr)` in `0.0..=1.0` into one `u32` (`cb` low 16 bits, `cr` high 16 bits).
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn pack_chroma_u16x2(cb: f32, cr: f32) -> u32 {
    let cb_q = to_u32_fast(clamp_fast(cb, 0.0, 1.0) * 65535.0 + 0.5);
    let cr_q = to_u32_fast(clamp_fast(cr, 0.0, 1.0) * 65535.0 + 0.5);

    cb_q | (cr_q << 16)
}

/// Unpacks one `unorm16x2` `u32` word into `(cb, cr)` in `0.0..=1.0`.
#[inline(always)]
pub(crate) fn unpack_chroma_u16x2(packed: u32) -> (f32, f32) {
    let cb = (packed & 0xFFFF) as f32 * (1.0 / 65535.0);
    let cr = (packed >> 16) as f32 * (1.0 / 65535.0);

    (cb, cr)
}

/// Edge-preserving 5-tap cross median of per-tile `f32::to_bits()` chroma `L1` noise stored at
/// `sigma_offset` in `pyramid_chroma`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn sample_chroma_sigma_median5(
    chroma_buf: &[u32],
    sigma_offset: u32,
    tiles_x: u32,
    tiles_y: u32,
    tx: u32,
    ty: u32,
) -> f32 {
    let max_x = tiles_x as i32 - 1;
    let max_y = tiles_y as i32 - 1;
    let ix = tx as i32;
    let iy = ty as i32;
    let lx = sclamp(ix - 1, 0, max_x) as u32;
    let rx = sclamp(ix + 1, 0, max_x) as u32;
    let uy = sclamp(iy - 1, 0, max_y) as u32;
    let dy = sclamp(iy + 1, 0, max_y) as u32;

    let center = f32::from_bits(read_unchecked(chroma_buf, sigma_offset + ty * tiles_x + tx));
    let left = f32::from_bits(read_unchecked(chroma_buf, sigma_offset + ty * tiles_x + lx));
    let right = f32::from_bits(read_unchecked(chroma_buf, sigma_offset + ty * tiles_x + rx));
    let up = f32::from_bits(read_unchecked(chroma_buf, sigma_offset + uy * tiles_x + tx));
    let down = f32::from_bits(read_unchecked(chroma_buf, sigma_offset + dy * tiles_x + tx));

    median5(center, left, right, up, down)
}
