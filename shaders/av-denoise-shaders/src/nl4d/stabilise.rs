use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    fmax,
    fmin,
    fround,
    fsqrt,
    read_unchecked,
    sclamp,
    sync_cube,
    to_u32_fast,
    unroll,
    write_unchecked,
};
use crate::motion::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};

/// The side of one fine block in pixels.
const BLOCK: u32 = 8;

/// Pixels between neighbouring fine blocks along each axis (half-block overlap).
const STEP: u32 = 4;

/// Workgroup side for [nl4d_stabilise_iir].
const IIR_TILE: u32 = 16;

/// Shared tile side (`16 + 2` for 1-px halo on each border).
const IIR_SHARED_SIDE: u32 = 18;

/// Total threads per workgroup for [nl4d_stabilise_iir].
const IIR_THREADS: u32 = IIR_TILE * IIR_TILE;

/// Total texels in the shared denoised tile (`18 * 18`).
const IIR_SHARED_TEXELS: u32 = IIR_SHARED_SIDE * IIR_SHARED_SIDE;

/// Motion discontinuity threshold across the 4 covering L1 blocks in pixels.
const MV_DISCONTINUITY_THRESH: f32 = 0.5;

/// Sub-pixel fractional threshold below which history uses an exact 1-tap load.
const FRAC_FAST_PATH: f32 = 0.05;

/// Sub-pixel fractional upper bound for detail damping smoothstep.
const FRAC_DAMP_HI: f32 = 0.25;

/// Minimum local standard deviation floor in 3x3 variance clamping.
const SIGMA_FLOOR: f32 = 1.0 / 255.0;

/// Variance clamp half-width multiplier.
const GAMMA_CLIP: f32 = 1.15;

/// Lower local texture standard deviation bound for detail damping smoothstep.
const SIGMA_TEX_LO: f32 = 2.0 / 255.0;

/// Upper local texture standard deviation bound for detail damping smoothstep.
const SIGMA_TEX_HI: f32 = 10.0 / 255.0;

/// Forward-backward confidence at which confidence weight saturates to 1.0.
const CONF_FULL_WEIGHT: f32 = 0.95;

/// Minimum high-confidence pixels in a tile required to apply fade compensation.
const FADE_MIN_PIXELS: u32 = 16;

/// Soft-threshold deadzone for tile brightness shift to preserve uniform flicker stabilization.
const FADE_DEADZONE: f32 = 1.0 / 255.0;

/// Maximum tile brightness shift compensated via history offset before alpha damping begins.
const FADE_MAX: f32 = 4.0 / 255.0;

/// Tile brightness shift at which alpha damping reaches zero.
const FADE_DAMP_END: f32 = 8.0 / 255.0;

/// Push constants for [nl4d_stabilise_iir].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StabiliseIirParams {
    /// Maximum recursive history weight in flat or static regions.
    pub alpha_max: f32,
    /// Minimum detail weight factor applied on moving fractional fine textures.
    pub detail_min_weight: f32,
    /// Per-pixel difference gate threshold in normalized `[0, 1]` units.
    pub tau_pix: f32,
    /// Minimum forward-backward confidence required for history blending.
    pub conf_floor: f32,
    /// Non-zero when `history` holds a valid previous stabilised frame.
    pub has_history: u32,
}

/// Maximum supported temporal radius in frames on each side of the centre frame.
const MAX_TEMPORAL_RADIUS: u32 = 8;

/// Maximum number of temporal neighbours (`2 * MAX_TEMPORAL_RADIUS`).
const MAX_NEIGHBOURS: usize = (2 * MAX_TEMPORAL_RADIUS) as usize;

/// Raised-sine overlap window `sin^2(pi * (u + 0.5) / 8.0)` for `u in 0..8`.
///
/// Opposite half-block pairs sum to 1.0: `WINDOW_WEIGHTS[u] + WINDOW_WEIGHTS[u + 4] == 1.0`.
const WINDOW_WEIGHTS: [f32; 8] = [
    0.038_060_234,
    0.308_658_27,
    0.691_341_7,
    0.961_939_75,
    0.961_939_75,
    0.691_341_7,
    0.308_658_27,
    0.038_060_234,
];

/// Push constants for [nl4d_stabilise_weights].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StabiliseWeightsParams {
    /// Ring slot of the centre frame in `frames`.
    pub centre_slot: u32,
    /// Per-sample MAD threshold above which a neighbour receives zero weight.
    pub th_mad: f32,
    /// Maximum total neighbour blend fraction in `[0.0, 1.0)`.
    pub max_blend: f32,
    /// Minimum motion confidence required for a neighbour to contribute.
    pub conf_floor: f32,
}

/// Push constants for [nl4d_stabilise_blend].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StabiliseBlendParams {
    /// Ring slot of the centre frame in `frames`.
    pub centre_slot: u32,
}

/// Samples channel `lane` of ring slot `slot` at sub-pixel coordinates `(fx, fy)` using bilinear
/// interpolation, clamping coordinates to `[0.0, (dim - 1) as f32]`.
#[expect(
    clippy::too_many_arguments,
    reason = "passes plane geometry and sample coordinates directly without wrapping"
)]
#[inline(always)]
fn sample_bilinear(
    frames: &[f32],
    slot: u32,
    width: u32,
    height: u32,
    channels: u32,
    lane: u32,
    fx: f32,
    fy: f32,
) -> f32 {
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let clamped_x = clamp_fast(fx, 0.0, max_x);
    let clamped_y = clamp_fast(fy, 0.0, max_y);
    let floor_x = ffloor(clamped_x);
    let floor_y = ffloor(clamped_y);
    let frac_x = clamped_x - floor_x;
    let frac_y = clamped_y - floor_y;
    let x0 = to_u32_fast(floor_x);
    let y0 = to_u32_fast(floor_y);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let slot_base = slot * height;
    let row0 = (slot_base + y0) * width;
    let row1 = (slot_base + y1) * width;
    let idx00 = (row0 + x0) * channels + lane;
    let idx10 = (row0 + x1) * channels + lane;
    let idx01 = (row1 + x0) * channels + lane;
    let idx11 = (row1 + x1) * channels + lane;
    let p00 = read_unchecked(frames, idx00);
    let p10 = read_unchecked(frames, idx10);
    let p01 = read_unchecked(frames, idx01);
    let p11 = read_unchecked(frames, idx11);

    let top_span = p10 - p00;
    let top = ffma(top_span, frac_x, p00);
    let bottom_span = p11 - p01;
    let bottom = ffma(bottom_span, frac_x, p01);
    let vertical_span = bottom - top;
    ffma(vertical_span, frac_y, top)
}

/// Computes normalized per-block, per-neighbour temporal stabilisation weights.
///
/// One thread runs per fine block `(bx, by)` with block origin `(bx * 4, by * 4)`. For each
/// neighbour `k` in `0..neighbours`, if `neighbour_slots[k] != u32::MAX` and
/// `confidence[k * conf_stride + block_idx] >= conf_floor`, it computes the 8x8 patch MAD over
/// `64 * channels` samples between the centre frame and the motion-compensated neighbour frame
/// sampled bilinearly at `(px + mv_x, py + mv_y)`. When `mad < th_mad`, the raw weight is
/// `((th_mad^2 - mad^2) / (th_mad^2 + mad^2)) * conf`. Total neighbour weight is capped at
/// `max_blend / (1.0 - max_blend)` and normalized by `1.0 / (1.0 + total_n)`.
///
/// Output layout: `block_weights[k * (blocks_x * blocks_y) + block_idx]`.
#[spirv(compute(threads(8, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn nl4d_stabilise_weights(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &StabiliseWeightsParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] blocks_x: u32,
    #[spirv(spec_constant(id = 4))] blocks_y: u32,
    #[spirv(spec_constant(id = 5))] neighbours: u32,
    #[spirv(spec_constant(id = 6))] mv_stride: u32,
    #[spirv(spec_constant(id = 7))] conf_stride: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frames: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] subpixel_mv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] confidence: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] neighbour_slots: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] block_weights: &mut [f32],
) {
    let bx = global_id.x;
    let by = global_id.y;
    if (bx >= blocks_x) | (by >= blocks_y) {
        return;
    }

    let block_idx = by * blocks_x + bx;
    let blocks = blocks_x * blocks_y;
    let origin_x = bx * STEP;
    let origin_y = by * STEP;
    let last_x = width - 1;
    let last_y = height - 1;
    let th_mad = params.th_mad;
    let th_sq = th_mad * th_mad;
    let inv_samples = 1.0 / (BLOCK * BLOCK * channels) as f32;
    let centre_base = params.centre_slot * height;

    let mut raw_weights = [0.0_f32; MAX_NEIGHBOURS];
    let mut total_n = 0.0_f32;

    if neighbours > 0 {
        let mut k = 0_u32;
        loop {
            let slot = read_unchecked(neighbour_slots, k);
            let conf = read_unchecked(confidence, k * conf_stride + block_idx);
            let mut weight = 0.0_f32;

            if (slot != u32::MAX) & (conf >= params.conf_floor) {
                let mv_idx = k * mv_stride + block_idx * 2;
                let mv_x = read_unchecked(subpixel_mv, mv_idx);
                let mv_y = read_unchecked(subpixel_mv, mv_idx + 1);
                let mut sad = 0.0_f32;

                let mut dy = 0_u32;
                loop {
                    let py = (origin_y + dy).min(last_y);
                    let fy = py as f32 + mv_y;
                    let centre_row = (centre_base + py) * width;

                    let mut dx = 0_u32;
                    loop {
                        let px = (origin_x + dx).min(last_x);
                        let fx = px as f32 + mv_x;
                        let centre_pixel = (centre_row + px) * channels;

                        unroll!(LANE in 0..2 => {
                            if LANE < channels {
                                let c_val = read_unchecked(frames, centre_pixel + LANE);
                                let n_val = sample_bilinear(
                                    frames, slot, width, height, channels, LANE, fx, fy,
                                );
                                let diff = c_val - n_val;
                                let abs_diff = if diff < 0.0 { -diff } else { diff };
                                sad += abs_diff;
                            }
                        });

                        dx += 1;
                        if dx >= BLOCK {
                            break;
                        }
                    }

                    dy += 1;
                    if dy >= BLOCK {
                        break;
                    }
                }

                let mad = sad * inv_samples;
                if mad < th_mad {
                    let mad_sq = mad * mad;
                    let numerator = th_sq - mad_sq;
                    let denominator = th_sq + mad_sq;
                    let safe_denominator = fmax(denominator, f32::MIN_POSITIVE);
                    let ratio = numerator / safe_denominator;
                    weight = ratio * conf;
                }
            }

            write_unchecked(&mut raw_weights, k, weight);
            total_n += weight;

            k += 1;
            if k >= neighbours {
                break;
            }
        }
    }

    let one_minus_max = fmax(1.0 - params.max_blend, f32::MIN_POSITIVE);
    let cap = params.max_blend / one_minus_max;
    let scale = if total_n > cap {
        let safe_total = fmax(total_n, f32::MIN_POSITIVE);
        params.max_blend / safe_total
    } else {
        1.0 / (1.0 + total_n)
    };

    if neighbours > 0 {
        let mut k = 0_u32;
        loop {
            let raw = read_unchecked(&raw_weights, k);
            let normalized = raw * scale;
            write_unchecked(block_weights, k * blocks + block_idx, normalized);

            k += 1;
            if k >= neighbours {
                break;
            }
        }
    }
}

/// Blends the centre frame with motion-compensated neighbour frames using overlapped raised-sine
/// block windows.
///
/// One thread runs per pixel `(px, py)` and evaluates up to 4 covering fine blocks `(bx, by)`,
/// where block `(bx, by)` covers `[bx * 4, bx * 4 + 8) x [by * 4, by * 4 + 8)`. Each covering
/// block reads its normalized neighbour weights from
/// `block_weights[k * (blocks_x * blocks_y) + block_idx]`, accumulates
/// `win_b * (w_centre * centre + sum_k w_k * sample_bilinear(...))`, and divides by `sum(win_b)`.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn nl4d_stabilise_blend(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &StabiliseBlendParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] blocks_x: u32,
    #[spirv(spec_constant(id = 4))] blocks_y: u32,
    #[spirv(spec_constant(id = 5))] neighbours: u32,
    #[spirv(spec_constant(id = 6))] mv_stride: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frames: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] subpixel_mv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] neighbour_slots: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] block_weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    let px = global_id.x;
    let py = global_id.y;
    if (px >= width) | (py >= height) {
        return;
    }

    let blocks = blocks_x * blocks_y;
    let last_bx = blocks_x - 1;
    let last_by = blocks_y - 1;
    let bx1 = (px / STEP).min(last_bx);
    let bx0 = if px >= STEP {
        ((px - STEP) / STEP).min(last_bx)
    } else {
        0
    };
    let by1 = (py / STEP).min(last_by);
    let by0 = if py >= STEP {
        ((py - STEP) / STEP).min(last_by)
    } else {
        0
    };

    let centre_pixel = ((params.centre_slot * height + py) * width + px) * channels;
    let mut centre_val = [0.0_f32; 2];
    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let sample = read_unchecked(frames, centre_pixel + LANE);
            write_unchecked(&mut centre_val, LANE, sample);
        }
    });

    let mut acc = [0.0_f32; 2];
    let mut win_sum = 0.0_f32;
    let mut total_weight = 0.0_f32;
    let fx_base = px as f32;
    let fy_base = py as f32;

    let mut by = by0;
    loop {
        let uy = (py - by * STEP).min(BLOCK - 1);
        let wy = read_unchecked(&WINDOW_WEIGHTS, uy);

        let mut bx = bx0;
        loop {
            let ux = (px - bx * STEP).min(BLOCK - 1);
            let wx = read_unchecked(&WINDOW_WEIGHTS, ux);
            let win = wx * wy;
            let block_idx = by * blocks_x + bx;

            let mut block_sum = [0.0_f32; 2];
            let mut weight_sum = 0.0_f32;

            if neighbours > 0 {
                let mut k = 0_u32;
                loop {
                    let w = read_unchecked(block_weights, k * blocks + block_idx);
                    if w > 0.0 {
                        let slot = read_unchecked(neighbour_slots, k);
                        let mv_idx = k * mv_stride + block_idx * 2;
                        let mv_x = read_unchecked(subpixel_mv, mv_idx);
                        let mv_y = read_unchecked(subpixel_mv, mv_idx + 1);
                        let sx = fx_base + mv_x;
                        let sy = fy_base + mv_y;
                        weight_sum += w;

                        unroll!(LANE in 0..2 => {
                            if LANE < channels {
                                let sample = sample_bilinear(
                                    frames, slot, width, height, channels, LANE, sx, sy,
                                );
                                let cur = read_unchecked(&block_sum, LANE);
                                let updated = ffma(w, sample, cur);
                                write_unchecked(&mut block_sum, LANE, updated);
                            }
                        });
                    }

                    k += 1;
                    if k >= neighbours {
                        break;
                    }
                }
            }

            total_weight += weight_sum;
            let w_centre = fmax(1.0 - weight_sum, 0.0);
            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let c = read_unchecked(&centre_val, LANE);
                    let b = read_unchecked(&block_sum, LANE);
                    let blended = ffma(w_centre, c, b);
                    let cur = read_unchecked(&acc, LANE);
                    let updated = ffma(win, blended, cur);
                    write_unchecked(&mut acc, LANE, updated);
                }
            });
            win_sum += win;

            if bx >= bx1 {
                break;
            }
            bx += 1;
        }

        if by >= by1 {
            break;
        }
        by += 1;
    }

    let inv_win = 1.0 / win_sum;
    let out_pixel = (py * width + px) * channels;
    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let val = if total_weight > 0.0 {
                read_unchecked(&acc, LANE) * inv_win
            } else {
                read_unchecked(&centre_val, LANE)
            };
            write_unchecked(output, out_pixel + LANE, val);
        }
    });
}

#[inline(always)]
fn fabs(value: f32) -> f32 {
    if value < 0.0 { -value } else { value }
}

#[inline(always)]
fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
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

#[inline(always)]
fn sample_bilinear_plane(
    plane: &[f32],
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
    let p00 = read_unchecked(plane, (row0 + x0) * channels + lane);
    let p10 = read_unchecked(plane, (row0 + x1) * channels + lane);
    let p01 = read_unchecked(plane, (row1 + x0) * channels + lane);
    let p11 = read_unchecked(plane, (row1 + x1) * channels + lane);

    let top = ffma(p10 - p00, frac_x, p00);
    let bottom = ffma(p11 - p01, frac_x, p01);
    ffma(bottom - top, frac_y, top)
}

#[inline(always)]
fn sample_catmull_rom_plane(
    plane: &[f32],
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
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y - 1.0,
    );
    let tap1 = sample_bilinear_plane(
        plane,
        width,
        height,
        channels,
        lane,
        base_x - 1.0,
        base_y + off12_y,
    );
    let tap2 = sample_bilinear_plane(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y + off12_y,
    );
    let tap3 = sample_bilinear_plane(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + 2.0,
        base_y + off12_y,
    );
    let tap4 = sample_bilinear_plane(
        plane,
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
    let p00 = read_unchecked(plane, (row0 + x0) * channels + lane);
    let p10 = read_unchecked(plane, (row0 + x1) * channels + lane);
    let p01 = read_unchecked(plane, (row1 + x0) * channels + lane);
    let p11 = read_unchecked(plane, (row1 + x1) * channels + lane);

    let lo = fmin(fmin(p00, p10), fmin(p01, p11));
    let hi = fmax(fmax(p00, p10), fmax(p01, p11));
    let anti_ring = clamp_fast(bicubic, lo, hi);
    clamp_fast(anti_ring, 0.0, 1.0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "passes shared tile and source plane coordinates directly"
)]
#[inline(always)]
fn load_tile_texel(
    denoised: &[f32],
    denoised_tile: &mut [f32; (IIR_SHARED_TEXELS * 2) as usize],
    tile_idx: u32,
    wg_origin_x: i32,
    wg_origin_y: i32,
    width: u32,
    height: u32,
    channels: u32,
) {
    let tile_y = tile_idx / IIR_SHARED_SIDE;
    let tile_x = tile_idx - tile_y * IIR_SHARED_SIDE;
    let clamped_x = sclamp(wg_origin_x + tile_x as i32, 0, width as i32 - 1) as u32;
    let clamped_y = sclamp(wg_origin_y + tile_y as i32, 0, height as i32 - 1) as u32;
    let src_pixel = (clamped_y * width + clamped_x) * channels;
    let dst_tile = tile_idx * 2;

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let sample = read_unchecked(denoised, src_pixel + LANE);
            write_unchecked(denoised_tile, dst_tile + LANE, sample);
        }
    });
}

/// Runs single-pass 1-step recursive (IIR) detail-preserving temporal stabilisation.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, workgroup shared buffer, builtin, or spec constant"
)]
pub fn nl4d_stabilise_iir(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(push_constant)] params: &StabiliseIirParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] blocks_x: u32,
    #[spirv(spec_constant(id = 4))] blocks_y: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] denoised: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] history: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] backward_flow: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] confidence: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pair_flags: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] denoised_tile: &mut [f32; (IIR_SHARED_TEXELS * 2) as usize],
    #[spirv(workgroup)] fade_diff_sum: &mut [f32; (IIR_THREADS * 2) as usize],
    #[spirv(workgroup)] fade_count: &mut [u32; IIR_THREADS as usize],
) {
    let px = global_id.x;
    let py = global_id.y;
    let in_frame = (px < width) & (py < height);

    let flags = read_unchecked(pair_flags, 0);
    let cut_reset = (params.has_history == 0) | ((flags & PAIR_FLAG_CUT) != 0);
    if cut_reset {
        if in_frame {
            let pixel = (py * width + px) * channels;
            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let sample = read_unchecked(denoised, pixel + LANE);
                    write_unchecked(output, pixel + LANE, sample);
                }
            });
        }
        return;
    }

    let tid = local_id.y * IIR_TILE + local_id.x;
    let wg_origin_x = (group_id.x * IIR_TILE) as i32 - 1;
    let wg_origin_y = (group_id.y * IIR_TILE) as i32 - 1;

    load_tile_texel(
        denoised,
        denoised_tile,
        tid,
        wg_origin_x,
        wg_origin_y,
        width,
        height,
        channels,
    );
    let second_idx = tid + IIR_THREADS;
    if second_idx < IIR_SHARED_TEXELS {
        load_tile_texel(
            denoised,
            denoised_tile,
            second_idx,
            wg_origin_x,
            wg_origin_y,
            width,
            height,
            channels,
        );
    }
    sync_cube();

    let is_repeat = (flags & PAIR_FLAG_REPEAT) != 0;
    let mut current_val = [0.0_f32; 2];
    let mut h_raw = [0.0_f32; 2];
    let mut mean_val = [0.0_f32; 2];
    let mut sigma_val = [0.0_f32; 2];
    let mut conf = 0.0_f32;
    let mut f_frac = 0.0_f32;
    let mut in_bounds_warp = false;

    if in_frame {
        let center_tile_idx = ((local_id.y + 1) * IIR_SHARED_SIDE + (local_id.x + 1)) * 2;
        unroll!(LANE in 0..2 => {
            if LANE < channels {
                let sample = read_unchecked(denoised_tile, center_tile_idx + LANE);
                write_unchecked(&mut current_val, LANE, sample);
            }
        });

        let (mv_x, mv_y, sampled_conf) = if is_repeat {
            (0.0_f32, 0.0_f32, 1.0_f32)
        } else {
            let max_bx = (blocks_x - 1) as f32;
            let max_by = (blocks_y - 1) as f32;
            let gx = clamp_fast((px as f32 - 1.5) * 0.25, 0.0, max_bx);
            let gy = clamp_fast((py as f32 - 1.5) * 0.25, 0.0, max_by);
            let bx0 = to_u32_fast(ffloor(gx));
            let by0 = to_u32_fast(ffloor(gy));
            let bx1 = (bx0 + 1).min(blocks_x - 1);
            let by1 = (by0 + 1).min(blocks_y - 1);
            let wx = gx - bx0 as f32;
            let wy = gy - by0 as f32;

            let idx00 = by0 * blocks_x + bx0;
            let idx10 = by0 * blocks_x + bx1;
            let idx01 = by1 * blocks_x + bx0;
            let idx11 = by1 * blocks_x + bx1;

            let vx00 = read_unchecked(backward_flow, idx00 * 2);
            let vy00 = read_unchecked(backward_flow, idx00 * 2 + 1);
            let vx10 = read_unchecked(backward_flow, idx10 * 2);
            let vy10 = read_unchecked(backward_flow, idx10 * 2 + 1);
            let vx01 = read_unchecked(backward_flow, idx01 * 2);
            let vy01 = read_unchecked(backward_flow, idx01 * 2 + 1);
            let vx11 = read_unchecked(backward_flow, idx11 * 2);
            let vy11 = read_unchecked(backward_flow, idx11 * 2 + 1);

            let min_vx = fmin(fmin(vx00, vx10), fmin(vx01, vx11));
            let max_vx = fmax(fmax(vx00, vx10), fmax(vx01, vx11));
            let min_vy = fmin(fmin(vy00, vy10), fmin(vy01, vy11));
            let max_vy = fmax(fmax(vy00, vy10), fmax(vy01, vy11));
            let span_x = max_vx - min_vx;
            let span_y = max_vy - min_vy;

            if (span_x > MV_DISCONTINUITY_THRESH) | (span_y > MV_DISCONTINUITY_THRESH) {
                let nbx = (px >> 2).min(blocks_x - 1);
                let nby = (py >> 2).min(blocks_y - 1);
                let nb_idx = nby * blocks_x + nbx;
                let near_vx = read_unchecked(backward_flow, nb_idx * 2);
                let near_vy = read_unchecked(backward_flow, nb_idx * 2 + 1);
                let near_conf = read_unchecked(confidence, nb_idx);
                (near_vx, near_vy, near_conf)
            } else {
                let top_x = ffma(vx10 - vx00, wx, vx00);
                let bot_x = ffma(vx11 - vx01, wx, vx01);
                let interp_vx = ffma(bot_x - top_x, wy, top_x);
                let top_y = ffma(vy10 - vy00, wx, vy00);
                let bot_y = ffma(vy11 - vy01, wx, vy01);
                let interp_vy = ffma(bot_y - top_y, wy, top_y);
                let c00 = read_unchecked(confidence, idx00);
                let c10 = read_unchecked(confidence, idx10);
                let c01 = read_unchecked(confidence, idx01);
                let c11 = read_unchecked(confidence, idx11);
                let min_conf = fmin(fmin(c00, c10), fmin(c01, c11));
                (interp_vx, interp_vy, min_conf)
            }
        };

        conf = sampled_conf;
        let sx = px as f32 + mv_x;
        let sy = py as f32 + mv_y;
        in_bounds_warp = (sx >= -0.5)
            & (sx <= (width - 1) as f32 + 0.5)
            & (sy >= -0.5)
            & (sy <= (height - 1) as f32 + 0.5);

        let rx = fround(sx);
        let ry = fround(sy);
        let frac_x = fabs(sx - rx);
        let frac_y = fabs(sy - ry);
        f_frac = fmax(frac_x, frac_y);

        let use_fast_path = (frac_x < FRAC_FAST_PATH) & (frac_y < FRAC_FAST_PATH);
        let fast_x = to_u32_fast(clamp_fast(rx, 0.0, (width - 1) as f32));
        let fast_y = to_u32_fast(clamp_fast(ry, 0.0, (height - 1) as f32));
        let fast_pixel = (fast_y * width + fast_x) * channels;

        unroll!(LANE in 0..2 => {
            if LANE < channels {
                let warped = if use_fast_path {
                    read_unchecked(history, fast_pixel + LANE)
                } else {
                    sample_catmull_rom_plane(history, width, height, channels, LANE, sx, sy)
                };
                write_unchecked(&mut h_raw, LANE, warped);

                let mut sum = 0.0_f32;
                unroll!(DY in 0..3 => {
                    let row_base = (local_id.y + DY) * IIR_SHARED_SIDE + local_id.x;
                    unroll!(DX in 0..3 => {
                        let tile_pos = (row_base + DX) * 2 + LANE;
                        sum += read_unchecked(denoised_tile, tile_pos);
                    });
                });
                let mean = sum * (1.0 / 9.0);

                let mut var_sum = 0.0_f32;
                unroll!(DY in 0..3 => {
                    let row_base = (local_id.y + DY) * IIR_SHARED_SIDE + local_id.x;
                    unroll!(DX in 0..3 => {
                        let tile_pos = (row_base + DX) * 2 + LANE;
                        let diff = read_unchecked(denoised_tile, tile_pos) - mean;
                        var_sum = ffma(diff, diff, var_sum);
                    });
                });
                let sigma = fsqrt(fmax(var_sum * (1.0 / 9.0), 0.0));
                write_unchecked(&mut mean_val, LANE, mean);
                write_unchecked(&mut sigma_val, LANE, sigma);
            }
        });
    }

    let valid_fade = in_frame & in_bounds_warp & (conf >= params.conf_floor);
    write_unchecked(fade_count, tid, if valid_fade { 1 } else { 0 });
    unroll!(LANE in 0..2 => {
        let diff = if valid_fade & (LANE < channels) {
            read_unchecked(&current_val, LANE) - read_unchecked(&h_raw, LANE)
        } else {
            0.0
        };
        write_unchecked(fade_diff_sum, tid * 2 + LANE, diff);
    });
    sync_cube();

    let mut stride = IIR_THREADS >> 1;
    loop {
        if tid < stride {
            let other = tid + stride;
            let count_sum = read_unchecked(fade_count, tid) + read_unchecked(fade_count, other);
            write_unchecked(fade_count, tid, count_sum);

            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let sum_a = read_unchecked(fade_diff_sum, tid * 2 + LANE);
                    let sum_b = read_unchecked(fade_diff_sum, other * 2 + LANE);
                    write_unchecked(fade_diff_sum, tid * 2 + LANE, sum_a + sum_b);
                }
            });
        }
        sync_cube();
        if stride <= 1 {
            break;
        }
        stride >>= 1;
    }

    if !in_frame {
        return;
    }

    let total_fade_count = read_unchecked(fade_count, 0);
    let mut h_clamped = [0.0_f32; 2];
    let mut w_fade = 1.0_f32;
    let mut d_eff = 0.0_f32;
    let mut sigma_max = 0.0_f32;

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let delta_mu = if total_fade_count >= FADE_MIN_PIXELS {
                read_unchecked(fade_diff_sum, LANE) / total_fade_count as f32
            } else {
                0.0
            };
            let abs_delta = fabs(delta_mu);
            let (fade_shift, w_fade_lane) = if abs_delta < FADE_MAX {
                let excess = fmax(abs_delta - FADE_DEADZONE, 0.0);
                let shift = if delta_mu >= 0.0 { excess } else { -excess };
                (shift, 1.0_f32)
            } else {
                let ratio = (FADE_DAMP_END - abs_delta) / (FADE_DAMP_END - FADE_MAX);
                (0.0_f32, clamp_fast(ratio, 0.0, 1.0))
            };
            w_fade = fmin(w_fade, w_fade_lane);

            let current = read_unchecked(&current_val, LANE);
            let shifted = clamp_fast(read_unchecked(&h_raw, LANE) + fade_shift, 0.0, 1.0);
            d_eff = fmax(d_eff, fabs(shifted - current));

            let sigma = read_unchecked(&sigma_val, LANE);
            sigma_max = fmax(sigma_max, sigma);
            let sigma_eff = fmax(sigma, SIGMA_FLOOR);
            let mean = read_unchecked(&mean_val, LANE);
            let half_width = GAMMA_CLIP * sigma_eff;
            let clamped = clamp_fast(shifted, mean - half_width, mean + half_width);
            write_unchecked(&mut h_clamped, LANE, clamped);
        }
    });

    let w_pixel = if d_eff < params.tau_pix {
        let tau_sq = params.tau_pix * params.tau_pix;
        let diff_sq = d_eff * d_eff;
        let denom = fmax(tau_sq + diff_sq, f32::MIN_POSITIVE);
        (tau_sq - diff_sq) / denom
    } else {
        0.0
    };

    let w_conf = if in_bounds_warp & (conf > params.conf_floor) {
        let span = fmax(CONF_FULL_WEIGHT - params.conf_floor, 0.05);
        clamp_fast((conf - params.conf_floor) / span, 0.0, 1.0)
    } else {
        0.0
    };

    let frac_factor = smoothstep(FRAC_FAST_PATH, FRAC_DAMP_HI, f_frac);
    let tex_factor = smoothstep(SIGMA_TEX_LO, SIGMA_TEX_HI, sigma_max);
    let w_detail = 1.0 - (1.0 - params.detail_min_weight) * frac_factor * tex_factor;
    let alpha = params.alpha_max * w_conf * w_pixel * w_detail * w_fade;

    let out_pixel = (py * width + px) * channels;
    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let current = read_unchecked(&current_val, LANE);
            let out_val = if alpha > 0.0 {
                let target = read_unchecked(&h_clamped, LANE);
                ffma(alpha, target - current, current)
            } else {
                current
            };
            write_unchecked(output, out_pixel + LANE, out_val);
        }
    });
}
