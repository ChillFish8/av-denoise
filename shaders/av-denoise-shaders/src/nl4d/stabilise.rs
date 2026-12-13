use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{clamp_fast, ffloor, ffma, fmax, read_unchecked, to_u32_fast, unroll, write_unchecked};

/// The side of one fine block in pixels.
const BLOCK: u32 = 8;

/// Pixels between neighbouring fine blocks along each axis (half-block overlap).
const STEP: u32 = 4;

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
