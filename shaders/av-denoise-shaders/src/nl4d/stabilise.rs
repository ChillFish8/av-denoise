use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    fmax,
    fmin,
    fround,
    read_unchecked,
    sclamp,
    to_i32_fast,
    unroll,
    write_unchecked,
};
use crate::shared::ic::{reduce_sum_64_x1, reduce_sum_64_x2, IC_RED_LEN};

/// Side of one overlapping MDegrain block in pixels.
pub(super) const BLOCK: u32 = 8;

/// Pixels between neighbouring blocks along each axis (half-block overlap, matching FlowPass L1).
pub(super) const STEP: u32 = 4;

/// Offset from L1 cell origin `(bx * 4, by * 4)` to concentric 8x8 block origin `(bx * 4 - 2, by * 4 - 2)`.
pub(super) const HALF_MARGIN: i32 = 2;

/// Maximum supported neighbour count (`2 * MAX_TEMPORAL_RADIUS`).
pub(super) const MAX_NEIGHBOURS: usize = 16;
const _: () = assert!(MAX_NEIGHBOURS <= 16);

const WEIGHTS_SHARED_WORDS: usize = IC_RED_LEN + MAX_NEIGHBOURS;
const WEIGHTS_SHARED_BYTES: usize = WEIGHTS_SHARED_WORDS * core::mem::size_of::<u32>();
const _: () = assert!(WEIGHTS_SHARED_BYTES <= 16_384);

/// Sub-pixel fractional threshold below which warping uses an exact 1-tap load.
const FRAC_FAST_PATH: f32 = 0.05;

/// Hard occlusion and cut cutoff matching `FlowPass`.
pub(super) const CONF_HARD_OCCLUSION: f32 = -0.99;

/// Motion-vector magnitude threshold below which a vector is already treated as exact `(0, 0)`.
const ZERO_MV_EPS: f32 = 1.0e-4;

/// Fraction of `th_mad` by which `(0, 0)` may trail a non-zero MV and still win on denoised frames.
const ZERO_MV_MAD_MARGIN_FRAC: f32 = 0.15;

/// Raised-sine `sin^2(pi * (u + 0.5) / 8)` 1D window with exact partition of unity.
pub(super) const RAISED_SINE_8: [f32; 8] = [
    0.038_060_233,
    0.308_658_27,
    0.691_341_7,
    0.961_939_75,
    0.961_939_75,
    0.691_341_7,
    0.308_658_27,
    0.038_060_233,
];

/// Push constants for [nl4d_stabilise_weights].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StabiliseWeightsParams {
    /// Ring slot of the centre frame in `frames`.
    pub centre_slot: u32,
    /// Block MAD error gate threshold (`thSAD / 16320.0`) in normalized `0.0..=1.0` units.
    pub th_mad: f32,
    /// Maximum total neighbour blend fraction in `0.0..1.0`.
    pub max_blend: f32,
    /// Up to 16 neighbour ring slot indices packed as `u8` (`0xFF` encodes inactive `u32::MAX`).
    pub neighbour_slots_packed: [u32; 4],
}

/// Push constants for [nl4d_stabilise_blend].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StabiliseBlendParams {
    /// Ring slot of the centre frame in `frames`.
    pub centre_slot: u32,
    /// Up to 16 neighbour ring slot indices packed as `u8` (`0xFF` encodes inactive `u32::MAX`).
    pub neighbour_slots_packed: [u32; 4],
}

/// Decodes neighbour ring slot `nb_k` from four `u8`-packed `u32` push-constant words.
#[inline(always)]
pub(super) fn unpack_neighbour_slot(packed: &[u32; 4], nb_k: u32) -> u32 {
    let word = read_unchecked(packed, nb_k >> 2);
    let byte = (word >> ((nb_k & 3) * 8)) & 0xFF;
    if byte == 0xFF { u32::MAX } else { byte }
}

#[inline(always)]
fn fabs(value: f32) -> f32 {
    if value < 0.0 {
        -value
    } else {
        value
    }
}

#[inline(always)]
fn catmull_rom_weights(frac: f32) -> (f32, f32, f32, f32) {
    let frac_sq = frac * frac;
    let frac_cu = frac_sq * frac;
    let w0 = -0.5 * frac_cu + frac_sq - 0.5 * frac;
    let w1 = 1.5 * frac_cu - 2.5 * frac_sq + 1.0;
    let w2 = -1.5 * frac_cu + 2.0 * frac_sq + 0.5 * frac;
    let w3 = 0.5 * frac_cu - 0.5 * frac_sq;
    (w0, w1, w2, w3)
}

#[expect(
    clippy::too_many_arguments,
    reason = "samples one channel of a ring-buffered plane with exact 16-tap Catmull-Rom"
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
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let rx = fround(coord_x);
    let ry = fround(coord_y);

    if (fabs(coord_x - rx) < FRAC_FAST_PATH) & (fabs(coord_y - ry) < FRAC_FAST_PATH) {
        let fast_x = sclamp(to_i32_fast(rx), 0, max_x) as u32;
        let fast_y = sclamp(to_i32_fast(ry), 0, max_y) as u32;
        return read_unchecked(plane, plane_base + (fast_y * width + fast_x) * channels + lane);
    }

    let bx = to_i32_fast(ffloor(coord_x));
    let by = to_i32_fast(ffloor(coord_y));
    let fx = coord_x - bx as f32;
    let fy = coord_y - by as f32;

    let (wx0, wx1, wx2, wx3) = catmull_rom_weights(fx);
    let (wy0, wy1, wy2, wy3) = catmull_rom_weights(fy);

    let x0 = sclamp(bx - 1, 0, max_x) as u32;
    let x1 = sclamp(bx, 0, max_x) as u32;
    let x2 = sclamp(bx + 1, 0, max_x) as u32;
    let x3 = sclamp(bx + 2, 0, max_x) as u32;

    let y0 = sclamp(by - 1, 0, max_y) as u32 * width;
    let y1 = sclamp(by, 0, max_y) as u32 * width;
    let y2 = sclamp(by + 1, 0, max_y) as u32 * width;
    let y3 = sclamp(by + 2, 0, max_y) as u32 * width;

    let p00 = read_unchecked(plane, plane_base + (y0 + x0) * channels + lane);
    let p01 = read_unchecked(plane, plane_base + (y0 + x1) * channels + lane);
    let p02 = read_unchecked(plane, plane_base + (y0 + x2) * channels + lane);
    let p03 = read_unchecked(plane, plane_base + (y0 + x3) * channels + lane);
    let r0 = ffma(wx3, p03, ffma(wx2, p02, ffma(wx1, p01, wx0 * p00)));

    let p10 = read_unchecked(plane, plane_base + (y1 + x0) * channels + lane);
    let p11 = read_unchecked(plane, plane_base + (y1 + x1) * channels + lane);
    let p12 = read_unchecked(plane, plane_base + (y1 + x2) * channels + lane);
    let p13 = read_unchecked(plane, plane_base + (y1 + x3) * channels + lane);
    let r1 = ffma(wx3, p13, ffma(wx2, p12, ffma(wx1, p11, wx0 * p10)));

    let p20 = read_unchecked(plane, plane_base + (y2 + x0) * channels + lane);
    let p21 = read_unchecked(plane, plane_base + (y2 + x1) * channels + lane);
    let p22 = read_unchecked(plane, plane_base + (y2 + x2) * channels + lane);
    let p23 = read_unchecked(plane, plane_base + (y2 + x3) * channels + lane);
    let r2 = ffma(wx3, p23, ffma(wx2, p22, ffma(wx1, p21, wx0 * p20)));

    let p30 = read_unchecked(plane, plane_base + (y3 + x0) * channels + lane);
    let p31 = read_unchecked(plane, plane_base + (y3 + x1) * channels + lane);
    let p32 = read_unchecked(plane, plane_base + (y3 + x2) * channels + lane);
    let p33 = read_unchecked(plane, plane_base + (y3 + x3) * channels + lane);
    let r3 = ffma(wx3, p33, ffma(wx2, p32, ffma(wx1, p31, wx0 * p30)));

    let bicubic = ffma(wy3, r3, ffma(wy2, r2, ffma(wy1, r1, wy0 * r0)));
    let lo = fmin(fmin(p11, p12), fmin(p21, p22));
    let hi = fmax(fmax(p11, p12), fmax(p21, p22));
    let anti_ring = clamp_fast(bicubic, lo, hi);

    clamp_fast(anti_ring, 0.0, 1.0)
}

#[inline(always)]
pub(super) fn is_center_in_bounds(
    center_x: f32,
    center_y: f32,
    vx: f32,
    vy: f32,
    width: u32,
    height: u32,
) -> bool {
    let wx = center_x + vx;
    let wy = center_y + vy;
    (wx >= -0.5) & (wx <= (width - 1) as f32 + 0.5) & (wy >= -0.5) & (wy <= (height - 1) as f32 + 0.5)
}

/// Computes normalized L1-MAD MDegrain block weights using `FlowPass` sub-pixel vectors directly.
#[spirv(compute(threads(8, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, workgroup shared buffer, builtin, or spec constant"
)]
pub fn nl4d_stabilise_weights(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] group_id: UVec3,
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] block_weights: &mut [f32],
    #[spirv(workgroup)] red_buf: &mut [f32; IC_RED_LEN],
    #[spirv(workgroup)] raw_w_buf: &mut [f32; MAX_NEIGHBOURS],
) {
    let bx = group_id.x;
    let by = group_id.y;
    if (bx >= blocks_x) | (by >= blocks_y) | (neighbours == 0) {
        return;
    }

    let u = local_id.x;
    let v = local_id.y;
    let tid = v * BLOCK + u;
    let block_idx = by * blocks_x + bx;

    let mut has_active = false;
    let mut scan_k = 0_u32;
    while scan_k < neighbours {
        if unpack_neighbour_slot(&params.neighbour_slots_packed, scan_k) != u32::MAX {
            has_active = true;
        }
        scan_k += 1;
    }

    if !has_active {
        if tid == 0 {
            let mut k = 0_u32;
            while k < neighbours {
                write_unchecked(block_weights, k * conf_stride + block_idx, 0.0);
                k += 1;
            }
        }

        return;
    }

    let frame_elems = width * height * channels;
    let centre_base = params.centre_slot * frame_elems;
    let origin_x = (bx * STEP) as i32 - HALF_MARGIN;
    let origin_y = (by * STEP) as i32 - HALF_MARGIN;

    let px = origin_x + u as i32;
    let py = origin_y + v as i32;
    let in_frame = (px >= 0) & (px < width as i32) & (py >= 0) & (py < height as i32);

    let valid_count = reduce_sum_64_x1(tid, if in_frame { 1.0 } else { 0.0 }, red_buf);
    let inv_valid = 1.0 / valid_count;

    let mut t_raw = [0.0_f32; 2];
    if in_frame {
        let centre_pixel = centre_base + (py as u32 * width + px as u32) * channels;
        unroll!(LANE in 0..2 => {
            if LANE < channels {
                let sample = read_unchecked(frames, centre_pixel + LANE);
                write_unchecked(&mut t_raw, LANE, sample);
            }
        });
    }

    let cell_x0 = (bx * STEP) as f32;
    let cell_x1 = ((bx * STEP + (STEP - 1)).min(width - 1)) as f32;
    let center_x = 0.5 * (cell_x0 + cell_x1);

    let cell_y0 = (by * STEP) as f32;
    let cell_y1 = ((by * STEP + (STEP - 1)).min(height - 1)) as f32;
    let center_y = 0.5 * (cell_y0 + cell_y1);

    let th_sq = params.th_mad * params.th_mad;
    let mut total_n = 0.0_f32;
    let mut nb_k = 0_u32;

    while nb_k < neighbours {
        let slot = unpack_neighbour_slot(&params.neighbour_slots_packed, nb_k);
        if slot == u32::MAX {
            if tid == 0 {
                write_unchecked(raw_w_buf, nb_k, 0.0);
            }
            nb_k += 1;
            continue;
        }

        let mv_in = nb_k * mv_stride + block_idx * 2;
        let vx0 = read_unchecked(subpixel_mv, mv_in);
        let vy0 = read_unchecked(subpixel_mv, mv_in + 1);
        let conf = read_unchecked(confidence, nb_k * conf_stride + block_idx);

        let seed_in_bounds = is_center_in_bounds(center_x, center_y, vx0, vy0, width, height);
        let seed_valid = (conf > CONF_HARD_OCCLUSION) & seed_in_bounds;

        if !seed_valid {
            if tid == 0 {
                write_unchecked(raw_w_buf, nb_k, 0.0);
            }
            nb_k += 1;
            continue;
        }

        let plane_base = slot * frame_elems;
        let mut abs_diff = [0.0_f32; 2];
        let mut zero_abs_diff = [0.0_f32; 2];
        let nonzero_mv = (fabs(vx0) > ZERO_MV_EPS) | (fabs(vy0) > ZERO_MV_EPS);

        if in_frame {
            let sx = px as f32 + vx0;
            let sy = py as f32 + vy0;
            let zero_pixel = plane_base + (py as u32 * width + px as u32) * channels;

            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let centre_val = read_unchecked(&t_raw, LANE);
                    let sample = sample_catmull_rom_plane(
                        frames,
                        plane_base,
                        width,
                        height,
                        channels,
                        LANE,
                        sx,
                        sy,
                    );
                    write_unchecked(&mut abs_diff, LANE, fabs(sample - centre_val));

                    if nonzero_mv {
                        let zero_sample = read_unchecked(frames, zero_pixel + LANE);
                        write_unchecked(&mut zero_abs_diff, LANE, fabs(zero_sample - centre_val));
                    }
                }
            });
        }

        let (sum0, sum1) = reduce_sum_64_x2(
            tid,
            read_unchecked(&abs_diff, 0),
            read_unchecked(&abs_diff, 1),
            red_buf,
        );

        let (zsum0, zsum1) = if nonzero_mv {
            reduce_sum_64_x2(
                tid,
                read_unchecked(&zero_abs_diff, 0),
                read_unchecked(&zero_abs_diff, 1),
                red_buf,
            )
        } else {
            (0.0, 0.0)
        };

        if tid == 0 {
            let mad_mv = if channels > 1 {
                fmax(sum0 * inv_valid, sum1 * inv_valid)
            } else {
                sum0 * inv_valid
            };

            let mad_zero = if nonzero_mv {
                if channels > 1 {
                    fmax(zsum0 * inv_valid, zsum1 * inv_valid)
                } else {
                    zsum0 * inv_valid
                }
            } else {
                1.0e30
            };

            // On denoised frames, prefer exact (0, 0) over a wandering raw-frame MV whenever
            // (0, 0) matches within a small fraction of th_mad (prevents grain-chasing MVs from
            // scrambling static walls/skin without ghosting real motion).
            let zero_wins = nonzero_mv
                & (mad_zero < params.th_mad)
                & (mad_zero <= mad_mv + ZERO_MV_MAD_MARGIN_FRAC * params.th_mad);
            let mad = if zero_wins { mad_zero } else { mad_mv };
            let mad_sq = mad * mad;
            let raw_w = if mad < params.th_mad {
                (th_sq - mad_sq) / (th_sq + mad_sq)
            } else {
                0.0
            };

            write_unchecked(raw_w_buf, nb_k, if zero_wins { -raw_w } else { raw_w });
            total_n += raw_w;
        }

        nb_k += 1;
    }

    if tid == 0 {
        let cap_denom = fmax(1.0 - params.max_blend, 1.0e-6);
        let cap = params.max_blend / cap_denom;
        let scale = if total_n > cap { cap / total_n } else { 1.0 };
        let norm = if total_n > 0.0 {
            scale / (1.0 + total_n * scale)
        } else {
            0.0
        };

        let mut k = 0_u32;
        while k < neighbours {
            let weight = read_unchecked(raw_w_buf, k) * norm;
            write_unchecked(block_weights, k * conf_stride + block_idx, weight);
            k += 1;
        }
    }
}

/// Reconstructs stabilised pixels via raised-sine `8x8` overlap-add and 16-tap Catmull-Rom warping.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, builtin, push constant, or spec constant"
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
    #[spirv(spec_constant(id = 7))] conf_stride: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frames: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] subpixel_mv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] block_weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let px = global_id.x;
    let py = global_id.y;
    if (px >= width) | (py >= height) {
        return;
    }

    let frame_elems = width * height * channels;
    let centre_base = params.centre_slot * frame_elems;
    let out_pixel = (py * width + px) * channels;
    let mut current_val = [0.0_f32; 2];

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let sample = read_unchecked(frames, centre_base + out_pixel + LANE);
            write_unchecked(&mut current_val, LANE, sample);
        }
    });

    let mut has_active = false;
    let mut scan_k = 0_u32;
    while scan_k < neighbours {
        if unpack_neighbour_slot(&params.neighbour_slots_packed, scan_k) != u32::MAX {
            has_active = true;
        }
        scan_k += 1;
    }

    if !has_active {
        unroll!(LANE in 0..2 => {
            if LANE < channels {
                write_unchecked(output, out_pixel + LANE, read_unchecked(&current_val, LANE));
            }
        });

        return;
    }

    let bx_hi = ((px + HALF_MARGIN as u32) >> 2) as i32;
    let bx_lo = bx_hi - 1;
    let by_hi = ((py + HALF_MARGIN as u32) >> 2) as i32;
    let by_lo = by_hi - 1;

    let mut delta_acc = [0.0_f32; 2];
    let mut win_sum = 0.0_f32;
    let mut total_weight = 0.0_f32;

    unroll!(DY in 0..2 => {
        let by_i = by_lo + DY as i32;
        if (by_i >= 0) & (by_i < blocks_y as i32) {
            let by = by_i as u32;
            let v = (py as i32 - (by as i32 * STEP as i32 - HALF_MARGIN)) as u32;
            let wy = read_unchecked(&RAISED_SINE_8, v);

            unroll!(DX in 0..2 => {
                let bx_i = bx_lo + DX as i32;
                if (bx_i >= 0) & (bx_i < blocks_x as i32) {
                    let bx = bx_i as u32;
                    let u = (px as i32 - (bx as i32 * STEP as i32 - HALF_MARGIN)) as u32;
                    let spatial_w = read_unchecked(&RAISED_SINE_8, u) * wy;
                    win_sum += spatial_w;

                    let block_idx = by * blocks_x + bx;
                    let mut nb_k = 0_u32;

                    while nb_k < neighbours {
                        let slot = unpack_neighbour_slot(&params.neighbour_slots_packed, nb_k);
                        if slot != u32::MAX {
                            let raw_weight = read_unchecked(block_weights, nb_k * conf_stride + block_idx);
                            if raw_weight != 0.0 {
                                let use_zero = raw_weight < 0.0;
                                let weight = if use_zero { -raw_weight } else { raw_weight };
                                let plane_base = slot * frame_elems;
                                let sw = spatial_w * weight;
                                total_weight += sw;

                                if use_zero {
                                    unroll!(LANE in 0..2 => {
                                        if LANE < channels {
                                            let nb_sample = read_unchecked(frames, plane_base + out_pixel + LANE);
                                            let prev = read_unchecked(&delta_acc, LANE);
                                            let curr = read_unchecked(&current_val, LANE);
                                            write_unchecked(&mut delta_acc, LANE, ffma(sw, nb_sample - curr, prev));
                                        }
                                    });
                                } else {
                                    let mv_idx = nb_k * mv_stride + block_idx * 2;
                                    let mv_x = read_unchecked(subpixel_mv, mv_idx);
                                    let mv_y = read_unchecked(subpixel_mv, mv_idx + 1);
                                    let sx = px as f32 + mv_x;
                                    let sy = py as f32 + mv_y;

                                    unroll!(LANE in 0..2 => {
                                        if LANE < channels {
                                            let nb_sample = sample_catmull_rom_plane(
                                                frames,
                                                plane_base,
                                                width,
                                                height,
                                                channels,
                                                LANE,
                                                sx,
                                                sy,
                                            );
                                            let prev = read_unchecked(&delta_acc, LANE);
                                            let curr = read_unchecked(&current_val, LANE);
                                            write_unchecked(&mut delta_acc, LANE, ffma(sw, nb_sample - curr, prev));
                                        }
                                    });
                                }
                            }
                        }

                        nb_k += 1;
                    }
                }
            });
        }
    });

    let inv_win = 1.0 / win_sum;
    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let current = read_unchecked(&current_val, LANE);
            let out_val = if total_weight > 0.0 {
                ffma(read_unchecked(&delta_acc, LANE), inv_win, current)
            } else {
                current
            };
            write_unchecked(output, out_pixel + LANE, out_val);
        }
    });
}
