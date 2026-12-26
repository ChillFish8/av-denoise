use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{luma_perceptual, pack_chroma_u16x2, sample_sigma_median5, unpack_chroma_u16x2};
use crate::helpers::{
    clamp_fast,
    fexp,
    fmax,
    fmin,
    fsqrt,
    read_unchecked,
    sclamp,
    sync_cube,
    workgroup_atomic_add_u32,
    write_unchecked,
};
#[cfg(target_arch = "spirv")]
use crate::helpers::{flog, to_u32_fast};

/// Workgroup side for Stage 0 guide kernels.
const TILE: u32 = 16;

/// Bilateral halo radius for the 5x5 edge-preserving prefilter.
const HALO: u32 = 2;

/// Padded shared tile side (`16 + 2 * 2 = 20`).
const PADDED_SIDE: u32 = TILE + 2 * HALO;

/// Padded shared tile element count (`20 * 20 = 400`).
const PADDED_LEN: usize = (PADDED_SIDE * PADDED_SIDE) as usize;

/// Workgroup shared element count (`16 * 16 = 256`).
const TILE_LEN: usize = (TILE * TILE) as usize;

/// Number of log-spaced bins used for workgroup median noise estimation.
pub(super) const HIST_BINS: usize = 64;

/// Lower magnitude threshold mapped to exact zero bin `0`.
const HIST_MIN: f32 = 1.0e-4;

/// `ln(HIST_MIN)` for log-histogram binning.
const LOG_HIST_MIN: f32 = -9.210_34;

/// `ln(0.5 / 1e-4) = ln(5000)` spanning `1e-4..=0.5`.
const LOG_HIST_SPAN: f32 = 8.517_193;

/// Reciprocal of `LOG_HIST_SPAN`.
const INV_LOG_HIST_RANGE: f32 = 1.0 / LOG_HIST_SPAN;

/// Reciprocal of `2 * sigma_s^2` with `sigma_s = 1.5`.
const INV_TWO_SIGMA_S_SQ: f32 = 1.0 / (2.0 * 1.5 * 1.5);

/// Push constants for `flow_guide_prefilter`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct PrefilterPush {
    pub width: u32,
    pub height: u32,
    pub l1_width: u32,
    pub l1_height: u32,
    pub l1_offset: u32,
    pub sigma_offset: u32,
}

/// Push constants for `flow_guide_downsample`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct DownsamplePush {
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
    pub src_offset: u32,
    pub dst_offset: u32,
    pub has_chroma: u32,
}

/// Push constants for `flow_guide_chroma_l1`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct ChromaL1Push {
    pub l1_width: u32,
    pub l1_height: u32,
    pub l1_offset: u32,
    pub chroma_sigma_offset: u32,
    pub chroma_width: u32,
    pub chroma_height: u32,
    pub shift_x: u32,
    pub shift_y: u32,
    pub samples_per_word: u32,
    pub float_flag: u32,
    pub inv_max: f32,
    pub bias: f32,
}

/// Push constants for `flow_census`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct CensusPush {
    pub width: u32,
    pub height: u32,
    pub level_offset: u32,
    pub tau_min: f32,
    pub tau_scale: f32,
    pub sigma_stride: u32,
}

/// Maps a non-negative response magnitude into a 64-bin log-spaced histogram index (`0..64`).
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn bin_log_hist(value: f32) -> u32 {
    if value <= HIST_MIN {
        0
    } else {
        let norm = (flog(value) - LOG_HIST_MIN) * INV_LOG_HIST_RANGE;
        1 + to_u32_fast(clamp_fast(norm * 62.0, 0.0, 62.0))
    }
}

/// Walks a 64-bin log-histogram to decode the sub-bin interpolated value at 1-indexed `target_rank`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn decode_log_hist_median(hist: &[u32; HIST_BINS], target_rank: u32) -> f32 {
    let mut acc = 0_u32;
    let mut bin = 0_u32;
    let mut count = 0_u32;
    while bin < HIST_BINS as u32 {
        count = read_unchecked(hist, bin);
        acc += count;
        if acc >= target_rank {
            break;
        }
        bin += 1;
    }

    if bin == 0 {
        0.0
    } else {
        let prev_acc = acc - count;
        let frac = clamp_fast(
            (target_rank - prev_acc) as f32 / fmax(count as f32, 1.0),
            0.0,
            1.0,
        );
        fexp(LOG_HIST_MIN + (((bin - 1) as f32 + frac) * (1.0 / 62.0)) * LOG_HIST_SPAN)
    }
}

/// Evaluates the 3x3 Immerkaer noise response at `stride` pixels inside `perc_tile`.
#[inline(always)]
fn immerkaer_response(perc_tile: &[f32; PADDED_LEN], center_x: u32, center_y: u32, stride: u32) -> f32 {
    let row_m = (center_y - stride) * PADDED_SIDE;
    let row_0 = center_y * PADDED_SIDE;
    let row_p = (center_y + stride) * PADDED_SIDE;
    let col_m = center_x - stride;
    let col_p = center_x + stride;

    let center = read_unchecked(perc_tile, row_0 + center_x);
    let cross = read_unchecked(perc_tile, row_0 + col_m)
        + read_unchecked(perc_tile, row_0 + col_p)
        + read_unchecked(perc_tile, row_m + center_x)
        + read_unchecked(perc_tile, row_p + center_x);
    let corners = read_unchecked(perc_tile, row_m + col_m)
        + read_unchecked(perc_tile, row_m + col_p)
        + read_unchecked(perc_tile, row_p + col_m)
        + read_unchecked(perc_tile, row_p + col_p);

    (4.0 * center - 2.0 * cross + corners).abs() * (1.0 / 6.0)
}

/// Computes perceptual log-luma, dual-scale Immerkaer noise and correlation estimation, an
/// adaptive 5x5 bilateral prefilter into `L0`, and 4x4 downsampled `L1` luma and noise sigma.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, storage buffers, and workgroup memory"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_guide_prefilter(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &PrefilterPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] l0_out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pyramid_luma: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pyramid_sigma: &mut [f32],
    #[spirv(workgroup)] perc_tile: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] l0_tile: &mut [f32; TILE_LEN],
    #[spirv(workgroup)] hist1: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] hist2: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] tile_params: &mut [f32; 4],
    #[spirv(workgroup)] l1_vals: &mut [f32; 16],
) {
    if local_idx < HIST_BINS as u32 {
        write_unchecked(hist1, local_idx, 0);
        write_unchecked(hist2, local_idx, 0);
    }

    let base_x = (group.x * TILE) as i32 - HALO as i32;
    let base_y = (group.y * TILE) as i32 - HALO as i32;
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;

    let mut load_idx = local_idx;
    while load_idx < PADDED_LEN as u32 {
        let tile_y = load_idx / PADDED_SIDE;
        let tile_x = load_idx - tile_y * PADDED_SIDE;
        let sample_x = sclamp(base_x + tile_x as i32, 0, max_x) as u32;
        let sample_y = sclamp(base_y + tile_y as i32, 0, max_y) as u32;
        let raw = read_unchecked(input, sample_y * push.width + sample_x);
        write_unchecked(perc_tile, load_idx, luma_perceptual(raw));
        load_idx += TILE_LEN as u32;
    }

    sync_cube();

    let center_tx = local.x + HALO;
    let center_ty = local.y + HALO;
    let global_x = group.x * TILE + local.x;
    let global_y = group.y * TILE + local.y;

    if global_x < push.width && global_y < push.height {
        let resp1 = immerkaer_response(perc_tile, center_tx, center_ty, 1);
        let resp2 = immerkaer_response(perc_tile, center_tx, center_ty, 2);
        let bin1 = bin_log_hist(resp1);
        let bin2 = bin_log_hist(resp2);
        // SAFETY: `bin_log_hist` clamps into `0..64`, strictly within `HIST_BINS`.
        unsafe {
            workgroup_atomic_add_u32(hist1.index_unchecked_mut(bin1 as usize), 1);
            workgroup_atomic_add_u32(hist2.index_unchecked_mut(bin2 as usize), 1);
        }
    }

    sync_cube();

    if local_idx == 0 {
        let valid_w = (push.width - group.x * TILE).min(TILE);
        let valid_h = (push.height - group.y * TILE).min(TILE);
        let target_rank = (valid_w * valid_h).div_ceil(2);

        let med1 = decode_log_hist_median(hist1, target_rank);
        let med2 = decode_log_hist_median(hist2, target_rank);
        let s1 = 1.4826 * med1;
        let s2 = 1.4826 * med2;
        let ratio = s2 / fmax(s1, 1.0e-6);

        // 2D separable AR(1) grain has E[s2/s1] = (1 + rho)(3 - rho^2)/(3 - rho) (1.65 at rho=0.50,
        // 1.76 at rho=0.60, 1.90 at rho=0.75); ratios >= 2.25 indicate smooth or multi-octave
        // texture (e.g. fbm), so taper to 0 at 2.25.
        let s1_weight = clamp_fast((s1 - 0.0020) * (1.0 / 0.0018), 0.0, 1.0);
        let rho_raw = if ratio <= 1.05 || ratio >= 2.25 {
            0.0
        } else if ratio <= 1.35 {
            (ratio - 1.05) * (1.0 / 1.20)
        } else if ratio <= 1.65 {
            0.25 + (ratio - 1.35) * (0.35 / 0.30)
        } else if ratio <= 1.95 {
            0.60
        } else {
            (2.25 - ratio) * 2.0
        };
        let rho_est = s1_weight * rho_raw;

        let c0 = 3.0 / ((1.0 - rho_est) * (3.0 - rho_est));
        let sigma_0 = s1 * c0;
        let sigma_r = clamp_fast(3.0 * sigma_0, 0.06, 0.35);
        let inv_two_sigma_r_sq = 1.0 / (2.0 * sigma_r * sigma_r);

        let rho_sq = rho_est * rho_est;
        let var1d = (4.0 + 2.0 * (3.0 * rho_est + 2.0 * rho_sq + rho_sq * rho_est)) * (1.0 / 16.0);
        let bilat_factor = 0.72 + 0.36 * rho_est;
        let sig_l1_tile = bilat_factor * var1d * sigma_0;

        write_unchecked(tile_params, 0, inv_two_sigma_r_sq);
        write_unchecked(tile_params, 1, sig_l1_tile);
        write_unchecked(tile_params, 2, s1);
        write_unchecked(tile_params, 3, s2);
    }

    sync_cube();

    let inv_two_sigma_r_sq = read_unchecked(tile_params, 0);
    let center_val = read_unchecked(perc_tile, center_ty * PADDED_SIDE + center_tx);

    let mut weighted_sum = 0.0_f32;
    let mut weight_sum = 0.0_f32;
    let mut dy = -2_i32;
    while dy <= 2_i32 {
        let row_idx = (center_ty as i32 + dy) as u32 * PADDED_SIDE;
        let dy_sq = (dy * dy) as f32;
        let mut dx = -2_i32;
        while dx <= 2_i32 {
            let sample = read_unchecked(perc_tile, row_idx + (center_tx as i32 + dx) as u32);
            let diff = sample - center_val;
            let spatial = (dx * dx) as f32 + dy_sq;
            let exponent = -spatial * INV_TWO_SIGMA_S_SQ - diff * diff * inv_two_sigma_r_sq;
            let weight = fexp(exponent);
            weighted_sum += weight * sample;
            weight_sum += weight;
            dx += 1;
        }
        dy += 1;
    }

    let l0_val = weighted_sum / weight_sum;
    let tile_pos = local.y * TILE + local.x;
    write_unchecked(l0_tile, tile_pos, l0_val);

    if global_x < push.width && global_y < push.height {
        write_unchecked(l0_out, global_y * push.width + global_x, l0_val);
    }

    sync_cube();

    if (local.x & 3) == 0 && (local.y & 3) == 0 {
        let sub_bx = local.x >> 2;
        let sub_by = local.y >> 2;
        let block_x = group.x * 4 + sub_bx;
        let block_y = group.y * 4 + sub_by;
        let mut l1_val = 0.0_f32;
        if block_x < push.l1_width && block_y < push.l1_height {
            let mut luma_sum = 0.0_f32;
            let mut count = 0.0_f32;
            let mut sub_y = 0_u32;
            while sub_y < 4 {
                let py = global_y + sub_y;
                if py < push.height {
                    let row = (local.y + sub_y) * TILE + local.x;
                    let mut sub_x = 0_u32;
                    while sub_x < 4 {
                        let px = global_x + sub_x;
                        if px < push.width {
                            luma_sum += read_unchecked(l0_tile, row + sub_x);
                            count += 1.0;
                        }
                        sub_x += 1;
                    }
                }
                sub_y += 1;
            }

            let inv_count = 1.0 / fmax(count, 1.0);
            l1_val = luma_sum * inv_count;
            let out_idx = block_y * push.l1_width + block_x;
            write_unchecked(pyramid_luma, push.l1_offset + out_idx, l1_val);
        }
        write_unchecked(l1_vals, sub_by * 4 + sub_bx, l1_val);
    }

    sync_cube();

    if local_idx == 0 {
        let base_sig_l1 = read_unchecked(tile_params, 1);
        let s1 = read_unchecked(tile_params, 2);
        let s2 = read_unchecked(tile_params, 3);
        let ratio = s2 / fmax(s1, 1.0e-6);
        let full_tile = (group.x * 4 + 4 <= push.l1_width) && (group.y * 4 + 4 <= push.l1_height);
        let mut final_sig_l1 = base_sig_l1;
        // Direct L1 2x2 mixed-difference floor for correlated grain tiles (cancels linear ramps
        // and 1D edges, rejects smooth multi-octave textures via `ratio < 2.25` and
        // `l1_range <= 18 * s1`, and caps the floor at `5.5 * s1` so textured tiles never blow up).
        if full_tile && s1 > 0.0030 && ratio > 1.25 && ratio < 2.25 {
            let mut l1_lo = f32::INFINITY;
            let mut l1_hi = f32::NEG_INFINITY;
            let mut k = 0_u32;
            while k < 16 {
                let v = read_unchecked(l1_vals, k);
                l1_lo = fmin(l1_lo, v);
                l1_hi = fmax(l1_hi, v);
                k += 1;
            }
            let mut quads = [0.0_f32; 9];
            let mut q_idx = 0_u32;
            let mut by = 0_u32;
            while by < 3 {
                let mut bx = 0_u32;
                while bx < 3 {
                    let v00 = read_unchecked(l1_vals, by * 4 + bx);
                    let v01 = read_unchecked(l1_vals, by * 4 + bx + 1);
                    let v10 = read_unchecked(l1_vals, (by + 1) * 4 + bx);
                    let v11 = read_unchecked(l1_vals, (by + 1) * 4 + bx + 1);
                    let diff = ((v00 - v01) - (v10 - v11)).abs() * 0.5;
                    write_unchecked(&mut quads, q_idx, diff);
                    q_idx += 1;
                    bx += 1;
                }
                by += 1;
            }
            let mut i = 1_u32;
            while i < 9 {
                let key = read_unchecked(&quads, i);
                let mut j = i;
                while j > 0 {
                    let prev = read_unchecked(&quads, j - 1);
                    if prev > key {
                        write_unchecked(&mut quads, j, prev);
                        j -= 1;
                    } else {
                        break;
                    }
                }
                write_unchecked(&mut quads, j, key);
                i += 1;
            }
            // Middle-5 trimmed mean of 9 half-normal samples (E[mean(q[2..=6])] = 0.697 * sigma)
            // cuts tile-to-tile variance roughly in half compared to the median of 9.
            let trim_mean = 0.2
                * (read_unchecked(&quads, 2)
                    + read_unchecked(&quads, 3)
                    + read_unchecked(&quads, 4)
                    + read_unchecked(&quads, 5)
                    + read_unchecked(&quads, 6));
            let s_l1_quad = 1.435 * trim_mean;
            let q_ratio = s_l1_quad / fmax(s1, 1.0e-6);
            let l1_range = l1_hi - l1_lo;
            let q_t = clamp_fast((q_ratio - 0.85) * (1.0 / 0.25), 0.0, 1.0);
            let ratio_t = clamp_fast((ratio - 1.45) * (1.0 / 0.15), 0.0, 1.0);
            let coarse_t = q_t * ratio_t;
            let heavy_t = clamp_fast((s1 - 0.032) * 16.0, 0.0, 1.0);
            let very_coarse_t =
                clamp_fast((q_ratio - 1.18) * 6.0, 0.0, 1.0) * clamp_fast((ratio - 1.55) * 6.0, 0.0, 1.0);
            let abs_range_limit = fmin(0.46, 0.20 + 0.26 * very_coarse_t + 0.22 * heavy_t);
            let l1_range_limit = fmin(abs_range_limit, (18.0 + 10.0 * very_coarse_t) * s1);
            // `q_ratio` is ~0.15 for white, ~0.75 for rho=0.50, and ~1.50 for rho=0.75.
            if q_ratio > 0.45 && s_l1_quad <= 1.25 * s2 && l1_range <= l1_range_limit {
                let mult = 1.55 + 3.00 * coarse_t + 0.45 * heavy_t;
                let direct_floor = fmin(mult * s_l1_quad, 5.5 * s1);
                final_sig_l1 = fmax(base_sig_l1, direct_floor);
            }
        }
        write_unchecked(tile_params, 1, final_sig_l1);
    }

    sync_cube();

    if (local.x & 3) == 0 && (local.y & 3) == 0 {
        let block_x = group.x * 4 + (local.x >> 2);
        let block_y = group.y * 4 + (local.y >> 2);
        if block_x < push.l1_width && block_y < push.l1_height {
            let out_idx = block_y * push.l1_width + block_x;
            write_unchecked(
                pyramid_sigma,
                push.sigma_offset + out_idx,
                read_unchecked(tile_params, 1),
            );
        }
    }
}

/// Unpacks one normalized chroma sample from a packed native `U8`, `U16`, or `F32` device plane.
#[inline(always)]
fn read_native_chroma_sample(
    plane: &[u32],
    idx: u32,
    samples_per_word: u32,
    float_flag: u32,
    inv_max: f32,
    bias: f32,
) -> f32 {
    if float_flag != 0 {
        f32::from_bits(read_unchecked(plane, idx)) + bias
    } else if samples_per_word == 4 {
        let word = read_unchecked(plane, idx >> 2);
        let shift = (idx & 3) * 8;
        ((word >> shift) & 0xFF) as f32 * inv_max
    } else {
        let word = read_unchecked(plane, idx >> 1);
        let shift = (idx & 1) * 16;
        ((word >> shift) & 0xFFFF) as f32 * inv_max
    }
}

/// Downsamples native `Cb`/`Cr` planes directly into `L1` `unorm16x2` packed chroma and writes one
/// per-`16x16`-`L1`-tile chroma noise estimate (`f32::to_bits()`) at `chroma_sigma_offset`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, storage buffers, and workgroup memory"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_guide_chroma_l1(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &ChromaL1Push,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cb_plane: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] cr_plane: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pyramid_chroma: &mut [u32],
    #[spirv(workgroup)] cb_tile: &mut [f32; TILE_LEN],
    #[spirv(workgroup)] cr_tile: &mut [f32; TILE_LEN],
    #[spirv(workgroup)] hist_nat: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] hist_l1: &mut [u32; HIST_BINS],
) {
    if local_idx < HIST_BINS as u32 {
        write_unchecked(hist_nat, local_idx, 0);
        write_unchecked(hist_l1, local_idx, 0);
    }
    sync_cube();

    let bx = group.x * TILE + local.x;
    let by = group.y * TILE + local.y;
    let step_x = 4_u32 >> push.shift_x;
    let step_y = 4_u32 >> push.shift_y;
    let tile_pos = local.y * TILE + local.x;

    if bx < push.l1_width && by < push.l1_height {
        let x0 = bx * step_x;
        let x1 = (x0 + step_x).min(push.chroma_width);
        let y0 = by * step_y;
        let y1 = (y0 + step_y).min(push.chroma_height);

        let mut cb_sum = 0.0_f32;
        let mut cr_sum = 0.0_f32;
        let mut count = 0.0_f32;
        let mut cb00 = 0.0_f32;
        let mut cb01 = 0.0_f32;
        let mut cb10 = 0.0_f32;
        let mut cb11 = 0.0_f32;
        let mut cr00 = 0.0_f32;
        let mut cr01 = 0.0_f32;
        let mut cr10 = 0.0_f32;
        let mut cr11 = 0.0_f32;

        let mut cy = y0;
        while cy < y1 {
            let row_base = cy * push.chroma_width;
            let dy = cy - y0;
            let mut cx = x0;
            while cx < x1 {
                let sample_idx = row_base + cx;
                let cb_val = read_native_chroma_sample(
                    cb_plane,
                    sample_idx,
                    push.samples_per_word,
                    push.float_flag,
                    push.inv_max,
                    push.bias,
                );
                let cr_val = read_native_chroma_sample(
                    cr_plane,
                    sample_idx,
                    push.samples_per_word,
                    push.float_flag,
                    push.inv_max,
                    push.bias,
                );
                cb_sum += cb_val;
                cr_sum += cr_val;
                count += 1.0;

                let dx = cx - x0;
                if dy == 0 && dx == 0 {
                    cb00 = cb_val;
                    cr00 = cr_val;
                } else if dy == 0 && dx == 1 {
                    cb01 = cb_val;
                    cr01 = cr_val;
                } else if dy == 1 && dx == 0 {
                    cb10 = cb_val;
                    cr10 = cr_val;
                } else if dy == 1 && dx == 1 {
                    cb11 = cb_val;
                    cr11 = cr_val;
                }

                cx += 1;
            }
            cy += 1;
        }

        let inv_count = 1.0 / fmax(count, 1.0);
        let cb_avg = cb_sum * inv_count;
        let cr_avg = cr_sum * inv_count;
        write_unchecked(cb_tile, tile_pos, cb_avg);
        write_unchecked(cr_tile, tile_pos, cr_avg);
        write_unchecked(
            pyramid_chroma,
            push.l1_offset + by * push.l1_width + bx,
            pack_chroma_u16x2(cb_avg, cr_avg),
        );

        if x0 + 1 < push.chroma_width && y0 + 1 < push.chroma_height {
            let d_cb = ((cb00 - cb01) - (cb10 - cb11)).abs();
            let d_cr = ((cr00 - cr01) - (cr10 - cr11)).abs();
            let d_nat = 0.25 * (d_cb + d_cr);
            let bin_nat = bin_log_hist(d_nat);
            // SAFETY: `bin_log_hist` clamps into `0..64`, strictly within `HIST_BINS`.
            unsafe {
                workgroup_atomic_add_u32(hist_nat.index_unchecked_mut(bin_nat as usize), 1);
            }
        }
    }

    sync_cube();

    let valid_w = (push.l1_width - group.x * TILE).min(TILE);
    let valid_h = (push.l1_height - group.y * TILE).min(TILE);
    if local.x + 1 < valid_w && local.y + 1 < valid_h {
        let idx00 = local.y * TILE + local.x;
        let idx01 = idx00 + 1;
        let idx10 = idx00 + TILE;
        let idx11 = idx10 + 1;
        let d_cb = ((read_unchecked(cb_tile, idx00) - read_unchecked(cb_tile, idx01))
            - (read_unchecked(cb_tile, idx10) - read_unchecked(cb_tile, idx11)))
        .abs();
        let d_cr = ((read_unchecked(cr_tile, idx00) - read_unchecked(cr_tile, idx01))
            - (read_unchecked(cr_tile, idx10) - read_unchecked(cr_tile, idx11)))
        .abs();
        let d_l1 = 0.25 * (d_cb + d_cr);
        let bin_l1 = bin_log_hist(d_l1);
        // SAFETY: `bin_log_hist` clamps into `0..64`, strictly within `HIST_BINS`.
        unsafe {
            workgroup_atomic_add_u32(hist_l1.index_unchecked_mut(bin_l1 as usize), 1);
        }
    }

    sync_cube();

    if local_idx == 0 {
        let mut nat_count = 0_u32;
        let mut l1_count = 0_u32;
        let mut b = 0_u32;
        while b < HIST_BINS as u32 {
            nat_count += read_unchecked(hist_nat, b);
            l1_count += read_unchecked(hist_l1, b);
            b += 1;
        }

        let sigma_c_l1 = compute_chroma_sigma_l1(hist_nat, hist_l1, nat_count, l1_count, step_x, step_y);

        let tiles_x = push.l1_width.div_ceil(TILE);
        let sigma_idx = push.chroma_sigma_offset + group.y * tiles_x + group.x;
        write_unchecked(pyramid_chroma, sigma_idx, sigma_c_l1.to_bits());
    }
}

/// Computes the L1 chroma noise sigma from native and L1 log-histograms.
#[inline(always)]
fn compute_chroma_sigma_l1(
    hist_nat: &[u32; HIST_BINS],
    hist_l1: &[u32; HIST_BINS],
    nat_count: u32,
    l1_count: u32,
    step_x: u32,
    step_y: u32,
) -> f32 {
    if nat_count == 0 {
        return 0.0_f32;
    }

    let med_nat = decode_log_hist_median(hist_nat, nat_count.div_ceil(2));
    let s_nat = 1.293 * med_nat;
    let r0 = 1.0 / fsqrt((step_x * step_y) as f32);
    if l1_count == 0 {
        return r0 * s_nat;
    }

    let med_l1 = decode_log_hist_median(hist_l1, l1_count.div_ceil(2));
    let s_l1_raw = 1.293 * med_l1;
    let ratio = s_l1_raw / fmax(s_nat, 1.0e-6);
    if s_nat < 0.002 || ratio > 2.2 * r0 + 0.5 {
        return r0 * s_nat;
    }

    let boost = clamp_fast(1.0 + 0.65 * (ratio / r0 - 1.0), 1.0, 1.65);
    boost * s_l1_raw
}

/// Downsamples one coarse pyramid level by 2x2 box averaging for luma, noise sigma, and optional chroma.
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_guide_downsample(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &DownsamplePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] pyramid_luma: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] pyramid_sigma: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pyramid_chroma: &mut [u32],
) {
    let dst_x = global.x;
    let dst_y = global.y;
    if dst_x >= push.dst_width || dst_y >= push.dst_height {
        return;
    }

    let x0 = (dst_x * 2).min(push.src_width - 1);
    let x1 = (dst_x * 2 + 1).min(push.src_width - 1);
    let y0 = (dst_y * 2).min(push.src_height - 1);
    let y1 = (dst_y * 2 + 1).min(push.src_height - 1);

    let row0 = push.src_offset + y0 * push.src_width;
    let row1 = push.src_offset + y1 * push.src_width;

    let luma_avg = 0.25
        * (read_unchecked(pyramid_luma, row0 + x0)
            + read_unchecked(pyramid_luma, row0 + x1)
            + read_unchecked(pyramid_luma, row1 + x0)
            + read_unchecked(pyramid_luma, row1 + x1));
    // Spatial correlation from the 5x5 bilateral prefilter makes 2x2 downsampled noise decay
    // slower than 0.5x per level (~0.64x), preventing spurious Census trits at L2/L3 on grain.
    let sigma_avg = 0.16
        * (read_unchecked(pyramid_sigma, row0 + x0)
            + read_unchecked(pyramid_sigma, row0 + x1)
            + read_unchecked(pyramid_sigma, row1 + x0)
            + read_unchecked(pyramid_sigma, row1 + x1));

    let out_idx = push.dst_offset + dst_y * push.dst_width + dst_x;
    write_unchecked(pyramid_luma, out_idx, luma_avg);
    write_unchecked(pyramid_sigma, out_idx, sigma_avg);

    if push.has_chroma != 0 {
        let (cb00, cr00) = unpack_chroma_u16x2(read_unchecked(pyramid_chroma, row0 + x0));
        let (cb01, cr01) = unpack_chroma_u16x2(read_unchecked(pyramid_chroma, row0 + x1));
        let (cb10, cr10) = unpack_chroma_u16x2(read_unchecked(pyramid_chroma, row1 + x0));
        let (cb11, cr11) = unpack_chroma_u16x2(read_unchecked(pyramid_chroma, row1 + x1));
        let cb_avg = 0.25 * (cb00 + cb01 + cb10 + cb11);
        let cr_avg = 0.25 * (cr00 + cr01 + cr10 + cr11);
        write_unchecked(pyramid_chroma, out_idx, pack_chroma_u16x2(cb_avg, cr_avg));
    }
}

/// Encodes one packed `u32` 16-neighbour Ternary Census descriptor per pixel at a coarse level.
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_census(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &CensusPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] pyramid_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] pyramid_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pyramid_census: &mut [u32],
) {
    let px = global.x;
    let py = global.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let center_idx = push.level_offset + py * push.width + px;
    let center = read_unchecked(pyramid_luma, center_idx);
    let sigma = sample_sigma_median5(
        pyramid_sigma,
        push.level_offset,
        push.width,
        push.height,
        px,
        py,
        push.sigma_stride as i32,
    );
    let tau = fmax(push.tau_min, push.tau_scale * sigma);

    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;
    let ix = px as i32;
    let iy = py as i32;

    let offsets: [(i32, i32); 16] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (-2, -2),
        (0, -2),
        (2, -2),
        (-2, 0),
        (2, 0),
        (-2, 2),
        (0, 2),
        (2, 2),
    ];

    let mut packed = 0_u32;
    let mut k = 0_u32;
    while k < 16 {
        let (dx, dy) = offsets[k as usize];
        let nx = sclamp(ix + dx, 0, max_x) as u32;
        let ny = sclamp(iy + dy, 0, max_y) as u32;
        let sample = read_unchecked(pyramid_luma, push.level_offset + ny * push.width + nx);
        let diff = sample - center;
        let trit = if diff > tau {
            1_u32
        } else if diff < -tau {
            2_u32
        } else {
            0_u32
        };
        packed |= trit << (k * 2);
        k += 1;
    }

    write_unchecked(pyramid_census, center_idx, packed);
}
