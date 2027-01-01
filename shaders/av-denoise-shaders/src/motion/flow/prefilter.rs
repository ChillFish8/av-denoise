use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::guide::{HIST_BINS, bin_log_hist, decode_log_hist_median};
use super::{luma_perceptual, pack_l0_unorm16x2};
use crate::helpers::{
    clamp_fast,
    fexp2,
    fmax,
    fmin,
    plane_ballot,
    plane_ballot_count,
    plane_ballot_exclusive_count,
    plane_min_u32,
    plane_shuffle_xor,
    read_unchecked,
    sclamp,
    sync_cube,
    unroll,
    workgroup_atomic_add_u32,
    write_unchecked,
};

/// Logical tile side for Stage 0 prefilter kernels.
const TILE: u32 = 16;

/// Bilateral halo radius for the 5x5 edge-preserving prefilter.
const HALO: u32 = 2;

/// Padded shared tile side (`16 + 2 * 2 = 20`).
const PADDED_SIDE: u32 = TILE + 2 * HALO;

/// Padded shared tile element count (`20 * 20 = 400`).
const PADDED_LEN: usize = (PADDED_SIDE * PADDED_SIDE) as usize;

/// Logical tile element count (`16 * 16 = 256`).
const TILE_LEN: usize = (TILE * TILE) as usize;

/// Reciprocal of `2 * sigma_s^2` with `sigma_s = 1.5`.
const INV_TWO_SIGMA_S_SQ: f32 = 1.0 / (2.0 * 1.5 * 1.5);

/// Negative spatial Gaussian factor folded with `log2(e)` for `fexp2`.
const NEG_INV_TWO_SIGMA_S_SQ_LOG2E: f32 = -INV_TWO_SIGMA_S_SQ * core::f32::consts::LOG2_E;

/// Push constants for `flow_guide_prefilter` variants.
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

/// Zeroes both 64-bin histograms and cooperatively loads the `20x20` perceptual log-luma tile.
#[inline(always)]
fn init_hist_and_load_perc_tile<const STRIDE: u32>(
    local_idx: u32,
    group: UVec3,
    push: &PrefilterPush,
    input: &[f32],
    perc_tile: &mut [f32; PADDED_LEN],
    hist1: &mut [u32; HIST_BINS],
    hist2: &mut [u32; HIST_BINS],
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
        load_idx += STRIDE;
    }
}

/// Bins one in-bounds pixel into both workgroup histograms via direct workgroup atomics.
#[inline(always)]
fn accumulate_hist_atomic(
    perc_tile: &[f32; PADDED_LEN],
    lx: u32,
    ly: u32,
    group: UVec3,
    push: &PrefilterPush,
    hist1: &mut [u32; HIST_BINS],
    hist2: &mut [u32; HIST_BINS],
) {
    let global_x = group.x * TILE + lx;
    let global_y = group.y * TILE + ly;
    if global_x < push.width && global_y < push.height {
        let resp1 = immerkaer_response(perc_tile, lx + HALO, ly + HALO, 1);
        let resp2 = immerkaer_response(perc_tile, lx + HALO, ly + HALO, 2);
        let bin1 = bin_log_hist(resp1);
        let bin2 = bin_log_hist(resp2);
        // SAFETY: `bin_log_hist` clamps into `0..64`, strictly within `HIST_BINS`.
        unsafe {
            workgroup_atomic_add_u32(hist1.index_unchecked_mut(bin1 as usize), 1);
            workgroup_atomic_add_u32(hist2.index_unchecked_mut(bin2 as usize), 1);
        }
    }
}

/// Coalesces equal histogram bin increments across the subgroup before issuing one atomic add per
/// unique active bin.
#[inline(always)]
fn accumulate_hist_subhist(hist: &mut [u32; HIST_BINS], in_bounds: bool, bin: u32) {
    let mut remaining = if in_bounds { bin } else { HIST_BINS as u32 };
    loop {
        let target = plane_min_u32(remaining);
        if target >= HIST_BINS as u32 {
            break;
        }

        let matches = remaining == target;
        let mask = plane_ballot(matches);
        if matches && plane_ballot_exclusive_count(mask) == 0 {
            let count = plane_ballot_count(mask);
            // SAFETY: `target < HIST_BINS` is checked above, strictly within `hist`.
            unsafe {
                workgroup_atomic_add_u32(hist.index_unchecked_mut(target as usize), count);
            }
        }

        if matches {
            remaining = HIST_BINS as u32;
        }
    }
}

/// Decodes tile noise histograms and stores bilateral and L1 sigma parameters in `tile_params`.
#[inline(always)]
fn compute_tile_params(
    group: UVec3,
    push: &PrefilterPush,
    hist1: &[u32; HIST_BINS],
    hist2: &[u32; HIST_BINS],
    tile_params: &mut [f32; 4],
) {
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
    let neg_inv_two_sigma_r_sq_log2e = -inv_two_sigma_r_sq * core::f32::consts::LOG2_E;

    let rho_sq = rho_est * rho_est;
    let var1d = (4.0 + 2.0 * (3.0 * rho_est + 2.0 * rho_sq + rho_sq * rho_est)) * (1.0 / 16.0);
    let bilat_factor = 0.72 + 0.36 * rho_est;
    let sig_l1_tile = bilat_factor * var1d * sigma_0;

    write_unchecked(tile_params, 0, neg_inv_two_sigma_r_sq_log2e);
    write_unchecked(tile_params, 1, sig_l1_tile);
    write_unchecked(tile_params, 2, s1);
    write_unchecked(tile_params, 3, s2);
}

/// Evaluates the unrolled 5x5 bilateral filter at tile pixel `(lx, ly)` using `fexp2`.
#[inline(always)]
fn bilateral_5x5_fexp2(
    perc_tile: &[f32; PADDED_LEN],
    lx: u32,
    ly: u32,
    neg_inv_two_sigma_r_sq_log2e: f32,
) -> f32 {
    let center_val = read_unchecked(perc_tile, (ly + HALO) * PADDED_SIDE + (lx + HALO));
    let mut weighted_sum = center_val;
    let mut weight_sum = 1.0_f32;

    unroll!(RY in 0..5 => {
        const DY: i32 = RY as i32 - 2;
        let row_idx = (ly + RY) * PADDED_SIDE;
        unroll!(RX in 0..5 => {
            if !(RY == 2 && RX == 2) {
                const DX: i32 = RX as i32 - 2;
                const SPATIAL_TERM: f32 = ((DX * DX + DY * DY) as f32) * NEG_INV_TWO_SIGMA_S_SQ_LOG2E;
                let sample = read_unchecked(perc_tile, row_idx + lx + RX);
                let diff = sample - center_val;
                let exponent = SPATIAL_TERM + diff * diff * neg_inv_two_sigma_r_sq_log2e;
                let weight = fexp2(exponent);
                weighted_sum += weight * sample;
                weight_sum += weight;
            }
        });
    });

    weighted_sum / weight_sum
}

/// Reduces one 4x4 `L1` block from `l0_tile` and writes `pyramid_luma` and `l1_vals`.
#[inline(always)]
fn reduce_l1_block_from_tile(
    group: UVec3,
    sub_bx: u32,
    sub_by: u32,
    push: &PrefilterPush,
    l0_tile: &[f32; TILE_LEN],
    pyramid_luma: &mut [f32],
    l1_vals: &mut [f32; 16],
) {
    let local_x = sub_bx * 4;
    let local_y = sub_by * 4;
    let global_x = group.x * TILE + local_x;
    let global_y = group.y * TILE + local_y;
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
                let row = (local_y + sub_y) * TILE + local_x;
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

/// Computes the final tile `L1` sigma on lane 0 and writes all in-bounds `4x4` `pyramid_sigma`
/// outputs directly, avoiding a trailing workgroup barrier.
#[inline(always)]
fn finish_sigma_and_write(
    local_idx: u32,
    group: UVec3,
    push: &PrefilterPush,
    tile_params: &[f32; 4],
    l1_vals: &[f32; 16],
    pyramid_sigma: &mut [f32],
) {
    if local_idx != 0 {
        return;
    }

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
            let val = read_unchecked(l1_vals, k);
            l1_lo = fmin(l1_lo, val);
            l1_hi = fmax(l1_hi, val);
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

    let mut sub_by = 0_u32;
    while sub_by < 4 {
        let block_y = group.y * 4 + sub_by;
        if block_y < push.l1_height {
            let row_offset = push.sigma_offset + block_y * push.l1_width;
            let mut sub_bx = 0_u32;
            while sub_bx < 4 {
                let block_x = group.x * 4 + sub_bx;
                if block_x < push.l1_width {
                    write_unchecked(pyramid_sigma, row_offset + block_x, final_sig_l1);
                }
                sub_bx += 1;
            }
        }
        sub_by += 1;
    }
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] l0_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pyramid_luma: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pyramid_sigma: &mut [f32],
    #[spirv(workgroup)] perc_tile: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] l0_tile: &mut [f32; TILE_LEN],
    #[spirv(workgroup)] hist1: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] hist2: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] tile_params: &mut [f32; 4],
    #[spirv(workgroup)] l1_vals: &mut [f32; 16],
) {
    init_hist_and_load_perc_tile::<256>(local_idx, group, push, input, perc_tile, hist1, hist2);
    sync_cube();

    accumulate_hist_atomic(perc_tile, local.x, local.y, group, push, hist1, hist2);
    sync_cube();

    if local_idx == 0 {
        compute_tile_params(group, push, hist1, hist2, tile_params);
    }

    sync_cube();

    let neg_inv_two_sigma_r_sq_log2e = read_unchecked(tile_params, 0);
    let l0_val = bilateral_5x5_fexp2(perc_tile, local.x, local.y, neg_inv_two_sigma_r_sq_log2e);
    write_unchecked(l0_tile, local.y * TILE + local.x, l0_val);

    sync_cube();

    let global_x = group.x * TILE + local.x;
    let global_y = group.y * TILE + local.y;
    if (local.x & 1) == 0 && global_x < push.width && global_y < push.height {
        let odd_val = if global_x + 1 < push.width {
            read_unchecked(l0_tile, local.y * TILE + local.x + 1)
        } else {
            0.0_f32
        };
        let row_words = push.width.div_ceil(2);
        write_unchecked(
            l0_out,
            global_y * row_words + (global_x >> 1),
            pack_l0_unorm16x2(l0_val, odd_val),
        );
    }

    if local_idx < 16 {
        reduce_l1_block_from_tile(
            group,
            local_idx & 3,
            local_idx >> 2,
            push,
            l0_tile,
            pyramid_luma,
            l1_vals,
        );
    }

    sync_cube();

    finish_sigma_and_write(local_idx, group, push, tile_params, l1_vals, pyramid_sigma);
}

/// 16x8 workgroup variant of `flow_guide_prefilter` processing 2 pixels per thread over the same
/// 16x16 logical tile.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, storage buffers, and workgroup memory"
)]
#[spirv(compute(threads(16, 8, 1)))]
pub fn flow_guide_prefilter_wg16x8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &PrefilterPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] l0_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pyramid_luma: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pyramid_sigma: &mut [f32],
    #[spirv(workgroup)] perc_tile: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] l0_tile: &mut [f32; TILE_LEN],
    #[spirv(workgroup)] hist1: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] hist2: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] tile_params: &mut [f32; 4],
    #[spirv(workgroup)] l1_vals: &mut [f32; 16],
) {
    init_hist_and_load_perc_tile::<128>(local_idx, group, push, input, perc_tile, hist1, hist2);
    sync_cube();

    let ly0 = local.y;
    let ly1 = local.y + 8;
    accumulate_hist_atomic(perc_tile, local.x, ly0, group, push, hist1, hist2);
    accumulate_hist_atomic(perc_tile, local.x, ly1, group, push, hist1, hist2);
    sync_cube();

    if local_idx == 0 {
        compute_tile_params(group, push, hist1, hist2, tile_params);
    }

    sync_cube();

    let neg_inv_two_sigma_r_sq_log2e = read_unchecked(tile_params, 0);
    let global_x = group.x * TILE + local.x;

    let l0_val0 = bilateral_5x5_fexp2(perc_tile, local.x, ly0, neg_inv_two_sigma_r_sq_log2e);
    write_unchecked(l0_tile, ly0 * TILE + local.x, l0_val0);

    let l0_val1 = bilateral_5x5_fexp2(perc_tile, local.x, ly1, neg_inv_two_sigma_r_sq_log2e);
    write_unchecked(l0_tile, ly1 * TILE + local.x, l0_val1);

    sync_cube();

    if (local.x & 1) == 0 && global_x < push.width {
        let row_words = push.width.div_ceil(2);
        let global_y0 = group.y * TILE + ly0;
        if global_y0 < push.height {
            let odd_val0 = if global_x + 1 < push.width {
                read_unchecked(l0_tile, ly0 * TILE + local.x + 1)
            } else {
                0.0_f32
            };
            write_unchecked(
                l0_out,
                global_y0 * row_words + (global_x >> 1),
                pack_l0_unorm16x2(l0_val0, odd_val0),
            );
        }

        let global_y1 = group.y * TILE + ly1;
        if global_y1 < push.height {
            let odd_val1 = if global_x + 1 < push.width {
                read_unchecked(l0_tile, ly1 * TILE + local.x + 1)
            } else {
                0.0_f32
            };
            write_unchecked(
                l0_out,
                global_y1 * row_words + (global_x >> 1),
                pack_l0_unorm16x2(l0_val1, odd_val1),
            );
        }
    }

    if local_idx < 16 {
        reduce_l1_block_from_tile(
            group,
            local_idx & 3,
            local_idx >> 2,
            push,
            l0_tile,
            pyramid_luma,
            l1_vals,
        );
    }

    sync_cube();

    finish_sigma_and_write(local_idx, group, push, tile_params, l1_vals, pyramid_sigma);
}

/// 16x16 workgroup variant of `flow_guide_prefilter` using portable subgroup-coalesced histogram
/// atomics.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, storage buffers, and workgroup memory"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_guide_prefilter_wg16x16_subhist(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &PrefilterPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] l0_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pyramid_luma: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pyramid_sigma: &mut [f32],
    #[spirv(workgroup)] perc_tile: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] l0_tile: &mut [f32; TILE_LEN],
    #[spirv(workgroup)] hist1: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] hist2: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] tile_params: &mut [f32; 4],
    #[spirv(workgroup)] l1_vals: &mut [f32; 16],
) {
    init_hist_and_load_perc_tile::<256>(local_idx, group, push, input, perc_tile, hist1, hist2);
    sync_cube();

    let global_x = group.x * TILE + local.x;
    let global_y = group.y * TILE + local.y;
    let in_bounds = global_x < push.width && global_y < push.height;
    let bin1 = if in_bounds {
        bin_log_hist(immerkaer_response(perc_tile, local.x + HALO, local.y + HALO, 1))
    } else {
        0
    };
    let bin2 = if in_bounds {
        bin_log_hist(immerkaer_response(perc_tile, local.x + HALO, local.y + HALO, 2))
    } else {
        0
    };
    accumulate_hist_subhist(hist1, in_bounds, bin1);
    accumulate_hist_subhist(hist2, in_bounds, bin2);
    sync_cube();

    if local_idx == 0 {
        compute_tile_params(group, push, hist1, hist2, tile_params);
    }

    sync_cube();

    let neg_inv_two_sigma_r_sq_log2e = read_unchecked(tile_params, 0);
    let l0_val = bilateral_5x5_fexp2(perc_tile, local.x, local.y, neg_inv_two_sigma_r_sq_log2e);
    write_unchecked(l0_tile, local.y * TILE + local.x, l0_val);

    sync_cube();

    if (local.x & 1) == 0 && in_bounds {
        let odd_val = if global_x + 1 < push.width {
            read_unchecked(l0_tile, local.y * TILE + local.x + 1)
        } else {
            0.0_f32
        };
        let row_words = push.width.div_ceil(2);
        write_unchecked(
            l0_out,
            global_y * row_words + (global_x >> 1),
            pack_l0_unorm16x2(l0_val, odd_val),
        );
    }

    if local_idx < 16 {
        reduce_l1_block_from_tile(
            group,
            local_idx & 3,
            local_idx >> 2,
            push,
            l0_tile,
            pyramid_luma,
            l1_vals,
        );
    }

    sync_cube();

    finish_sigma_and_write(local_idx, group, push, tile_params, l1_vals, pyramid_sigma);
}

/// 256x1 workgroup variant of `flow_guide_prefilter` with subgroup-coalesced histograms and
/// 16-lane `plane_shuffle_xor` 4x4 L1 reductions (omitting `l0_tile` and barrier #4).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, storage buffers, and workgroup memory"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn flow_guide_prefilter_wg16x16_subl1(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &PrefilterPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] l0_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pyramid_luma: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pyramid_sigma: &mut [f32],
    #[spirv(workgroup)] perc_tile: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] hist1: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] hist2: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] tile_params: &mut [f32; 4],
    #[spirv(workgroup)] l1_vals: &mut [f32; 16],
) {
    init_hist_and_load_perc_tile::<256>(local_idx, group, push, input, perc_tile, hist1, hist2);
    sync_cube();

    let sub_bx = (local_idx >> 4) & 3;
    let sub_by = local_idx >> 6;
    let lx = sub_bx * 4 + (local_idx & 3);
    let ly = sub_by * 4 + ((local_idx >> 2) & 3);
    let global_x = group.x * TILE + lx;
    let global_y = group.y * TILE + ly;
    let in_bounds = global_x < push.width && global_y < push.height;

    let bin1 = if in_bounds {
        bin_log_hist(immerkaer_response(perc_tile, lx + HALO, ly + HALO, 1))
    } else {
        0
    };
    let bin2 = if in_bounds {
        bin_log_hist(immerkaer_response(perc_tile, lx + HALO, ly + HALO, 2))
    } else {
        0
    };
    accumulate_hist_subhist(hist1, in_bounds, bin1);
    accumulate_hist_subhist(hist2, in_bounds, bin2);
    sync_cube();

    if local_idx == 0 {
        compute_tile_params(group, push, hist1, hist2, tile_params);
    }

    sync_cube();

    let neg_inv_two_sigma_r_sq_log2e = read_unchecked(tile_params, 0);
    let l0_val = bilateral_5x5_fexp2(perc_tile, lx, ly, neg_inv_two_sigma_r_sq_log2e);
    let neighbor_val = plane_shuffle_xor(l0_val, 1);
    if (local_idx & 1) == 0 && in_bounds {
        let odd_val = if global_x + 1 < push.width {
            neighbor_val
        } else {
            0.0_f32
        };
        let row_words = push.width.div_ceil(2);
        write_unchecked(
            l0_out,
            global_y * row_words + (global_x >> 1),
            pack_l0_unorm16x2(l0_val, odd_val),
        );
    }

    let mut sum = if in_bounds { l0_val } else { 0.0_f32 };
    sum += plane_shuffle_xor(sum, 1);
    sum += plane_shuffle_xor(sum, 2);
    sum += plane_shuffle_xor(sum, 4);
    sum += plane_shuffle_xor(sum, 8);

    if (local_idx & 15) == 0 {
        let block_x = group.x * 4 + sub_bx;
        let block_y = group.y * 4 + sub_by;
        let x0 = block_x * 4;
        let y0 = block_y * 4;
        let mut l1_val = 0.0_f32;
        if block_x < push.l1_width && block_y < push.l1_height && x0 < push.width && y0 < push.height {
            let valid_w_block = (push.width - x0).min(4);
            let valid_h_block = (push.height - y0).min(4);
            let inv_count = 1.0 / ((valid_w_block * valid_h_block).max(1) as f32);
            l1_val = sum * inv_count;
            let out_idx = block_y * push.l1_width + block_x;
            write_unchecked(pyramid_luma, push.l1_offset + out_idx, l1_val);
        }
        write_unchecked(l1_vals, sub_by * 4 + sub_bx, l1_val);
    }

    sync_cube();

    finish_sigma_and_write(local_idx, group, push, tile_params, l1_vals, pyramid_sigma);
}
