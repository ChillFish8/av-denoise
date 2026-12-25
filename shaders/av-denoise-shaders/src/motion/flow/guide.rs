use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::luma_perceptual;
use crate::helpers::{fexp, fmax, read_unchecked, sclamp, sync_cube, write_unchecked};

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

/// Reciprocal of `2 * sigma_s^2` with `sigma_s = 1.5`.
const INV_TWO_SIGMA_S_SQ: f32 = 1.0 / (2.0 * 1.5 * 1.5);

/// Reciprocal of `2 * sigma_r^2` with `sigma_r = 0.06` in perceptual luma units.
const INV_TWO_SIGMA_R_SQ: f32 = 1.0 / (2.0 * 0.06 * 0.06);

/// MAD-to-sigma conversion factor scaled for 4x4 downsampled `L1` noise estimation.
const L1_SIGMA_SCALE: f32 = 0.5 * 1.4826;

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
}

/// Computes perceptual log-luma, a 5x5 bilateral prefilter into `L0`, and 4x4 downsampled `L1`
/// luma and local noise sigma.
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
    #[spirv(workgroup)] res_tile: &mut [f32; TILE_LEN],
) {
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
            let exponent = -spatial * INV_TWO_SIGMA_S_SQ - diff * diff * INV_TWO_SIGMA_R_SQ;
            let weight = fexp(exponent);
            weighted_sum += weight * sample;
            weight_sum += weight;
            dx += 1;
        }
        dy += 1;
    }

    let l0_val = weighted_sum / weight_sum;
    let residual = (center_val - l0_val).abs();
    let tile_pos = local.y * TILE + local.x;
    write_unchecked(l0_tile, tile_pos, l0_val);
    write_unchecked(res_tile, tile_pos, residual);

    let global_x = group.x * TILE + local.x;
    let global_y = group.y * TILE + local.y;
    if global_x < push.width && global_y < push.height {
        write_unchecked(l0_out, global_y * push.width + global_x, l0_val);
    }

    sync_cube();

    if (local.x & 3) == 0 && (local.y & 3) == 0 {
        let block_x = group.x * 4 + (local.x >> 2);
        let block_y = group.y * 4 + (local.y >> 2);
        if block_x < push.l1_width && block_y < push.l1_height {
            let mut luma_sum = 0.0_f32;
            let mut res_sum = 0.0_f32;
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
                            res_sum += read_unchecked(res_tile, row + sub_x);
                            count += 1.0;
                        }
                        sub_x += 1;
                    }
                }
                sub_y += 1;
            }

            let inv_count = 1.0 / fmax(count, 1.0);
            let out_idx = block_y * push.l1_width + block_x;
            write_unchecked(pyramid_luma, push.l1_offset + out_idx, luma_sum * inv_count);
            write_unchecked(
                pyramid_sigma,
                push.sigma_offset + out_idx,
                res_sum * inv_count * L1_SIGMA_SCALE,
            );
        }
    }
}

/// Downsamples one coarse pyramid level by 2x2 box averaging for luma and halving noise sigma.
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_guide_downsample(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &DownsamplePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] pyramid_luma: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] pyramid_sigma: &mut [f32],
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
    let sigma = read_unchecked(pyramid_sigma, center_idx);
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
