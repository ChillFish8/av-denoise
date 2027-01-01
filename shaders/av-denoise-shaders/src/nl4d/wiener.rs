use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::stabilise::{
    BLOCK,
    CONF_HARD_OCCLUSION,
    FRAC_FAST_PATH,
    HALF_MARGIN,
    NB_TILE_LEN,
    RAISED_SINE_8,
    STEP,
    catmull_rom_weights_arr,
    eval_catmull_rom_from_tile,
    fabs,
    is_center_in_bounds,
    load_catmull_rom_tile_11x11,
    unpack_neighbour_slot,
};
use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    fmax,
    fround,
    plane_shuffle_xor,
    read_unchecked,
    sclamp,
    sync_cube,
    sync_plane,
    to_i32_fast,
    unroll,
    write_unchecked,
};
use crate::shared::dct8::{DCT8_BASIS, dct8_reg_fwd, dct8_reg_inv};
use crate::shared::ic::{IC_RED_LEN, reduce_sum_64_x1, reduce_sum_64_x2};
use crate::shared::transpose::transpose8_shuffle;

/// Stride-9 padded 8x8 DCT workgroup tile length (`8 * 9 = 72` words) to avoid bank conflicts.
const DCT_TILE_LEN: usize = 8 * 9;

/// Stride between consecutive rows in a padded 8x8 DCT workgroup tile.
const DCT_TILE_STRIDE: u32 = 9;

/// Total workgroup shared memory words used by [nl4d_wiener_filter].
const WIENER_SHARED_WORDS: usize = DCT_TILE_LEN * 2 + IC_RED_LEN + NB_TILE_LEN;

/// Total workgroup shared memory bytes used by [nl4d_wiener_filter] (`2,312 B`).
const WIENER_SHARED_BYTES: usize = WIENER_SHARED_WORDS * core::mem::size_of::<u32>();
const _: () = assert!(WIENER_SHARED_BYTES == 2_312);
const _: () = assert!(WIENER_SHARED_BYTES <= 16_384);

/// Number of 8x8 blocks processed per workgroup in [nl4d_wiener_filter_sub] (8 lanes per block).
const WIENER_SUB_BLOCKS: usize = 8;

/// Shared `11x11` neighbour tile words for [nl4d_wiener_filter_sub] (`8 * 242 = 1,936` words).
const WIENER_SUB_TILE_LEN: usize = WIENER_SUB_BLOCKS * NB_TILE_LEN;

/// Total workgroup shared memory bytes used by [nl4d_wiener_filter_sub] (`7,744 B`).
const WIENER_SUB_SHARED_BYTES: usize = WIENER_SUB_TILE_LEN * core::mem::size_of::<u32>();
const _: () = assert!(WIENER_SUB_SHARED_BYTES == 7_744);
const _: () = assert!(WIENER_SUB_SHARED_BYTES <= 16_384);

/// 1D spatial frequency noise-scale weights for 8x8 DCT-II coefficients (`f = 0..8`).
const SPATIAL_SCALE_8: [f32; 8] = [
    2.828_427,
    2.343_334_2,
    1.932_871,
    1.597_037_4,
    1.335_833_6,
    1.149_259_4,
    1.037_314_8,
    1.000_000_0,
];

/// Push constants for [nl4d_wiener_filter].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct WienerFilterParams {
    /// Ring slot of the centre frame in `frames`.
    pub centre_slot: u32,
    /// Block L2 RMS error gate threshold in normalized `0.0..=1.0` units.
    pub th_gate: f32,
    /// Base frequency-domain noise standard deviation for Wiener shrinkage.
    pub sigma_ac: f32,
    /// Maximum temporal-AC residual damping factor in `0.0..=1.0`.
    pub ac_damp: f32,
    /// Up to 16 neighbour ring slot indices packed as `u8` (`0xFF` encodes inactive `u32::MAX`).
    pub neighbour_slots_packed: [u32; 4],
}

/// Push constants for [nl4d_wiener_overlap].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct WienerOverlapParams {
    /// Ring slot of the centre frame in `frames`.
    pub centre_slot: u32,
    /// Non-zero when at least one neighbour slot is active.
    pub has_active: u32,
    /// Starting `f32` element index in `output` (`0` for standalone frames, `slot * frame_elems` for ring slots).
    pub output_offset_elems: u32,
}

#[inline(always)]
fn zero_filtered_block(filtered_blocks: &mut [f32], block_idx: u32, tid: u32, channels: u32) {
    let out_base = (block_idx * 64 + tid) * channels;
    unroll!(LANE in 0..2 => {
        if LANE < channels {
            write_unchecked(filtered_blocks, out_base + LANE, 0.0);
        }
    });
}

#[inline(always)]
fn dct2d_fwd_tile(
    u: u32,
    v: u32,
    value: f32,
    tile_a: &mut [f32; DCT_TILE_LEN],
    tile_b: &mut [f32; DCT_TILE_LEN],
) -> f32 {
    write_unchecked(tile_a, v * DCT_TILE_STRIDE + u, value);
    sync_cube();

    let mut row_sum = 0.0_f32;
    let row_base = v * DCT_TILE_STRIDE;
    let u_basis = u * BLOCK;
    unroll!(K in 0..8 => {
        let basis = read_unchecked(&DCT8_BASIS, u_basis + K);
        let sample = read_unchecked(tile_a, row_base + K);
        row_sum = ffma(basis, sample, row_sum);
    });
    write_unchecked(tile_b, row_base + u, row_sum);
    sync_cube();

    let mut col_sum = 0.0_f32;
    let v_basis = v * BLOCK;
    unroll!(K in 0..8 => {
        let basis = read_unchecked(&DCT8_BASIS, v_basis + K);
        let sample = read_unchecked(tile_b, K * DCT_TILE_STRIDE + u);
        col_sum = ffma(basis, sample, col_sum);
    });
    sync_cube();

    col_sum
}

#[inline(always)]
fn dct2d_inv_tile(
    u: u32,
    v: u32,
    coeff: f32,
    tile_a: &mut [f32; DCT_TILE_LEN],
    tile_b: &mut [f32; DCT_TILE_LEN],
) -> f32 {
    write_unchecked(tile_a, v * DCT_TILE_STRIDE + u, coeff);
    sync_cube();

    let mut row_sum = 0.0_f32;
    let row_base = v * DCT_TILE_STRIDE;
    unroll!(K in 0..8 => {
        let basis = read_unchecked(&DCT8_BASIS, K * BLOCK + u);
        let sample = read_unchecked(tile_a, row_base + K);
        row_sum = ffma(basis, sample, row_sum);
    });
    write_unchecked(tile_b, row_base + u, row_sum);
    sync_cube();

    let mut col_sum = 0.0_f32;
    unroll!(K in 0..8 => {
        let basis = read_unchecked(&DCT8_BASIS, K * BLOCK + v);
        let sample = read_unchecked(tile_b, K * DCT_TILE_STRIDE + u);
        col_sum = ffma(basis, sample, col_sum);
    });
    sync_cube();

    col_sum
}

/// Computes frequency-domain residual Wiener deltas for each overlapping 8x8 block.
#[spirv(compute(threads(8, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, workgroup shared buffer, builtin, or spec constant"
)]
pub fn nl4d_wiener_filter(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(push_constant)] params: &WienerFilterParams,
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] filtered_blocks: &mut [f32],
    #[spirv(workgroup)] dct_tile_a: &mut [f32; DCT_TILE_LEN],
    #[spirv(workgroup)] dct_tile_b: &mut [f32; DCT_TILE_LEN],
    #[spirv(workgroup)] red_buf: &mut [f32; IC_RED_LEN],
    #[spirv(workgroup)] nb_tile: &mut [f32; NB_TILE_LEN],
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
        zero_filtered_block(filtered_blocks, block_idx, tid, channels);
        return;
    }

    let frame_elems = width * height * channels;
    let centre_base = params.centre_slot * frame_elems;
    let origin_x = (bx * STEP) as i32 - HALF_MARGIN;
    let origin_y = (by * STEP) as i32 - HALF_MARGIN;

    let px = origin_x + u as i32;
    let py = origin_y + v as i32;
    let in_frame = (px >= 0) & (px < width as i32) & (py >= 0) & (py < height as i32);

    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let cpx = sclamp(px, 0, max_x) as u32;
    let cpy = sclamp(py, 0, max_y) as u32;
    let cpx_min = sclamp(origin_x, 0, max_x);
    let cpy_min = sclamp(origin_y, 0, max_y);
    let lu = cpx - cpx_min as u32;
    let lv = cpy - cpy_min as u32;

    let valid_count = reduce_sum_64_x1(tid, if in_frame { 1.0 } else { 0.0 }, red_buf);
    let inv_valid = 1.0 / valid_count;

    let mut t_raw = [0.0_f32; 2];
    let centre_pixel = centre_base + (cpy * width + cpx) * channels;
    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let sample = read_unchecked(frames, centre_pixel + LANE);
            write_unchecked(&mut t_raw, LANE, sample);
        }
    });

    let cell_x0 = (bx * STEP) as f32;
    let cell_x1 = ((bx * STEP + (STEP - 1)).min(width - 1)) as f32;
    let center_x = 0.5 * (cell_x0 + cell_x1);

    let cell_y0 = (by * STEP) as f32;
    let cell_y1 = ((by * STEP + (STEP - 1)).min(height - 1)) as f32;
    let center_y = 0.5 * (cell_y0 + cell_y1);

    let th_sq = params.th_gate * params.th_gate;
    let mut g_sum = 0.0_f32;
    let mut g_sq_sum = 0.0_f32;
    let mut res_acc = [0.0_f32; 2];
    let mut nb_k = 0_u32;

    while nb_k < neighbours {
        let slot = unpack_neighbour_slot(&params.neighbour_slots_packed, nb_k);
        if slot == u32::MAX {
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
            nb_k += 1;
            continue;
        }

        let plane_base = slot * frame_elems;
        let ax = cpx_min as f32 + vx0;
        let ay = cpy_min as f32 + vy0;
        let rx = fround(ax);
        let ry = fround(ay);
        let fast_path = (fabs(ax - rx) < FRAC_FAST_PATH) & (fabs(ay - ry) < FRAC_FAST_PATH);
        let mut diff_val = [0.0_f32; 2];
        let mut sq_diff = [0.0_f32; 2];

        if fast_path {
            let fast_x = sclamp(to_i32_fast(rx) + lu as i32, 0, max_x) as u32;
            let fast_y = sclamp(to_i32_fast(ry) + lv as i32, 0, max_y) as u32;
            let nb_pixel = plane_base + (fast_y * width + fast_x) * channels;
            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let sample = read_unchecked(frames, nb_pixel + LANE);
                    let diff = sample - read_unchecked(&t_raw, LANE);
                    write_unchecked(&mut diff_val, LANE, diff);
                    if in_frame {
                        write_unchecked(&mut sq_diff, LANE, diff * diff);
                    }
                }
            });
        } else {
            let floor_x = to_i32_fast(ffloor(ax));
            let floor_y = to_i32_fast(ffloor(ay));
            let wx = catmull_rom_weights_arr(ax - floor_x as f32);
            let wy = catmull_rom_weights_arr(ay - floor_y as f32);

            load_catmull_rom_tile_11x11(
                frames,
                plane_base,
                width,
                height,
                channels,
                floor_x - 1,
                floor_y - 1,
                tid,
                64,
                nb_tile,
                0,
            );
            sync_cube();

            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let sample = eval_catmull_rom_from_tile(nb_tile, 0, lu, lv, channels, LANE, wx, wy);
                    let diff = sample - read_unchecked(&t_raw, LANE);
                    write_unchecked(&mut diff_val, LANE, diff);
                    if in_frame {
                        write_unchecked(&mut sq_diff, LANE, diff * diff);
                    }
                }
            });
        }

        let (sum0, sum1) = if channels > 1 {
            reduce_sum_64_x2(
                tid,
                read_unchecked(&sq_diff, 0),
                read_unchecked(&sq_diff, 1),
                red_buf,
            )
        } else {
            (reduce_sum_64_x1(tid, read_unchecked(&sq_diff, 0), red_buf), 0.0)
        };

        let mse = if channels > 1 {
            fmax(sum0 * inv_valid, sum1 * inv_valid)
        } else {
            sum0 * inv_valid
        };

        let g_n = if mse < th_sq {
            let ratio = mse / th_sq;
            1.0 - ratio * ratio
        } else {
            0.0
        };

        if g_n > 0.0 {
            g_sum += g_n;
            g_sq_sum = ffma(g_n, g_n, g_sq_sum);

            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let prev = read_unchecked(&res_acc, LANE);
                    let diff = read_unchecked(&diff_val, LANE);
                    write_unchecked(&mut res_acc, LANE, ffma(g_n, diff, prev));
                }
            });
        }

        nb_k += 1;
    }

    if g_sum == 0.0 {
        zero_filtered_block(filtered_blocks, block_idx, tid, channels);
        return;
    }

    let inv_w = 1.0 / (1.0 + g_sum);
    let mut spec_bar = [0.0_f32; 2];

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let d_bar = read_unchecked(&res_acc, LANE) * inv_w;
            let coeff = dct2d_fwd_tile(u, v, d_bar, dct_tile_a, dct_tile_b);
            write_unchecked(&mut spec_bar, LANE, coeff);
        }
    });

    let var_scale = ffma(g_sum, g_sum, g_sq_sum) * (inv_w * inv_w);
    let sig_eff = params.sigma_ac * read_unchecked(&SPATIAL_SCALE_8, u) * read_unchecked(&SPATIAL_SCALE_8, v);
    let sig_sq = var_scale * (sig_eff * sig_eff);

    let spec_0 = read_unchecked(&spec_bar, 0);
    let energy = if channels > 1 {
        let spec_1 = read_unchecked(&spec_bar, 1);
        0.5 * ffma(spec_0, spec_0, spec_1 * spec_1)
    } else {
        spec_0 * spec_0
    };

    let wiener_w = if energy > sig_sq {
        (energy - sig_sq) / energy
    } else {
        0.0
    };
    let alpha = params.ac_damp * (1.0 - wiener_w);
    let out_base = (block_idx * 64 + tid) * channels;

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let delta_dct = alpha * read_unchecked(&spec_bar, LANE);
            let delta_px = dct2d_inv_tile(u, v, delta_dct, dct_tile_a, dct_tile_b);
            write_unchecked(filtered_blocks, out_base + LANE, delta_px);
        }
    });
}

#[inline(always)]
fn plane_sum_8(mut value: f32) -> f32 {
    value += plane_shuffle_xor(value, 1);
    value += plane_shuffle_xor(value, 2);
    value += plane_shuffle_xor(value, 4);
    value
}

#[inline(always)]
fn dct2d_fwd_reg_sub(line: &mut [f32; 8], sub: u32) {
    dct8_reg_fwd(line);
    transpose8_shuffle(line, sub);
    dct8_reg_fwd(line);
}

#[inline(always)]
fn dct2d_inv_reg_sub(line: &mut [f32; 8], sub: u32) {
    dct8_reg_inv(line);
    transpose8_shuffle(line, sub);
    dct8_reg_inv(line);
}

#[inline(always)]
fn zero_filtered_column(filtered_blocks: &mut [f32], block_idx: u32, u: u32, channels: u32) {
    unroll!(V in 0..8 => {
        let out_base = (block_idx * 64 + V * BLOCK + u) * channels;
        unroll!(LANE in 0..2 => {
            if LANE < channels {
                write_unchecked(filtered_blocks, out_base + LANE, 0.0);
            }
        });
    });
}

/// Subgroup-cooperative frequency-domain Wiener filter (8 lanes per 8x8 block, 8 blocks/WG).
///
/// Uses register 8-point DCT-II butterflies and `transpose8_shuffle` with zero `sync_cube()`
/// barriers. All `sync_plane()` barriers and shuffle operations execute unconditionally across
/// sibling blocks sharing a subgroup.
#[spirv(compute(threads(64, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, workgroup shared buffer, builtin, or spec constant"
)]
pub fn nl4d_wiener_filter_sub(
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(push_constant)] params: &WienerFilterParams,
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] filtered_blocks: &mut [f32],
    #[spirv(workgroup)] nb_tile: &mut [f32; WIENER_SUB_TILE_LEN],
) {
    if neighbours == 0 {
        return;
    }

    let blk_slot = local_idx >> 3;
    let u = local_idx & 7;
    let bx = group_id.x * (WIENER_SUB_BLOCKS as u32) + blk_slot;
    let by = group_id.y;
    let block_in_bounds = (bx < blocks_x) & (by < blocks_y);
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
        if block_in_bounds {
            zero_filtered_column(filtered_blocks, block_idx, u, channels);
        }

        return;
    }

    let frame_elems = width * height * channels;
    let centre_base = params.centre_slot * frame_elems;
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;

    let origin_x = (bx * STEP) as i32 - HALF_MARGIN;
    let origin_y = (by * STEP) as i32 - HALF_MARGIN;
    let px = origin_x + u as i32;
    let in_x = (px >= 0) & (px < width as i32);
    let cpx = sclamp(px, 0, max_x) as u32;
    let cpx_min = sclamp(origin_x, 0, max_x);
    let cpy_min = sclamp(origin_y, 0, max_y);
    let lu = cpx - cpx_min as u32;

    let valid_x = sclamp(origin_x + BLOCK as i32, 0, width as i32) - sclamp(origin_x, 0, width as i32);
    let valid_y = sclamp(origin_y + BLOCK as i32, 0, height as i32) - sclamp(origin_y, 0, height as i32);
    let inv_valid = if block_in_bounds {
        1.0 / ((valid_x * valid_y) as f32)
    } else {
        0.0
    };

    let mut t_raw_0 = [0.0_f32; 8];
    let mut t_raw_1 = [0.0_f32; 8];

    if block_in_bounds {
        unroll!(V in 0..8 => {
            let py = origin_y + V as i32;
            let cpy = sclamp(py, 0, max_y) as u32;
            let centre_pixel = centre_base + (cpy * width + cpx) * channels;
            write_unchecked(&mut t_raw_0, V, read_unchecked(frames, centre_pixel));
            if channels > 1 {
                write_unchecked(&mut t_raw_1, V, read_unchecked(frames, centre_pixel + 1));
            }
        });
    }

    let cell_x0 = (bx * STEP) as f32;
    let cell_x1 = ((bx * STEP + (STEP - 1)).min(width - 1)) as f32;
    let center_x = 0.5 * (cell_x0 + cell_x1);

    let cell_y0 = (by * STEP) as f32;
    let cell_y1 = ((by * STEP + (STEP - 1)).min(height - 1)) as f32;
    let center_y = 0.5 * (cell_y0 + cell_y1);

    let tile_base = blk_slot * (NB_TILE_LEN as u32);
    let th_sq = params.th_gate * params.th_gate;
    let mut g_sum = 0.0_f32;
    let mut g_sq_sum = 0.0_f32;
    let mut res_acc_0 = [0.0_f32; 8];
    let mut res_acc_1 = [0.0_f32; 8];
    let mut nb_k = 0_u32;

    while nb_k < neighbours {
        let slot = unpack_neighbour_slot(&params.neighbour_slots_packed, nb_k);
        if slot == u32::MAX {
            nb_k += 1;
            continue;
        }

        let mut seed_valid = false;
        let mut fast_path = true;
        let mut rx_i = 0_i32;
        let mut ry_i = 0_i32;
        let mut wx = [0.0_f32; 4];
        let mut wy = [0.0_f32; 4];
        let plane_base = slot * frame_elems;

        if block_in_bounds {
            let mv_in = nb_k * mv_stride + block_idx * 2;
            let vx0 = read_unchecked(subpixel_mv, mv_in);
            let vy0 = read_unchecked(subpixel_mv, mv_in + 1);
            let conf = read_unchecked(confidence, nb_k * conf_stride + block_idx);
            let seed_in_bounds = is_center_in_bounds(center_x, center_y, vx0, vy0, width, height);
            seed_valid = (conf > CONF_HARD_OCCLUSION) & seed_in_bounds;

            if seed_valid {
                let ax = cpx_min as f32 + vx0;
                let ay = cpy_min as f32 + vy0;
                let rx = fround(ax);
                let ry = fround(ay);
                fast_path = (fabs(ax - rx) < FRAC_FAST_PATH) & (fabs(ay - ry) < FRAC_FAST_PATH);

                if fast_path {
                    rx_i = to_i32_fast(rx);
                    ry_i = to_i32_fast(ry);
                } else {
                    let floor_x = to_i32_fast(ffloor(ax));
                    let floor_y = to_i32_fast(ffloor(ay));
                    wx = catmull_rom_weights_arr(ax - floor_x as f32);
                    wy = catmull_rom_weights_arr(ay - floor_y as f32);
                    load_catmull_rom_tile_11x11(
                        frames,
                        plane_base,
                        width,
                        height,
                        channels,
                        floor_x - 1,
                        floor_y - 1,
                        u,
                        BLOCK,
                        nb_tile,
                        tile_base,
                    );
                }
            }
        }

        sync_plane();

        let mut diff_0 = [0.0_f32; 8];
        let mut diff_1 = [0.0_f32; 8];
        let mut sq_0 = 0.0_f32;
        let mut sq_1 = 0.0_f32;

        if seed_valid {
            if fast_path {
                let fast_x = sclamp(rx_i + lu as i32, 0, max_x) as u32;
                unroll!(V in 0..8 => {
                    let py = origin_y + V as i32;
                    let in_frame = in_x & (py >= 0) & (py < height as i32);
                    let cpy = sclamp(py, 0, max_y) as u32;
                    let lv = cpy - cpy_min as u32;
                    let fast_y = sclamp(ry_i + lv as i32, 0, max_y) as u32;
                    let nb_pixel = plane_base + (fast_y * width + fast_x) * channels;

                    let d0 = read_unchecked(frames, nb_pixel) - read_unchecked(&t_raw_0, V);
                    write_unchecked(&mut diff_0, V, d0);
                    if in_frame {
                        sq_0 = ffma(d0, d0, sq_0);
                    }

                    if channels > 1 {
                        let d1 = read_unchecked(frames, nb_pixel + 1) - read_unchecked(&t_raw_1, V);
                        write_unchecked(&mut diff_1, V, d1);
                        if in_frame {
                            sq_1 = ffma(d1, d1, sq_1);
                        }
                    }
                });
            } else {
                unroll!(V in 0..8 => {
                    let py = origin_y + V as i32;
                    let in_frame = in_x & (py >= 0) & (py < height as i32);
                    let cpy = sclamp(py, 0, max_y) as u32;
                    let lv = cpy - cpy_min as u32;

                    let s0 = eval_catmull_rom_from_tile(nb_tile, tile_base, lu, lv, channels, 0, wx, wy);
                    let d0 = s0 - read_unchecked(&t_raw_0, V);
                    write_unchecked(&mut diff_0, V, d0);
                    if in_frame {
                        sq_0 = ffma(d0, d0, sq_0);
                    }

                    if channels > 1 {
                        let s1 = eval_catmull_rom_from_tile(nb_tile, tile_base, lu, lv, channels, 1, wx, wy);
                        let d1 = s1 - read_unchecked(&t_raw_1, V);
                        write_unchecked(&mut diff_1, V, d1);
                        if in_frame {
                            sq_1 = ffma(d1, d1, sq_1);
                        }
                    }
                });
            }
        }

        let sum0 = plane_sum_8(sq_0);
        let sum1 = if channels > 1 { plane_sum_8(sq_1) } else { 0.0 };

        if seed_valid {
            let mse = if channels > 1 {
                fmax(sum0 * inv_valid, sum1 * inv_valid)
            } else {
                sum0 * inv_valid
            };

            let g_n = if mse < th_sq {
                let ratio = mse / th_sq;
                1.0 - ratio * ratio
            } else {
                0.0
            };

            if g_n > 0.0 {
                g_sum += g_n;
                g_sq_sum = ffma(g_n, g_n, g_sq_sum);

                unroll!(V in 0..8 => {
                    let prev0 = read_unchecked(&res_acc_0, V);
                    write_unchecked(&mut res_acc_0, V, ffma(g_n, read_unchecked(&diff_0, V), prev0));
                    if channels > 1 {
                        let prev1 = read_unchecked(&res_acc_1, V);
                        write_unchecked(&mut res_acc_1, V, ffma(g_n, read_unchecked(&diff_1, V), prev1));
                    }
                });
            }
        }

        sync_plane();
        nb_k += 1;
    }

    let active_block = block_in_bounds & (g_sum > 0.0);
    let inv_w = if active_block { 1.0 / (1.0 + g_sum) } else { 0.0 };

    let mut line_0 = [0.0_f32; 8];
    let mut line_1 = [0.0_f32; 8];

    unroll!(V in 0..8 => {
        write_unchecked(&mut line_0, V, read_unchecked(&res_acc_0, V) * inv_w);
        if channels > 1 {
            write_unchecked(&mut line_1, V, read_unchecked(&res_acc_1, V) * inv_w);
        }
    });

    dct2d_fwd_reg_sub(&mut line_0, u);
    if channels > 1 {
        dct2d_fwd_reg_sub(&mut line_1, u);
    }

    let var_scale = ffma(g_sum, g_sum, g_sq_sum) * (inv_w * inv_w);
    let scale_v = read_unchecked(&SPATIAL_SCALE_8, u);

    unroll!(FU in 0..8 => {
        let sig_eff = params.sigma_ac * read_unchecked(&SPATIAL_SCALE_8, FU) * scale_v;
        let sig_sq = var_scale * (sig_eff * sig_eff);

        let spec_0 = read_unchecked(&line_0, FU);
        let energy = if channels > 1 {
            let spec_1 = read_unchecked(&line_1, FU);
            0.5 * ffma(spec_0, spec_0, spec_1 * spec_1)
        } else {
            spec_0 * spec_0
        };

        let wiener_w = if energy > sig_sq {
            (energy - sig_sq) / energy
        } else {
            0.0
        };
        let alpha = params.ac_damp * (1.0 - wiener_w);

        write_unchecked(&mut line_0, FU, alpha * spec_0);
        if channels > 1 {
            let spec_1 = read_unchecked(&line_1, FU);
            write_unchecked(&mut line_1, FU, alpha * spec_1);
        }
    });

    dct2d_inv_reg_sub(&mut line_0, u);
    if channels > 1 {
        dct2d_inv_reg_sub(&mut line_1, u);
    }

    if block_in_bounds {
        if g_sum > 0.0 {
            unroll!(V in 0..8 => {
                let out_base = (block_idx * 64 + V * BLOCK + u) * channels;
                write_unchecked(filtered_blocks, out_base, read_unchecked(&line_0, V));
                if channels > 1 {
                    write_unchecked(filtered_blocks, out_base + 1, read_unchecked(&line_1, V));
                }
            });
        } else {
            zero_filtered_column(filtered_blocks, block_idx, u, channels);
        }
    }
}

/// Reconstructs Wiener-filtered pixels via raised-sine 8x8 overlap-add with zero warping.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, builtin, push constant, or spec constant"
)]
pub fn nl4d_wiener_overlap(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &WienerOverlapParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] blocks_x: u32,
    #[spirv(spec_constant(id = 4))] blocks_y: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frames: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filtered_blocks: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let px = global_id.x;
    let py = global_id.y;
    if (px >= width) | (py >= height) {
        return;
    }

    let frame_elems = width * height * channels;
    let centre_base = params.centre_slot * frame_elems;
    let out_pixel = (py * width + px) * channels;
    let out_write_base = params.output_offset_elems + out_pixel;
    let mut current_val = [0.0_f32; 2];

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let sample = read_unchecked(frames, centre_base + out_pixel + LANE);
            write_unchecked(&mut current_val, LANE, sample);
        }
    });

    if params.has_active == 0 {
        unroll!(LANE in 0..2 => {
            if LANE < channels {
                write_unchecked(output, out_write_base + LANE, read_unchecked(&current_val, LANE));
            }
        });

        return;
    }

    let bx_hi = ((px + HALF_MARGIN as u32) >> 2) as i32;
    let bx_lo = bx_hi - 1;
    let by_hi = ((py + HALF_MARGIN as u32) >> 2) as i32;
    let by_lo = by_hi - 1;

    let mut delta_acc = [0.0_f32; 2];
    let mut has_delta = [0_u32; 2];
    let mut win_sum = 0.0_f32;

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
                    let tid = v * BLOCK + u;
                    let blk_base = (block_idx * 64 + tid) * channels;

                    unroll!(LANE in 0..2 => {
                        if LANE < channels {
                            let delta = read_unchecked(filtered_blocks, blk_base + LANE);
                            if delta != 0.0 {
                                write_unchecked(&mut has_delta, LANE, 1);
                                let prev = read_unchecked(&delta_acc, LANE);
                                write_unchecked(&mut delta_acc, LANE, ffma(spatial_w, delta, prev));
                            }
                        }
                    });
                }
            });
        }
    });

    let inv_win = 1.0 / win_sum;
    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let current = read_unchecked(&current_val, LANE);
            let out_val = if read_unchecked(&has_delta, LANE) != 0 {
                clamp_fast(ffma(read_unchecked(&delta_acc, LANE), inv_win, current), 0.0, 1.0)
            } else {
                current
            };
            write_unchecked(output, out_write_base + LANE, out_val);
        }
    });
}
