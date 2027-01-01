use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::prefilter::accumulate_hist_subhist;
use super::{pack_chroma_u16x2, sample_sigma_median5, unpack_chroma_u16x2};
use crate::helpers::{
    clamp_fast,
    fmax,
    fsqrt,
    read_unchecked,
    sclamp,
    sync_cube,
    unroll,
    write_unchecked,
};
#[cfg(target_arch = "spirv")]
use crate::helpers::{fexp, flog, to_u32_fast};

/// Workgroup side for Stage 0 guide kernels.
const TILE: u32 = 16;

/// Workgroup shared element count (`16 * 16 = 256`).
const TILE_LEN: usize = (TILE * TILE) as usize;

/// Padded shared luma tile side for `flow_census` (`16 + 2 * 2 = 20`).
const CENSUS_TILE_SIDE: u32 = TILE + 4;

/// Padded shared luma tile element count for `flow_census` (`20 * 20 = 400`, `1,600 B`).
const CENSUS_TILE_LEN: usize = (CENSUS_TILE_SIDE * CENSUS_TILE_SIDE) as usize;

/// 16-neighbour Ternary Census tap offsets `(dx, dy)` in `-2..=2`.
const CENSUS_OFFSETS: [(i32, i32); 16] = [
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
    let mut nat_active = false;
    let mut bin_nat = 0_u32;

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
            bin_nat = bin_log_hist(d_nat);
            nat_active = true;
        }
    }

    accumulate_hist_subhist(hist_nat, nat_active, bin_nat);
    sync_cube();

    let valid_w = (push.l1_width - group.x * TILE).min(TILE);
    let valid_h = (push.l1_height - group.y * TILE).min(TILE);
    let l1_active = local.x + 1 < valid_w && local.y + 1 < valid_h;
    let bin_l1 = if l1_active {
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
        bin_log_hist(d_l1)
    } else {
        0
    };

    accumulate_hist_subhist(hist_l1, l1_active, bin_l1);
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
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, storage buffers, and shared tile"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_census(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &CensusPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] pyramid_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] pyramid_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pyramid_census: &mut [u32],
    #[spirv(workgroup)] tile_luma: &mut [f32; CENSUS_TILE_LEN],
) {
    let wg_x0 = (group.x * TILE) as i32 - 2;
    let wg_y0 = (group.y * TILE) as i32 - 2;
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;

    let mut load_idx = local_idx;
    while load_idx < CENSUS_TILE_LEN as u32 {
        let ty = load_idx / CENSUS_TILE_SIDE;
        let tx = load_idx - ty * CENSUS_TILE_SIDE;
        let gx = sclamp(wg_x0 + tx as i32, 0, max_x) as u32;
        let gy = sclamp(wg_y0 + ty as i32, 0, max_y) as u32;
        let val = read_unchecked(pyramid_luma, push.level_offset + gy * push.width + gx);
        write_unchecked(tile_luma, load_idx, val);
        load_idx += TILE_LEN as u32;
    }

    sync_cube();

    let px = global.x;
    let py = global.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let cx = (local.x + 2) as i32;
    let cy = (local.y + 2) as i32;
    let center = read_unchecked(tile_luma, (cy as u32) * CENSUS_TILE_SIDE + (cx as u32));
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

    let mut packed = 0_u32;
    unroll!(K in 0..16 => {
        let (dx, dy) = CENSUS_OFFSETS[K as usize];
        let tile_idx = ((cy + dy) as u32) * CENSUS_TILE_SIDE + ((cx + dx) as u32);
        let sample = read_unchecked(tile_luma, tile_idx);
        let diff = sample - center;
        let trit = if diff > tau {
            1_u32
        } else if diff < -tau {
            2_u32
        } else {
            0_u32
        };
        packed |= trit << (K * 2);
    });

    let center_idx = push.level_offset + py * push.width + px;
    write_unchecked(pyramid_census, center_idx, packed);
}
