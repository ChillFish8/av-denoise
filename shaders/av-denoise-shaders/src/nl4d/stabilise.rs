use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    fmax,
    plane_shuffle_xor,
    read_unchecked,
    sync_cube,
    to_u32_fast,
    unroll,
    write_unchecked,
};

/// The side of one fine block in pixels.
const BLOCK: u32 = 8;

/// Pixels between neighbouring fine blocks along each axis (half-block overlap).
const STEP: u32 = 4;

/// Maximum supported temporal radius in frames on each side of the centre frame.
const MAX_TEMPORAL_RADIUS: u32 = 8;

/// Maximum number of temporal neighbours (`2 * MAX_TEMPORAL_RADIUS`).
const MAX_NEIGHBOURS: usize = (2 * MAX_TEMPORAL_RADIUS) as usize;

/// Sentinel byte value for an inactive temporal neighbour slot.
const INVALID_SLOT: u32 = 0xFF;

/// Number of covering fine blocks loaded into workgroup memory for one 16x16 pixel tile (`5 x 5`).
const TILE_BLOCKS: usize = 25;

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
    /// Maximum total neighbour blend fraction in `0.0..1.0`.
    pub max_blend: f32,
    /// Minimum motion confidence required for a neighbour to contribute.
    pub conf_floor: f32,
    /// Packed neighbour ring slots, one byte per neighbour (`0xFF` = invalid).
    pub neighbour_slots: [u32; 4],
}

/// Push constants for [nl4d_stabilise_blend].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StabiliseBlendParams {
    /// Ring slot of the centre frame in `frames`.
    pub centre_slot: u32,
    /// Packed neighbour ring slots, one byte per neighbour (`0xFF` = invalid).
    pub neighbour_slots: [u32; 4],
}

#[inline(always)]
fn unpack_slot(packed: [u32; 4], k: u32) -> u32 {
    let word = read_unchecked(&packed, k >> 2);
    let shift = (k & 3) * 8;
    (word >> shift) & 0xFF
}

#[expect(
    clippy::too_many_arguments,
    reason = "passes plane geometry and row coordinates directly without wrapping"
)]
#[inline(always)]
fn sample_row_horiz(
    frames: &[f32],
    slot_base: u32,
    width: u32,
    channels: u32,
    y: u32,
    x0: u32,
    x1: u32,
    frac_x: f32,
) -> (f32, f32) {
    let row = (slot_base + y) * width;
    let idx0 = (row + x0) * channels;
    let idx1 = (row + x1) * channels;
    let p0 = read_unchecked(frames, idx0);
    let p1 = read_unchecked(frames, idx1);
    let span0 = p1 - p0;
    let val0 = ffma(span0, frac_x, p0);

    let val1 = if channels == 2 {
        let q0 = read_unchecked(frames, idx0 + 1);
        let q1 = read_unchecked(frames, idx1 + 1);
        let span1 = q1 - q0;
        ffma(span1, frac_x, q0)
    } else {
        0.0
    };

    (val0, val1)
}

#[inline(always)]
fn sample_bilinear_pair(
    frames: &[f32],
    slot: u32,
    width: u32,
    height: u32,
    channels: u32,
    fx: f32,
    fy: f32,
) -> (f32, f32) {
    let last_x = width - 1;
    let last_y = height - 1;
    let clamped_x = clamp_fast(fx, 0.0, last_x as f32);
    let clamped_y = clamp_fast(fy, 0.0, last_y as f32);
    let floor_x = ffloor(clamped_x);
    let floor_y = ffloor(clamped_y);
    let frac_x = clamped_x - floor_x;
    let frac_y = clamped_y - floor_y;
    let x0 = to_u32_fast(floor_x);
    let y0 = to_u32_fast(floor_y);
    let x1 = (x0 + 1).min(last_x);
    let y1 = (y0 + 1).min(last_y);

    let slot_base = slot * height;
    let (top0, top1) = sample_row_horiz(frames, slot_base, width, channels, y0, x0, x1, frac_x);
    let (bot0, bot1) = sample_row_horiz(frames, slot_base, width, channels, y1, x0, x1, frac_x);

    let span0 = bot0 - top0;
    let val0 = ffma(span0, frac_y, top0);
    let val1 = if channels == 2 {
        let span1 = bot1 - top1;
        ffma(span1, frac_y, top1)
    } else {
        0.0
    };

    (val0, val1)
}

#[inline(always)]
fn abs_diff(a: f32, b: f32) -> f32 {
    let diff = a - b;
    if diff < 0.0 { -diff } else { diff }
}

#[expect(
    clippy::too_many_arguments,
    reason = "passes row-sliding bilinear state directly without wrapping"
)]
#[inline(always)]
fn eval_sliding_row(
    frames: &[f32],
    slot_base: u32,
    width: u32,
    channels: u32,
    last_y: u32,
    max_y: f32,
    py: u32,
    mv_y: f32,
    x0: u32,
    x1: u32,
    frac_x: f32,
    prev_y1: u32,
    prev_bot0: f32,
    prev_bot1: f32,
    c0_val: f32,
    c1_val: f32,
) -> (f32, u32, f32, f32) {
    let fy = py as f32 + mv_y;
    let cy = clamp_fast(fy, 0.0, max_y);
    let floor_y = ffloor(cy);
    let frac_y = cy - floor_y;
    let y0 = to_u32_fast(floor_y);
    let y1 = (y0 + 1).min(last_y);

    let (top0, top1) = if y0 == prev_y1 {
        (prev_bot0, prev_bot1)
    } else {
        sample_row_horiz(frames, slot_base, width, channels, y0, x0, x1, frac_x)
    };
    let (bot0, bot1) = if y1 == y0 {
        (top0, top1)
    } else {
        sample_row_horiz(frames, slot_base, width, channels, y1, x0, x1, frac_x)
    };

    let n0 = ffma(bot0 - top0, frac_y, top0);
    let mut row_sad = abs_diff(c0_val, n0);
    if channels == 2 {
        let n1 = ffma(bot1 - top1, frac_y, top1);
        row_sad += abs_diff(c1_val, n1);
    }

    (row_sad, y1, bot0, bot1)
}

/// Computes normalized per-block, per-neighbour temporal stabilisation weights.
///
/// Eight threads (`local_id.x in 0..8`) cooperate on each 8x8 fine block `(bx, by)`, where
/// `bx = workgroup_id.x` and `by = workgroup_id.y * 8 + local_id.y`. Each lane caches its
/// 8 vertical centre samples in registers, evaluates row-sliding bilinear differences across
/// `dy in 0..8`, and reduces the patch SAD across the 8 lanes via subgroup XOR shuffles.
///
/// Output layout: `block_weights[k * (blocks_x * blocks_y) + block_idx]`.
#[spirv(compute(threads(8, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn nl4d_stabilise_weights(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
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
) {
    let dx = local_id.x;
    let bx = workgroup_id.x;
    let by = workgroup_id.y * BLOCK + local_id.y;
    if (bx >= blocks_x) | (by >= blocks_y) {
        return;
    }

    let block_idx = by * blocks_x + bx;
    let blocks = blocks_x * blocks_y;
    let origin_x = bx * STEP;
    let origin_y = by * STEP;
    let last_x = width - 1;
    let last_y = height - 1;
    let max_x = last_x as f32;
    let max_y = last_y as f32;
    let px = (origin_x + dx).min(last_x);
    let px_f = px as f32;
    let th_mad = params.th_mad;
    let th_sq = th_mad * th_mad;
    let inv_samples = 1.0 / (BLOCK * BLOCK * channels) as f32;
    let centre_base = params.centre_slot * height;

    let mut c0 = [0.0_f32; 8];
    let mut c1 = [0.0_f32; 8];
    unroll!(DY in 0..8 => {
        let py = (origin_y + DY).min(last_y);
        let centre_pixel = ((centre_base + py) * width + px) * channels;
        c0[DY as usize] = read_unchecked(frames, centre_pixel);
        if channels == 2 {
            c1[DY as usize] = read_unchecked(frames, centre_pixel + 1);
        }
    });

    let mut raw_weights = [0.0_f32; MAX_NEIGHBOURS];
    let mut total_n = 0.0_f32;

    if neighbours > 0 {
        let mut k = 0_u32;
        loop {
            let slot = unpack_slot(params.neighbour_slots, k);
            let mut weight = 0.0_f32;

            if slot != INVALID_SLOT {
                let conf = read_unchecked(confidence, k * conf_stride + block_idx);

                if conf >= params.conf_floor {
                    let mv_idx = k * mv_stride + block_idx * 2;
                    let mv_x = read_unchecked(subpixel_mv, mv_idx);
                    let mv_y = read_unchecked(subpixel_mv, mv_idx + 1);

                    let fx = px_f + mv_x;
                    let clamped_x = clamp_fast(fx, 0.0, max_x);
                    let floor_x = ffloor(clamped_x);
                    let frac_x = clamped_x - floor_x;
                    let x0 = to_u32_fast(floor_x);
                    let x1 = (x0 + 1).min(last_x);
                    let slot_base = slot * height;

                    let py0 = origin_y.min(last_y);
                    let fy0 = py0 as f32 + mv_y;
                    let cy0 = clamp_fast(fy0, 0.0, max_y);
                    let floor_y0 = ffloor(cy0);
                    let frac_y0 = cy0 - floor_y0;
                    let y0_init = to_u32_fast(floor_y0);
                    let y1_init = (y0_init + 1).min(last_y);

                    let (top0_init, top1_init) =
                        sample_row_horiz(frames, slot_base, width, channels, y0_init, x0, x1, frac_x);
                    let (bot0_init, bot1_init) = if y1_init == y0_init {
                        (top0_init, top1_init)
                    } else {
                        sample_row_horiz(frames, slot_base, width, channels, y1_init, x0, x1, frac_x)
                    };

                    let n0_init = ffma(bot0_init - top0_init, frac_y0, top0_init);
                    let mut sad = abs_diff(c0[0], n0_init);
                    if channels == 2 {
                        let n1_init = ffma(bot1_init - top1_init, frac_y0, top1_init);
                        sad += abs_diff(c1[0], n1_init);
                    }

                    let mut prev_y1 = y1_init;
                    let mut prev_bot0 = bot0_init;
                    let mut prev_bot1 = bot1_init;

                    unroll!(DY in 1..7 => {
                        let py = (origin_y + DY).min(last_y);
                        let (row_sad, y1, bot0, bot1) = eval_sliding_row(
                            frames,
                            slot_base,
                            width,
                            channels,
                            last_y,
                            max_y,
                            py,
                            mv_y,
                            x0,
                            x1,
                            frac_x,
                            prev_y1,
                            prev_bot0,
                            prev_bot1,
                            c0[DY as usize],
                            c1[DY as usize],
                        );
                        sad += row_sad;
                        prev_y1 = y1;
                        prev_bot0 = bot0;
                        prev_bot1 = bot1;
                    });

                    let py7 = (origin_y + 7).min(last_y);
                    let (row_sad7, _, _, _) = eval_sliding_row(
                        frames, slot_base, width, channels, last_y, max_y, py7, mv_y, x0, x1, frac_x,
                        prev_y1, prev_bot0, prev_bot1, c0[7], c1[7],
                    );
                    sad += row_sad7;

                    sad += plane_shuffle_xor(sad, 4);
                    sad += plane_shuffle_xor(sad, 2);
                    sad += plane_shuffle_xor(sad, 1);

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
            }

            write_unchecked(&mut raw_weights, k, weight);
            total_n += weight;

            k += 1;
            if k >= neighbours {
                break;
            }
        }
    }

    if dx == 0 {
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
}

/// Blends the centre frame with motion-compensated neighbour frames using overlapped raised-sine
/// block windows.
///
/// One thread runs per pixel `(px, py)` in a 16x16 workgroup. The outer loop iterates over
/// temporal neighbours `k` so all 256 threads sample one neighbour frame at a time. For each
/// active neighbour, the workgroup preloads the 5x5 covering fine blocks' weights and motion
/// vectors into shared memory, merges duplicate motion vectors among each pixel's up-to-4
/// covering blocks, and accumulates the windowed blend.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
pub fn nl4d_stabilise_blend(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] block_weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] shared_w: &mut [f32; TILE_BLOCKS],
    #[spirv(workgroup)] shared_mvx: &mut [f32; TILE_BLOCKS],
    #[spirv(workgroup)] shared_mvy: &mut [f32; TILE_BLOCKS],
) {
    let px = global_id.x;
    let py = global_id.y;
    let in_bounds = (px < width) & (py < height);

    let last_x = width - 1;
    let last_y = height - 1;
    let px_c = px.min(last_x);
    let py_c = py.min(last_y);

    let blocks = blocks_x * blocks_y;
    let last_bx = blocks_x - 1;
    let last_by = blocks_y - 1;

    let wg_bx = workgroup_id.x * STEP;
    let wg_by = workgroup_id.y * STEP;
    let bx_base = if wg_bx > 0 { wg_bx - 1 } else { 0 }.min(last_bx);
    let by_base = if wg_by > 0 { wg_by - 1 } else { 0 }.min(last_by);

    let bx1 = (px_c / STEP).min(last_bx);
    let bx0 = if px_c >= STEP {
        ((px_c - STEP) / STEP).min(last_bx)
    } else {
        0
    };
    let by1 = (py_c / STEP).min(last_by);
    let by0 = if py_c >= STEP {
        ((py_c - STEP) / STEP).min(last_by)
    } else {
        0
    };

    let lbx0 = bx0 - bx_base;
    let lbx1 = bx1 - bx_base;
    let lby0 = by0 - by_base;
    let lby1 = by1 - by_base;
    let idx0 = lby0 * 5 + lbx0;
    let idx1 = lby0 * 5 + lbx1;
    let idx2 = lby1 * 5 + lbx0;
    let idx3 = lby1 * 5 + lbx1;

    let ux0 = (px_c - bx0 * STEP).min(BLOCK - 1);
    let ux1 = (px_c - bx1 * STEP).min(BLOCK - 1);
    let uy0 = (py_c - by0 * STEP).min(BLOCK - 1);
    let uy1 = (py_c - by1 * STEP).min(BLOCK - 1);
    let wx0 = read_unchecked(&WINDOW_WEIGHTS, ux0);
    let wx1 = if bx1 != bx0 {
        read_unchecked(&WINDOW_WEIGHTS, ux1)
    } else {
        0.0
    };
    let wy0 = read_unchecked(&WINDOW_WEIGHTS, uy0);
    let wy1 = if by1 != by0 {
        read_unchecked(&WINDOW_WEIGHTS, uy1)
    } else {
        0.0
    };

    let win0 = wx0 * wy0;
    let win1 = wx1 * wy0;
    let win2 = wx0 * wy1;
    let win3 = wx1 * wy1;
    let win_sum = (win0 + win1) + (win2 + win3);

    let centre_pixel = ((params.centre_slot * height + py_c) * width + px_c) * channels;
    let centre0 = read_unchecked(frames, centre_pixel);
    let centre1 = if channels == 2 {
        read_unchecked(frames, centre_pixel + 1)
    } else {
        0.0
    };

    let fx_base = px_c as f32;
    let fy_base = py_c as f32;
    let tid = local_id.y * 16 + local_id.x;

    let mut acc0 = 0.0_f32;
    let mut acc1 = 0.0_f32;
    let mut total_win_w = 0.0_f32;

    if neighbours > 0 {
        let mut k = 0_u32;
        loop {
            let slot = unpack_slot(params.neighbour_slots, k);

            if slot != INVALID_SLOT {
                if tid < TILE_BLOCKS as u32 {
                    let ly = tid / 5;
                    let lx = tid - ly * 5;
                    let gbx = (bx_base + lx).min(last_bx);
                    let gby = (by_base + ly).min(last_by);
                    let block_idx = gby * blocks_x + gbx;

                    let w = read_unchecked(block_weights, k * blocks + block_idx);
                    write_unchecked(shared_w, tid, w);

                    let mv_idx = k * mv_stride + block_idx * 2;
                    let mvx = read_unchecked(subpixel_mv, mv_idx);
                    let mvy = read_unchecked(subpixel_mv, mv_idx + 1);
                    write_unchecked(shared_mvx, tid, mvx);
                    write_unchecked(shared_mvy, tid, mvy);
                }

                sync_cube();

                let mut tw0 = win0 * read_unchecked(shared_w, idx0);
                let mut tw1 = win1 * read_unchecked(shared_w, idx1);
                let mut tw2 = win2 * read_unchecked(shared_w, idx2);
                let mut tw3 = win3 * read_unchecked(shared_w, idx3);

                let mvx0 = read_unchecked(shared_mvx, idx0);
                let mvy0 = read_unchecked(shared_mvy, idx0);
                let mvx1 = read_unchecked(shared_mvx, idx1);
                let mvy1 = read_unchecked(shared_mvy, idx1);
                let mvx2 = read_unchecked(shared_mvx, idx2);
                let mvy2 = read_unchecked(shared_mvy, idx2);
                let mvx3 = read_unchecked(shared_mvx, idx3);
                let mvy3 = read_unchecked(shared_mvy, idx3);

                total_win_w += (tw0 + tw1) + (tw2 + tw3);

                if (tw0 > 0.0) & (tw1 > 0.0) & (mvx1 == mvx0) & (mvy1 == mvy0) {
                    tw0 += tw1;
                    tw1 = 0.0;
                }
                if (tw0 > 0.0) & (tw2 > 0.0) & (mvx2 == mvx0) & (mvy2 == mvy0) {
                    tw0 += tw2;
                    tw2 = 0.0;
                }
                if (tw0 > 0.0) & (tw3 > 0.0) & (mvx3 == mvx0) & (mvy3 == mvy0) {
                    tw0 += tw3;
                    tw3 = 0.0;
                }
                if (tw1 > 0.0) & (tw2 > 0.0) & (mvx2 == mvx1) & (mvy2 == mvy1) {
                    tw1 += tw2;
                    tw2 = 0.0;
                }
                if (tw1 > 0.0) & (tw3 > 0.0) & (mvx3 == mvx1) & (mvy3 == mvy1) {
                    tw1 += tw3;
                    tw3 = 0.0;
                }
                if (tw2 > 0.0) & (tw3 > 0.0) & (mvx3 == mvx2) & (mvy3 == mvy2) {
                    tw2 += tw3;
                    tw3 = 0.0;
                }

                if tw0 > 0.0 {
                    let (s0, s1) = sample_bilinear_pair(
                        frames,
                        slot,
                        width,
                        height,
                        channels,
                        fx_base + mvx0,
                        fy_base + mvy0,
                    );
                    acc0 = ffma(tw0, s0, acc0);
                    if channels == 2 {
                        acc1 = ffma(tw0, s1, acc1);
                    }
                }
                if tw1 > 0.0 {
                    let (s0, s1) = sample_bilinear_pair(
                        frames,
                        slot,
                        width,
                        height,
                        channels,
                        fx_base + mvx1,
                        fy_base + mvy1,
                    );
                    acc0 = ffma(tw1, s0, acc0);
                    if channels == 2 {
                        acc1 = ffma(tw1, s1, acc1);
                    }
                }
                if tw2 > 0.0 {
                    let (s0, s1) = sample_bilinear_pair(
                        frames,
                        slot,
                        width,
                        height,
                        channels,
                        fx_base + mvx2,
                        fy_base + mvy2,
                    );
                    acc0 = ffma(tw2, s0, acc0);
                    if channels == 2 {
                        acc1 = ffma(tw2, s1, acc1);
                    }
                }
                if tw3 > 0.0 {
                    let (s0, s1) = sample_bilinear_pair(
                        frames,
                        slot,
                        width,
                        height,
                        channels,
                        fx_base + mvx3,
                        fy_base + mvy3,
                    );
                    acc0 = ffma(tw3, s0, acc0);
                    if channels == 2 {
                        acc1 = ffma(tw3, s1, acc1);
                    }
                }

                sync_cube();
            }

            k += 1;
            if k >= neighbours {
                break;
            }
        }
    }

    if in_bounds {
        let w_centre = fmax(win_sum - total_win_w, 0.0);
        let inv_win = 1.0 / win_sum;
        let out_pixel = (py * width + px) * channels;

        let val0 = if total_win_w > 0.0 {
            ffma(w_centre, centre0, acc0) * inv_win
        } else {
            centre0
        };
        write_unchecked(output, out_pixel, val0);

        if channels == 2 {
            let val1 = if total_win_w > 0.0 {
                ffma(w_centre, centre1, acc1) * inv_win
            } else {
                centre1
            };
            write_unchecked(output, out_pixel + 1, val1);
        }
    }
}
