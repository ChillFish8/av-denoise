use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    fmax,
    read_unchecked,
    sync_cube,
    workgroup_atomic_add_u32,
    workgroup_atomic_load_u32,
    workgroup_atomic_store_u32,
    write_unchecked,
};

/// Side length of the tiled 2D grain field scored per seed.
const FIELD_SIZE: u32 = 512;
/// Half the FFT length, matching the 256 threads in one workgroup.
const HALF_SIZE: u32 = FIELD_SIZE / 2;
/// Log2 of [FIELD_SIZE].
const FFT_STAGES: u32 = 9;
/// Number of half-plane lag rows (`dy in 0..200`) retained after the column inverse FFT.
const HALF_ROWS: u32 = 200;
/// Number of compact columns per row in `autocov_half` (`0..200` for `dx >= 0`, `200..399` for
/// `dx in -199..=-1`, `399` padded with `0.0`).
const HALF_COLS: u32 = 400;
/// Total elements in one seed's compact half-plane autocorrelation buffer.
const HALF_PLANE_ELEMS: u32 = HALF_ROWS * HALF_COLS;
/// Elements in one 73x82 AV1 luma template.
const TEMPLATE_LEN: u32 = 73 * 82;
/// Columns in one 73x82 AV1 luma template.
const TEMPLATE_COLS: u32 = 82;
/// 32x32 blocks per seed in a 512x512 field (`16 * 16`).
const BLOCKS_PER_SEED: u32 = 16 * 16;
/// Scale applied to 8-bit template samples before FFT to keep PSD values well inside `f32`.
const SAMPLE_SCALE: f32 = 1.0 / 128.0;
/// Normalization applied to the 2D power spectrum before inverse FFT.
const PSD_SCALE: f32 = 1.0 / ((FIELD_SIZE * FIELD_SIZE) as f32);
/// Inverse FFT length normalization (`1 / 512`).
const INV_FIELD_SCALE: f32 = 1.0 / (FIELD_SIZE as f32);
/// Threads per workgroup in `grain_seed_score_reduce`.
const REDUCE_THREADS: u32 = 256;
/// `f32` words written per seed into `seed_stats`.
const SEED_STATS_STRIDE: u32 = 8;
/// Squared minimum lag distance (`12 * 12`) excluded from the half-plane tiling metric.
const MIN_LAG_DIST_SQ: u32 = 144;
/// Number of non-zero 32x32 block-grid multiples in the half-plane (`6 + 6 * 13`).
const BLOCK_GRID_POINTS: u32 = 84;
/// Length of the horizontal and vertical directional streak bands (`13..200`).
const AXIS_BAND_LEN: u32 = HALF_ROWS - 13;
/// Length of the diagonal directional streak bands (`9..141`).
const DIAG_BAND_LEN: u32 = 141 - 9;

const fn kept_lag_count() -> u32 {
    let mut count = 0u32;
    let mut dy = 0u32;
    while dy < HALF_ROWS {
        let dx_start = if dy == 0 { 0i32 } else { -(HALF_ROWS as i32 - 1) };
        let mut dx = dx_start;
        while dx < HALF_ROWS as i32 {
            let dist_sq = dy * dy + (dx * dx) as u32;
            if dist_sq > MIN_LAG_DIST_SQ {
                count += 1;
            }
            dx += 1;
        }
        dy += 1;
    }

    count
}

const KEPT_LAG_COUNT: u32 = kept_lag_count();
const _: () = assert!(KEPT_LAG_COUNT == 79_380);
const TAIL_RANK: u32 = (0.999_f64 * (KEPT_LAG_COUNT - 1) as f64) as u32;
const _: () = assert!(TAIL_RANK == 79_299);

/// Push constants for the batched 512x512 2D FFT seed-scoring passes.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SeedFftParams {
    /// Number of seeds in the current GPU chunk dispatch.
    pub batch_seeds: u32,
    /// Base seed index into the full-batch `templates`, `block_offsets`, and `seed_stats` buffers.
    pub seed_offset: u32,
}

/// In-place 512-point radix-2 FFT in shared memory using 256 threads (`tid in 0..256`).
///
/// The caller must synchronize shared memory before calling. On return, shared memory is
/// synchronized and holds the transformed sequence (divided by 512 when `inverse` is true).
#[inline(always)]
fn fft_512(
    re: &mut [f32; FIELD_SIZE as usize],
    im: &mut [f32; FIELD_SIZE as usize],
    twiddles: &[f32],
    tid: u32,
    inverse: bool,
) {
    // Bit-reversal permutation: each pair `(i, j)` with `i < j` is swapped by exactly one thread.
    let mut pass = 0u32;
    while pass < 2 {
        let i = tid + pass * HALF_SIZE;
        let j = i.reverse_bits() >> (32 - FFT_STAGES);
        if i < j {
            let ri = read_unchecked(re, i);
            let ii = read_unchecked(im, i);
            let rj = read_unchecked(re, j);
            let ij = read_unchecked(im, j);
            write_unchecked(re, i, rj);
            write_unchecked(im, i, ij);
            write_unchecked(re, j, ri);
            write_unchecked(im, j, ii);
        }
        pass += 1;
    }
    sync_cube();

    let mut stage = 0u32;
    while stage < FFT_STAGES {
        let half = 1u32 << stage;
        let group = tid >> stage;
        let k = tid & (half - 1);
        let even = (group << (stage + 1)) | k;
        let odd = even + half;

        let tw_idx = k << ((FFT_STAGES - 1) - stage);
        let cos = read_unchecked(twiddles, tw_idx * 2);
        let sin_pos = read_unchecked(twiddles, tw_idx * 2 + 1);
        let sin = if inverse { sin_pos } else { -sin_pos };

        let er = read_unchecked(re, even);
        let ei = read_unchecked(im, even);
        let or = read_unchecked(re, odd);
        let oi = read_unchecked(im, odd);

        let tr = or * cos - oi * sin;
        let ti = or * sin + oi * cos;

        write_unchecked(re, even, er + tr);
        write_unchecked(im, even, ei + ti);
        write_unchecked(re, odd, er - tr);
        write_unchecked(im, odd, ei - ti);

        sync_cube();
        stage += 1;
    }

    if inverse {
        let r0 = read_unchecked(re, tid) * INV_FIELD_SCALE;
        let i0 = read_unchecked(im, tid) * INV_FIELD_SCALE;
        let r1 = read_unchecked(re, tid + HALF_SIZE) * INV_FIELD_SCALE;
        let i1 = read_unchecked(im, tid + HALF_SIZE) * INV_FIELD_SCALE;
        write_unchecked(re, tid, r0);
        write_unchecked(im, tid, i0);
        write_unchecked(re, tid + HALF_SIZE, r1);
        write_unchecked(im, tid + HALF_SIZE, i1);
        sync_cube();
    }
}

/// Forward 512-point row FFT of each seed's tiled 512x512 luma grain field, writing transposed
/// complex frequencies `freq_a[b, x, y]` for coalesced column reads.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, push constants, or a shared array"
)]
pub fn grain_seed_fft_row(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] params: &SeedFftParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] templates: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_offsets: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] freq_a: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] twiddles: &[f32],
    #[spirv(workgroup)] re: &mut [f32; FIELD_SIZE as usize],
    #[spirv(workgroup)] im: &mut [f32; FIELD_SIZE as usize],
) {
    let y = wg_id.x;
    let b = wg_id.y;
    if b >= params.batch_seeds {
        return;
    }

    let tid = local_id.x;
    let block_row = y >> 5;
    let local_y = y & 31;
    let global_seed = params.seed_offset + b;
    let tmpl_base = global_seed * TEMPLATE_LEN;
    let off_base = global_seed * BLOCKS_PER_SEED + block_row * 16;

    let mut pass = 0u32;
    while pass < 2 {
        let x = tid + pass * HALF_SIZE;
        let packed = read_unchecked(block_offsets, off_base + (x >> 5));
        let ox = packed & 0xFFFF;
        let oy = packed >> 16;
        let sample = read_unchecked(
            templates,
            tmpl_base + (oy + local_y) * TEMPLATE_COLS + (ox + (x & 31)),
        );
        write_unchecked(re, x, (sample as f32) * SAMPLE_SCALE);
        write_unchecked(im, x, 0.0_f32);
        pass += 1;
    }
    sync_cube();

    fft_512(re, im, twiddles, tid, false);

    let mut store = 0u32;
    while store < 2 {
        let x = tid + store * HALF_SIZE;
        let dst = ((b * FIELD_SIZE + x) * FIELD_SIZE + y) * 2;
        write_unchecked(freq_a, dst, read_unchecked(re, x));
        write_unchecked(freq_a, dst + 1, read_unchecked(im, x));
        store += 1;
    }
}

/// Forward 512-point column FFT, exact DC removal (`X[0, 0] = 0`), normalized power spectrum, and
/// inverse 512-point column FFT in shared memory, writing transposed `freq_b[b, y, x]` for
/// `y < 200` only.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, push constants, or a shared array"
)]
pub fn grain_seed_fft_col_psd(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] params: &SeedFftParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] freq_a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] freq_b: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] twiddles: &[f32],
    #[spirv(workgroup)] re: &mut [f32; FIELD_SIZE as usize],
    #[spirv(workgroup)] im: &mut [f32; FIELD_SIZE as usize],
) {
    let x = wg_id.x;
    let b = wg_id.y;
    if b >= params.batch_seeds {
        return;
    }

    let tid = local_id.x;
    let col_base = (b * FIELD_SIZE + x) * FIELD_SIZE;
    let mut load = 0u32;
    while load < 2 {
        let y = tid + load * HALF_SIZE;
        let src = (col_base + y) * 2;
        write_unchecked(re, y, read_unchecked(freq_a, src));
        write_unchecked(im, y, read_unchecked(freq_a, src + 1));
        load += 1;
    }
    sync_cube();

    fft_512(re, im, twiddles, tid, false);

    let mut psd_pass = 0u32;
    while psd_pass < 2 {
        let k = tid + psd_pass * HALF_SIZE;
        let r = read_unchecked(re, k);
        let i = read_unchecked(im, k);
        let power = if x == 0 && k == 0 {
            0.0_f32
        } else {
            (r * r + i * i) * PSD_SCALE
        };
        write_unchecked(re, k, power);
        write_unchecked(im, k, 0.0_f32);
        psd_pass += 1;
    }
    sync_cube();

    fft_512(re, im, twiddles, tid, true);

    if tid < HALF_ROWS {
        let dst = ((b * HALF_ROWS + tid) * FIELD_SIZE + x) * 2;
        write_unchecked(freq_b, dst, read_unchecked(re, tid));
        write_unchecked(freq_b, dst + 1, read_unchecked(im, tid));
    }
}

/// Inverse 512-point row FFT for `y < 200`, writing the compact real half-plane autocorrelation
/// `autocov_half[b, y, 0..400]`.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, push constants, or a shared array"
)]
pub fn grain_seed_ifft_row(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] params: &SeedFftParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] freq_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] autocov_half: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] twiddles: &[f32],
    #[spirv(workgroup)] re: &mut [f32; FIELD_SIZE as usize],
    #[spirv(workgroup)] im: &mut [f32; FIELD_SIZE as usize],
) {
    let y = wg_id.x;
    let b = wg_id.y;
    if b >= params.batch_seeds {
        return;
    }

    let tid = local_id.x;
    let row_base = (b * HALF_ROWS + y) * FIELD_SIZE;
    let mut load = 0u32;
    while load < 2 {
        let x = tid + load * HALF_SIZE;
        let src = (row_base + x) * 2;
        write_unchecked(re, x, read_unchecked(freq_b, src));
        write_unchecked(im, x, read_unchecked(freq_b, src + 1));
        load += 1;
    }
    sync_cube();

    fft_512(re, im, twiddles, tid, true);

    let dst_base = (b * HALF_ROWS + y) * HALF_COLS;
    if tid < HALF_ROWS {
        write_unchecked(autocov_half, dst_base + tid, read_unchecked(re, tid));
    }

    if tid < HALF_ROWS - 1 {
        write_unchecked(
            autocov_half,
            dst_base + HALF_ROWS + tid,
            read_unchecked(re, FIELD_SIZE - (HALF_ROWS - 1) + tid),
        );
    }

    if tid == HALF_SIZE - 1 {
        write_unchecked(autocov_half, dst_base + (HALF_COLS - 1), 0.0_f32);
    }
}

#[inline(always)]
fn is_finite_f32(value: f32) -> bool {
    (value.to_bits() & 0x7F80_0000) != 0x7F80_0000
}

#[inline(always)]
fn f32_to_sortable_u32(value: f32) -> u32 {
    let bits = value.to_bits();
    let mask = (((bits as i32) >> 31) as u32) | 0x8000_0000;
    bits ^ mask
}

#[inline(always)]
fn sortable_u32_to_f32(key: u32) -> f32 {
    let mask = if (key & 0x8000_0000) != 0 {
        0x8000_0000
    } else {
        0xFFFF_FFFF
    };
    f32::from_bits(key ^ mask)
}

#[inline(always)]
fn is_kept_lag(idx: u32) -> bool {
    let dy = idx / HALF_COLS;
    let col = idx - dy * HALF_COLS;
    if col == HALF_COLS - 1 || (dy == 0 && col >= HALF_ROWS) {
        return false;
    }

    let dx = if col < HALF_ROWS {
        col as i32
    } else {
        col as i32 - (HALF_COLS as i32 - 1)
    };
    dy * dy + (dx * dx) as u32 > MIN_LAG_DIST_SQ
}

#[inline(always)]
fn at_half_plane(autocov_half: &[f32], seed_base: u32, dy: u32, dx: i32, inv_zero: f32) -> f32 {
    let col = if dx >= 0 {
        dx as u32
    } else {
        (HALF_COLS as i32 - 1 + dx) as u32
    };

    read_unchecked(autocov_half, seed_base + dy * HALF_COLS + col) * inv_zero
}

#[inline(always)]
fn reduce_max_256(value: f32, tid: u32, scratch: &mut [f32; REDUCE_THREADS as usize]) -> f32 {
    write_unchecked(scratch, tid, value);
    sync_cube();

    let mut stride = REDUCE_THREADS >> 1;
    while stride > 0 {
        if tid < stride {
            let left = read_unchecked(scratch, tid);
            let right = read_unchecked(scratch, tid + stride);
            write_unchecked(scratch, tid, fmax(left, right));
        }
        sync_cube();
        stride >>= 1;
    }

    read_unchecked(scratch, 0)
}

#[inline(always)]
fn reduce_top8_positive_mean(
    mut value: f32,
    tid: u32,
    scratch: &mut [f32; REDUCE_THREADS as usize],
    idx_scratch: &mut [u32; REDUCE_THREADS as usize],
) -> f32 {
    let mut band_sum = 0.0_f32;
    let mut round = 0u32;
    while round < 8 {
        write_unchecked(scratch, tid, value);
        write_unchecked(idx_scratch, tid, tid);
        sync_cube();

        let mut stride = REDUCE_THREADS >> 1;
        while stride > 0 {
            if tid < stride {
                let left_val = read_unchecked(scratch, tid);
                let left_idx = read_unchecked(idx_scratch, tid);
                let right_val = read_unchecked(scratch, tid + stride);
                let right_idx = read_unchecked(idx_scratch, tid + stride);
                if right_val > left_val || (right_val == left_val && right_idx < left_idx) {
                    write_unchecked(scratch, tid, right_val);
                    write_unchecked(idx_scratch, tid, right_idx);
                }
            }
            sync_cube();
            stride >>= 1;
        }

        let win_val = read_unchecked(scratch, 0);
        let win_idx = read_unchecked(idx_scratch, 0);
        if tid == 0 {
            band_sum += fmax(win_val, 0.0_f32);
        }
        if tid == win_idx {
            value = -1.0_f32;
        }
        sync_cube();
        round += 1;
    }

    band_sum * 0.125_f32
}

#[inline(always)]
fn write_invalid_stats(seed_stats: &mut [f32], out_base: u32, zero_lag: f32) {
    write_unchecked(seed_stats, out_base, zero_lag);
    write_unchecked(seed_stats, out_base + 1, f32::INFINITY);
    write_unchecked(seed_stats, out_base + 2, f32::INFINITY);
    write_unchecked(seed_stats, out_base + 3, f32::INFINITY);
    write_unchecked(seed_stats, out_base + 4, f32::INFINITY);
    write_unchecked(seed_stats, out_base + 5, 1.0_f32);
    write_unchecked(seed_stats, out_base + 6, 0.0_f32);
    write_unchecked(seed_stats, out_base + 7, 0.0_f32);
}

#[inline(always)]
fn load_band_value(
    autocov_half: &[f32],
    seed_base: u32,
    inv_zero: f32,
    in_band: bool,
    dy: u32,
    dx: i32,
    nan_flag: &mut [u32; 1],
) -> f32 {
    if !in_band {
        return -1.0_f32;
    }

    let corr = at_half_plane(autocov_half, seed_base, dy, dx, inv_zero);
    if !is_finite_f32(corr) {
        // SAFETY: index 0 is within `nan_flag` (length 1).
        let flag_ref = unsafe { nan_flag.index_unchecked_mut(0) };
        workgroup_atomic_store_u32(flag_ref, 1);
        return -1.0_f32;
    }

    fmax(corr, 0.0_f32)
}

/// Exact on-GPU reduction of each seed's half-plane autocorrelation into
/// `[zero_lag, max_r, p999_r, axis_streak_score, block_grid_score, invalid_flag, 0, 0]`.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, push constants, or a shared array"
)]
pub fn grain_seed_score_reduce(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] params: &SeedFftParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] autocov_half: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] seed_stats: &mut [f32],
    #[spirv(workgroup)] hist: &mut [u32; REDUCE_THREADS as usize],
    #[spirv(workgroup)] nan_flag: &mut [u32; 1],
    #[spirv(workgroup)] scratch: &mut [f32; REDUCE_THREADS as usize],
    #[spirv(workgroup)] idx_scratch: &mut [u32; REDUCE_THREADS as usize],
    #[spirv(workgroup)] state: &mut [u32; 4],
) {
    let b = wg_id.x;
    if b >= params.batch_seeds {
        return;
    }

    let tid = local_id.x;
    let seed_base = b * HALF_PLANE_ELEMS;
    let out_base = (params.seed_offset + b) * SEED_STATS_STRIDE;
    let zero_lag = read_unchecked(autocov_half, seed_base);

    if tid == 0 {
        let valid = is_finite_f32(zero_lag) && zero_lag > 0.0_f32;
        if valid {
            write_unchecked(state, 0, 0);
            write_unchecked(state, 1, TAIL_RANK);
            write_unchecked(state, 2, 1);
            write_unchecked(state, 3, 0);
            // SAFETY: index 0 is within `nan_flag` (length 1).
            let flag_ref = unsafe { nan_flag.index_unchecked_mut(0) };
            workgroup_atomic_store_u32(flag_ref, 0);
        } else {
            write_unchecked(state, 2, 0);
            write_invalid_stats(seed_stats, out_base, zero_lag);
        }
    }
    sync_cube();

    if read_unchecked(state, 2) == 0 {
        return;
    }

    let inv_zero = 1.0_f32 / zero_lag;

    // Exact 4-pass radix-256 selection for `p999_r`, fusing `max_r` into pass 0.
    let mut local_max = f32::NEG_INFINITY;
    let mut prefix = 0u32;
    let mut pass = 0u32;
    while pass < 4 {
        let shift = 24 - pass * 8;
        // SAFETY: `tid` is in `0..256`, matching `hist.len()`.
        let bin_ref = unsafe { hist.index_unchecked_mut(tid as usize) };
        workgroup_atomic_store_u32(bin_ref, 0);
        sync_cube();

        let mut idx = tid;
        while idx < HALF_PLANE_ELEMS {
            if is_kept_lag(idx) {
                let corr = read_unchecked(autocov_half, seed_base + idx) * inv_zero;
                if !is_finite_f32(corr) {
                    // SAFETY: index 0 is within `nan_flag` (length 1).
                    let flag_ref = unsafe { nan_flag.index_unchecked_mut(0) };
                    workgroup_atomic_store_u32(flag_ref, 1);
                } else {
                    let key = f32_to_sortable_u32(corr);
                    let matches = if pass == 0 {
                        local_max = fmax(local_max, corr);
                        true
                    } else {
                        (key >> (shift + 8)) == prefix
                    };
                    if matches {
                        let bucket = (key >> shift) & 0xFF;
                        // SAFETY: `bucket` is masked to `0..256`, matching `hist.len()`.
                        let bucket_ref = unsafe { hist.index_unchecked_mut(bucket as usize) };
                        workgroup_atomic_add_u32(bucket_ref, 1);
                    }
                }
            }
            idx += REDUCE_THREADS;
        }
        sync_cube();

        if tid == 0 {
            let mut remaining = read_unchecked(state, 1);
            let mut win_bucket = 255u32;
            let mut bucket = 0u32;
            while bucket < 256 {
                // SAFETY: `bucket` is in `0..256`, matching `hist.len()`.
                let bucket_ref = unsafe { hist.index_unchecked(bucket as usize) };
                let count = workgroup_atomic_load_u32(bucket_ref);
                if count > remaining {
                    win_bucket = bucket;
                    break;
                }
                remaining -= count;
                bucket += 1;
            }
            write_unchecked(state, 0, (prefix << 8) | win_bucket);
            write_unchecked(state, 1, remaining);
        }
        sync_cube();

        prefix = read_unchecked(state, 0);
        pass += 1;
    }

    let max_r = reduce_max_256(local_max, tid, scratch);
    let p999_r = sortable_u32_to_f32(prefix);

    // Directional streak score: mean of top-8 positive correlations across 4 bands.
    let horiz_val = load_band_value(
        autocov_half,
        seed_base,
        inv_zero,
        tid < AXIS_BAND_LEN,
        0,
        13 + tid as i32,
        nan_flag,
    );
    let horiz = reduce_top8_positive_mean(horiz_val, tid, scratch, idx_scratch);

    let vert_val = load_band_value(
        autocov_half,
        seed_base,
        inv_zero,
        tid < AXIS_BAND_LEN,
        13 + tid,
        0,
        nan_flag,
    );
    let vert = reduce_top8_positive_mean(vert_val, tid, scratch, idx_scratch);

    let diag_dist = 9 + tid;
    let diag1_val = load_band_value(
        autocov_half,
        seed_base,
        inv_zero,
        tid < DIAG_BAND_LEN,
        diag_dist,
        diag_dist as i32,
        nan_flag,
    );
    let diag1 = reduce_top8_positive_mean(diag1_val, tid, scratch, idx_scratch);

    let diag2_val = load_band_value(
        autocov_half,
        seed_base,
        inv_zero,
        tid < DIAG_BAND_LEN,
        diag_dist,
        -(diag_dist as i32),
        nan_flag,
    );
    let diag2 = reduce_top8_positive_mean(diag2_val, tid, scratch, idx_scratch);

    let axis_streak = fmax(fmax(horiz, vert), fmax(diag1, diag2));

    // 32x32 block-grid periodicity score over the 84 non-zero half-plane multiples.
    let mut grid_val = 0.0_f32;
    if tid < BLOCK_GRID_POINTS {
        let (dy, dx) = if tid < 6 {
            (0u32, ((tid + 1) * 32) as i32)
        } else {
            let rem = tid - 6;
            let row_idx = rem / 13;
            let col_idx = rem - row_idx * 13;
            ((row_idx + 1) * 32, (col_idx as i32 - 6) * 32)
        };
        let corr = at_half_plane(autocov_half, seed_base, dy, dx, inv_zero);
        if !is_finite_f32(corr) {
            // SAFETY: index 0 is within `nan_flag` (length 1).
            let flag_ref = unsafe { nan_flag.index_unchecked_mut(0) };
            workgroup_atomic_store_u32(flag_ref, 1);
        } else {
            grid_val = fmax(corr, 0.0_f32);
        }
    }

    let block_grid = reduce_max_256(grid_val, tid, scratch);

    if tid == 0 {
        // SAFETY: index 0 is within `nan_flag` (length 1).
        let flag_ref = unsafe { nan_flag.index_unchecked(0) };
        let has_nan = workgroup_atomic_load_u32(flag_ref) != 0;
        if has_nan {
            write_invalid_stats(seed_stats, out_base, zero_lag);
        } else {
            write_unchecked(seed_stats, out_base, zero_lag);
            write_unchecked(seed_stats, out_base + 1, max_r);
            write_unchecked(seed_stats, out_base + 2, p999_r);
            write_unchecked(seed_stats, out_base + 3, axis_streak);
            write_unchecked(seed_stats, out_base + 4, block_grid);
            write_unchecked(seed_stats, out_base + 5, 0.0_f32);
            write_unchecked(seed_stats, out_base + 6, 0.0_f32);
            write_unchecked(seed_stats, out_base + 7, 0.0_f32);
        }
    }
}
