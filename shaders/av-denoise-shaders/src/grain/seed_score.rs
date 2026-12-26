use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{fcos, fsin, read_unchecked, sync_cube, write_unchecked};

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

/// Push constants for the batched 512x512 2D FFT seed-scoring passes.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SeedFftParams {
    /// Number of seeds in the current dispatch batch.
    pub batch_seeds: u32,
}

/// In-place 512-point radix-2 FFT in shared memory using 256 threads (`tid in 0..256`).
///
/// The caller must synchronize shared memory before calling. On return, shared memory is
/// synchronized and holds the transformed sequence (divided by 512 when `inverse` is true).
#[inline(always)]
fn fft_512(
    re: &mut [f32; FIELD_SIZE as usize],
    im: &mut [f32; FIELD_SIZE as usize],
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

    let direction = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut stage = 0u32;
    while stage < FFT_STAGES {
        let half = 1u32 << stage;
        let group = tid >> stage;
        let k = tid & (half - 1);
        let even = (group << (stage + 1)) | k;
        let odd = even + half;

        let angle = direction * core::f32::consts::PI * (k as f32) / (half as f32);
        let cos = fcos(angle);
        let sin = fsin(angle);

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
    let tmpl_base = b * TEMPLATE_LEN;
    let off_base = b * BLOCKS_PER_SEED + block_row * 16;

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

    fft_512(re, im, tid, false);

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
pub fn grain_seed_fft_col_psd(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] params: &SeedFftParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] freq_a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] freq_b: &mut [f32],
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

    fft_512(re, im, tid, false);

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

    fft_512(re, im, tid, true);

    if tid < HALF_ROWS {
        let dst = ((b * HALF_ROWS + tid) * FIELD_SIZE + x) * 2;
        write_unchecked(freq_b, dst, read_unchecked(re, tid));
        write_unchecked(freq_b, dst + 1, read_unchecked(im, tid));
    }
}

/// Inverse 512-point row FFT for `y < 200`, writing the compact real half-plane autocorrelation
/// `autocov_half[b, y, 0..400]`.
#[spirv(compute(threads(256)))]
pub fn grain_seed_ifft_row(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] params: &SeedFftParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] freq_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] autocov_half: &mut [f32],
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

    fft_512(re, im, tid, true);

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
