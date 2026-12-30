use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    fmax,
    fmin,
    fround,
    fsqrt,
    read_unchecked,
    sclamp,
    sync_cube,
    to_i32_fast,
    to_u32_fast,
    unroll,
    write_unchecked,
};
use crate::shared::ic::{
    IC_RED_LEN,
    principal_eigenvector_2x2,
    reduce_sum_64_x1,
    reduce_sum_64_x2,
    reduce_sum_64_x3,
    solve_ic_step,
};

/// Side of one overlapping MDegrain block in pixels.
const BLOCK: u32 = 8;

/// Pixels between neighbouring blocks along each axis (half-block overlap, matching FlowPass L1).
const STEP: u32 = 4;

/// Offset from L1 cell origin `(bx * 4, by * 4)` to concentric 8x8 block origin `(bx * 4 - 2, by * 4 - 2)`.
const HALF_MARGIN: i32 = 2;

/// Threads per workgroup in [nl4d_stabilise_weights] (`8 x 8 = 64`).
const WEIGHTS_THREADS: u32 = BLOCK * BLOCK;

/// Maximum supported neighbour count (`2 * MAX_TEMPORAL_RADIUS`).
const MAX_NEIGHBOURS: usize = 16;

/// Centre shared tile side (`8 + 2` for 1-px central-difference gradient halo).
const CENTRE_TILE_SIDE: u32 = BLOCK + 2;

/// Texels in the `10x10` centre shared tile.
const CENTRE_TILE_TEXELS: u32 = CENTRE_TILE_SIDE * CENTRE_TILE_SIDE;

/// Neighbour shared tile side covering `8x8` block + `[-1.5, +2.5)` IC range + Catmull-Rom `[-1, +2]` taps.
const NB_TILE_SIDE: u32 = 15;

/// Texels in the `15x15` neighbour shared tile.
const NB_TILE_TEXELS: u32 = NB_TILE_SIDE * NB_TILE_SIDE;

/// Maximum valid coordinate index inside the `15x15` neighbour shared tile.
const NB_TILE_MAX: u32 = NB_TILE_SIDE - 1;

const WEIGHTS_SHARED_WORDS: usize =
    (CENTRE_TILE_TEXELS as usize * 2) + (NB_TILE_TEXELS as usize * 2) + IC_RED_LEN + MAX_NEIGHBOURS;
const WEIGHTS_SHARED_BYTES: usize = WEIGHTS_SHARED_WORDS * core::mem::size_of::<u32>();
const _: () = assert!(WEIGHTS_SHARED_BYTES <= 16_384);

/// Sub-pixel fractional threshold below which warping uses an exact 1-tap load.
const FRAC_FAST_PATH: f32 = 0.05;

/// Hard occlusion and cut cutoff matching `FlowPass`.
const CONF_HARD_OCCLUSION: f32 = -0.99;

/// Number of Inverse-Compositional Gauss-Newton refinement iterations per active neighbour.
const IC_ITERS: u32 = 3;

/// Maximum displacement in pixels that IC-GN may shift `(vx, vy)` from its `FlowPass` seed.
const IC_MAX_SHIFT: f32 = 1.5;

/// Per-channel Tikhonov damping floor on the `8x8` denoised Hessian.
const IC_LAMBDA_BASE_PER_CH: f32 = 5.0e-4;

/// Trace-proportional Levenberg-Marquardt damping factor preventing overshoot on high-contrast blocks.
const IC_BETA: f32 = 0.02;

/// Per-channel minimum principal Hessian eigenvalue required to run IC-GN.
const IC_MIN_EIGEN_PER_CH: f32 = 2.0e-4;

/// Eigenvalue anisotropy ratio below which a block is treated as a 1D edge.
const IC_ANISO_RATIO: f32 = 0.05;

/// Raised-sine `sin^2(pi * (u + 0.5) / 8)` 1D window with exact partition of unity.
const RAISED_SINE_8: [f32; 8] = [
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
    /// Block RMS error gate threshold (`thSAD / 16320.0`) in normalized `0.0..=1.0` units.
    pub th_mad: f32,
    /// Maximum total neighbour blend fraction in `0.0..1.0`.
    pub max_blend: f32,
    /// Forward-backward confidence at which `w_conf` saturates to `1.0`.
    pub conf_floor: f32,
}

/// Push constants for [nl4d_stabilise_blend].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StabiliseBlendParams {
    /// Ring slot of the centre frame in `frames`.
    pub centre_slot: u32,
}

#[inline(always)]
fn fabs(value: f32) -> f32 {
    if value < 0.0 { -value } else { value }
}

#[inline(always)]
fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = clamp_fast((value - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * ffma(-2.0, t, 3.0)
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
fn sample_catmull_rom_plane(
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
fn sample_catmull_rom_tile(
    tile: &[f32; (NB_TILE_TEXELS * 2) as usize],
    lane: u32,
    rel_x: f32,
    rel_y: f32,
) -> f32 {
    let tile_max = NB_TILE_MAX as i32;
    let rx = fround(rel_x);
    let ry = fround(rel_y);

    if (fabs(rel_x - rx) < FRAC_FAST_PATH) & (fabs(rel_y - ry) < FRAC_FAST_PATH) {
        let fast_x = sclamp(to_i32_fast(rx), 0, tile_max) as u32;
        let fast_y = sclamp(to_i32_fast(ry), 0, tile_max) as u32;
        return read_unchecked(tile, (fast_y * NB_TILE_SIDE + fast_x) * 2 + lane);
    }

    let bx = to_i32_fast(ffloor(rel_x));
    let by = to_i32_fast(ffloor(rel_y));
    let fx = rel_x - bx as f32;
    let fy = rel_y - by as f32;

    let (wx0, wx1, wx2, wx3) = catmull_rom_weights(fx);
    let (wy0, wy1, wy2, wy3) = catmull_rom_weights(fy);

    let x0 = sclamp(bx - 1, 0, tile_max) as u32;
    let x1 = sclamp(bx, 0, tile_max) as u32;
    let x2 = sclamp(bx + 1, 0, tile_max) as u32;
    let x3 = sclamp(bx + 2, 0, tile_max) as u32;

    let y0 = sclamp(by - 1, 0, tile_max) as u32 * NB_TILE_SIDE;
    let y1 = sclamp(by, 0, tile_max) as u32 * NB_TILE_SIDE;
    let y2 = sclamp(by + 1, 0, tile_max) as u32 * NB_TILE_SIDE;
    let y3 = sclamp(by + 2, 0, tile_max) as u32 * NB_TILE_SIDE;

    let p00 = read_unchecked(tile, (y0 + x0) * 2 + lane);
    let p01 = read_unchecked(tile, (y0 + x1) * 2 + lane);
    let p02 = read_unchecked(tile, (y0 + x2) * 2 + lane);
    let p03 = read_unchecked(tile, (y0 + x3) * 2 + lane);
    let r0 = ffma(wx3, p03, ffma(wx2, p02, ffma(wx1, p01, wx0 * p00)));

    let p10 = read_unchecked(tile, (y1 + x0) * 2 + lane);
    let p11 = read_unchecked(tile, (y1 + x1) * 2 + lane);
    let p12 = read_unchecked(tile, (y1 + x2) * 2 + lane);
    let p13 = read_unchecked(tile, (y1 + x3) * 2 + lane);
    let r1 = ffma(wx3, p13, ffma(wx2, p12, ffma(wx1, p11, wx0 * p10)));

    let p20 = read_unchecked(tile, (y2 + x0) * 2 + lane);
    let p21 = read_unchecked(tile, (y2 + x1) * 2 + lane);
    let p22 = read_unchecked(tile, (y2 + x2) * 2 + lane);
    let p23 = read_unchecked(tile, (y2 + x3) * 2 + lane);
    let r2 = ffma(wx3, p23, ffma(wx2, p22, ffma(wx1, p21, wx0 * p20)));

    let p30 = read_unchecked(tile, (y3 + x0) * 2 + lane);
    let p31 = read_unchecked(tile, (y3 + x1) * 2 + lane);
    let p32 = read_unchecked(tile, (y3 + x2) * 2 + lane);
    let p33 = read_unchecked(tile, (y3 + x3) * 2 + lane);
    let r3 = ffma(wx3, p33, ffma(wx2, p32, ffma(wx1, p31, wx0 * p30)));

    let bicubic = ffma(wy3, r3, ffma(wy2, r2, ffma(wy1, r1, wy0 * r0)));
    let lo = fmin(fmin(p11, p12), fmin(p21, p22));
    let hi = fmax(fmax(p11, p12), fmax(p21, p22));
    let anti_ring = clamp_fast(bicubic, lo, hi);

    clamp_fast(anti_ring, 0.0, 1.0)
}

#[inline(always)]
fn sample_bilinear_tile(
    tile: &[f32; (NB_TILE_TEXELS * 2) as usize],
    lane: u32,
    rel_x: f32,
    rel_y: f32,
) -> f32 {
    let tile_max_f = NB_TILE_MAX as f32;
    let clamped_x = clamp_fast(rel_x, 0.0, tile_max_f);
    let clamped_y = clamp_fast(rel_y, 0.0, tile_max_f);
    let floor_x = ffloor(clamped_x);
    let floor_y = ffloor(clamped_y);
    let fx = clamped_x - floor_x;
    let fy = clamped_y - floor_y;

    let x0 = to_u32_fast(floor_x).min(NB_TILE_MAX);
    let y0 = to_u32_fast(floor_y).min(NB_TILE_MAX);
    let x1 = (x0 + 1).min(NB_TILE_MAX);
    let y1 = (y0 + 1).min(NB_TILE_MAX);

    let row0 = y0 * NB_TILE_SIDE;
    let row1 = y1 * NB_TILE_SIDE;
    let p00 = read_unchecked(tile, (row0 + x0) * 2 + lane);
    let p10 = read_unchecked(tile, (row0 + x1) * 2 + lane);
    let p01 = read_unchecked(tile, (row1 + x0) * 2 + lane);
    let p11 = read_unchecked(tile, (row1 + x1) * 2 + lane);

    let top = ffma(p10 - p00, fx, p00);
    let bottom = ffma(p11 - p01, fx, p01);

    ffma(bottom - top, fy, top)
}

#[expect(
    clippy::too_many_arguments,
    reason = "cooperatively loads the 10x10 centre tile from the denoised frame ring"
)]
#[inline(always)]
fn load_centre_tile(
    frames: &[f32],
    centre_base: u32,
    centre_tile: &mut [f32; (CENTRE_TILE_TEXELS * 2) as usize],
    tid: u32,
    anchor_x: i32,
    anchor_y: i32,
    width: u32,
    height: u32,
    channels: u32,
) {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let mut idx = tid;

    while idx < CENTRE_TILE_TEXELS {
        let ty = idx / CENTRE_TILE_SIDE;
        let tx = idx - ty * CENTRE_TILE_SIDE;
        let sx = sclamp(anchor_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(anchor_y + ty as i32, 0, max_y) as u32;
        let src_pixel = centre_base + (sy * width + sx) * channels;
        let dst_tile = idx * 2;

        unroll!(LANE in 0..2 => {
            if LANE < channels {
                let sample = read_unchecked(frames, src_pixel + LANE);
                write_unchecked(centre_tile, dst_tile + LANE, sample);
            }
        });

        idx += WEIGHTS_THREADS;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "cooperatively loads the 15x15 neighbour tile from the denoised frame ring"
)]
#[inline(always)]
fn load_nb_tile(
    frames: &[f32],
    plane_base: u32,
    nb_tile: &mut [f32; (NB_TILE_TEXELS * 2) as usize],
    tid: u32,
    anchor_x: i32,
    anchor_y: i32,
    width: u32,
    height: u32,
    channels: u32,
) {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let mut idx = tid;

    while idx < NB_TILE_TEXELS {
        let ty = idx / NB_TILE_SIDE;
        let tx = idx - ty * NB_TILE_SIDE;
        let sx = sclamp(anchor_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(anchor_y + ty as i32, 0, max_y) as u32;
        let src_pixel = plane_base + (sy * width + sx) * channels;
        let dst_tile = idx * 2;

        unroll!(LANE in 0..2 => {
            if LANE < channels {
                let sample = read_unchecked(frames, src_pixel + LANE);
                write_unchecked(nb_tile, dst_tile + LANE, sample);
            }
        });

        idx += WEIGHTS_THREADS;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes the 8x8 Catmull-Rom block MSE in shared memory across active channels"
)]
#[inline(always)]
fn compute_block_mse_tile(
    nb_tile: &[f32; (NB_TILE_TEXELS * 2) as usize],
    red_buf: &mut [f32; IC_RED_LEN],
    tid: u32,
    in_frame: bool,
    channels: u32,
    inv_valid: f32,
    rel_x: f32,
    rel_y: f32,
    t_raw: &[f32; 2],
) -> f32 {
    let mut sq_diff = [0.0_f32; 2];

    if in_frame {
        unroll!(LANE in 0..2 => {
            if LANE < channels {
                let sample = sample_catmull_rom_tile(nb_tile, LANE, rel_x, rel_y);
                let diff = sample - read_unchecked(t_raw, LANE);
                write_unchecked(&mut sq_diff, LANE, diff * diff);
            }
        });
    }

    let (sum0, sum1) = reduce_sum_64_x2(
        tid,
        read_unchecked(&sq_diff, 0),
        read_unchecked(&sq_diff, 1),
        red_buf,
    );

    if channels > 1 {
        fmax(sum0 * inv_valid, sum1 * inv_valid)
    } else {
        sum0 * inv_valid
    }
}

#[inline(always)]
fn is_center_in_bounds(center_x: f32, center_y: f32, vx: f32, vy: f32, width: u32, height: u32) -> bool {
    let wx = center_x + vx;
    let wy = center_y + vy;
    (wx >= -0.5) & (wx <= (width - 1) as f32 + 0.5) & (wy >= -0.5) & (wy <= (height - 1) as f32 + 0.5)
}

/// Refines `FlowPass` sub-pixel vectors directly on denoised frames via regularized IC-GN and
/// computes normalized MDegrain block weights.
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] neighbour_slots: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] refined_mv: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] block_weights: &mut [f32],
    #[spirv(workgroup)] centre_tile: &mut [f32; (CENTRE_TILE_TEXELS * 2) as usize],
    #[spirv(workgroup)] nb_tile: &mut [f32; (NB_TILE_TEXELS * 2) as usize],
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
        if read_unchecked(neighbour_slots, scan_k) != u32::MAX {
            has_active = true;
        }
        scan_k += 1;
    }

    if !has_active {
        if tid == 0 {
            let mut k = 0_u32;
            while k < neighbours {
                let mv_out = k * mv_stride + block_idx * 2;
                write_unchecked(refined_mv, mv_out, 0.0);
                write_unchecked(refined_mv, mv_out + 1, 0.0);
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

    load_centre_tile(
        frames,
        centre_base,
        centre_tile,
        tid,
        origin_x - 1,
        origin_y - 1,
        width,
        height,
        channels,
    );
    sync_cube();

    let px = origin_x + u as i32;
    let py = origin_y + v as i32;
    let in_frame = (px >= 0) & (px < width as i32) & (py >= 0) & (py < height as i32);

    let valid_count = reduce_sum_64_x1(tid, if in_frame { 1.0 } else { 0.0 }, red_buf);
    let inv_valid = 1.0 / valid_count;

    let mut t_raw = [0.0_f32; 2];
    let mut gx = [0.0_f32; 2];
    let mut gy = [0.0_f32; 2];
    let tx = u + 1;
    let ty = v + 1;
    let row = ty * CENTRE_TILE_SIDE;

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let center = read_unchecked(centre_tile, (row + tx) * 2 + LANE);
            write_unchecked(&mut t_raw, LANE, center);

            if in_frame {
                let left = read_unchecked(centre_tile, (row + tx - 1) * 2 + LANE);
                let right = read_unchecked(centre_tile, (row + tx + 1) * 2 + LANE);
                let up = read_unchecked(centre_tile, (row - CENTRE_TILE_SIDE + tx) * 2 + LANE);
                let down = read_unchecked(centre_tile, (row + CENTRE_TILE_SIDE + tx) * 2 + LANE);
                write_unchecked(&mut gx, LANE, 0.5 * (right - left));
                write_unchecked(&mut gy, LANE, 0.5 * (down - up));
            }
        }
    });

    let (sum_t0, sum_t1) = reduce_sum_64_x2(
        tid,
        if in_frame { read_unchecked(&t_raw, 0) } else { 0.0 },
        if in_frame { read_unchecked(&t_raw, 1) } else { 0.0 },
        red_buf,
    );
    let mean_t = [sum_t0 * inv_valid, sum_t1 * inv_valid];

    let mut t_demean = [0.0_f32; 2];
    let mut h00_p = 0.0_f32;
    let mut h01_p = 0.0_f32;
    let mut h11_p = 0.0_f32;

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let demeaned = if in_frame {
                read_unchecked(&t_raw, LANE) - read_unchecked(&mean_t, LANE)
            } else {
                0.0
            };
            write_unchecked(&mut t_demean, LANE, demeaned);

            let gx_l = read_unchecked(&gx, LANE);
            let gy_l = read_unchecked(&gy, LANE);
            h00_p += gx_l * gx_l;
            h01_p += gx_l * gy_l;
            h11_p += gy_l * gy_l;
        }
    });

    let (h00, h01, h11) = reduce_sum_64_x3(tid, h00_p, h01_p, h11_p, red_buf);
    let trace = h00 + h11;
    let diff = h00 - h11;
    let disc = fsqrt(ffma(diff, diff, 4.0 * h01 * h01));
    let l_max = 0.5 * (trace + disc);
    let l_min = 0.5 * (trace - disc);
    let is_1d = l_min < IC_ANISO_RATIO * l_max;
    let (eig_x, eig_y) = principal_eigenvector_2x2(h00, h01, h11, l_max);
    let ch_f = channels as f32;
    let reg = ch_f * IC_LAMBDA_BASE_PER_CH + IC_BETA * trace;
    let min_eigen = ch_f * IC_MIN_EIGEN_PER_CH;

    let cell_x0 = (bx * STEP) as f32;
    let cell_x1 = ((bx * STEP + (STEP - 1)).min(width - 1)) as f32;
    let center_x = 0.5 * (cell_x0 + cell_x1);

    let cell_y0 = (by * STEP) as f32;
    let cell_y1 = ((by * STEP + (STEP - 1)).min(height - 1)) as f32;
    let center_y = 0.5 * (cell_y0 + cell_y1);

    let mut total_n = 0.0_f32;
    let mut nb_k = 0_u32;

    while nb_k < neighbours {
        let slot = read_unchecked(neighbour_slots, nb_k);
        if slot == u32::MAX {
            if tid == 0 {
                let mv_out = nb_k * mv_stride + block_idx * 2;
                write_unchecked(refined_mv, mv_out, 0.0);
                write_unchecked(refined_mv, mv_out + 1, 0.0);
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
                write_unchecked(refined_mv, mv_in, 0.0);
                write_unchecked(refined_mv, mv_in + 1, 0.0);
                write_unchecked(raw_w_buf, nb_k, 0.0);
            }
            nb_k += 1;
            continue;
        }

        let ivx = to_i32_fast(ffloor(vx0));
        let ivy = to_i32_fast(ffloor(vy0));
        let plane_base = slot * frame_elems;

        load_nb_tile(
            frames,
            plane_base,
            nb_tile,
            tid,
            origin_x + ivx - 3,
            origin_y + ivy - 3,
            width,
            height,
            channels,
        );
        sync_cube();

        let seed_rel_x = (u + 3) as f32 + (vx0 - ivx as f32);
        let seed_rel_y = (v + 3) as f32 + (vy0 - ivy as f32);
        let mse_seed = compute_block_mse_tile(
            nb_tile, red_buf, tid, in_frame, channels, inv_valid, seed_rel_x, seed_rel_y, &t_raw,
        );

        let mut final_vx = vx0;
        let mut final_vy = vy0;
        let mut final_mse = mse_seed;

        if (l_max > min_eigen) & (mse_seed > 0.0) {
            let mut vx = vx0;
            let mut vy = vy0;
            let mut iter = 0_u32;

            while iter < IC_ITERS {
                let rel_x = (u + 3) as f32 + (vx - ivx as f32);
                let rel_y = (v + 3) as f32 + (vy - ivy as f32);
                let mut w_val = [0.0_f32; 2];

                if in_frame {
                    unroll!(LANE in 0..2 => {
                        if LANE < channels {
                            let sample = sample_bilinear_tile(nb_tile, LANE, rel_x, rel_y);
                            write_unchecked(&mut w_val, LANE, sample);
                        }
                    });
                }

                let (sum_w0, sum_w1) =
                    reduce_sum_64_x2(tid, read_unchecked(&w_val, 0), read_unchecked(&w_val, 1), red_buf);
                let mean_w = [sum_w0 * inv_valid, sum_w1 * inv_valid];

                let mut bx_p = 0.0_f32;
                let mut by_p = 0.0_f32;

                unroll!(LANE in 0..2 => {
                    if LANE < channels {
                        let res = if in_frame {
                            (read_unchecked(&w_val, LANE) - read_unchecked(&mean_w, LANE))
                                - read_unchecked(&t_demean, LANE)
                        } else {
                            0.0
                        };
                        bx_p = ffma(res, read_unchecked(&gx, LANE), bx_p);
                        by_p = ffma(res, read_unchecked(&gy, LANE), by_p);
                    }
                });

                let (rhs_x, rhs_y) = reduce_sum_64_x2(tid, bx_p, by_p, red_buf);
                let (dvx, dvy) = solve_ic_step(h00, h01, h11, reg, l_max, is_1d, eig_x, eig_y, rhs_x, rhs_y);

                vx = clamp_fast(vx + dvx, vx0 - IC_MAX_SHIFT, vx0 + IC_MAX_SHIFT);
                vy = clamp_fast(vy + dvy, vy0 - IC_MAX_SHIFT, vy0 + IC_MAX_SHIFT);
                iter += 1;
            }

            let ref_in_bounds = is_center_in_bounds(center_x, center_y, vx, vy, width, height);
            let moved = (vx != vx0) | (vy != vy0);

            if ref_in_bounds & moved {
                let ref_rel_x = (u + 3) as f32 + (vx - ivx as f32);
                let ref_rel_y = (v + 3) as f32 + (vy - ivy as f32);
                let mse_ref = compute_block_mse_tile(
                    nb_tile, red_buf, tid, in_frame, channels, inv_valid, ref_rel_x, ref_rel_y, &t_raw,
                );

                if mse_ref < mse_seed {
                    final_vx = vx;
                    final_vy = vy;
                    final_mse = mse_ref;
                }
            }
        }

        if tid == 0 {
            let th_sq = params.th_mad * params.th_mad;
            let w_sad = if final_mse < th_sq {
                (th_sq - final_mse) / (th_sq + final_mse)
            } else {
                0.0
            };
            let w_conf = smoothstep(CONF_HARD_OCCLUSION, params.conf_floor, conf);
            let raw_w = w_sad * w_conf;

            write_unchecked(refined_mv, mv_in, final_vx);
            write_unchecked(refined_mv, mv_in + 1, final_vy);
            write_unchecked(raw_w_buf, nb_k, raw_w);
            total_n += raw_w;
        }

        // WAR barrier before the next neighbour iteration overwrites `nb_tile`.
        sync_cube();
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] refined_mv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] block_weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] neighbour_slots: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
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
        if read_unchecked(neighbour_slots, scan_k) != u32::MAX {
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
                        let slot = read_unchecked(neighbour_slots, nb_k);
                        if slot != u32::MAX {
                            let weight = read_unchecked(block_weights, nb_k * conf_stride + block_idx);
                            if weight > 0.0 {
                                let mv_idx = nb_k * mv_stride + block_idx * 2;
                                let mv_x = read_unchecked(refined_mv, mv_idx);
                                let mv_y = read_unchecked(refined_mv, mv_idx + 1);
                                let sx = px as f32 + mv_x;
                                let sy = py as f32 + mv_y;
                                let plane_base = slot * frame_elems;
                                let sw = spatial_w * weight;
                                total_weight += sw;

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
