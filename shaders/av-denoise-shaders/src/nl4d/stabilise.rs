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
    to_u32_fast,
    unroll,
    write_unchecked,
};
use crate::motion::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};

/// Workgroup side for [nl4d_stabilise_iir].
const IIR_TILE: u32 = 16;

/// Shared tile side (`16 + 2` for 1-px halo on each border).
const IIR_SHARED_SIDE: u32 = 18;

/// Total threads per workgroup for [nl4d_stabilise_iir].
const IIR_THREADS: u32 = IIR_TILE * IIR_TILE;

/// Total texels in the shared denoised tile (`18 * 18`).
const IIR_SHARED_TEXELS: u32 = IIR_SHARED_SIDE * IIR_SHARED_SIDE;

/// Outer-ring border texels in the `18x18` shared tile (`324 - 256`).
const IIR_HALO_TEXELS: u32 = IIR_SHARED_TEXELS - IIR_THREADS;

const SHARED_WORDS: usize = (IIR_SHARED_TEXELS as usize * 2)
    + (IIR_SHARED_TEXELS as usize * 2)
    + (IIR_SHARED_TEXELS as usize)
    + (IIR_THREADS as usize * 2)
    + (IIR_THREADS as usize);
const SHARED_BYTES: usize = SHARED_WORDS * core::mem::size_of::<u32>();
const _: () = assert!(SHARED_BYTES <= 16_384);

/// Motion discontinuity threshold across the 4 covering L1 blocks in pixels.
const MV_DISCONTINUITY_THRESH: f32 = 0.5;

/// Sub-pixel fractional threshold below which history uses an exact 1-tap load.
const FRAC_FAST_PATH: f32 = 0.05;

/// Sub-pixel fractional upper bound for detail damping smoothstep.
const FRAC_DAMP_HI: f32 = 0.25;

/// Variance clamp half-width multiplier.
const GAMMA_CLIP: f32 = 1.15;

/// Center-pixel impulse and moving-edge guard scale in `d_eff`.
const CENTER_SPIKE_SCALE: f32 = 0.40;

/// Flat-top deadzone upper ratio (`0.5 * th_mad`) for `w_pixel`.
const W_PIXEL_LO_RATIO: f32 = 0.5;

/// Zero-weight cutoff ratio (`1.5 * th_mad`) for `w_pixel`.
const W_PIXEL_HI_RATIO: f32 = 1.5;

/// Minimum lower local texture standard deviation bound for detail damping smoothstep.
const SIGMA_TEX_LO_MIN: f32 = 4.0 / 255.0;

/// Multiplier coupling `sigma_tex_lo` to `th_mad` above the residual-grain floor.
const SIGMA_TEX_TH_MULT: f32 = 1.25;

/// Span between `sigma_tex_lo` and `sigma_tex_hi` for detail damping smoothstep.
const SIGMA_TEX_SPAN: f32 = 8.0 / 255.0;

/// Forward-backward confidence at which confidence weight saturates to 1.0.
const CONF_FULL_WEIGHT: f32 = 0.78;

/// Hard occlusion and extreme FB divergence cutoff below which flat-surface rescue never activates.
const CONF_HARD_OCCLUSION: f32 = -0.99;

/// Lower 3x3 local standard deviation bound for full flat-surface confidence rescue.
const FLAT_SIGMA_LO: f32 = 1.5 / 255.0;

/// Upper 3x3 local standard deviation bound where flat-surface confidence rescue reaches zero.
const FLAT_SIGMA_HI: f32 = 3.5 / 255.0;

/// `h_valid_tile` tag for out-of-bounds warps or hard occlusions (`conf <= CONF_HARD_OCCLUSION`).
const VALID_NONE: u32 = 0;

/// `h_valid_tile` tag for in-bounds FB-drift pixels (`CONF_HARD_OCCLUSION < conf <= conf_floor`).
const VALID_DRIFT: u32 = 1;

/// `h_valid_tile` tag for in-bounds high-confidence pixels (`conf > conf_floor`).
const VALID_HIGH: u32 = 2;

/// Minimum high-confidence pixels in a tile required to apply fade compensation.
const FADE_MIN_PIXELS: u32 = 16;

/// Soft-threshold deadzone for tile brightness shift to ignore coarse grain swimming.
const FADE_DEADZONE: f32 = 1.75 / 255.0;

/// Maximum tile brightness shift compensated via history offset before alpha damping begins.
const FADE_MAX: f32 = 5.0 / 255.0;

/// Tile brightness shift at which alpha damping reaches zero.
const FADE_DAMP_END: f32 = 9.0 / 255.0;

/// Push constants for [nl4d_stabilise_iir].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StabiliseIirParams {
    /// Maximum recursive history weight in flat or static regions.
    pub alpha_max: f32,
    /// Minimum detail weight factor applied on moving fractional fine textures.
    pub detail_min_weight: f32,
    /// Noise-adaptive 3x3 patch MAD gate threshold and variance-clamp floor in 0.0..=1.0 units.
    pub th_mad: f32,
    /// Minimum forward-backward confidence required for history blending.
    pub conf_floor: f32,
    /// Non-zero when `history` holds a valid previous stabilised frame.
    pub has_history: u32,
}

/// Classifies one warped history texel into `VALID_NONE`, `VALID_DRIFT`, or `VALID_HIGH`.
#[inline(always)]
fn classify_history_validity(in_bounds_warp: bool, conf: f32, conf_floor: f32) -> u32 {
    if in_bounds_warp & (conf > CONF_HARD_OCCLUSION) {
        if conf > conf_floor {
            VALID_HIGH
        } else {
            VALID_DRIFT
        }
    } else {
        VALID_NONE
    }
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
fn catmull_rom_axis(frac: f32) -> (f32, f32, f32, f32) {
    let frac_sq = frac * frac;
    let frac_cu = frac_sq * frac;
    let w0 = -0.5 * frac_cu + frac_sq - 0.5 * frac;
    let w1 = 1.5 * frac_cu - 2.5 * frac_sq + 1.0;
    let w2 = -1.5 * frac_cu + 2.0 * frac_sq + 0.5 * frac;
    let w3 = 0.5 * frac_cu - 0.5 * frac_sq;
    let w12 = w1 + w2;
    let off12 = w2 / w12;
    (w0, w12, w3, off12)
}

#[inline(always)]
fn sample_bilinear_plane(
    plane: &[f32],
    width: u32,
    height: u32,
    channels: u32,
    lane: u32,
    coord_x: f32,
    coord_y: f32,
) -> f32 {
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let clamped_x = clamp_fast(coord_x, 0.0, max_x);
    let clamped_y = clamp_fast(coord_y, 0.0, max_y);
    let floor_x = ffloor(clamped_x);
    let floor_y = ffloor(clamped_y);
    let frac_x = clamped_x - floor_x;
    let frac_y = clamped_y - floor_y;
    let x0 = to_u32_fast(floor_x);
    let y0 = to_u32_fast(floor_y);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let row0 = y0 * width;
    let row1 = y1 * width;
    let p00 = read_unchecked(plane, (row0 + x0) * channels + lane);
    let p10 = read_unchecked(plane, (row0 + x1) * channels + lane);
    let p01 = read_unchecked(plane, (row1 + x0) * channels + lane);
    let p11 = read_unchecked(plane, (row1 + x1) * channels + lane);

    let top = ffma(p10 - p00, frac_x, p00);
    let bottom = ffma(p11 - p01, frac_x, p01);
    ffma(bottom - top, frac_y, top)
}

#[inline(always)]
fn sample_catmull_rom_plane(
    plane: &[f32],
    width: u32,
    height: u32,
    channels: u32,
    lane: u32,
    coord_x: f32,
    coord_y: f32,
) -> f32 {
    let base_x = ffloor(coord_x);
    let base_y = ffloor(coord_y);
    let frac_x = coord_x - base_x;
    let frac_y = coord_y - base_y;

    let (w0_x, w12_x, w3_x, off12_x) = catmull_rom_axis(frac_x);
    let (w0_y, w12_y, w3_y, off12_y) = catmull_rom_axis(frac_y);

    let wt0 = w12_x * w0_y;
    let wt1 = w0_x * w12_y;
    let wt2 = w12_x * w12_y;
    let wt3 = w3_x * w12_y;
    let wt4 = w12_x * w3_y;

    let tap0 = sample_bilinear_plane(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y - 1.0,
    );
    let tap1 = sample_bilinear_plane(
        plane,
        width,
        height,
        channels,
        lane,
        base_x - 1.0,
        base_y + off12_y,
    );
    let tap2 = sample_bilinear_plane(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y + off12_y,
    );
    let tap3 = sample_bilinear_plane(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + 2.0,
        base_y + off12_y,
    );
    let tap4 = sample_bilinear_plane(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y + 2.0,
    );

    let weight_sum = wt0 + wt1 + wt2 + wt3 + wt4;
    let weighted = ffma(
        wt4,
        tap4,
        ffma(wt3, tap3, ffma(wt2, tap2, ffma(wt1, tap1, wt0 * tap0))),
    );
    let bicubic = weighted / weight_sum;

    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let x0 = to_u32_fast(clamp_fast(base_x, 0.0, max_x));
    let x1 = to_u32_fast(clamp_fast(base_x + 1.0, 0.0, max_x));
    let y0 = to_u32_fast(clamp_fast(base_y, 0.0, max_y));
    let y1 = to_u32_fast(clamp_fast(base_y + 1.0, 0.0, max_y));

    let row0 = y0 * width;
    let row1 = y1 * width;
    let p00 = read_unchecked(plane, (row0 + x0) * channels + lane);
    let p10 = read_unchecked(plane, (row0 + x1) * channels + lane);
    let p01 = read_unchecked(plane, (row1 + x0) * channels + lane);
    let p11 = read_unchecked(plane, (row1 + x1) * channels + lane);

    let lo = fmin(fmin(p00, p10), fmin(p01, p11));
    let hi = fmax(fmax(p00, p10), fmax(p01, p11));
    let anti_ring = clamp_fast(bicubic, lo, hi);
    clamp_fast(anti_ring, 0.0, 1.0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "passes shared tile and source plane coordinates directly"
)]
#[inline(always)]
fn load_tile_texel(
    denoised: &[f32],
    denoised_tile: &mut [f32; (IIR_SHARED_TEXELS * 2) as usize],
    tile_idx: u32,
    wg_origin_x: i32,
    wg_origin_y: i32,
    width: u32,
    height: u32,
    channels: u32,
) {
    let tile_y = tile_idx / IIR_SHARED_SIDE;
    let tile_x = tile_idx - tile_y * IIR_SHARED_SIDE;
    let clamped_x = sclamp(wg_origin_x + tile_x as i32, 0, width as i32 - 1) as u32;
    let clamped_y = sclamp(wg_origin_y + tile_y as i32, 0, height as i32 - 1) as u32;
    let src_pixel = (clamped_y * width + clamped_x) * channels;
    let dst_tile = tile_idx * 2;

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let sample = read_unchecked(denoised, src_pixel + LANE);
            write_unchecked(denoised_tile, dst_tile + LANE, sample);
        }
    });
}

/// Maps an outer-ring index in `0..68` to unique `(tx, ty)` coordinates in the `18x18` tile.
#[inline(always)]
fn halo_tile_coords(halo_idx: u32) -> (u32, u32) {
    if halo_idx < IIR_SHARED_SIDE {
        (halo_idx, 0)
    } else if halo_idx < 2 * IIR_SHARED_SIDE {
        (halo_idx - IIR_SHARED_SIDE, IIR_SHARED_SIDE - 1)
    } else if halo_idx < 2 * IIR_SHARED_SIDE + IIR_TILE {
        (0, halo_idx - 2 * IIR_SHARED_SIDE + 1)
    } else {
        (
            IIR_SHARED_SIDE - 1,
            halo_idx - (2 * IIR_SHARED_SIDE + IIR_TILE) + 1,
        )
    }
}

/// Warps `history` at frame coordinate `(fx, fy)` using `backward_flow` and `confidence`.
///
/// Returns `(h_lane0, h_lane1, conf, f_frac, in_bounds_warp)`.
#[expect(
    clippy::too_many_arguments,
    reason = "warps one history texel directly from shader bindings and geometry"
)]
#[inline(always)]
fn warp_history_pixel(
    history: &[f32],
    backward_flow: &[f32],
    confidence: &[f32],
    fx: u32,
    fy: u32,
    width: u32,
    height: u32,
    channels: u32,
    blocks_x: u32,
    blocks_y: u32,
    is_repeat: bool,
) -> (f32, f32, f32, f32, bool) {
    let (mv_x, mv_y, conf) = if is_repeat {
        (0.0_f32, 0.0_f32, 1.0_f32)
    } else {
        let max_bx = (blocks_x - 1) as f32;
        let max_by = (blocks_y - 1) as f32;
        let gx = clamp_fast((fx as f32 - 1.5) * 0.25, 0.0, max_bx);
        let gy = clamp_fast((fy as f32 - 1.5) * 0.25, 0.0, max_by);
        let bx0 = to_u32_fast(ffloor(gx));
        let by0 = to_u32_fast(ffloor(gy));
        let bx1 = (bx0 + 1).min(blocks_x - 1);
        let by1 = (by0 + 1).min(blocks_y - 1);
        let wx = gx - bx0 as f32;
        let wy = gy - by0 as f32;

        let idx00 = by0 * blocks_x + bx0;
        let idx10 = by0 * blocks_x + bx1;
        let idx01 = by1 * blocks_x + bx0;
        let idx11 = by1 * blocks_x + bx1;

        let vx00 = read_unchecked(backward_flow, idx00 * 2);
        let vy00 = read_unchecked(backward_flow, idx00 * 2 + 1);
        let vx10 = read_unchecked(backward_flow, idx10 * 2);
        let vy10 = read_unchecked(backward_flow, idx10 * 2 + 1);
        let vx01 = read_unchecked(backward_flow, idx01 * 2);
        let vy01 = read_unchecked(backward_flow, idx01 * 2 + 1);
        let vx11 = read_unchecked(backward_flow, idx11 * 2);
        let vy11 = read_unchecked(backward_flow, idx11 * 2 + 1);

        let min_vx = fmin(fmin(vx00, vx10), fmin(vx01, vx11));
        let max_vx = fmax(fmax(vx00, vx10), fmax(vx01, vx11));
        let min_vy = fmin(fmin(vy00, vy10), fmin(vy01, vy11));
        let max_vy = fmax(fmax(vy00, vy10), fmax(vy01, vy11));
        let span_x = max_vx - min_vx;
        let span_y = max_vy - min_vy;

        if (span_x > MV_DISCONTINUITY_THRESH) | (span_y > MV_DISCONTINUITY_THRESH) {
            let nbx = (fx >> 2).min(blocks_x - 1);
            let nby = (fy >> 2).min(blocks_y - 1);
            let nb_idx = nby * blocks_x + nbx;
            let near_vx = read_unchecked(backward_flow, nb_idx * 2);
            let near_vy = read_unchecked(backward_flow, nb_idx * 2 + 1);
            let near_conf = read_unchecked(confidence, nb_idx);
            (near_vx, near_vy, near_conf)
        } else {
            let top_x = ffma(vx10 - vx00, wx, vx00);
            let bot_x = ffma(vx11 - vx01, wx, vx01);
            let interp_vx = ffma(bot_x - top_x, wy, top_x);
            let top_y = ffma(vy10 - vy00, wx, vy00);
            let bot_y = ffma(vy11 - vy01, wx, vy01);
            let interp_vy = ffma(bot_y - top_y, wy, top_y);
            let c00 = read_unchecked(confidence, idx00);
            let c10 = read_unchecked(confidence, idx10);
            let c01 = read_unchecked(confidence, idx01);
            let c11 = read_unchecked(confidence, idx11);
            let all_valid = (c00 > CONF_HARD_OCCLUSION)
                & (c10 > CONF_HARD_OCCLUSION)
                & (c01 > CONF_HARD_OCCLUSION)
                & (c11 > CONF_HARD_OCCLUSION);
            let min_conf = if all_valid {
                fmin(fmin(c00, c10), fmin(c01, c11))
            } else {
                -1.0
            };
            (interp_vx, interp_vy, min_conf)
        }
    };

    let sx = fx as f32 + mv_x;
    let sy = fy as f32 + mv_y;
    let in_bounds_warp =
        (sx >= -0.5) & (sx <= (width - 1) as f32 + 0.5) & (sy >= -0.5) & (sy <= (height - 1) as f32 + 0.5);

    let rx = fround(sx);
    let ry = fround(sy);
    let frac_x = fabs(sx - rx);
    let frac_y = fabs(sy - ry);
    let f_frac = fmax(frac_x, frac_y);

    let use_fast_path = (frac_x < FRAC_FAST_PATH) & (frac_y < FRAC_FAST_PATH);
    let fast_x = to_u32_fast(clamp_fast(rx, 0.0, (width - 1) as f32));
    let fast_y = to_u32_fast(clamp_fast(ry, 0.0, (height - 1) as f32));
    let fast_pixel = (fast_y * width + fast_x) * channels;

    let h_lane0 = if use_fast_path {
        read_unchecked(history, fast_pixel)
    } else {
        sample_catmull_rom_plane(history, width, height, channels, 0, sx, sy)
    };
    let h_lane1 = if channels > 1 {
        if use_fast_path {
            read_unchecked(history, fast_pixel + 1)
        } else {
            sample_catmull_rom_plane(history, width, height, channels, 1, sx, sy)
        }
    } else {
        0.0
    };

    (h_lane0, h_lane1, conf, f_frac, in_bounds_warp)
}

/// Runs single-pass 1-step recursive (IIR) detail-preserving temporal stabilisation.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, workgroup shared buffer, builtin, or spec constant"
)]
pub fn nl4d_stabilise_iir(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(push_constant)] params: &StabiliseIirParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] blocks_x: u32,
    #[spirv(spec_constant(id = 4))] blocks_y: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] denoised: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] history: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] backward_flow: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] confidence: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pair_flags: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] denoised_tile: &mut [f32; (IIR_SHARED_TEXELS * 2) as usize],
    #[spirv(workgroup)] h_raw_tile: &mut [f32; (IIR_SHARED_TEXELS * 2) as usize],
    #[spirv(workgroup)] h_valid_tile: &mut [u32; IIR_SHARED_TEXELS as usize],
    #[spirv(workgroup)] fade_diff_sum: &mut [f32; (IIR_THREADS * 2) as usize],
    #[spirv(workgroup)] fade_count: &mut [u32; IIR_THREADS as usize],
) {
    let px = global_id.x;
    let py = global_id.y;
    let in_frame = (px < width) & (py < height);

    let flags = read_unchecked(pair_flags, 0);
    let cut_reset = (params.has_history == 0) | ((flags & PAIR_FLAG_CUT) != 0);
    if cut_reset {
        if in_frame {
            let pixel = (py * width + px) * channels;
            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let sample = read_unchecked(denoised, pixel + LANE);
                    write_unchecked(output, pixel + LANE, sample);
                }
            });
        }
        return;
    }

    let tid = local_id.y * IIR_TILE + local_id.x;
    let wg_origin_x = (group_id.x * IIR_TILE) as i32 - 1;
    let wg_origin_y = (group_id.y * IIR_TILE) as i32 - 1;

    load_tile_texel(
        denoised,
        denoised_tile,
        tid,
        wg_origin_x,
        wg_origin_y,
        width,
        height,
        channels,
    );
    let second_idx = tid + IIR_THREADS;
    if second_idx < IIR_SHARED_TEXELS {
        load_tile_texel(
            denoised,
            denoised_tile,
            second_idx,
            wg_origin_x,
            wg_origin_y,
            width,
            height,
            channels,
        );
    }

    let is_repeat = (flags & PAIR_FLAG_REPEAT) != 0;
    let center_tile = (local_id.y + 1) * IIR_SHARED_SIDE + (local_id.x + 1);
    let clamped_px = px.min(width - 1);
    let clamped_py = py.min(height - 1);
    let (h_lane0, h_lane1, conf, f_frac, in_bounds_warp) = warp_history_pixel(
        history,
        backward_flow,
        confidence,
        clamped_px,
        clamped_py,
        width,
        height,
        channels,
        blocks_x,
        blocks_y,
        is_repeat,
    );
    write_unchecked(h_raw_tile, center_tile * 2, h_lane0);
    if channels > 1 {
        write_unchecked(h_raw_tile, center_tile * 2 + 1, h_lane1);
    }
    let center_valid = classify_history_validity(in_bounds_warp, conf, params.conf_floor);
    write_unchecked(h_valid_tile, center_tile, center_valid);

    if tid < IIR_HALO_TEXELS {
        let (tx, ty) = halo_tile_coords(tid);
        let hx = sclamp(wg_origin_x + tx as i32, 0, width as i32 - 1) as u32;
        let hy = sclamp(wg_origin_y + ty as i32, 0, height as i32 - 1) as u32;
        let (halo_h0, halo_h1, halo_conf, _, halo_in_bounds) = warp_history_pixel(
            history,
            backward_flow,
            confidence,
            hx,
            hy,
            width,
            height,
            channels,
            blocks_x,
            blocks_y,
            is_repeat,
        );
        let halo_tile = ty * IIR_SHARED_SIDE + tx;
        write_unchecked(h_raw_tile, halo_tile * 2, halo_h0);
        if channels > 1 {
            write_unchecked(h_raw_tile, halo_tile * 2 + 1, halo_h1);
        }
        let halo_valid = classify_history_validity(halo_in_bounds, halo_conf, params.conf_floor);
        write_unchecked(h_valid_tile, halo_tile, halo_valid);
    }
    sync_cube();

    let mut current_val = [0.0_f32; 2];
    let h_raw = [h_lane0, h_lane1];
    if in_frame {
        let center_tile_idx = center_tile * 2;
        unroll!(LANE in 0..2 => {
            if LANE < channels {
                let sample = read_unchecked(denoised_tile, center_tile_idx + LANE);
                write_unchecked(&mut current_val, LANE, sample);
            }
        });
    }

    let valid_fade = in_frame & in_bounds_warp & (conf >= params.conf_floor);
    write_unchecked(fade_count, tid, if valid_fade { 1 } else { 0 });
    unroll!(LANE in 0..2 => {
        let diff = if valid_fade & (LANE < channels) {
            read_unchecked(&current_val, LANE) - read_unchecked(&h_raw, LANE)
        } else {
            0.0
        };
        write_unchecked(fade_diff_sum, tid * 2 + LANE, diff);
    });
    sync_cube();

    let mut stride = IIR_THREADS >> 1;
    loop {
        if tid < stride {
            let other = tid + stride;
            let count_sum = read_unchecked(fade_count, tid) + read_unchecked(fade_count, other);
            write_unchecked(fade_count, tid, count_sum);

            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let sum_a = read_unchecked(fade_diff_sum, tid * 2 + LANE);
                    let sum_b = read_unchecked(fade_diff_sum, other * 2 + LANE);
                    write_unchecked(fade_diff_sum, tid * 2 + LANE, sum_a + sum_b);
                }
            });
        }
        sync_cube();
        if stride <= 1 {
            break;
        }
        stride >>= 1;
    }

    if !in_frame {
        return;
    }

    let total_fade_count = read_unchecked(fade_count, 0);
    let mut h_clamped = [0.0_f32; 2];
    let mut w_fade = 1.0_f32;
    let mut d_eff = 0.0_f32;
    let mut sigma_max = 0.0_f32;

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let delta_mu = if total_fade_count >= FADE_MIN_PIXELS {
                read_unchecked(fade_diff_sum, LANE) / total_fade_count as f32
            } else {
                0.0
            };
            let abs_delta = fabs(delta_mu);
            let fade_deadzone = fmin(FADE_DEADZONE, params.th_mad);
            let capped_excess = fmin(
                fmax(abs_delta - fade_deadzone, 0.0),
                FADE_MAX - fade_deadzone,
            );
            let fade_shift = if delta_mu >= 0.0 {
                capped_excess
            } else {
                -capped_excess
            };
            let w_fade_lane = if abs_delta <= FADE_MAX {
                1.0_f32
            } else {
                let ratio = (FADE_DAMP_END - abs_delta) / (FADE_DAMP_END - FADE_MAX);
                clamp_fast(ratio, 0.0, 1.0)
            };
            w_fade = fmin(w_fade, w_fade_lane);

            let mut sum = 0.0_f32;
            unroll!(DY in 0..3 => {
                let row_base = (local_id.y + DY) * IIR_SHARED_SIDE + local_id.x;
                unroll!(DX in 0..3 => {
                    let tile_pos = (row_base + DX) * 2 + LANE;
                    sum += read_unchecked(denoised_tile, tile_pos);
                });
            });
            let mean = sum * (1.0 / 9.0);

            let mut var_sum = 0.0_f32;
            let mut mad_sum = 0.0_f32;
            let mut valid_cnt = 0_u32;
            unroll!(DY in 0..3 => {
                let row_base = (local_id.y + DY) * IIR_SHARED_SIDE + local_id.x;
                unroll!(DX in 0..3 => {
                    let nb_idx = row_base + DX;
                    let c_nb = read_unchecked(denoised_tile, nb_idx * 2 + LANE);
                    let diff = c_nb - mean;
                    var_sum = ffma(diff, diff, var_sum);
                    if (center_valid != VALID_NONE) & (read_unchecked(h_valid_tile, nb_idx) == center_valid) {
                        let h_nb = clamp_fast(
                            read_unchecked(h_raw_tile, nb_idx * 2 + LANE) + fade_shift,
                            0.0,
                            1.0,
                        );
                        mad_sum += fabs(h_nb - c_nb);
                        valid_cnt += 1;
                    }
                });
            });
            let sigma = fsqrt(fmax(var_sum * (1.0 / 9.0), 0.0));
            sigma_max = fmax(sigma_max, sigma);

            let current = read_unchecked(&current_val, LANE);
            let shifted = clamp_fast(read_unchecked(&h_raw, LANE) + fade_shift, 0.0, 1.0);
            let half_width = fmax(GAMMA_CLIP * sigma, params.th_mad);
            let clamped = clamp_fast(shifted, mean - half_width, mean + half_width);
            write_unchecked(&mut h_clamped, LANE, clamped);

            let center_diff = fabs(shifted - current);
            let mad_3x3 = if valid_cnt > 0 {
                mad_sum / valid_cnt as f32
            } else {
                center_diff
            };
            let d_lane = fmax(mad_3x3, CENTER_SPIKE_SCALE * center_diff);
            d_eff = fmax(d_eff, d_lane);
        }
    });

    let th = fmax(params.th_mad, f32::MIN_POSITIVE);
    let w_pixel = 1.0 - smoothstep(W_PIXEL_LO_RATIO * th, W_PIXEL_HI_RATIO * th, d_eff);

    let w_conf_base = if in_bounds_warp & (conf > params.conf_floor) {
        let span = fmax(CONF_FULL_WEIGHT - params.conf_floor, 0.05);
        clamp_fast((conf - params.conf_floor) / span, 0.0, 1.0)
    } else {
        0.0
    };
    let w_conf = if in_bounds_warp & (conf > CONF_HARD_OCCLUSION) {
        let flat_w = 1.0 - smoothstep(FLAT_SIGMA_LO, FLAT_SIGMA_HI, sigma_max);
        fmax(w_conf_base, flat_w)
    } else {
        0.0
    };

    let sigma_tex_lo = fmax(SIGMA_TEX_LO_MIN, SIGMA_TEX_TH_MULT * params.th_mad);
    let sigma_tex_hi = sigma_tex_lo + SIGMA_TEX_SPAN;
    let frac_factor = smoothstep(FRAC_FAST_PATH, FRAC_DAMP_HI, f_frac);
    let tex_factor = smoothstep(sigma_tex_lo, sigma_tex_hi, sigma_max);
    let w_detail = 1.0 - (1.0 - params.detail_min_weight) * frac_factor * tex_factor;
    let alpha = params.alpha_max * w_conf * w_pixel * w_detail * w_fade;

    let out_pixel = (py * width + px) * channels;
    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let current = read_unchecked(&current_val, LANE);
            let out_val = if alpha > 0.0 {
                let target = read_unchecked(&h_clamped, LANE);
                ffma(alpha, target - current, current)
            } else {
                current
            };
            write_unchecked(output, out_pixel + LANE, out_val);
        }
    });
}
