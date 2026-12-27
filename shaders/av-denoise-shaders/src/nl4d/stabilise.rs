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

/// Workgroup side for [nl4d_stabilise_fir].
const FIR_TILE: u32 = 16;

/// Border halo width for the 5x5 patch MAD.
const FIR_HALO: u32 = 2;

/// Shared tile side (`16 + 2 * 2` for 2-px halo on each border).
const FIR_SHARED_SIDE: u32 = FIR_TILE + 2 * FIR_HALO;

/// Total threads per workgroup for [nl4d_stabilise_fir].
const FIR_THREADS: u32 = FIR_TILE * FIR_TILE;

/// Total texels in the shared `20x20` tile.
const FIR_SHARED_TEXELS: u32 = FIR_SHARED_SIDE * FIR_SHARED_SIDE;

/// Outer 2-px ring border texels (`400 - 256`).
const FIR_HALO_TEXELS: u32 = FIR_SHARED_TEXELS - FIR_THREADS;

const FIR_SHARED_WORDS: usize = (FIR_SHARED_TEXELS as usize * 2)
    + (FIR_SHARED_TEXELS as usize * 2)
    + (FIR_SHARED_TEXELS as usize)
    + (FIR_THREADS as usize * 2)
    + (FIR_THREADS as usize);
const FIR_SHARED_BYTES: usize = FIR_SHARED_WORDS * core::mem::size_of::<u32>();
const _: () = assert!(FIR_SHARED_BYTES <= 16_384);

/// Motion discontinuity threshold across the 4 covering L1 blocks in pixels.
const MV_DISCONTINUITY_THRESH: f32 = 0.5;

/// Sub-pixel fractional threshold below which warping uses an exact 1-tap load.
const FRAC_FAST_PATH: f32 = 0.05;

/// Sub-pixel fractional upper bound for detail damping smoothstep.
const FRAC_DAMP_HI: f32 = 0.25;

/// Center-pixel impulse and 1-px hair guard scale in `d_eff`.
const CENTER_SPIKE_SCALE: f32 = 0.45;

/// Flat-top deadzone upper ratio (`0.5 * th_mad`) for `w_pixel`.
const W_PIXEL_LO_RATIO: f32 = 0.5;

/// Lower local texture standard deviation bound for detail damping smoothstep.
const SIGMA_TEX_LO: f32 = 2.75 / 255.0;

/// Upper local texture standard deviation bound for detail damping smoothstep.
const SIGMA_TEX_HI: f32 = 9.5 / 255.0;

/// Hard occlusion and cut cutoff below which flat-surface rescue never activates.
const CONF_HARD_OCCLUSION: f32 = -0.99;

/// Lower 3x3 local standard deviation bound for full flat-surface confidence rescue.
const FLAT_SIGMA_LO: f32 = 1.5 / 255.0;

/// Upper 3x3 local standard deviation bound where flat-surface confidence rescue reaches zero.
const FLAT_SIGMA_HI: f32 = 3.5 / 255.0;

/// Lower plane-pixel MV magnitude bound for full flat-surface confidence rescue.
const FLAT_MV_LO: f32 = 2.0;

/// Upper plane-pixel MV magnitude bound where flat-surface confidence rescue reaches zero.
const FLAT_MV_HI: f32 = 4.0;

const _: () = assert!(FLAT_MV_LO > 0.0 && FLAT_MV_LO < FLAT_MV_HI);

/// `nb_valid_tile` tag for out-of-bounds warps, cuts, hard occlusions (`conf <= -0.99`),
/// or rejected large-MV outliers (`conf <= conf_floor` and `mv_mag >= FLAT_MV_HI`).
const VALID_NONE: u32 = 0;

/// `nb_valid_tile` tag for in-bounds small-MV FB-drift pixels
/// (`-0.99 < conf <= conf_floor` and `mv_mag < FLAT_MV_HI`).
const VALID_DRIFT: u32 = 1;

/// `nb_valid_tile` tag for in-bounds high-confidence pixels (`conf > conf_floor`).
const VALID_HIGH: u32 = 2;

/// Minimum high-confidence pixels in a tile required to apply fade compensation.
const FADE_MIN_PIXELS: u32 = 16;

/// Soft-threshold deadzone for tile brightness shift to ignore coarse grain swimming.
const FADE_DEADZONE: f32 = 1.75 / 255.0;

/// Maximum tile brightness shift compensated via neighbour offset before damping begins.
const FADE_MAX: f32 = 5.0 / 255.0;

/// Tile brightness shift at which fade damping reaches zero.
const FADE_DAMP_END: f32 = 9.0 / 255.0;

/// Push constants for [nl4d_stabilise_fir].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StabiliseFirParams {
    /// Ring slot of the centre frame in `frames`.
    pub centre_slot: u32,
    /// Maximum total neighbour blend fraction in `0.0..1.0`.
    pub max_blend: f32,
    /// Minimum detail weight factor applied on moving fractional fine textures.
    pub detail_min_weight: f32,
    /// Noise-adaptive 5x5 patch MAD gate threshold in `0.0..=1.0` units.
    pub th_mad: f32,
    /// Minimum forward-backward confidence required for high-confidence blending and fade voting.
    pub conf_floor: f32,
    /// Upper cutoff ratio (`w_pixel_hi_ratio * th_mad`) where `w_pixel` reaches 0.0.
    pub w_pixel_hi_ratio: f32,
    /// Forward-backward confidence at which `w_conf_base` saturates to 1.0.
    pub conf_full_weight: f32,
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

#[expect(
    clippy::too_many_arguments,
    reason = "samples one plane inside a ring buffer with explicit base offset and geometry"
)]
#[inline(always)]
fn sample_bilinear_plane(
    plane: &[f32],
    plane_base: u32,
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
    let p00 = read_unchecked(plane, plane_base + (row0 + x0) * channels + lane);
    let p10 = read_unchecked(plane, plane_base + (row0 + x1) * channels + lane);
    let p01 = read_unchecked(plane, plane_base + (row1 + x0) * channels + lane);
    let p11 = read_unchecked(plane, plane_base + (row1 + x1) * channels + lane);

    let top = ffma(p10 - p00, frac_x, p00);
    let bottom = ffma(p11 - p01, frac_x, p01);
    ffma(bottom - top, frac_y, top)
}

#[expect(
    clippy::too_many_arguments,
    reason = "samples one plane inside a ring buffer with explicit base offset and geometry"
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
        plane_base,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y - 1.0,
    );
    let tap1 = sample_bilinear_plane(
        plane,
        plane_base,
        width,
        height,
        channels,
        lane,
        base_x - 1.0,
        base_y + off12_y,
    );
    let tap2 = sample_bilinear_plane(
        plane,
        plane_base,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y + off12_y,
    );
    let tap3 = sample_bilinear_plane(
        plane,
        plane_base,
        width,
        height,
        channels,
        lane,
        base_x + 2.0,
        base_y + off12_y,
    );
    let tap4 = sample_bilinear_plane(
        plane,
        plane_base,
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
    let p00 = read_unchecked(plane, plane_base + (row0 + x0) * channels + lane);
    let p10 = read_unchecked(plane, plane_base + (row0 + x1) * channels + lane);
    let p01 = read_unchecked(plane, plane_base + (row1 + x0) * channels + lane);
    let p11 = read_unchecked(plane, plane_base + (row1 + x1) * channels + lane);

    let lo = fmin(fmin(p00, p10), fmin(p01, p11));
    let hi = fmax(fmax(p00, p10), fmax(p01, p11));
    let anti_ring = clamp_fast(bicubic, lo, hi);
    clamp_fast(anti_ring, 0.0, 1.0)
}

#[inline(always)]
fn classify_validity(in_bounds_warp: bool, conf: f32, conf_floor: f32, mv_mag: f32) -> u32 {
    if in_bounds_warp & (conf > CONF_HARD_OCCLUSION) {
        if conf > conf_floor {
            VALID_HIGH
        } else if mv_mag < FLAT_MV_HI {
            VALID_DRIFT
        } else {
            VALID_NONE
        }
    } else {
        VALID_NONE
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "loads one centre-frame texel into shared memory directly"
)]
#[inline(always)]
fn load_centre_texel(
    frames: &[f32],
    centre_base: u32,
    centre_tile: &mut [f32; (FIR_SHARED_TEXELS * 2) as usize],
    tile_idx: u32,
    wg_origin_x: i32,
    wg_origin_y: i32,
    width: u32,
    height: u32,
    channels: u32,
) {
    let tile_y = tile_idx / FIR_SHARED_SIDE;
    let tile_x = tile_idx - tile_y * FIR_SHARED_SIDE;
    let clamped_x = sclamp(wg_origin_x + tile_x as i32, 0, width as i32 - 1) as u32;
    let clamped_y = sclamp(wg_origin_y + tile_y as i32, 0, height as i32 - 1) as u32;
    let src_pixel = centre_base + (clamped_y * width + clamped_x) * channels;
    let dst_tile = tile_idx * 2;

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let sample = read_unchecked(frames, src_pixel + LANE);
            write_unchecked(centre_tile, dst_tile + LANE, sample);
        }
    });
}

/// Maps an outer 2-px ring index in `0..144` to unique `(tx, ty)` coordinates in the `20x20` tile.
#[inline(always)]
fn halo_tile_coords_20(halo_idx: u32) -> (u32, u32) {
    if halo_idx < 20 {
        (halo_idx, 0)
    } else if halo_idx < 40 {
        (halo_idx - 20, 1)
    } else if halo_idx < 60 {
        (halo_idx - 40, 18)
    } else if halo_idx < 80 {
        (halo_idx - 60, 19)
    } else if halo_idx < 112 {
        let rem = halo_idx - 80;
        (rem & 1, 2 + (rem >> 1))
    } else {
        let rem = halo_idx - 112;
        (18 + (rem & 1), 2 + (rem >> 1))
    }
}

/// Warps one neighbour texel from `frames[plane_base..]` using composed 4x4 flow and confidence.
#[expect(
    clippy::too_many_arguments,
    reason = "warps one neighbour texel directly from shader bindings and geometry"
)]
#[inline(always)]
fn warp_neighbour_pixel(
    frames: &[f32],
    plane_base: u32,
    subpixel_mv: &[f32],
    mv_base: u32,
    confidence: &[f32],
    conf_base: u32,
    fx: u32,
    fy: u32,
    width: u32,
    height: u32,
    channels: u32,
    blocks_x: u32,
    blocks_y: u32,
) -> (f32, f32, f32, f32, f32, bool) {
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

    let vx00 = read_unchecked(subpixel_mv, mv_base + idx00 * 2);
    let vy00 = read_unchecked(subpixel_mv, mv_base + idx00 * 2 + 1);
    let vx10 = read_unchecked(subpixel_mv, mv_base + idx10 * 2);
    let vy10 = read_unchecked(subpixel_mv, mv_base + idx10 * 2 + 1);
    let vx01 = read_unchecked(subpixel_mv, mv_base + idx01 * 2);
    let vy01 = read_unchecked(subpixel_mv, mv_base + idx01 * 2 + 1);
    let vx11 = read_unchecked(subpixel_mv, mv_base + idx11 * 2);
    let vy11 = read_unchecked(subpixel_mv, mv_base + idx11 * 2 + 1);

    let min_vx = fmin(fmin(vx00, vx10), fmin(vx01, vx11));
    let max_vx = fmax(fmax(vx00, vx10), fmax(vx01, vx11));
    let min_vy = fmin(fmin(vy00, vy10), fmin(vy01, vy11));
    let max_vy = fmax(fmax(vy00, vy10), fmax(vy01, vy11));
    let span_x = max_vx - min_vx;
    let span_y = max_vy - min_vy;

    let (mv_x, mv_y, conf) = resolve_pixel_mv_and_conf(
        subpixel_mv,
        confidence,
        mv_base,
        conf_base,
        blocks_x,
        blocks_y,
        fx,
        fy,
        idx00,
        idx10,
        idx01,
        idx11,
        vx00,
        vy00,
        vx10,
        vy10,
        vx01,
        vy01,
        vx11,
        vy11,
        wx,
        wy,
        span_x,
        span_y,
    );

    let mv_mag = fsqrt(ffma(mv_x, mv_x, mv_y * mv_y));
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
    let fast_pixel = plane_base + (fast_y * width + fast_x) * channels;

    let nb_lane0 = sample_neighbour_lane(
        frames,
        plane_base,
        width,
        height,
        channels,
        0,
        fast_pixel,
        sx,
        sy,
        use_fast_path,
    );
    let nb_lane1 = if channels > 1 {
        sample_neighbour_lane(
            frames,
            plane_base,
            width,
            height,
            channels,
            1,
            fast_pixel,
            sx,
            sy,
            use_fast_path,
        )
    } else {
        0.0
    };

    (nb_lane0, nb_lane1, conf, f_frac, mv_mag, in_bounds_warp)
}

/// Resolves per-pixel motion vector and confidence via nearest block on discontinuities or bilinear blend.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a motion/confidence buffer, corner index, corner vector, or weight"
)]
#[inline(always)]
fn resolve_pixel_mv_and_conf(
    subpixel_mv: &[f32],
    confidence: &[f32],
    mv_base: u32,
    conf_base: u32,
    blocks_x: u32,
    blocks_y: u32,
    fx: u32,
    fy: u32,
    idx00: u32,
    idx10: u32,
    idx01: u32,
    idx11: u32,
    vx00: f32,
    vy00: f32,
    vx10: f32,
    vy10: f32,
    vx01: f32,
    vy01: f32,
    vx11: f32,
    vy11: f32,
    wx: f32,
    wy: f32,
    span_x: f32,
    span_y: f32,
) -> (f32, f32, f32) {
    if (span_x > MV_DISCONTINUITY_THRESH) | (span_y > MV_DISCONTINUITY_THRESH) {
        let nbx = (fx >> 2).min(blocks_x - 1);
        let nby = (fy >> 2).min(blocks_y - 1);
        let nb_idx = nby * blocks_x + nbx;
        let near_vx = read_unchecked(subpixel_mv, mv_base + nb_idx * 2);
        let near_vy = read_unchecked(subpixel_mv, mv_base + nb_idx * 2 + 1);
        let near_conf = read_unchecked(confidence, conf_base + nb_idx);
        return (near_vx, near_vy, near_conf);
    }

    let top_x = ffma(vx10 - vx00, wx, vx00);
    let bot_x = ffma(vx11 - vx01, wx, vx01);
    let interp_vx = ffma(bot_x - top_x, wy, top_x);
    let top_y = ffma(vy10 - vy00, wx, vy00);
    let bot_y = ffma(vy11 - vy01, wx, vy01);
    let interp_vy = ffma(bot_y - top_y, wy, top_y);
    let c00 = read_unchecked(confidence, conf_base + idx00);
    let c10 = read_unchecked(confidence, conf_base + idx10);
    let c01 = read_unchecked(confidence, conf_base + idx01);
    let c11 = read_unchecked(confidence, conf_base + idx11);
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

/// Samples one channel lane of a warped neighbour pixel using fast integer copy or Catmull-Rom.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a frame buffer, plane dimension, lane index, or sample coordinate"
)]
#[inline(always)]
fn sample_neighbour_lane(
    frames: &[f32],
    plane_base: u32,
    width: u32,
    height: u32,
    channels: u32,
    lane: u32,
    fast_pixel: u32,
    sx: f32,
    sy: f32,
    use_fast_path: bool,
) -> f32 {
    if use_fast_path {
        return read_unchecked(frames, fast_pixel + lane);
    }

    sample_catmull_rom_plane(frames, plane_base, width, height, channels, lane, sx, sy)
}

/// Runs single-pass symmetric multi-frame Flow-FIR temporal stabilisation.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, workgroup shared buffer, builtin, or spec constant"
)]
pub fn nl4d_stabilise_fir(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(push_constant)] params: &StabiliseFirParams,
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(workgroup)] centre_tile: &mut [f32; (FIR_SHARED_TEXELS * 2) as usize],
    #[spirv(workgroup)] nb_raw_tile: &mut [f32; (FIR_SHARED_TEXELS * 2) as usize],
    #[spirv(workgroup)] nb_valid_tile: &mut [u32; FIR_SHARED_TEXELS as usize],
    #[spirv(workgroup)] fade_diff_sum: &mut [f32; (FIR_THREADS * 2) as usize],
    #[spirv(workgroup)] fade_count: &mut [u32; FIR_THREADS as usize],
) {
    let px = global_id.x;
    let py = global_id.y;
    let in_frame = (px < width) & (py < height);
    let frame_elems = width * height * channels;
    let centre_base = params.centre_slot * frame_elems;

    let mut has_active = false;
    let mut scan_k = 0_u32;
    while scan_k < neighbours {
        if read_unchecked(neighbour_slots, scan_k) != u32::MAX {
            has_active = true;
        }
        scan_k += 1;
    }

    if !has_active {
        if in_frame {
            let pixel = (py * width + px) * channels;
            unroll!(LANE in 0..2 => {
                if LANE < channels {
                    let sample = read_unchecked(frames, centre_base + pixel + LANE);
                    write_unchecked(output, pixel + LANE, sample);
                }
            });
        }

        return;
    }

    let tid = local_id.y * FIR_TILE + local_id.x;
    let wg_origin_x = (group_id.x * FIR_TILE) as i32 - FIR_HALO as i32;
    let wg_origin_y = (group_id.y * FIR_TILE) as i32 - FIR_HALO as i32;

    load_centre_texel(
        frames,
        centre_base,
        centre_tile,
        tid,
        wg_origin_x,
        wg_origin_y,
        width,
        height,
        channels,
    );
    if tid < FIR_HALO_TEXELS {
        load_centre_texel(
            frames,
            centre_base,
            centre_tile,
            tid + FIR_THREADS,
            wg_origin_x,
            wg_origin_y,
            width,
            height,
            channels,
        );
    }
    sync_cube();

    let center_tile = (local_id.y + FIR_HALO) * FIR_SHARED_SIDE + (local_id.x + FIR_HALO);
    let mut current_val = [0.0_f32; 2];
    let mut sigma_max = 0.0_f32;

    if in_frame {
        let center_tile_idx = center_tile * 2;
        unroll!(LANE in 0..2 => {
            if LANE < channels {
                let sample = read_unchecked(centre_tile, center_tile_idx + LANE);
                write_unchecked(&mut current_val, LANE, sample);

                let mut sum = 0.0_f32;
                unroll!(DY in 1..4 => {
                    let row_base = (local_id.y + DY) * FIR_SHARED_SIDE + local_id.x;
                    unroll!(DX in 1..4 => {
                        sum += read_unchecked(centre_tile, (row_base + DX) * 2 + LANE);
                    });
                });
                let mean = sum * (1.0 / 9.0);

                let mut var_sum = 0.0_f32;
                unroll!(DY in 1..4 => {
                    let row_base = (local_id.y + DY) * FIR_SHARED_SIDE + local_id.x;
                    unroll!(DX in 1..4 => {
                        let c_nb = read_unchecked(centre_tile, (row_base + DX) * 2 + LANE);
                        let diff = c_nb - mean;
                        var_sum = ffma(diff, diff, var_sum);
                    });
                });
                let sigma = fsqrt(fmax(var_sum * (1.0 / 9.0), 0.0));
                sigma_max = fmax(sigma_max, sigma);
            }
        });
    }

    let flat_w = 1.0 - smoothstep(FLAT_SIGMA_LO, FLAT_SIGMA_HI, sigma_max);
    let tex_factor = smoothstep(SIGMA_TEX_LO, SIGMA_TEX_HI, sigma_max);
    let th = fmax(params.th_mad, f32::MIN_POSITIVE);
    let clamped_px = px.min(width - 1);
    let clamped_py = py.min(height - 1);

    let mut acc = [0.0_f32; 2];
    let mut raw_w_sum = 0.0_f32;
    let mut no_detail_sum = 0.0_f32;

    let mut nb_k = 0_u32;
    while nb_k < neighbours {
        let slot = read_unchecked(neighbour_slots, nb_k);
        if slot != u32::MAX {
            let plane_base = slot * frame_elems;
            let mv_base = nb_k * mv_stride;
            let conf_base = nb_k * conf_stride;

            let (nb_lane0, nb_lane1, conf, f_frac, mv_mag, in_bounds_warp) = warp_neighbour_pixel(
                frames,
                plane_base,
                subpixel_mv,
                mv_base,
                confidence,
                conf_base,
                clamped_px,
                clamped_py,
                width,
                height,
                channels,
                blocks_x,
                blocks_y,
            );
            write_unchecked(nb_raw_tile, center_tile * 2, nb_lane0);
            if channels > 1 {
                write_unchecked(nb_raw_tile, center_tile * 2 + 1, nb_lane1);
            }
            let center_valid = classify_validity(in_bounds_warp, conf, params.conf_floor, mv_mag);
            write_unchecked(nb_valid_tile, center_tile, center_valid);

            if tid < FIR_HALO_TEXELS {
                let (tx, ty) = halo_tile_coords_20(tid);
                let hx = sclamp(wg_origin_x + tx as i32, 0, width as i32 - 1) as u32;
                let hy = sclamp(wg_origin_y + ty as i32, 0, height as i32 - 1) as u32;
                let (halo_l0, halo_l1, halo_conf, _, halo_mv_mag, halo_in_bounds) = warp_neighbour_pixel(
                    frames,
                    plane_base,
                    subpixel_mv,
                    mv_base,
                    confidence,
                    conf_base,
                    hx,
                    hy,
                    width,
                    height,
                    channels,
                    blocks_x,
                    blocks_y,
                );
                let halo_tile = ty * FIR_SHARED_SIDE + tx;
                write_unchecked(nb_raw_tile, halo_tile * 2, halo_l0);
                if channels > 1 {
                    write_unchecked(nb_raw_tile, halo_tile * 2 + 1, halo_l1);
                }
                let halo_valid = classify_validity(halo_in_bounds, halo_conf, params.conf_floor, halo_mv_mag);
                write_unchecked(nb_valid_tile, halo_tile, halo_valid);
            }
            sync_cube();

            let nb_raw = [nb_lane0, nb_lane1];
            let valid_fade = in_frame & (center_valid == VALID_HIGH);
            write_unchecked(fade_count, tid, if valid_fade { 1 } else { 0 });
            unroll!(LANE in 0..2 => {
                let diff = if valid_fade & (LANE < channels) {
                    read_unchecked(&current_val, LANE) - read_unchecked(&nb_raw, LANE)
                } else {
                    0.0
                };
                write_unchecked(fade_diff_sum, tid * 2 + LANE, diff);
            });
            sync_cube();

            let mut stride = FIR_THREADS >> 1;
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

            if in_frame {
                let total_fade_count = read_unchecked(fade_count, 0);
                let mut w_fade = 1.0_f32;
                let mut d_eff = 0.0_f32;
                let mut nb_shifted = [0.0_f32; 2];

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

                        let mut mad_sum = 0.0_f32;
                        let mut valid_cnt = 0_u32;
                        unroll!(DY in 0..5 => {
                            let row_base = (local_id.y + DY) * FIR_SHARED_SIDE + local_id.x;
                            unroll!(DX in 0..5 => {
                                let nb_idx = row_base + DX;
                                if (center_valid != VALID_NONE)
                                    & (read_unchecked(nb_valid_tile, nb_idx) == center_valid)
                                {
                                    let h_nb = clamp_fast(
                                        read_unchecked(nb_raw_tile, nb_idx * 2 + LANE) + fade_shift,
                                        0.0,
                                        1.0,
                                    );
                                    let c_nb = read_unchecked(centre_tile, nb_idx * 2 + LANE);
                                    mad_sum += fabs(h_nb - c_nb);
                                    valid_cnt += 1;
                                }
                            });
                        });

                        let current = read_unchecked(&current_val, LANE);
                        let shifted = clamp_fast(read_unchecked(&nb_raw, LANE) + fade_shift, 0.0, 1.0);
                        write_unchecked(&mut nb_shifted, LANE, shifted);

                        let center_diff = fabs(shifted - current);
                        let mad_5x5 = if valid_cnt > 0 {
                            mad_sum / valid_cnt as f32
                        } else {
                            center_diff
                        };
                        let d_lane = fmax(mad_5x5, CENTER_SPIKE_SCALE * center_diff);
                        d_eff = fmax(d_eff, d_lane);
                    }
                });

                let w_pixel = 1.0 - smoothstep(W_PIXEL_LO_RATIO * th, params.w_pixel_hi_ratio * th, d_eff);

                let w_conf_base = if in_bounds_warp & (conf > params.conf_floor) {
                    let span = fmax(params.conf_full_weight - params.conf_floor, 0.05);
                    clamp_fast((conf - params.conf_floor) / span, 0.0, 1.0)
                } else {
                    0.0
                };

                let w_conf = if in_bounds_warp & (conf > CONF_HARD_OCCLUSION) {
                    let flat_mv_w = 1.0 - smoothstep(FLAT_MV_LO, FLAT_MV_HI, mv_mag);
                    fmax(w_conf_base, flat_w * flat_mv_w)
                } else {
                    0.0
                };

                let frac_factor = smoothstep(FRAC_FAST_PATH, FRAC_DAMP_HI, f_frac);
                let w_detail = 1.0 - (1.0 - params.detail_min_weight) * frac_factor * tex_factor;

                let w_no_detail = w_conf * w_pixel * w_fade;
                let raw_w = w_no_detail * w_detail;
                if raw_w > 0.0 {
                    no_detail_sum += w_no_detail;
                    raw_w_sum += raw_w;
                    unroll!(LANE in 0..2 => {
                        if LANE < channels {
                            let cur_acc = read_unchecked(&acc, LANE);
                            let sample = read_unchecked(&nb_shifted, LANE);
                            write_unchecked(&mut acc, LANE, ffma(raw_w, sample, cur_acc));
                        }
                    });
                }
            }

            sync_cube();
        }
        nb_k += 1;
    }

    if !in_frame {
        return;
    }

    let total_blend = if raw_w_sum > 0.0 {
        let effective_max_blend = params.max_blend * (raw_w_sum / no_detail_sum);
        let natural_blend = raw_w_sum / (1.0 + raw_w_sum);
        fmin(natural_blend, effective_max_blend)
    } else {
        0.0
    };

    let out_pixel = (py * width + px) * channels;
    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let current = read_unchecked(&current_val, LANE);
            let out_val = if total_blend > 0.0 {
                let nb_mean = read_unchecked(&acc, LANE) / raw_w_sum;
                ffma(total_blend, nb_mean - current, current)
            } else {
                current
            };
            write_unchecked(output, out_pixel + LANE, out_val);
        }
    });
}
