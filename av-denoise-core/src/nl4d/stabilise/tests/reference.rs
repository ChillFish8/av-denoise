use crate::gpu::GpuClient;
use crate::nl4d::stabilise::kernels::{StabiliseBindings, StabiliseGeometry, launch_stabilise};
use crate::nl4d::stabilise::{StabilisePreset, StabilizeSmoothing};

const BLOCK: u32 = 8;
const STEP: u32 = 4;
const HALF_MARGIN: i32 = 2;
const CENTRE_TILE_SIDE: usize = 10;
const NB_TILE_SIDE: usize = 15;
const NB_TILE_MAX: i32 = 14;
const FRAC_FAST_PATH: f32 = 0.05;
const CONF_HARD_OCCLUSION: f32 = -0.99;
const IC_ITERS: u32 = 3;
const IC_MAX_SHIFT: f32 = 1.5;
const IC_LAMBDA_BASE_PER_CH: f32 = 5.0e-4;
const IC_BETA: f32 = 0.02;
const IC_MIN_EIGEN_PER_CH: f32 = 2.0e-4;
const IC_ANISO_RATIO: f32 = 0.05;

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

/// CPU reference outputs from Pass 1 (`nl4d_stabilise_weights`).
#[derive(Debug, Clone)]
pub(super) struct CpuWeightsOutput {
    pub refined_mv: Vec<f32>,
    pub block_weights: Vec<f32>,
}

/// GPU outputs from running Pass 1 (`weights`) followed by Pass 2 (`blend`).
#[derive(Debug, Clone)]
pub(super) struct GpuStabiliseOutput {
    pub refined_mv: Vec<f32>,
    pub block_weights: Vec<f32>,
    pub output: Vec<f32>,
}

fn reduce_sum_64(mut buf: [f32; 64]) -> f32 {
    let mut stride = 32_usize;
    while stride > 0 {
        for idx in 0..stride {
            buf[idx] += buf[idx + stride];
        }
        stride >>= 1;
    }

    buf[0]
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (-2.0_f32).mul_add(t, 3.0)
}

fn catmull_rom_weights(frac: f32) -> (f32, f32, f32, f32) {
    let frac_sq = frac * frac;
    let frac_cu = frac_sq * frac;
    let w0 = -0.5 * frac_cu + frac_sq - 0.5 * frac;
    let w1 = 1.5 * frac_cu - 2.5 * frac_sq + 1.0;
    let w2 = -1.5 * frac_cu + 2.0 * frac_sq + 0.5 * frac;
    let w3 = 0.5 * frac_cu - 0.5 * frac_sq;
    (w0, w1, w2, w3)
}

fn principal_eigenvector_2x2(h00: f32, h01: f32, h11: f32, l_max: f32) -> (f32, f32) {
    if h00 >= h11 {
        let vx = l_max - h11;
        let vy = h01;
        let norm = (vx * vx + vy * vy).sqrt();
        if norm > 1.0e-7 {
            return (vx / norm, vy / norm);
        }

        return (1.0, 0.0);
    }

    let vx = h01;
    let vy = l_max - h00;
    let norm = (vx * vx + vy * vy).sqrt();
    if norm > 1.0e-7 {
        return (vx / norm, vy / norm);
    }

    (0.0, 1.0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors shader solve_ic_step scalar Hessian, eigenvector, and RHS arguments"
)]
fn solve_ic_step(
    h00: f32,
    h01: f32,
    h11: f32,
    reg: f32,
    l_max: f32,
    is_1d: bool,
    eig_x: f32,
    eig_y: f32,
    rhs_x: f32,
    rhs_y: f32,
) -> (f32, f32) {
    if l_max <= 1.0e-7 {
        return (0.0, 0.0);
    }

    if is_1d {
        let proj = -(rhs_x * eig_x + rhs_y * eig_y) / (l_max + reg);
        return (proj * eig_x, proj * eig_y);
    }

    let a00 = h00 + reg;
    let a11 = h11 + reg;
    let det = a00 * a11 - h01 * h01;
    if det <= 1.0e-12 {
        return (0.0, 0.0);
    }

    let inv_det = 1.0 / det;
    (
        -(a11 * rhs_x - h01 * rhs_y) * inv_det,
        -(-h01 * rhs_x + a00 * rhs_y) * inv_det,
    )
}

fn is_center_in_bounds(center_x: f32, center_y: f32, vx: f32, vy: f32, width: u32, height: u32) -> bool {
    let wx = center_x + vx;
    let wy = center_y + vy;
    (wx >= -0.5) && (wx <= (width - 1) as f32 + 0.5) && (wy >= -0.5) && (wy <= (height - 1) as f32 + 0.5)
}

fn sample_catmull_rom_grid(
    max_x: i32,
    max_y: i32,
    coord_x: f32,
    coord_y: f32,
    load: impl Fn(usize, usize) -> f32,
) -> f32 {
    let rx = coord_x.round();
    let ry = coord_y.round();

    if (coord_x - rx).abs() < FRAC_FAST_PATH && (coord_y - ry).abs() < FRAC_FAST_PATH {
        let fast_x = (rx as i32).clamp(0, max_x) as usize;
        let fast_y = (ry as i32).clamp(0, max_y) as usize;
        return load(fast_x, fast_y);
    }

    let bx = coord_x.floor() as i32;
    let by = coord_y.floor() as i32;
    let fx = coord_x - bx as f32;
    let fy = coord_y - by as f32;

    let (wx0, wx1, wx2, wx3) = catmull_rom_weights(fx);
    let (wy0, wy1, wy2, wy3) = catmull_rom_weights(fy);

    let xs = [
        (bx - 1).clamp(0, max_x) as usize,
        bx.clamp(0, max_x) as usize,
        (bx + 1).clamp(0, max_x) as usize,
        (bx + 2).clamp(0, max_x) as usize,
    ];
    let ys = [
        (by - 1).clamp(0, max_y) as usize,
        by.clamp(0, max_y) as usize,
        (by + 1).clamp(0, max_y) as usize,
        (by + 2).clamp(0, max_y) as usize,
    ];

    let mut rows = [0.0_f32; 4];
    let mut inner = [0.0_f32; 4];
    for (row_idx, &y) in ys.iter().enumerate() {
        let p0 = load(xs[0], y);
        let p1 = load(xs[1], y);
        let p2 = load(xs[2], y);
        let p3 = load(xs[3], y);
        rows[row_idx] = wx3.mul_add(p3, wx2.mul_add(p2, wx1.mul_add(p1, wx0 * p0)));
        if row_idx == 1 {
            inner[0] = p1;
            inner[1] = p2;
        } else if row_idx == 2 {
            inner[2] = p1;
            inner[3] = p2;
        }
    }

    let bicubic = wy3.mul_add(rows[3], wy2.mul_add(rows[2], wy1.mul_add(rows[1], wy0 * rows[0])));
    let lo = inner[0].min(inner[1]).min(inner[2].min(inner[3]));
    let hi = inner[0].max(inner[1]).max(inner[2].max(inner[3]));

    bicubic.clamp(lo, hi).clamp(0.0, 1.0)
}

fn sample_catmull_rom_tile(
    tile: &[[f32; 2]; NB_TILE_SIDE * NB_TILE_SIDE],
    lane: usize,
    rel_x: f32,
    rel_y: f32,
) -> f32 {
    sample_catmull_rom_grid(NB_TILE_MAX, NB_TILE_MAX, rel_x, rel_y, |x, y| {
        tile[y * NB_TILE_SIDE + x][lane]
    })
}

fn sample_bilinear_tile(
    tile: &[[f32; 2]; NB_TILE_SIDE * NB_TILE_SIDE],
    lane: usize,
    rel_x: f32,
    rel_y: f32,
) -> f32 {
    let tile_max_f = NB_TILE_MAX as f32;
    let clamped_x = rel_x.clamp(0.0, tile_max_f);
    let clamped_y = rel_y.clamp(0.0, tile_max_f);
    let floor_x = clamped_x.floor();
    let floor_y = clamped_y.floor();
    let fx = clamped_x - floor_x;
    let fy = clamped_y - floor_y;

    let x0 = (floor_x as usize).min(NB_TILE_MAX as usize);
    let y0 = (floor_y as usize).min(NB_TILE_MAX as usize);
    let x1 = (x0 + 1).min(NB_TILE_MAX as usize);
    let y1 = (y0 + 1).min(NB_TILE_MAX as usize);

    let row0 = y0 * NB_TILE_SIDE;
    let row1 = y1 * NB_TILE_SIDE;
    let p00 = tile[row0 + x0][lane];
    let p10 = tile[row0 + x1][lane];
    let p01 = tile[row1 + x0][lane];
    let p11 = tile[row1 + x1][lane];

    let top = (p10 - p00).mul_add(fx, p00);
    let bottom = (p11 - p01).mul_add(fx, p01);

    (bottom - top).mul_add(fy, top)
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors shader sample_catmull_rom_plane arguments"
)]
pub(super) fn sample_catmull_rom_plane(
    plane: &[f32],
    plane_base: usize,
    width: u32,
    height: u32,
    channels: usize,
    lane: usize,
    coord_x: f32,
    coord_y: f32,
) -> f32 {
    let w_usize = width as usize;
    sample_catmull_rom_grid(width as i32 - 1, height as i32 - 1, coord_x, coord_y, |x, y| {
        plane[plane_base + (y * w_usize + x) * channels + lane]
    })
}

fn compute_block_mse_cpu(
    nb_tile: &[[f32; 2]; NB_TILE_SIDE * NB_TILE_SIDE],
    in_frame: &[bool; 64],
    t_raw: &[[f32; 2]; 64],
    channels: usize,
    inv_valid: f32,
    dx_rel: f32,
    dy_rel: f32,
) -> f32 {
    let mut sq0 = [0.0_f32; 64];
    let mut sq1 = [0.0_f32; 64];

    for tid in 0..64 {
        if !in_frame[tid] {
            continue;
        }

        let u = (tid & 7) as f32;
        let v = (tid >> 3) as f32;
        let rel_x = (u + 3.0) + dx_rel;
        let rel_y = (v + 3.0) + dy_rel;

        let s0 = sample_catmull_rom_tile(nb_tile, 0, rel_x, rel_y);
        let d0 = s0 - t_raw[tid][0];
        sq0[tid] = d0 * d0;

        if channels > 1 {
            let s1 = sample_catmull_rom_tile(nb_tile, 1, rel_x, rel_y);
            let d1 = s1 - t_raw[tid][1];
            sq1[tid] = d1 * d1;
        }
    }

    let mse0 = reduce_sum_64(sq0) * inv_valid;
    if channels > 1 {
        let mse1 = reduce_sum_64(sq1) * inv_valid;
        mse0.max(mse1)
    } else {
        mse0
    }
}

/// CPU reference implementation of Pass 1 (`nl4d_stabilise_weights`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors launch_stabilise_weights geometry, parameters, and slice inputs"
)]
pub(super) fn cpu_stabilise_weights(
    geom: &StabiliseGeometry,
    preset: StabilisePreset,
    smoothing: StabilizeSmoothing,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
) -> CpuWeightsOutput {
    let neighbours = geom.neighbours as usize;
    let mv_stride = geom.mv_stride as usize;
    let conf_stride = geom.conf_stride as usize;
    let mut refined_mv = vec![0.0_f32; neighbours * mv_stride];
    let mut block_weights = vec![0.0_f32; neighbours * conf_stride];

    if neighbours == 0 {
        return CpuWeightsOutput {
            refined_mv,
            block_weights,
        };
    }

    let has_active = neighbour_slots[..neighbours].iter().any(|&slot| slot != u32::MAX);
    if !has_active {
        return CpuWeightsOutput {
            refined_mv,
            block_weights,
        };
    }

    let resolved = preset.resolve(smoothing);
    let channels = geom.channels as usize;
    let width = geom.width;
    let height = geom.height;
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let frame_elems = (width * height * geom.channels) as usize;
    let centre_base = centre_slot as usize * frame_elems;
    let th_sq = resolved.th_mad * resolved.th_mad;

    for by in 0..geom.blocks_y {
        for bx in 0..geom.blocks_x {
            let block_idx = (by * geom.blocks_x + bx) as usize;
            let origin_x = (bx * STEP) as i32 - HALF_MARGIN;
            let origin_y = (by * STEP) as i32 - HALF_MARGIN;

            let mut centre_tile = [[0.0_f32; 2]; CENTRE_TILE_SIDE * CENTRE_TILE_SIDE];
            for ty in 0..CENTRE_TILE_SIDE {
                for tx in 0..CENTRE_TILE_SIDE {
                    let sx = (origin_x - 1 + tx as i32).clamp(0, max_x) as usize;
                    let sy = (origin_y - 1 + ty as i32).clamp(0, max_y) as usize;
                    let pixel = centre_base + (sy * width as usize + sx) * channels;
                    centre_tile[ty * CENTRE_TILE_SIDE + tx][..channels]
                        .copy_from_slice(&frames[pixel..pixel + channels]);
                }
            }

            let mut in_frame = [false; 64];
            let mut valid_buf = [0.0_f32; 64];
            let mut t_raw = [[0.0_f32; 2]; 64];
            let mut gx = [[0.0_f32; 2]; 64];
            let mut gy = [[0.0_f32; 2]; 64];
            let mut t0_buf = [0.0_f32; 64];
            let mut t1_buf = [0.0_f32; 64];

            for v in 0..BLOCK {
                for u in 0..BLOCK {
                    let tid = (v * BLOCK + u) as usize;
                    let px = origin_x + u as i32;
                    let py = origin_y + v as i32;
                    let inside = px >= 0 && px < width as i32 && py >= 0 && py < height as i32;
                    in_frame[tid] = inside;
                    valid_buf[tid] = if inside { 1.0 } else { 0.0 };

                    let tx = (u + 1) as usize;
                    let ty = (v + 1) as usize;
                    let row = ty * CENTRE_TILE_SIDE;

                    for lane in 0..channels {
                        let center = centre_tile[row + tx][lane];
                        t_raw[tid][lane] = center;
                        if inside {
                            let left = centre_tile[row + tx - 1][lane];
                            let right = centre_tile[row + tx + 1][lane];
                            let up = centre_tile[row - CENTRE_TILE_SIDE + tx][lane];
                            let down = centre_tile[row + CENTRE_TILE_SIDE + tx][lane];
                            gx[tid][lane] = 0.5 * (right - left);
                            gy[tid][lane] = 0.5 * (down - up);
                        }
                    }

                    if inside {
                        t0_buf[tid] = t_raw[tid][0];
                        t1_buf[tid] = t_raw[tid][1];
                    }
                }
            }

            let inv_valid = 1.0 / reduce_sum_64(valid_buf);
            let mean_t = [
                reduce_sum_64(t0_buf) * inv_valid,
                reduce_sum_64(t1_buf) * inv_valid,
            ];

            let mut t_demean = [[0.0_f32; 2]; 64];
            let mut h00_buf = [0.0_f32; 64];
            let mut h01_buf = [0.0_f32; 64];
            let mut h11_buf = [0.0_f32; 64];

            for tid in 0..64 {
                for lane in 0..channels {
                    if in_frame[tid] {
                        t_demean[tid][lane] = t_raw[tid][lane] - mean_t[lane];
                    }
                    let gx_l = gx[tid][lane];
                    let gy_l = gy[tid][lane];
                    h00_buf[tid] += gx_l * gx_l;
                    h01_buf[tid] += gx_l * gy_l;
                    h11_buf[tid] += gy_l * gy_l;
                }
            }

            let h00 = reduce_sum_64(h00_buf);
            let h01 = reduce_sum_64(h01_buf);
            let h11 = reduce_sum_64(h11_buf);
            let trace = h00 + h11;
            let diff = h00 - h11;
            let disc = diff.mul_add(diff, 4.0 * h01 * h01).sqrt();
            let l_max = 0.5 * (trace + disc);
            let l_min = 0.5 * (trace - disc);
            let is_1d = l_min < IC_ANISO_RATIO * l_max;
            let (eig_x, eig_y) = principal_eigenvector_2x2(h00, h01, h11, l_max);
            let ch_f = geom.channels as f32;
            let reg = ch_f * IC_LAMBDA_BASE_PER_CH + IC_BETA * trace;
            let min_eigen = ch_f * IC_MIN_EIGEN_PER_CH;

            let cell_x0 = (bx * STEP) as f32;
            let cell_x1 = (bx * STEP + (STEP - 1)).min(width - 1) as f32;
            let center_x = 0.5 * (cell_x0 + cell_x1);

            let cell_y0 = (by * STEP) as f32;
            let cell_y1 = (by * STEP + (STEP - 1)).min(height - 1) as f32;
            let center_y = 0.5 * (cell_y0 + cell_y1);

            let mut raw_w_buf = vec![0.0_f32; neighbours];
            let mut total_n = 0.0_f32;

            for nb_k in 0..neighbours {
                let slot = neighbour_slots[nb_k];
                let mv_in = nb_k * mv_stride + block_idx * 2;
                if slot == u32::MAX {
                    refined_mv[mv_in] = 0.0;
                    refined_mv[mv_in + 1] = 0.0;
                    raw_w_buf[nb_k] = 0.0;
                    continue;
                }

                let vx0 = subpixel_mv[mv_in];
                let vy0 = subpixel_mv[mv_in + 1];
                let conf = confidence[nb_k * conf_stride + block_idx];
                let seed_valid = (conf > CONF_HARD_OCCLUSION)
                    && is_center_in_bounds(center_x, center_y, vx0, vy0, width, height);

                if !seed_valid {
                    refined_mv[mv_in] = 0.0;
                    refined_mv[mv_in + 1] = 0.0;
                    raw_w_buf[nb_k] = 0.0;
                    continue;
                }

                let ivx = vx0.floor() as i32;
                let ivy = vy0.floor() as i32;
                let plane_base = slot as usize * frame_elems;
                let mut nb_tile = [[0.0_f32; 2]; NB_TILE_SIDE * NB_TILE_SIDE];
                let anchor_x = origin_x + ivx - 3;
                let anchor_y = origin_y + ivy - 3;

                for ty in 0..NB_TILE_SIDE {
                    for tx in 0..NB_TILE_SIDE {
                        let sx = (anchor_x + tx as i32).clamp(0, max_x) as usize;
                        let sy = (anchor_y + ty as i32).clamp(0, max_y) as usize;
                        let pixel = plane_base + (sy * width as usize + sx) * channels;
                        nb_tile[ty * NB_TILE_SIDE + tx][..channels]
                            .copy_from_slice(&frames[pixel..pixel + channels]);
                    }
                }

                let mse_seed = compute_block_mse_cpu(
                    &nb_tile,
                    &in_frame,
                    &t_raw,
                    channels,
                    inv_valid,
                    vx0 - ivx as f32,
                    vy0 - ivy as f32,
                );

                let mut final_vx = vx0;
                let mut final_vy = vy0;
                let mut final_mse = mse_seed;

                if l_max > min_eigen && mse_seed > 0.0 {
                    let mut vx = vx0;
                    let mut vy = vy0;

                    for _ in 0..IC_ITERS {
                        let dx_rel = vx - ivx as f32;
                        let dy_rel = vy - ivy as f32;
                        let mut w_vals = [[0.0_f32; 2]; 64];
                        let mut w0_buf = [0.0_f32; 64];
                        let mut w1_buf = [0.0_f32; 64];

                        for tid in 0..64 {
                            if !in_frame[tid] {
                                continue;
                            }
                            let u = (tid & 7) as f32;
                            let v = (tid >> 3) as f32;
                            let rel_x = (u + 3.0) + dx_rel;
                            let rel_y = (v + 3.0) + dy_rel;
                            for (lane, val) in w_vals[tid].iter_mut().enumerate().take(channels) {
                                *val = sample_bilinear_tile(&nb_tile, lane, rel_x, rel_y);
                            }
                            w0_buf[tid] = w_vals[tid][0];
                            w1_buf[tid] = w_vals[tid][1];
                        }

                        let mean_w = [
                            reduce_sum_64(w0_buf) * inv_valid,
                            reduce_sum_64(w1_buf) * inv_valid,
                        ];

                        let mut bx_buf = [0.0_f32; 64];
                        let mut by_buf = [0.0_f32; 64];
                        for tid in 0..64 {
                            if !in_frame[tid] {
                                continue;
                            }
                            for lane in 0..channels {
                                let res = (w_vals[tid][lane] - mean_w[lane]) - t_demean[tid][lane];
                                bx_buf[tid] = res.mul_add(gx[tid][lane], bx_buf[tid]);
                                by_buf[tid] = res.mul_add(gy[tid][lane], by_buf[tid]);
                            }
                        }

                        let rhs_x = reduce_sum_64(bx_buf);
                        let rhs_y = reduce_sum_64(by_buf);
                        let (dvx, dvy) =
                            solve_ic_step(h00, h01, h11, reg, l_max, is_1d, eig_x, eig_y, rhs_x, rhs_y);
                        vx = (vx + dvx).clamp(vx0 - IC_MAX_SHIFT, vx0 + IC_MAX_SHIFT);
                        vy = (vy + dvy).clamp(vy0 - IC_MAX_SHIFT, vy0 + IC_MAX_SHIFT);
                    }

                    let ref_in_bounds = is_center_in_bounds(center_x, center_y, vx, vy, width, height);
                    let moved = vx != vx0 || vy != vy0;

                    if ref_in_bounds && moved {
                        let mse_ref = compute_block_mse_cpu(
                            &nb_tile,
                            &in_frame,
                            &t_raw,
                            channels,
                            inv_valid,
                            vx - ivx as f32,
                            vy - ivy as f32,
                        );
                        if mse_ref < mse_seed {
                            final_vx = vx;
                            final_vy = vy;
                            final_mse = mse_ref;
                        }
                    }
                }

                let w_sad = if final_mse < th_sq {
                    (th_sq - final_mse) / (th_sq + final_mse)
                } else {
                    0.0
                };
                let w_conf = smoothstep(CONF_HARD_OCCLUSION, resolved.conf_floor, conf);
                let raw_w = w_sad * w_conf;

                refined_mv[mv_in] = final_vx;
                refined_mv[mv_in + 1] = final_vy;
                raw_w_buf[nb_k] = raw_w;
                total_n += raw_w;
            }

            let cap_denom = (1.0 - resolved.max_blend).max(1.0e-6);
            let cap = resolved.max_blend / cap_denom;
            let scale = if total_n > cap { cap / total_n } else { 1.0 };
            let norm = if total_n > 0.0 {
                scale / (1.0 + total_n * scale)
            } else {
                0.0
            };

            for (nb_k, &raw_w) in raw_w_buf.iter().enumerate() {
                block_weights[nb_k * conf_stride + block_idx] = raw_w * norm;
            }
        }
    }

    CpuWeightsOutput {
        refined_mv,
        block_weights,
    }
}

/// CPU reference implementation of Pass 2 (`nl4d_stabilise_blend`).
pub(super) fn cpu_stabilise_blend(
    geom: &StabiliseGeometry,
    centre_slot: u32,
    frames: &[f32],
    refined_mv: &[f32],
    block_weights: &[f32],
    neighbour_slots: &[u32],
) -> Vec<f32> {
    let channels = geom.channels as usize;
    let width = geom.width;
    let height = geom.height;
    let frame_elems = (width * height * geom.channels) as usize;
    let centre_base = centre_slot as usize * frame_elems;
    let mut output = frames[centre_base..centre_base + frame_elems].to_vec();

    let neighbours = geom.neighbours as usize;
    if neighbours == 0 {
        return output;
    }

    let has_active = neighbour_slots[..neighbours].iter().any(|&slot| slot != u32::MAX);
    if !has_active {
        return output;
    }

    let mv_stride = geom.mv_stride as usize;
    let conf_stride = geom.conf_stride as usize;

    for py in 0..height {
        let by_hi = ((py + HALF_MARGIN as u32) >> 2) as i32;
        let by_lo = by_hi - 1;

        for px in 0..width {
            let bx_hi = ((px + HALF_MARGIN as u32) >> 2) as i32;
            let bx_lo = bx_hi - 1;
            let out_pixel = (py * width + px) as usize * channels;
            let mut current_val = [0.0_f32; 2];
            for lane in 0..channels {
                current_val[lane] = frames[centre_base + out_pixel + lane];
            }

            let mut delta_acc = [0.0_f32; 2];
            let mut win_sum = 0.0_f32;
            let mut total_weight = 0.0_f32;

            for dy in 0..2 {
                let by_i = by_lo + dy;
                if by_i < 0 || by_i >= geom.blocks_y as i32 {
                    continue;
                }
                let by = by_i as u32;
                let v = (py as i32 - (by as i32 * STEP as i32 - HALF_MARGIN)) as usize;
                let wy = RAISED_SINE_8[v];

                for dx in 0..2 {
                    let bx_i = bx_lo + dx;
                    if bx_i < 0 || bx_i >= geom.blocks_x as i32 {
                        continue;
                    }
                    let bx = bx_i as u32;
                    let u = (px as i32 - (bx as i32 * STEP as i32 - HALF_MARGIN)) as usize;
                    let spatial_w = RAISED_SINE_8[u] * wy;
                    win_sum += spatial_w;

                    let block_idx = (by * geom.blocks_x + bx) as usize;
                    for (nb_k, &slot) in neighbour_slots[..neighbours].iter().enumerate() {
                        if slot == u32::MAX {
                            continue;
                        }

                        let weight = block_weights[nb_k * conf_stride + block_idx];
                        if weight <= 0.0 {
                            continue;
                        }

                        let mv_idx = nb_k * mv_stride + block_idx * 2;
                        let sx = px as f32 + refined_mv[mv_idx];
                        let sy = py as f32 + refined_mv[mv_idx + 1];
                        let plane_base = slot as usize * frame_elems;
                        let sw = spatial_w * weight;
                        total_weight += sw;

                        for lane in 0..channels {
                            let nb_sample = sample_catmull_rom_plane(
                                frames, plane_base, width, height, channels, lane, sx, sy,
                            );
                            delta_acc[lane] = sw.mul_add(nb_sample - current_val[lane], delta_acc[lane]);
                        }
                    }
                }
            }

            let inv_win = 1.0 / win_sum;
            for lane in 0..channels {
                output[out_pixel + lane] = if total_weight > 0.0 {
                    delta_acc[lane].mul_add(inv_win, current_val[lane])
                } else {
                    current_val[lane]
                };
            }
        }
    }

    output
}

/// CPU reference implementation of both MDegrain passes (`weights` + `blend`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors launch_stabilise geometry, parameters, and slice inputs"
)]
pub(super) fn cpu_stabilise(
    geom: &StabiliseGeometry,
    preset: StabilisePreset,
    smoothing: StabilizeSmoothing,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
) -> (CpuWeightsOutput, Vec<f32>) {
    let weights = cpu_stabilise_weights(
        geom,
        preset,
        smoothing,
        centre_slot,
        frames,
        subpixel_mv,
        confidence,
        neighbour_slots,
    );
    let output = cpu_stabilise_blend(
        geom,
        centre_slot,
        frames,
        &weights.refined_mv,
        &weights.block_weights,
        neighbour_slots,
    );

    (weights, output)
}

/// Uploads inputs, runs both GPU MDegrain passes, and reads back `refined_mv`, `block_weights`, and `output`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors launch_stabilise inputs for GPU test execution"
)]
pub(super) fn run_stabilise_gpu(
    client: &GpuClient,
    geom: &StabiliseGeometry,
    preset: StabilisePreset,
    smoothing: StabilizeSmoothing,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
) -> GpuStabiliseOutput {
    let frame_elems = (geom.width * geom.height * geom.channels) as usize;
    let mv_len = (geom.neighbours * geom.mv_stride).max(1) as usize;
    let conf_len = (geom.neighbours * geom.conf_stride).max(1) as usize;

    let frames_buf = client.upload(frames).expect("upload frames");
    let mv_upload = if subpixel_mv.is_empty() {
        &[0.0_f32][..]
    } else {
        subpixel_mv
    };
    let conf_upload = if confidence.is_empty() {
        &[0.0_f32][..]
    } else {
        confidence
    };
    let slots_upload = if neighbour_slots.is_empty() {
        &[u32::MAX][..]
    } else {
        neighbour_slots
    };

    let mv_buf = client.upload(mv_upload).expect("upload subpixel_mv");
    let conf_buf = client.upload(conf_upload).expect("upload confidence");
    let slots_buf = client.upload(slots_upload).expect("upload neighbour_slots");
    let refined_mv_buf = client.alloc((mv_len * 4) as u64).expect("alloc refined_mv");
    let block_weights_buf = client.alloc((conf_len * 4) as u64).expect("alloc block_weights");
    let output_buf = client.alloc((frame_elems * 4) as u64).expect("alloc output");

    launch_stabilise(
        client,
        geom,
        preset,
        smoothing,
        centre_slot,
        StabiliseBindings {
            frames: frames_buf.whole(),
            subpixel_mv: mv_buf.whole(),
            confidence: conf_buf.whole(),
            neighbour_slots: slots_buf.whole(),
            refined_mv: refined_mv_buf.whole(),
            block_weights: block_weights_buf.whole(),
            output: output_buf.whole(),
        },
    )
    .expect("launch_stabilise");

    let refined_mv = if geom.neighbours == 0 {
        Vec::new()
    } else {
        client.read(&refined_mv_buf).expect("read refined_mv")
    };
    let block_weights = if geom.neighbours == 0 {
        Vec::new()
    } else {
        client.read(&block_weights_buf).expect("read block_weights")
    };
    let output = client.read(&output_buf).expect("read output");

    GpuStabiliseOutput {
        refined_mv,
        block_weights,
        output,
    }
}

/// Asserts that GPU `refined_mv`, `block_weights`, and `output` all match the CPU reference within `tol`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors launch_stabilise inputs plus parity tolerance"
)]
pub(super) fn assert_stabilise_gpu_cpu_parity(
    client: &GpuClient,
    geom: &StabiliseGeometry,
    preset: StabilisePreset,
    smoothing: StabilizeSmoothing,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    tol: f32,
) {
    let (cpu_weights, cpu_out) = cpu_stabilise(
        geom,
        preset,
        smoothing,
        centre_slot,
        frames,
        subpixel_mv,
        confidence,
        neighbour_slots,
    );
    let gpu = run_stabilise_gpu(
        client,
        geom,
        preset,
        smoothing,
        centre_slot,
        frames,
        subpixel_mv,
        confidence,
        neighbour_slots,
    );

    assert_eq!(
        gpu.refined_mv.len(),
        cpu_weights.refined_mv.len(),
        "refined_mv length"
    );
    let max_mv_diff = gpu
        .refined_mv
        .iter()
        .zip(cpu_weights.refined_mv.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_mv_diff < tol,
        "refined_mv GPU-vs-CPU parity exceeded {tol}: max_abs_diff={max_mv_diff}"
    );

    assert_eq!(
        gpu.block_weights.len(),
        cpu_weights.block_weights.len(),
        "block_weights length"
    );
    let max_w_diff = gpu
        .block_weights
        .iter()
        .zip(cpu_weights.block_weights.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_w_diff < tol,
        "block_weights GPU-vs-CPU parity exceeded {tol}: max_abs_diff={max_w_diff}"
    );

    assert_eq!(gpu.output.len(), cpu_out.len(), "output length");
    let max_out_diff = gpu
        .output
        .iter()
        .zip(cpu_out.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_out_diff < tol,
        "output GPU-vs-CPU parity exceeded {tol}: max_abs_diff={max_out_diff}"
    );
}

/// Builds a tightly packed [StabiliseGeometry] for unit tests.
pub(super) fn make_geom(width: u32, height: u32, channels: u32, radius: u32) -> StabiliseGeometry {
    let blocks_x = width.div_ceil(STEP).max(1);
    let blocks_y = height.div_ceil(STEP).max(1);
    let blocks = blocks_x * blocks_y;
    let neighbours = 2 * radius;
    let ring_frames = 2 * radius + 1;

    StabiliseGeometry {
        width,
        height,
        channels,
        blocks_x,
        blocks_y,
        neighbours,
        mv_stride: blocks * 2,
        conf_stride: blocks,
        ring_frames,
    }
}

/// Generates a deterministic multi-frame textured synthetic ring in `0.0..=1.0`.
pub(super) fn synthetic_ring(width: u32, height: u32, channels: u32, ring_frames: u32) -> Vec<f32> {
    let frame_elems = (width * height * channels) as usize;
    let mut ring = vec![0.0_f32; ring_frames as usize * frame_elems];

    for slot in 0..ring_frames {
        let base = slot as usize * frame_elems;
        let phase = slot as f32 * 0.17;
        for py in 0..height {
            for px in 0..width {
                let x = px as f32;
                let y = py as f32;
                let pixel = base + ((py * width + px) * channels) as usize;
                let wave0 = 0.50
                    + 0.18 * (x * 0.23 + phase).sin() * (y * 0.19 - phase * 0.5).cos()
                    + 0.04 * ((px ^ py) as f32 * 0.11).sin();
                ring[pixel] = wave0.clamp(0.05, 0.95);
                if channels > 1 {
                    let wave1 = 0.50 + 0.14 * (x * 0.17 - phase * 0.7).cos() * (y * 0.27 + phase).sin()
                        - 0.03 * ((px + 3 * py) as f32 * 0.07).cos();
                    ring[pixel + 1] = wave1.clamp(0.05, 0.95);
                }
            }
        }
    }

    ring
}
