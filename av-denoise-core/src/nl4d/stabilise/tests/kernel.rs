use crate::engine::align::StorageAlign;
use crate::gpu::WORD_BYTES;
use crate::motion::flow::constants::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::stabilise::kernels::{StabiliseIirBindings, StabiliseIirGeometry, launch_stabilise_iir};
use crate::nl4d::stabilise::{StabiliseIirPreset, StabilizeStrength};
use crate::testing::test_gpu_client;

const IIR_TILE: u32 = 16;
const MV_DISCONTINUITY_THRESH: f32 = 0.5;
const FRAC_FAST_PATH: f32 = 0.05;
const FRAC_DAMP_HI: f32 = 0.25;
const SIGMA_FLOOR: f32 = 1.0 / 255.0;
const GAMMA_CLIP: f32 = 1.15;
const SIGMA_TEX_LO: f32 = 2.0 / 255.0;
const SIGMA_TEX_HI: f32 = 10.0 / 255.0;
const CONF_FULL_WEIGHT: f32 = 0.95;
const FADE_MIN_PIXELS: u32 = 16;
const FADE_DEADZONE: f32 = 1.0 / 255.0;
const FADE_MAX: f32 = 4.0 / 255.0;
const FADE_DAMP_END: f32 = 8.0 / 255.0;

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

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

fn cpu_sample_bilinear(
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
    let clamped_x = coord_x.clamp(0.0, max_x);
    let clamped_y = coord_y.clamp(0.0, max_y);
    let floor_x = clamped_x.floor();
    let floor_y = clamped_y.floor();
    let frac_x = clamped_x - floor_x;
    let frac_y = clamped_y - floor_y;
    let x0 = floor_x as u32;
    let y0 = floor_y as u32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let width_usize = width as usize;
    let channels_usize = channels as usize;
    let lane_usize = lane as usize;
    let row0 = y0 as usize * width_usize;
    let row1 = y1 as usize * width_usize;
    let p00 = plane[(row0 + x0 as usize) * channels_usize + lane_usize];
    let p10 = plane[(row0 + x1 as usize) * channels_usize + lane_usize];
    let p01 = plane[(row1 + x0 as usize) * channels_usize + lane_usize];
    let p11 = plane[(row1 + x1 as usize) * channels_usize + lane_usize];

    let top = (p10 - p00).mul_add(frac_x, p00);
    let bottom = (p11 - p01).mul_add(frac_x, p01);
    (bottom - top).mul_add(frac_y, top)
}

fn cpu_sample_catmull_rom(
    plane: &[f32],
    width: u32,
    height: u32,
    channels: u32,
    lane: u32,
    coord_x: f32,
    coord_y: f32,
) -> f32 {
    let base_x = coord_x.floor();
    let base_y = coord_y.floor();
    let frac_x = coord_x - base_x;
    let frac_y = coord_y - base_y;

    let (w0_x, w12_x, w3_x, off12_x) = catmull_rom_axis(frac_x);
    let (w0_y, w12_y, w3_y, off12_y) = catmull_rom_axis(frac_y);

    let wt0 = w12_x * w0_y;
    let wt1 = w0_x * w12_y;
    let wt2 = w12_x * w12_y;
    let wt3 = w3_x * w12_y;
    let wt4 = w12_x * w3_y;

    let tap0 = cpu_sample_bilinear(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y - 1.0,
    );
    let tap1 = cpu_sample_bilinear(
        plane,
        width,
        height,
        channels,
        lane,
        base_x - 1.0,
        base_y + off12_y,
    );
    let tap2 = cpu_sample_bilinear(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y + off12_y,
    );
    let tap3 = cpu_sample_bilinear(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + 2.0,
        base_y + off12_y,
    );
    let tap4 = cpu_sample_bilinear(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y + 2.0,
    );

    let weight_sum = wt0 + wt1 + wt2 + wt3 + wt4;
    let weighted = wt0 * tap0 + wt1 * tap1 + wt2 * tap2 + wt3 * tap3 + wt4 * tap4;
    let bicubic = weighted / weight_sum;

    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let x0 = base_x.clamp(0.0, max_x) as u32;
    let x1 = (base_x + 1.0).clamp(0.0, max_x) as u32;
    let y0 = base_y.clamp(0.0, max_y) as u32;
    let y1 = (base_y + 1.0).clamp(0.0, max_y) as u32;

    let width_usize = width as usize;
    let channels_usize = channels as usize;
    let lane_usize = lane as usize;
    let p00 = plane[(y0 as usize * width_usize + x0 as usize) * channels_usize + lane_usize];
    let p10 = plane[(y0 as usize * width_usize + x1 as usize) * channels_usize + lane_usize];
    let p01 = plane[(y1 as usize * width_usize + x0 as usize) * channels_usize + lane_usize];
    let p11 = plane[(y1 as usize * width_usize + x1 as usize) * channels_usize + lane_usize];

    let lo = p00.min(p10).min(p01.min(p11));
    let hi = p00.max(p10).max(p01.max(p11));
    bicubic.clamp(lo, hi).clamp(0.0, 1.0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "CPU reference mirrors the shader inputs directly"
)]
pub(super) fn cpu_stabilise_iir(
    geom: &StabiliseIirGeometry,
    preset: StabiliseIirPreset,
    has_history: bool,
    denoised: &[f32],
    history: &[f32],
    backward_flow: &[f32],
    confidence: &[f32],
    pair_flags: u32,
) -> Vec<f32> {
    let total_elems = (geom.width * geom.height * geom.channels) as usize;
    if !has_history || (pair_flags & PAIR_FLAG_CUT) != 0 {
        return denoised[..total_elems].to_vec();
    }

    let is_repeat = (pair_flags & PAIR_FLAG_REPEAT) != 0;
    let groups_x = geom.width.div_ceil(IIR_TILE);
    let groups_y = geom.height.div_ceil(IIR_TILE);
    let mut output = vec![0.0_f32; total_elems];

    let width_i32 = geom.width as i32;
    let height_i32 = geom.height as i32;
    let channels_usize = geom.channels as usize;

    for wg_y in 0..groups_y {
        for wg_x in 0..groups_x {
            let mut h_raw_tile = [[0.0_f32; 2]; (IIR_TILE * IIR_TILE) as usize];
            let mut mean_tile = [[0.0_f32; 2]; (IIR_TILE * IIR_TILE) as usize];
            let mut sigma_tile = [[0.0_f32; 2]; (IIR_TILE * IIR_TILE) as usize];
            let mut conf_tile = [0.0_f32; (IIR_TILE * IIR_TILE) as usize];
            let mut f_frac_tile = [0.0_f32; (IIR_TILE * IIR_TILE) as usize];
            let mut in_bounds_tile = [false; (IIR_TILE * IIR_TILE) as usize];

            let mut fade_diff_sum = [0.0_f32; 2];
            let mut fade_count = 0_u32;

            for ly in 0..IIR_TILE {
                for lx in 0..IIR_TILE {
                    let px = wg_x * IIR_TILE + lx;
                    let py = wg_y * IIR_TILE + ly;
                    if px >= geom.width || py >= geom.height {
                        continue;
                    }

                    let tid = (ly * IIR_TILE + lx) as usize;
                    let (mv_x, mv_y, conf) = if is_repeat {
                        (0.0_f32, 0.0_f32, 1.0_f32)
                    } else {
                        let gx = ((px as f32 - 1.5) * 0.25).clamp(0.0, (geom.blocks_x - 1) as f32);
                        let gy = ((py as f32 - 1.5) * 0.25).clamp(0.0, (geom.blocks_y - 1) as f32);
                        let bx0 = gx.floor() as u32;
                        let by0 = gy.floor() as u32;
                        let bx1 = (bx0 + 1).min(geom.blocks_x - 1);
                        let by1 = (by0 + 1).min(geom.blocks_y - 1);
                        let wx = gx - bx0 as f32;
                        let wy = gy - by0 as f32;

                        let idx00 = (by0 * geom.blocks_x + bx0) as usize;
                        let idx10 = (by0 * geom.blocks_x + bx1) as usize;
                        let idx01 = (by1 * geom.blocks_x + bx0) as usize;
                        let idx11 = (by1 * geom.blocks_x + bx1) as usize;

                        let vx00 = backward_flow[idx00 * 2];
                        let vy00 = backward_flow[idx00 * 2 + 1];
                        let vx10 = backward_flow[idx10 * 2];
                        let vy10 = backward_flow[idx10 * 2 + 1];
                        let vx01 = backward_flow[idx01 * 2];
                        let vy01 = backward_flow[idx01 * 2 + 1];
                        let vx11 = backward_flow[idx11 * 2];
                        let vy11 = backward_flow[idx11 * 2 + 1];

                        let span_x = vx00.max(vx10).max(vx01.max(vx11)) - vx00.min(vx10).min(vx01.min(vx11));
                        let span_y = vy00.max(vy10).max(vy01.max(vy11)) - vy00.min(vy10).min(vy01.min(vy11));

                        if span_x > MV_DISCONTINUITY_THRESH || span_y > MV_DISCONTINUITY_THRESH {
                            let nbx = (px >> 2).min(geom.blocks_x - 1);
                            let nby = (py >> 2).min(geom.blocks_y - 1);
                            let nb_idx = (nby * geom.blocks_x + nbx) as usize;
                            (
                                backward_flow[nb_idx * 2],
                                backward_flow[nb_idx * 2 + 1],
                                confidence[nb_idx],
                            )
                        } else {
                            let top_x = (vx10 - vx00).mul_add(wx, vx00);
                            let bot_x = (vx11 - vx01).mul_add(wx, vx01);
                            let mv_x = (bot_x - top_x).mul_add(wy, top_x);
                            let top_y = (vy10 - vy00).mul_add(wx, vy00);
                            let bot_y = (vy11 - vy01).mul_add(wx, vy01);
                            let mv_y = (bot_y - top_y).mul_add(wy, top_y);
                            let c_min = confidence[idx00]
                                .min(confidence[idx10])
                                .min(confidence[idx01].min(confidence[idx11]));
                            (mv_x, mv_y, c_min)
                        }
                    };

                    let sx = px as f32 + mv_x;
                    let sy = py as f32 + mv_y;
                    let in_bounds_warp = sx >= -0.5
                        && sx <= (geom.width - 1) as f32 + 0.5
                        && sy >= -0.5
                        && sy <= (geom.height - 1) as f32 + 0.5;
                    let rx = sx.round();
                    let ry = sy.round();
                    let frac_x = (sx - rx).abs();
                    let frac_y = (sy - ry).abs();
                    let f_frac = frac_x.max(frac_y);

                    conf_tile[tid] = conf;
                    f_frac_tile[tid] = f_frac;
                    in_bounds_tile[tid] = in_bounds_warp;

                    for lane in 0..geom.channels {
                        let lane_usize = lane as usize;
                        let warped = if frac_x < FRAC_FAST_PATH && frac_y < FRAC_FAST_PATH {
                            let ix = rx.clamp(0.0, (geom.width - 1) as f32) as u32;
                            let iy = ry.clamp(0.0, (geom.height - 1) as f32) as u32;
                            history[(iy * geom.width + ix) as usize * channels_usize + lane_usize]
                        } else {
                            cpu_sample_catmull_rom(
                                history,
                                geom.width,
                                geom.height,
                                geom.channels,
                                lane,
                                sx,
                                sy,
                            )
                        };
                        h_raw_tile[tid][lane_usize] = warped;

                        let mut sum = 0.0_f32;
                        for dy in -1..=1_i32 {
                            let ny = (py as i32 + dy).clamp(0, height_i32 - 1) as u32;
                            for dx in -1..=1_i32 {
                                let nx = (px as i32 + dx).clamp(0, width_i32 - 1) as u32;
                                sum +=
                                    denoised[(ny * geom.width + nx) as usize * channels_usize + lane_usize];
                            }
                        }
                        let mean = sum / 9.0;
                        let mut var_sum = 0.0_f32;
                        for dy in -1..=1_i32 {
                            let ny = (py as i32 + dy).clamp(0, height_i32 - 1) as u32;
                            for dx in -1..=1_i32 {
                                let nx = (px as i32 + dx).clamp(0, width_i32 - 1) as u32;
                                let diff = denoised
                                    [(ny * geom.width + nx) as usize * channels_usize + lane_usize]
                                    - mean;
                                var_sum += diff * diff;
                            }
                        }
                        mean_tile[tid][lane_usize] = mean;
                        sigma_tile[tid][lane_usize] = (var_sum / 9.0).max(0.0).sqrt();
                    }

                    if in_bounds_warp && conf >= preset.conf_floor {
                        fade_count += 1;
                        let center_idx = (py * geom.width + px) as usize * channels_usize;
                        for lane in 0..channels_usize {
                            fade_diff_sum[lane] += denoised[center_idx + lane] - h_raw_tile[tid][lane];
                        }
                    }
                }
            }

            let mut fade_shift = [0.0_f32; 2];
            let mut w_fade = 1.0_f32;
            for lane in 0..channels_usize {
                let delta_mu = if fade_count >= FADE_MIN_PIXELS {
                    fade_diff_sum[lane] / fade_count as f32
                } else {
                    0.0
                };
                let abs_delta = delta_mu.abs();
                if abs_delta < FADE_MAX {
                    let excess = (abs_delta - FADE_DEADZONE).max(0.0);
                    fade_shift[lane] = if delta_mu >= 0.0 { excess } else { -excess };
                } else {
                    let w_fade_lane =
                        ((FADE_DAMP_END - abs_delta) / (FADE_DAMP_END - FADE_MAX)).clamp(0.0, 1.0);
                    w_fade = w_fade.min(w_fade_lane);
                }
            }

            for ly in 0..IIR_TILE {
                for lx in 0..IIR_TILE {
                    let px = wg_x * IIR_TILE + lx;
                    let py = wg_y * IIR_TILE + ly;
                    if px >= geom.width || py >= geom.height {
                        continue;
                    }

                    let tid = (ly * IIR_TILE + lx) as usize;
                    let pixel_idx = (py * geom.width + px) as usize * channels_usize;
                    let mut h_clamped = [0.0_f32; 2];
                    let mut d_eff = 0.0_f32;
                    let mut sigma_max = 0.0_f32;

                    for lane in 0..channels_usize {
                        let current = denoised[pixel_idx + lane];
                        let h_shifted = (h_raw_tile[tid][lane] + fade_shift[lane]).clamp(0.0, 1.0);
                        d_eff = d_eff.max((h_shifted - current).abs());

                        let sigma_eff = sigma_tile[tid][lane].max(SIGMA_FLOOR);
                        sigma_max = sigma_max.max(sigma_tile[tid][lane]);
                        let lo = mean_tile[tid][lane] - GAMMA_CLIP * sigma_eff;
                        let hi = mean_tile[tid][lane] + GAMMA_CLIP * sigma_eff;
                        h_clamped[lane] = h_shifted.clamp(lo, hi);
                    }

                    let w_pixel = if d_eff < preset.tau_pix {
                        let tau_sq = preset.tau_pix * preset.tau_pix;
                        let diff_sq = d_eff * d_eff;
                        (tau_sq - diff_sq) / (tau_sq + diff_sq).max(f32::MIN_POSITIVE)
                    } else {
                        0.0
                    };
                    let conf = conf_tile[tid];
                    let w_conf = if in_bounds_tile[tid] && conf > preset.conf_floor {
                        ((conf - preset.conf_floor) / (CONF_FULL_WEIGHT - preset.conf_floor).max(0.05))
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let frac_factor = smoothstep(FRAC_FAST_PATH, FRAC_DAMP_HI, f_frac_tile[tid]);
                    let tex_factor = smoothstep(SIGMA_TEX_LO, SIGMA_TEX_HI, sigma_max);
                    let w_detail = 1.0 - (1.0 - preset.detail_min_weight) * frac_factor * tex_factor;
                    let alpha = preset.alpha_max * w_conf * w_pixel * w_detail * w_fade;

                    for lane in 0..channels_usize {
                        let current = denoised[pixel_idx + lane];
                        output[pixel_idx + lane] = if alpha > 0.0 {
                            alpha.mul_add(h_clamped[lane] - current, current)
                        } else {
                            current
                        };
                    }
                }
            }
        }
    }

    output
}

pub(super) fn synthetic_frame(width: u32, height: u32, channels: u32, phase: f32, delta: f32) -> Vec<f32> {
    let mut frame = Vec::with_capacity((width * height * channels) as usize);
    for row in 0..height {
        for col in 0..width {
            let fx = col as f32 / width as f32;
            let fy = row as f32 / height as f32;
            for lane in 0..channels {
                let lane_offset = lane as f32 * 0.17;
                let base = 0.5
                    + 0.25 * (fx * std::f32::consts::TAU + phase + lane_offset).sin()
                    + 0.15 * (fy * 3.0 * std::f32::consts::PI - phase * 0.5).cos();
                let jitter = delta * (((col * 17 + row * 31 + lane * 13) % 11) as f32 / 10.0 - 0.5);
                frame.push((base + jitter).clamp(0.0, 1.0));
            }
        }
    }
    frame
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper dispatches the single IIR kernel and reads back output"
)]
fn run_gpu_iir(
    width: u32,
    height: u32,
    channels: u32,
    preset: StabiliseIirPreset,
    has_history: bool,
    denoised: &[f32],
    history: &[f32],
    backward_flow: &[f32],
    confidence: &[f32],
    pair_flags: u32,
) -> Vec<f32> {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(width, height, 0, align);
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    };

    let denoised_gpu = client.upload(denoised).expect("upload denoised");
    let history_gpu = client.upload(history).expect("upload history");
    let flow_gpu = client.upload(backward_flow).expect("upload backward flow");
    let conf_gpu = client.upload(confidence).expect("upload confidence");
    let flags_gpu = client.upload(&[pair_flags]).expect("upload pair flags");
    let out_gpu = client
        .alloc(u64::from(width * height * channels) * WORD_BYTES)
        .expect("alloc output");

    launch_stabilise_iir(
        &client,
        &geom,
        preset,
        has_history,
        StabiliseIirBindings {
            denoised: denoised_gpu.whole(),
            history: history_gpu.whole(),
            backward_flow: flow_gpu.whole(),
            confidence: conf_gpu.whole(),
            pair_flags: flags_gpu.whole(),
            output: out_gpu.whole(),
        },
    )
    .expect("launch_stabilise_iir");

    client.read(&out_gpu).expect("read output")
}

fn assert_iir_parity(width: u32, height: u32, channels: u32) {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(width, height, 0, align);
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    };
    let preset = StabilizeStrength::Medium.iir_preset();

    let denoised = synthetic_frame(width, height, channels, 0.25, 0.004);
    let history = synthetic_frame(width, height, channels, 0.25, -0.004);

    let mut backward_flow = vec![0.0_f32; blocks * 2];
    let mut confidence = vec![0.0_f32; blocks];
    for block_idx in 0..blocks {
        let tweak = ((block_idx % 5) as f32 - 2.0) * 0.125;
        backward_flow[block_idx * 2] = 0.35 + tweak;
        backward_flow[block_idx * 2 + 1] = -0.25 - tweak * 0.5;
        confidence[block_idx] = match block_idx % 4 {
            0 => 0.15,
            1 => 0.45,
            2 => 0.78,
            _ => 0.98,
        };
    }

    let expected = cpu_stabilise_iir(
        &geom,
        preset,
        true,
        &denoised,
        &history,
        &backward_flow,
        &confidence,
        0,
    );
    let actual = run_gpu_iir(
        width,
        height,
        channels,
        preset,
        true,
        &denoised,
        &history,
        &backward_flow,
        &confidence,
        0,
    );

    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(expected_val, actual_val)| (expected_val - actual_val).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "{width}x{height} c={channels} IIR parity max_abs_diff={max_diff}"
    );
}

#[test]
fn luma_and_chroma_iir_parity_64x48() {
    assert_iir_parity(64, 48, 1);
    assert_iir_parity(64, 48, 2);
}

#[test]
fn non_multiple_borders_37x29_and_min_8x8_parity() {
    assert_iir_parity(37, 29, 1);
    assert_iir_parity(37, 29, 2);
    assert_iir_parity(8, 8, 1);
    assert_iir_parity(8, 8, 2);
}

#[test]
fn static_fast_path_preserves_exact_1_tap_copy() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;

    let mut checkerboard = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        for col in 0..width {
            checkerboard.push(if (row + col) % 2 == 0 { 0.2 } else { 0.8 });
        }
    }

    let mut flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        flow[block_idx * 2] = 0.03;
        flow[block_idx * 2 + 1] = -0.02;
    }
    let confidence = vec![1.0_f32; blocks];
    let preset = StabilizeStrength::VeryHigh.iir_preset();

    let output = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &checkerboard,
        &checkerboard,
        &flow,
        &confidence,
        0,
    );

    let max_diff = output
        .iter()
        .zip(checkerboard.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        max_diff, 0.0,
        "1-tap fast path should have zero interpolation blur on identical checkerboard"
    );
}

#[test]
fn catmull_rom_sharpness_beats_bilinear_without_ringing() {
    let width = 32_u32;
    let height = 16_u32;
    let mut history = vec![0.2_f32; (width * height) as usize];
    for row in 0..height {
        for col in 16..width {
            history[(row * width + col) as usize] = 0.8;
        }
    }

    // Half-pixel shifted step edge: compare Catmull-Rom vs bilinear across x = 14..18.
    let mut bilinear_slope = 0.0_f32;
    let mut catmull_slope = 0.0_f32;
    for col in 14..17_u32 {
        let sx0 = col as f32 + 0.5;
        let sx1 = (col + 1) as f32 + 0.5;
        let b0 = cpu_sample_bilinear(&history, width, height, 1, 0, sx0, 8.0);
        let b1 = cpu_sample_bilinear(&history, width, height, 1, 0, sx1, 8.0);
        let c0 = cpu_sample_catmull_rom(&history, width, height, 1, 0, sx0, 8.0);
        let c1 = cpu_sample_catmull_rom(&history, width, height, 1, 0, sx1, 8.0);

        assert!(
            (0.2..=0.8).contains(&c0) && (0.2..=0.8).contains(&c1),
            "Catmull-Rom sample must stay within 2x2 anti-ringing hull [0.2, 0.8], got {c0}, {c1}"
        );
        bilinear_slope = bilinear_slope.max((b1 - b0).abs());
        catmull_slope = catmull_slope.max((c1 - c0).abs());
    }

    // For a sharp step edge at x=16 sampled at x=15.5, Catmull-Rom is >= bilinear and stays within hull.
    // On a 1-px bright line at x=16, Catmull-Rom preserves strictly higher contrast than bilinear.
    let mut line_history = vec![0.2_f32; (width * height) as usize];
    for row in 0..height {
        line_history[(row * width + 16) as usize] = 0.8;
        line_history[(row * width + 17) as usize] = 0.8;
    }
    let bil_center = cpu_sample_bilinear(&line_history, width, height, 1, 0, 15.75, 8.0);
    let cat_center = cpu_sample_catmull_rom(&line_history, width, height, 1, 0, 15.75, 8.0);
    assert!(
        cat_center > bil_center,
        "Catmull-Rom ({cat_center}) should preserve steeper edge contrast than bilinear ({bil_center})"
    );
    assert!(
        (0.2..=0.8).contains(&cat_center),
        "Catmull-Rom ({cat_center}) must stay inside 2x2 hull [0.2, 0.8]"
    );
    assert!(
        catmull_slope >= bilinear_slope - 1e-6,
        "Catmull-Rom slope ({catmull_slope}) should not be softer than bilinear ({bilinear_slope})"
    );
}

#[test]
fn sub_block_single_pixel_detail_is_not_smeared_or_ghosted() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;

    let mut history = vec![0.25_f32; (width * height) as usize];
    let mut denoised = vec![0.25_f32; (width * height) as usize];
    for row in 8..24 {
        history[(row * width + 12) as usize] = 0.85;
        denoised[(row * width + 14) as usize] = 0.85;
    }

    let flow = vec![0.0_f32; blocks * 2];
    let confidence = vec![1.0_f32; blocks];
    let preset = StabilizeStrength::VeryHigh.iir_preset();

    let output = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &denoised,
        &history,
        &flow,
        &confidence,
        0,
    );

    for row in 8..24 {
        let old_idx = (row * width + 12) as usize;
        let new_idx = (row * width + 14) as usize;
        assert_eq!(
            output[old_idx], denoised[old_idx],
            "old strand pixel at row {row} should have zero ghosting"
        );
        assert_eq!(
            output[new_idx], denoised[new_idx],
            "new strand pixel at row {row} should have zero smearing"
        );
    }
}

#[test]
fn motion_discontinuity_snaps_to_nearest_block() {
    let width = 32_u32;
    let height = 16_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    };

    let denoised = synthetic_frame(width, height, 1, 0.1, 0.002);
    let history = synthetic_frame(width, height, 1, 0.1, -0.002);
    let mut flow = vec![0.0_f32; blocks * 2];
    let mut confidence = vec![0.95_f32; blocks];
    let mid_bx = grid.blocks_x / 2;
    for by in 0..grid.blocks_y {
        for bx in 0..grid.blocks_x {
            let idx = (by * grid.blocks_x + bx) as usize;
            if bx >= mid_bx {
                flow[idx * 2] = 4.0;
                confidence[idx] = 0.85;
            }
        }
    }

    let preset = StabilizeStrength::High.iir_preset();
    let expected = cpu_stabilise_iir(&geom, preset, true, &denoised, &history, &flow, &confidence, 0);
    let actual = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &denoised,
        &history,
        &flow,
        &confidence,
        0,
    );

    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(exp, act)| (exp - act).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "motion discontinuity snap parity failed: max_abs_diff={max_diff}"
    );
}

#[test]
fn structure_and_motion_adaptive_alpha_damps_moving_texture_only() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let preset = StabilizeStrength::High.iir_preset();
    let confidence = vec![1.0_f32; blocks];

    // (a) Flat region with fractional MV (0.5, 0.0) and small uniform shift (0.5 / 255.0 < FADE_DEADZONE).
    let flat_denoised = vec![0.5_f32; (width * height) as usize];
    let flat_history = vec![0.5_f32 - 0.5 / 255.0; (width * height) as usize];
    let mut frac_flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        frac_flow[block_idx * 2] = 0.5;
    }
    let flat_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &flat_denoised,
        &flat_history,
        &frac_flow,
        &confidence,
        0,
    );
    let center = (16 * width + 16) as usize;
    let alpha_flat_frac =
        (flat_out[center] - flat_denoised[center]) / (flat_history[center] - flat_denoised[center]);

    // (b) Textured region with integer MV (1.0, 0.0).
    let mut tex_denoised = vec![0.5_f32; (width * height) as usize];
    let mut tex_history = vec![0.5_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let pattern = if (row + col) % 2 == 0 { 0.45 } else { 0.55 };
            tex_denoised[(row * width + col) as usize] = pattern;
            let shifted_col = (col + 1).min(width - 1);
            tex_history[(row * width + shifted_col) as usize] = pattern - 0.5 / 255.0;
        }
    }
    let mut int_flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        int_flow[block_idx * 2] = 1.0;
    }
    let tex_int_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &tex_denoised,
        &tex_history,
        &int_flow,
        &confidence,
        0,
    );
    let alpha_tex_int = (tex_int_out[center] - tex_denoised[center]) / (-0.5 / 255.0);

    // (c) Textured region with fractional MV (0.5, 0.0): build history so warped value is denoised - 0.5/255.
    // Use a smooth high-contrast ramp along y (high sigma_3x3 > 10/255) and constant along x so fractional
    // x warp evaluates identically to denoised - 0.5/255.
    let mut ramp_denoised = vec![0.5_f32; (width * height) as usize];
    let mut ramp_history = vec![0.5_f32; (width * height) as usize];
    for row in 0..height {
        let base = if row % 2 == 0 { 0.40 } else { 0.60 };
        for col in 0..width {
            ramp_denoised[(row * width + col) as usize] = base;
            ramp_history[(row * width + col) as usize] = base - 0.5 / 255.0;
        }
    }
    let tex_frac_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &ramp_denoised,
        &ramp_history,
        &frac_flow,
        &confidence,
        0,
    );
    let alpha_tex_frac = (tex_frac_out[center] - ramp_denoised[center]) / (-0.5 / 255.0);

    let detail_cap = preset.alpha_max * preset.detail_min_weight;
    assert!(
        alpha_flat_frac > detail_cap + 0.2,
        "flat region with fractional MV should keep high alpha, got {alpha_flat_frac}"
    );
    assert!(
        alpha_tex_int > detail_cap + 0.2,
        "textured region with integer MV should keep high alpha, got {alpha_tex_int}"
    );
    assert!(
        alpha_tex_frac <= detail_cap + 1e-4,
        "moving fractional texture alpha ({alpha_tex_frac}) must be damped to <= detail_cap ({detail_cap})"
    );
}

#[test]
fn resets_and_repeat_flags_behave_as_specified() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let preset = StabilizeStrength::High.iir_preset();

    let denoised = synthetic_frame(width, height, 1, 0.3, 0.002);
    let history = synthetic_frame(width, height, 1, 0.3, -0.002);
    let zero_flow = vec![0.0_f32; blocks * 2];
    let high_conf = vec![1.0_f32; blocks];

    // has_history == false -> bit-identical to denoised.
    let no_hist = run_gpu_iir(
        width, height, 1, preset, false, &denoised, &history, &zero_flow, &high_conf, 0,
    );
    assert_eq!(
        no_hist, denoised,
        "has_history=false must copy denoised bit-identically"
    );

    // PAIR_FLAG_CUT -> bit-identical to denoised.
    let cut_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &denoised,
        &history,
        &zero_flow,
        &high_conf,
        PAIR_FLAG_CUT,
    );
    assert_eq!(
        cut_out, denoised,
        "PAIR_FLAG_CUT must copy denoised bit-identically"
    );

    // conf <= conf_floor -> bit-identical to denoised.
    let low_conf = vec![preset.conf_floor; blocks];
    let low_conf_out = run_gpu_iir(
        width, height, 1, preset, true, &denoised, &history, &zero_flow, &low_conf, 0,
    );
    assert_eq!(
        low_conf_out, denoised,
        "conf <= conf_floor must copy denoised bit-identically"
    );

    // Out-of-bounds warp at x=2 (mv_x = -20.0 -> sx = -18.0 < -0.5) -> bit-identical to denoised.
    let mut oob_flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        oob_flow[block_idx * 2] = -20.0;
    }
    let oob_out = run_gpu_iir(
        width, height, 1, preset, true, &denoised, &history, &oob_flow, &high_conf, 0,
    );
    assert_eq!(
        oob_out[(16 * width + 2) as usize],
        denoised[(16 * width + 2) as usize],
        "out-of-bounds warp must reset alpha to 0"
    );

    // PAIR_FLAG_REPEAT with arbitrary nonzero MV and low conf -> exact 1-tap (0, 0) blend.
    let zero_conf = vec![0.0_f32; blocks];
    let repeat_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &denoised,
        &history,
        &oob_flow,
        &zero_conf,
        PAIR_FLAG_REPEAT,
    );
    let expected_repeat = run_gpu_iir(
        width, height, 1, preset, true, &denoised, &history, &zero_flow, &high_conf, 0,
    );
    let max_repeat_diff = repeat_out
        .iter()
        .zip(expected_repeat.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_repeat_diff < 1e-6,
        "PAIR_FLAG_REPEAT must override MV and conf to 1-tap (0, 0) blend, diff={max_repeat_diff}"
    );
}

#[test]
fn fade_compensation_tracks_slow_ramp_and_damps_large_flash() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let preset = StabilizeStrength::High.iir_preset();
    let zero_flow = vec![0.0_f32; blocks * 2];
    let high_conf = vec![1.0_f32; blocks];

    // 2.5 / 255.0 uniform ramp -> compensated h_shifted shifts by 1.5/255, capping lag <= 1.0/255.
    let history = vec![0.4_f32; (width * height) as usize];
    let ramp_denoised = vec![0.4_f32 + 2.5 / 255.0; (width * height) as usize];
    let ramp_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &ramp_denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let ramp_lag = (ramp_denoised[0] - ramp_out[0]).abs();
    assert!(
        ramp_lag <= 1.0 / 255.0 + 1e-6,
        "slow fade lag ({ramp_lag}) must be capped <= FADE_DEADZONE (1/255)"
    );

    // 0.8 / 255.0 uniform flicker (< FADE_DEADZONE) -> fade_shift == 0, fully stabilized.
    let flicker_denoised = vec![0.4_f32 + 0.8 / 255.0; (width * height) as usize];
    let flicker_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &flicker_denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let flicker_pull = flicker_denoised[0] - flicker_out[0];
    assert!(
        flicker_pull > 0.4 * (0.8 / 255.0),
        "small uniform flicker below FADE_DEADZONE should be stabilized, pull={flicker_pull}"
    );

    // 10.0 / 255.0 large exposure jump (>= FADE_DAMP_END) -> w_fade == 0, bit-identical to denoised.
    let flash_denoised = vec![0.4_f32 + 10.0 / 255.0; (width * height) as usize];
    let flash_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        true,
        &flash_denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    assert_eq!(
        flash_out, flash_denoised,
        "large exposure flash >= FADE_DAMP_END must reset w_fade to 0"
    );
}
