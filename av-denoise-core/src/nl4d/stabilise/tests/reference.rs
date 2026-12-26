use crate::motion::flow::constants::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};
use crate::nl4d::stabilise::StabilisePreset;
use crate::nl4d::stabilise::kernels::StabiliseIirGeometry;

const IIR_TILE: u32 = 16;
const MV_DISCONTINUITY_THRESH: f32 = 0.5;
const FRAC_FAST_PATH: f32 = 0.05;
const FRAC_DAMP_HI: f32 = 0.25;
const GAMMA_CLIP: f32 = 1.15;
const CENTER_SPIKE_SCALE: f32 = 0.40;
const W_PIXEL_LO_RATIO: f32 = 0.5;
const W_PIXEL_HI_RATIO: f32 = 1.5;
const SIGMA_TEX_LO_MIN: f32 = 4.0 / 255.0;
const SIGMA_TEX_TH_MULT: f32 = 1.25;
const SIGMA_TEX_SPAN: f32 = 8.0 / 255.0;
const CONF_FULL_WEIGHT: f32 = 0.78;
const CONF_HARD_OCCLUSION: f32 = -0.99;
const FLAT_SIGMA_LO: f32 = 1.5 / 255.0;
const FLAT_SIGMA_HI: f32 = 3.5 / 255.0;
const VALID_NONE: u8 = 0;
const VALID_DRIFT: u8 = 1;
const VALID_HIGH: u8 = 2;
const FADE_MIN_PIXELS: u32 = 16;
const FADE_DEADZONE: f32 = 1.75 / 255.0;
const FADE_MAX: f32 = 5.0 / 255.0;
const FADE_DAMP_END: f32 = 9.0 / 255.0;

fn classify_history_validity(in_bounds_warp: bool, conf: f32, conf_floor: f32) -> u8 {
    if in_bounds_warp && conf > CONF_HARD_OCCLUSION {
        if conf > conf_floor {
            VALID_HIGH
        } else {
            VALID_DRIFT
        }
    } else {
        VALID_NONE
    }
}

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

pub(super) fn cpu_sample_bilinear(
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

pub(super) fn cpu_sample_catmull_rom(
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

fn cpu_warp_history_pixel(
    geom: &StabiliseIirGeometry,
    history: &[f32],
    backward_flow: &[f32],
    confidence: &[f32],
    fx: u32,
    fy: u32,
    is_repeat: bool,
) -> ([f32; 2], f32, f32, bool) {
    let (mv_x, mv_y, conf) = if is_repeat {
        (0.0_f32, 0.0_f32, 1.0_f32)
    } else {
        let gx = ((fx as f32 - 1.5) * 0.25).clamp(0.0, (geom.blocks_x - 1) as f32);
        let gy = ((fy as f32 - 1.5) * 0.25).clamp(0.0, (geom.blocks_y - 1) as f32);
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
            let nbx = (fx >> 2).min(geom.blocks_x - 1);
            let nby = (fy >> 2).min(geom.blocks_y - 1);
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
            let c00 = confidence[idx00];
            let c10 = confidence[idx10];
            let c01 = confidence[idx01];
            let c11 = confidence[idx11];
            let all_valid = c00 > CONF_HARD_OCCLUSION
                && c10 > CONF_HARD_OCCLUSION
                && c01 > CONF_HARD_OCCLUSION
                && c11 > CONF_HARD_OCCLUSION;
            let c_min = if all_valid {
                c00.min(c10).min(c01.min(c11))
            } else {
                -1.0
            };
            (mv_x, mv_y, c_min)
        }
    };

    let sx = fx as f32 + mv_x;
    let sy = fy as f32 + mv_y;
    let in_bounds_warp = sx >= -0.5
        && sx <= (geom.width - 1) as f32 + 0.5
        && sy >= -0.5
        && sy <= (geom.height - 1) as f32 + 0.5;
    let rx = sx.round();
    let ry = sy.round();
    let frac_x = (sx - rx).abs();
    let frac_y = (sy - ry).abs();
    let f_frac = frac_x.max(frac_y);

    let channels_usize = geom.channels as usize;
    let mut warped = [0.0_f32; 2];
    for lane in 0..geom.channels {
        let lane_usize = lane as usize;
        warped[lane_usize] = if frac_x < FRAC_FAST_PATH && frac_y < FRAC_FAST_PATH {
            let ix = rx.clamp(0.0, (geom.width - 1) as f32) as u32;
            let iy = ry.clamp(0.0, (geom.height - 1) as f32) as u32;
            history[(iy * geom.width + ix) as usize * channels_usize + lane_usize]
        } else {
            cpu_sample_catmull_rom(history, geom.width, geom.height, geom.channels, lane, sx, sy)
        };
    }

    (warped, conf, f_frac, in_bounds_warp)
}

#[expect(
    clippy::too_many_arguments,
    reason = "CPU reference mirrors the shader inputs directly"
)]
pub(super) fn cpu_stabilise_iir(
    geom: &StabiliseIirGeometry,
    preset: StabilisePreset,
    sigma_est: f32,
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

    let th_mad = preset.resolve_th_mad(sigma_est);
    let is_repeat = (pair_flags & PAIR_FLAG_REPEAT) != 0;
    let pixels = (geom.width * geom.height) as usize;
    let mut warped_frame = vec![[0.0_f32; 2]; pixels];
    let mut conf_frame = vec![0.0_f32; pixels];
    let mut f_frac_frame = vec![0.0_f32; pixels];
    let mut in_bounds_frame = vec![false; pixels];
    let mut valid_frame = vec![VALID_NONE; pixels];

    for py in 0..geom.height {
        for px in 0..geom.width {
            let idx = (py * geom.width + px) as usize;
            let (warped, conf, f_frac, in_bounds) =
                cpu_warp_history_pixel(geom, history, backward_flow, confidence, px, py, is_repeat);
            warped_frame[idx] = warped;
            conf_frame[idx] = conf;
            f_frac_frame[idx] = f_frac;
            in_bounds_frame[idx] = in_bounds;
            valid_frame[idx] = classify_history_validity(in_bounds, conf, preset.conf_floor);
        }
    }

    let groups_x = geom.width.div_ceil(IIR_TILE);
    let groups_y = geom.height.div_ceil(IIR_TILE);
    let mut output = vec![0.0_f32; total_elems];

    let width_i32 = geom.width as i32;
    let height_i32 = geom.height as i32;
    let channels_usize = geom.channels as usize;

    for wg_y in 0..groups_y {
        for wg_x in 0..groups_x {
            let mut fade_diff_sum = [0.0_f32; 2];
            let mut fade_count = 0_u32;

            for ly in 0..IIR_TILE {
                for lx in 0..IIR_TILE {
                    let px = wg_x * IIR_TILE + lx;
                    let py = wg_y * IIR_TILE + ly;
                    if px >= geom.width || py >= geom.height {
                        continue;
                    }

                    let idx = (py * geom.width + px) as usize;
                    if in_bounds_frame[idx] && conf_frame[idx] >= preset.conf_floor {
                        fade_count += 1;
                        let center_idx = idx * channels_usize;
                        for lane in 0..channels_usize {
                            fade_diff_sum[lane] += denoised[center_idx + lane] - warped_frame[idx][lane];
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
                let fade_deadzone = FADE_DEADZONE.min(th_mad);
                let capped_excess = (abs_delta - fade_deadzone).clamp(0.0, FADE_MAX - fade_deadzone);
                fade_shift[lane] = if delta_mu >= 0.0 {
                    capped_excess
                } else {
                    -capped_excess
                };
                let w_fade_lane = if abs_delta <= FADE_MAX {
                    1.0_f32
                } else {
                    ((FADE_DAMP_END - abs_delta) / (FADE_DAMP_END - FADE_MAX)).clamp(0.0, 1.0)
                };
                w_fade = w_fade.min(w_fade_lane);
            }

            for ly in 0..IIR_TILE {
                for lx in 0..IIR_TILE {
                    let px = wg_x * IIR_TILE + lx;
                    let py = wg_y * IIR_TILE + ly;
                    if px >= geom.width || py >= geom.height {
                        continue;
                    }

                    let idx = (py * geom.width + px) as usize;
                    let pixel_idx = idx * channels_usize;
                    let center_valid = valid_frame[idx];
                    let mut h_clamped = [0.0_f32; 2];
                    let mut d_eff = 0.0_f32;
                    let mut sigma_max = 0.0_f32;

                    for lane in 0..channels_usize {
                        let current = denoised[pixel_idx + lane];
                        let h_shifted = (warped_frame[idx][lane] + fade_shift[lane]).clamp(0.0, 1.0);

                        let mut sum = 0.0_f32;
                        for dy in -1..=1_i32 {
                            let ny = (py as i32 + dy).clamp(0, height_i32 - 1) as u32;
                            for dx in -1..=1_i32 {
                                let nx = (px as i32 + dx).clamp(0, width_i32 - 1) as u32;
                                sum += denoised[(ny * geom.width + nx) as usize * channels_usize + lane];
                            }
                        }
                        let mean = sum / 9.0;

                        let mut var_sum = 0.0_f32;
                        let mut mad_sum = 0.0_f32;
                        let mut valid_cnt = 0_u32;
                        for dy in -1..=1_i32 {
                            let ny = (py as i32 + dy).clamp(0, height_i32 - 1) as u32;
                            for dx in -1..=1_i32 {
                                let nx = (px as i32 + dx).clamp(0, width_i32 - 1) as u32;
                                let nb_idx = (ny * geom.width + nx) as usize;
                                let c_nb = denoised[nb_idx * channels_usize + lane];
                                let diff = c_nb - mean;
                                var_sum += diff * diff;
                                if center_valid != VALID_NONE && valid_frame[nb_idx] == center_valid {
                                    let h_nb =
                                        (warped_frame[nb_idx][lane] + fade_shift[lane]).clamp(0.0, 1.0);
                                    mad_sum += (h_nb - c_nb).abs();
                                    valid_cnt += 1;
                                }
                            }
                        }
                        let sigma = (var_sum / 9.0).max(0.0).sqrt();
                        sigma_max = sigma_max.max(sigma);

                        let half_width = (GAMMA_CLIP * sigma).max(th_mad);
                        h_clamped[lane] = h_shifted.clamp(mean - half_width, mean + half_width);

                        let center_diff = (h_shifted - current).abs();
                        let mad_3x3 = if valid_cnt > 0 {
                            mad_sum / valid_cnt as f32
                        } else {
                            center_diff
                        };
                        let d_lane = mad_3x3.max(CENTER_SPIKE_SCALE * center_diff);
                        d_eff = d_eff.max(d_lane);
                    }

                    let th = th_mad.max(f32::MIN_POSITIVE);
                    let w_pixel = 1.0 - smoothstep(W_PIXEL_LO_RATIO * th, W_PIXEL_HI_RATIO * th, d_eff);

                    let conf = conf_frame[idx];
                    let w_conf_base = if in_bounds_frame[idx] && conf > preset.conf_floor {
                        ((conf - preset.conf_floor) / (CONF_FULL_WEIGHT - preset.conf_floor).max(0.05))
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let w_conf = if in_bounds_frame[idx] && conf > CONF_HARD_OCCLUSION {
                        let flat_w = 1.0 - smoothstep(FLAT_SIGMA_LO, FLAT_SIGMA_HI, sigma_max);
                        w_conf_base.max(flat_w)
                    } else {
                        0.0
                    };

                    let sigma_tex_lo = SIGMA_TEX_LO_MIN.max(SIGMA_TEX_TH_MULT * th_mad);
                    let sigma_tex_hi = sigma_tex_lo + SIGMA_TEX_SPAN;
                    let frac_factor = smoothstep(FRAC_FAST_PATH, FRAC_DAMP_HI, f_frac_frame[idx]);
                    let tex_factor = smoothstep(sigma_tex_lo, sigma_tex_hi, sigma_max);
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
