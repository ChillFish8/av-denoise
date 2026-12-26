use crate::gpu::{GpuClient, WORD_BYTES};
use crate::nl4d::stabilise::StabilizeStrength;
use crate::nl4d::stabilise::kernels::{
    FirPushValues,
    StabiliseFirBindings,
    StabiliseFirGeometry,
    launch_stabilise_fir,
};

const FIR_TILE: u32 = 16;
const MV_DISCONTINUITY_THRESH: f32 = 0.5;
const FRAC_FAST_PATH: f32 = 0.05;
const FRAC_DAMP_HI: f32 = 0.25;
const CENTER_SPIKE_SCALE: f32 = 0.45;
const W_PIXEL_LO_RATIO: f32 = 0.5;
const W_PIXEL_HI_RATIO: f32 = 1.5;
const SIGMA_TEX_LO: f32 = 2.75 / 255.0;
const SIGMA_TEX_HI: f32 = 9.5 / 255.0;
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

#[derive(Debug, Copy, Clone, PartialEq)]
pub(super) struct FirPresetSpec {
    pub max_blend: f32,
    pub detail_min_weight: f32,
    pub th_mad_min: f32,
    pub th_mad_max: f32,
    pub sigma_scale: f32,
    pub conf_floor: f32,
}

impl FirPresetSpec {
    pub(super) fn resolve_th_mad(self, sigma_est: f32) -> f32 {
        let sigma = if sigma_est.is_finite() {
            sigma_est.max(0.0)
        } else {
            0.0
        };

        (self.th_mad_min + self.sigma_scale * sigma).clamp(self.th_mad_min, self.th_mad_max)
    }

    pub(super) fn push_values(self, sigma_est: f32) -> FirPushValues {
        FirPushValues {
            max_blend: self.max_blend,
            detail_min_weight: self.detail_min_weight,
            th_mad: self.resolve_th_mad(sigma_est),
            conf_floor: self.conf_floor,
        }
    }
}

pub(super) fn fir_preset(strength: StabilizeStrength) -> FirPresetSpec {
    match strength {
        StabilizeStrength::VeryLow => FirPresetSpec {
            max_blend: 0.30,
            detail_min_weight: 0.15 / 0.30,
            th_mad_min: 1.00 / 255.0,
            th_mad_max: 1.80 / 255.0,
            sigma_scale: 0.16,
            conf_floor: 0.55,
        },
        StabilizeStrength::Low => FirPresetSpec {
            max_blend: 0.45,
            detail_min_weight: 0.22 / 0.45,
            th_mad_min: 1.40 / 255.0,
            th_mad_max: 2.50 / 255.0,
            sigma_scale: 0.24,
            conf_floor: 0.45,
        },
        StabilizeStrength::Medium => FirPresetSpec {
            max_blend: 0.60,
            detail_min_weight: 0.28 / 0.60,
            th_mad_min: 1.85 / 255.0,
            th_mad_max: 3.25 / 255.0,
            sigma_scale: 0.32,
            conf_floor: 0.35,
        },
        StabilizeStrength::High => FirPresetSpec {
            max_blend: 0.72,
            detail_min_weight: 0.32 / 0.72,
            th_mad_min: 2.35 / 255.0,
            th_mad_max: 4.05 / 255.0,
            sigma_scale: 0.42,
            conf_floor: 0.25,
        },
        StabilizeStrength::VeryHigh => FirPresetSpec {
            max_blend: 0.85,
            detail_min_weight: 0.35 / 0.85,
            th_mad_min: 2.90 / 255.0,
            th_mad_max: 4.85 / 255.0,
            sigma_scale: 0.52,
            conf_floor: 0.20,
        },
    }
}

fn classify_validity(in_bounds_warp: bool, conf: f32, conf_floor: f32) -> u8 {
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

fn sample_bilinear(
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

fn sample_catmull_rom(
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

    let tap0 = sample_bilinear(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y - 1.0,
    );
    let tap1 = sample_bilinear(
        plane,
        width,
        height,
        channels,
        lane,
        base_x - 1.0,
        base_y + off12_y,
    );
    let tap2 = sample_bilinear(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + off12_x,
        base_y + off12_y,
    );
    let tap3 = sample_bilinear(
        plane,
        width,
        height,
        channels,
        lane,
        base_x + 2.0,
        base_y + off12_y,
    );
    let tap4 = sample_bilinear(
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

fn warp_neighbour_pixel(
    geom: &StabiliseFirGeometry,
    nb_plane: &[f32],
    mv_slice: &[f32],
    conf_slice: &[f32],
    fx: u32,
    fy: u32,
) -> ([f32; 2], f32, f32, bool) {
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

    let vx00 = mv_slice[idx00 * 2];
    let vy00 = mv_slice[idx00 * 2 + 1];
    let vx10 = mv_slice[idx10 * 2];
    let vy10 = mv_slice[idx10 * 2 + 1];
    let vx01 = mv_slice[idx01 * 2];
    let vy01 = mv_slice[idx01 * 2 + 1];
    let vx11 = mv_slice[idx11 * 2];
    let vy11 = mv_slice[idx11 * 2 + 1];

    let span_x = vx00.max(vx10).max(vx01.max(vx11)) - vx00.min(vx10).min(vx01.min(vx11));
    let span_y = vy00.max(vy10).max(vy01.max(vy11)) - vy00.min(vy10).min(vy01.min(vy11));

    let (mv_x, mv_y, conf) = if span_x > MV_DISCONTINUITY_THRESH || span_y > MV_DISCONTINUITY_THRESH {
        let nbx = (fx >> 2).min(geom.blocks_x - 1);
        let nby = (fy >> 2).min(geom.blocks_y - 1);
        let nb_idx = (nby * geom.blocks_x + nbx) as usize;
        (mv_slice[nb_idx * 2], mv_slice[nb_idx * 2 + 1], conf_slice[nb_idx])
    } else {
        let top_x = (vx10 - vx00).mul_add(wx, vx00);
        let bot_x = (vx11 - vx01).mul_add(wx, vx01);
        let mv_x = (bot_x - top_x).mul_add(wy, top_x);
        let top_y = (vy10 - vy00).mul_add(wx, vy00);
        let bot_y = (vy11 - vy01).mul_add(wx, vy01);
        let mv_y = (bot_y - top_y).mul_add(wy, top_y);
        let c00 = conf_slice[idx00];
        let c10 = conf_slice[idx10];
        let c01 = conf_slice[idx01];
        let c11 = conf_slice[idx11];
        let all_valid = c00 > CONF_HARD_OCCLUSION
            && c10 > CONF_HARD_OCCLUSION
            && c01 > CONF_HARD_OCCLUSION
            && c11 > CONF_HARD_OCCLUSION;
        let min_conf = if all_valid {
            c00.min(c10).min(c01.min(c11))
        } else {
            -1.0
        };
        (mv_x, mv_y, min_conf)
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
            nb_plane[(iy * geom.width + ix) as usize * channels_usize + lane_usize]
        } else {
            sample_catmull_rom(nb_plane, geom.width, geom.height, geom.channels, lane, sx, sy)
        };
    }

    (warped, conf, f_frac, in_bounds_warp)
}

pub(super) fn cpu_stabilise_fir(
    geom: &StabiliseFirGeometry,
    values: FirPushValues,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
) -> Vec<f32> {
    let frame_elems = (geom.width * geom.height * geom.channels) as usize;
    let centre_base = centre_slot as usize * frame_elems;
    let centre = &frames[centre_base..centre_base + frame_elems];

    let active_neighbours = geom.neighbours as usize;
    let has_active = neighbour_slots[..active_neighbours]
        .iter()
        .any(|&slot| slot != u32::MAX);
    if !has_active {
        return centre.to_vec();
    }

    let pixels = (geom.width * geom.height) as usize;
    let width_i32 = geom.width as i32;
    let height_i32 = geom.height as i32;
    let channels_usize = geom.channels as usize;

    let mut flat_w_frame = vec![0.0_f32; pixels];
    let mut tex_factor_frame = vec![0.0_f32; pixels];
    for py in 0..geom.height {
        for px in 0..geom.width {
            let mut sigma_max = 0.0_f32;
            for lane in 0..channels_usize {
                let mut sum = 0.0_f32;
                for dy in -1..=1_i32 {
                    let ny = (py as i32 + dy).clamp(0, height_i32 - 1) as u32;
                    for dx in -1..=1_i32 {
                        let nx = (px as i32 + dx).clamp(0, width_i32 - 1) as u32;
                        sum += centre[(ny * geom.width + nx) as usize * channels_usize + lane];
                    }
                }
                let mean = sum / 9.0;

                let mut var_sum = 0.0_f32;
                for dy in -1..=1_i32 {
                    let ny = (py as i32 + dy).clamp(0, height_i32 - 1) as u32;
                    for dx in -1..=1_i32 {
                        let nx = (px as i32 + dx).clamp(0, width_i32 - 1) as u32;
                        let val = centre[(ny * geom.width + nx) as usize * channels_usize + lane];
                        let diff = val - mean;
                        var_sum += diff * diff;
                    }
                }
                let sigma = (var_sum / 9.0).max(0.0).sqrt();
                sigma_max = sigma_max.max(sigma);
            }
            let idx = (py * geom.width + px) as usize;
            flat_w_frame[idx] = 1.0 - smoothstep(FLAT_SIGMA_LO, FLAT_SIGMA_HI, sigma_max);
            tex_factor_frame[idx] = smoothstep(SIGMA_TEX_LO, SIGMA_TEX_HI, sigma_max);
        }
    }

    let mut acc = vec![[0.0_f32; 2]; pixels];
    let mut raw_w_sum = vec![0.0_f32; pixels];
    let mut no_detail_sum = vec![0.0_f32; pixels];

    let groups_x = geom.width.div_ceil(FIR_TILE);
    let groups_y = geom.height.div_ceil(FIR_TILE);
    let th = values.th_mad.max(f32::MIN_POSITIVE);

    for (nb_k, &slot) in neighbour_slots[..active_neighbours].iter().enumerate() {
        if slot == u32::MAX {
            continue;
        }

        let nb_base = slot as usize * frame_elems;
        let nb_plane = &frames[nb_base..nb_base + frame_elems];
        let mv_base = nb_k * geom.mv_stride as usize;
        let conf_base = nb_k * geom.conf_stride as usize;
        let mv_slice = &subpixel_mv[mv_base..mv_base + geom.mv_stride as usize];
        let conf_slice = &confidence[conf_base..conf_base + geom.conf_stride as usize];

        let mut warped_frame = vec![[0.0_f32; 2]; pixels];
        let mut conf_frame = vec![0.0_f32; pixels];
        let mut f_frac_frame = vec![0.0_f32; pixels];
        let mut in_bounds_frame = vec![false; pixels];
        let mut valid_frame = vec![VALID_NONE; pixels];

        for py in 0..geom.height {
            for px in 0..geom.width {
                let idx = (py * geom.width + px) as usize;
                let (warped, conf, f_frac, in_bounds) =
                    warp_neighbour_pixel(geom, nb_plane, mv_slice, conf_slice, px, py);
                warped_frame[idx] = warped;
                conf_frame[idx] = conf;
                f_frac_frame[idx] = f_frac;
                in_bounds_frame[idx] = in_bounds;
                valid_frame[idx] = classify_validity(in_bounds, conf, values.conf_floor);
            }
        }

        for wg_y in 0..groups_y {
            for wg_x in 0..groups_x {
                let mut fade_diff_sum = [0.0_f32; 2];
                let mut fade_count = 0_u32;

                for ly in 0..FIR_TILE {
                    for lx in 0..FIR_TILE {
                        let px = wg_x * FIR_TILE + lx;
                        let py = wg_y * FIR_TILE + ly;
                        if px >= geom.width || py >= geom.height {
                            continue;
                        }

                        let idx = (py * geom.width + px) as usize;
                        if valid_frame[idx] == VALID_HIGH {
                            fade_count += 1;
                            let pixel_idx = idx * channels_usize;
                            for lane in 0..channels_usize {
                                fade_diff_sum[lane] += centre[pixel_idx + lane] - warped_frame[idx][lane];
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
                    let fade_deadzone = FADE_DEADZONE.min(values.th_mad);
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

                for ly in 0..FIR_TILE {
                    for lx in 0..FIR_TILE {
                        let px = wg_x * FIR_TILE + lx;
                        let py = wg_y * FIR_TILE + ly;
                        if px >= geom.width || py >= geom.height {
                            continue;
                        }

                        let idx = (py * geom.width + px) as usize;
                        let pixel_idx = idx * channels_usize;
                        let center_valid = valid_frame[idx];
                        let mut nb_shifted = [0.0_f32; 2];
                        let mut d_eff = 0.0_f32;

                        for lane in 0..channels_usize {
                            let current = centre[pixel_idx + lane];
                            let shifted = (warped_frame[idx][lane] + fade_shift[lane]).clamp(0.0, 1.0);
                            nb_shifted[lane] = shifted;

                            let mut mad_sum = 0.0_f32;
                            let mut valid_cnt = 0_u32;
                            for dy in -2..=2_i32 {
                                let ny = (py as i32 + dy).clamp(0, height_i32 - 1) as u32;
                                for dx in -2..=2_i32 {
                                    let nx = (px as i32 + dx).clamp(0, width_i32 - 1) as u32;
                                    let nb_idx = (ny * geom.width + nx) as usize;
                                    if center_valid != VALID_NONE && valid_frame[nb_idx] == center_valid {
                                        let h_nb =
                                            (warped_frame[nb_idx][lane] + fade_shift[lane]).clamp(0.0, 1.0);
                                        let c_nb = centre[nb_idx * channels_usize + lane];
                                        mad_sum += (h_nb - c_nb).abs();
                                        valid_cnt += 1;
                                    }
                                }
                            }

                            let center_diff = (shifted - current).abs();
                            let mad_5x5 = if valid_cnt > 0 {
                                mad_sum / valid_cnt as f32
                            } else {
                                center_diff
                            };
                            let d_lane = mad_5x5.max(CENTER_SPIKE_SCALE * center_diff);
                            d_eff = d_eff.max(d_lane);
                        }

                        let w_pixel = 1.0 - smoothstep(W_PIXEL_LO_RATIO * th, W_PIXEL_HI_RATIO * th, d_eff);
                        let conf = conf_frame[idx];
                        let w_conf_base = if in_bounds_frame[idx] && conf > values.conf_floor {
                            ((conf - values.conf_floor) / (CONF_FULL_WEIGHT - values.conf_floor).max(0.05))
                                .clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let w_conf = if in_bounds_frame[idx] && conf > CONF_HARD_OCCLUSION {
                            w_conf_base.max(flat_w_frame[idx])
                        } else {
                            0.0
                        };

                        let frac_factor = smoothstep(FRAC_FAST_PATH, FRAC_DAMP_HI, f_frac_frame[idx]);
                        let w_detail =
                            1.0 - (1.0 - values.detail_min_weight) * frac_factor * tex_factor_frame[idx];

                        let w_no_detail = w_conf * w_pixel * w_fade;
                        let raw_w = w_no_detail * w_detail;
                        if raw_w > 0.0 {
                            no_detail_sum[idx] += w_no_detail;
                            raw_w_sum[idx] += raw_w;
                            for lane in 0..channels_usize {
                                acc[idx][lane] = raw_w.mul_add(nb_shifted[lane], acc[idx][lane]);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut output = vec![0.0_f32; frame_elems];
    for idx in 0..pixels {
        let total_blend = if raw_w_sum[idx] > 0.0 {
            let effective_max_blend = values.max_blend * (raw_w_sum[idx] / no_detail_sum[idx]);
            let natural_blend = raw_w_sum[idx] / (1.0 + raw_w_sum[idx]);
            natural_blend.min(effective_max_blend)
        } else {
            0.0
        };

        let pixel_idx = idx * channels_usize;
        for lane in 0..channels_usize {
            let current = centre[pixel_idx + lane];
            output[pixel_idx + lane] = if total_blend > 0.0 {
                let nb_mean = acc[idx][lane] / raw_w_sum[idx];
                total_blend.mul_add(nb_mean - current, current)
            } else {
                current
            };
        }
    }

    output
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper uploads inputs, dispatches nl4d_stabilise_fir, and reads output"
)]
pub(super) fn run_fir_gpu(
    client: &GpuClient,
    geom: &StabiliseFirGeometry,
    values: FirPushValues,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
) -> Vec<f32> {
    let frames_gpu = client.upload(frames).expect("upload frames ring");
    let mv_gpu = if subpixel_mv.is_empty() {
        client.upload(&[0.0_f32]).expect("upload dummy mv")
    } else {
        client.upload(subpixel_mv).expect("upload subpixel_mv")
    };
    let conf_gpu = if confidence.is_empty() {
        client.upload(&[0.0_f32]).expect("upload dummy confidence")
    } else {
        client.upload(confidence).expect("upload confidence")
    };
    let slots_gpu = if neighbour_slots.is_empty() {
        client.upload(&[u32::MAX]).expect("upload dummy slots")
    } else {
        client.upload(neighbour_slots).expect("upload neighbour_slots")
    };
    let out_gpu = client
        .alloc(u64::from(geom.width * geom.height * geom.channels) * WORD_BYTES)
        .expect("alloc fir output");

    launch_stabilise_fir(
        client,
        geom,
        values,
        centre_slot,
        StabiliseFirBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            confidence: conf_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            output: out_gpu.whole(),
        },
    )
    .expect("launch_stabilise_fir");

    client.read(&out_gpu).expect("read fir output")
}

pub(super) fn synthetic_fir_ring(width: u32, height: u32, channels: u32, ring_frames: u32) -> Vec<f32> {
    let frame_elems = (width * height * channels) as usize;
    let mut ring = Vec::with_capacity(ring_frames as usize * frame_elems);
    for slot in 0..ring_frames {
        let phase = 0.25 + slot as f32 * 0.03;
        let delta = ((slot as f32) - (ring_frames as f32 * 0.5)) * 0.0025;
        for row in 0..height {
            for col in 0..width {
                let fx = col as f32 / width as f32;
                let fy = row as f32 / height as f32;
                for lane in 0..channels {
                    let lane_offset = lane as f32 * 0.19;
                    let base = 0.5
                        + 0.22 * (fx * std::f32::consts::TAU + phase + lane_offset).sin()
                        + 0.14 * (fy * 3.0 * std::f32::consts::PI - phase * 0.4).cos();
                    let jitter =
                        delta * (((col * 17 + row * 31 + lane * 13 + slot * 7) % 11) as f32 / 10.0 - 0.5);
                    ring.push((base + jitter).clamp(0.0, 1.0));
                }
            }
        }
    }
    ring
}

#[expect(
    clippy::too_many_arguments,
    reason = "parity assertion helper forwards all kernel inputs to CPU and GPU paths"
)]
pub(super) fn assert_fir_gpu_cpu_parity(
    geom: &StabiliseFirGeometry,
    values: FirPushValues,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    label: &str,
) -> Vec<f32> {
    let client = crate::testing::test_gpu_client();
    let expected = cpu_stabilise_fir(
        geom,
        values,
        centre_slot,
        frames,
        subpixel_mv,
        confidence,
        neighbour_slots,
    );
    let actual = run_fir_gpu(
        &client,
        geom,
        values,
        centre_slot,
        frames,
        subpixel_mv,
        confidence,
        neighbour_slots,
    );

    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(exp, act)| (exp - act).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "{label}: GPU/CPU parity failed (max_abs_diff={max_diff})"
    );
    actual
}

pub(super) fn make_fir_geom(width: u32, height: u32, channels: u32, radius: u32) -> StabiliseFirGeometry {
    let client = crate::testing::test_gpu_client();
    let align = crate::engine::align::StorageAlign::from_gpu_client(&client);
    let grid = crate::motion::pass::grid::fine_motion_ctx(width, height, 0, align);
    StabiliseFirGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours: 2 * radius,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames: 2 * radius + 1,
    }
}
